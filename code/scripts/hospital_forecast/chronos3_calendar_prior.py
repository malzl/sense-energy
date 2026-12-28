"""Bank holidays, the day after and the Christmas period: Chronos-3 Large with and without a
known calendar input, and a Sunday-based prior.

Question: the univariate Chronos-2 forecast was 19.6% too high on bank holidays and 14.2% too
low on the day after (special_days/dense_scores.csv), and its calendar inputs did not fix it.
Does Chronos-3 Large, with 683 days of history, have the same miss, and does a known-future
holiday flag or a simple Sunday prior remove it?

Protocol
- Rows: the one-day-ahead daily issues of the test year (special_days/daily_issues.parquet,
  issued on the day before), in priority order: bank holidays and the day after a bank
  holiday; 100 ordinary site-days drawn at random (seed 413) as a control; the Christmas period
  (special_days/calendar.csv: 24 and 27 to 31 December and 2 January, the days of the period that
  are not bank holidays). On each special day, 30 sites drawn at random (seed 413, the same on
  every day): the bootstrap draws whole days, so more sites on a day add little.
- Variants, all Chronos-3 Large (revision 7145d9f8), float32, 32,768 half-hours of history,
  cross_learning=False, symmetric averaging off (as the CPU replay in chronos3_head_finetune.py):
  "uni" (no input) and "flag" (a known-future input that is 1 on bank holidays, 0 otherwise,
  over the whole history and the forecast day). A first version also flagged 24 December to
  1 January; it was dropped before any flag forecast finished, because the weekdays between
  Christmas and New Year 2025 ran at 100-105% of an ordinary weekday.
- Prior: "sunday": for each half-hour, the empirical quantiles of the last six Sundays at the same
  local half-hour; "pool": the quantile average of "uni" and "sunday" on bank holidays (on
  other days "pool" is "uni", so it changes nothing there).
- Also scored on the same site-days: Chronos-2 and the tree-based model with calendar inputs
  from the earlier special-day study (special_days/dense_site_days.parquet).
- Scores: site-scaled CRPS (exact CRPS of the 13 quantiles, uncertainty.crps) and bias of the
  median for each kind of day; paired
  differences against "uni" with 95% intervals from 3,999 bootstrap draws of whole days, and the
  share of sites whose CRPS fell.

Steps:
    project env:  python chronos3_calendar_prior.py prepare
    chronos3 env: python chronos3_calendar_prior.py predict --variant uni flag
    project env:  python chronos3_calendar_prior.py score
Outputs in results/experiments/hospital_forecast/main/chronos3_calendar/.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

THREADS = int(os.environ.get("THREADS", "3"))
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = str(THREADS)
DEVICE = os.environ.get("DEVICE", "cpu")
if DEVICE == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
STUDY = HERE.parents[2] / "results/experiments/hospital_forecast/main"
OUT = STUDY / "chronos3_calendar"
CONTEXT = 32768
LEVELS = [0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95]
GROUPS = ("bank holiday", "day after a bank holiday", "ordinary day", "Christmas period")
CONTROL = 100
PER_DAY = 30
SUNDAYS = 6
SEED = 413
DRAWS = 3999
# Earlier special-day study, same lead-1 readings: Chronos-2 (13 levels) and the tree-based model
# with calendar inputs.
EARLIER = {"chronos2_load_common13": "chronos2", "lgb_q_calendar": "tree_calendar"}
LARGE_REVISION = "7145d9f8c5e26d06b13dd03a26cb3276e22be9f6"


def dest():
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT


def save_npz(path, **arrays):
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".npz") as tmp:
        np.savez(tmp, **arrays)
    Path(tmp.name).replace(path)


# ---------------------------------------------------------------- project environment


def prepare():
    from design import load
    from foundation import LEVELS as BENCHMARK

    from sense_energy.experiments.features import _holiday_set

    assert list(BENCHMARK) == LEVELS
    _, _, arrays = load("main")
    out = dest()
    utc = pd.DatetimeIndex(pd.to_datetime(arrays["utc"]))
    utc = utc.tz_localize("UTC") if utc.tz is None else utc
    local = utc.tz_convert("Europe/London")
    day = local.normalize().tz_localize(None)
    # The meter stamps are local wall time with a UTC label (on spring-forward days 93% of meters
    # hold filled readings at stored 01:00-01:30). The design's day windows use tz_convert, so the
    # flag follows them (it lines up with the scored readings; in summer it runs 23:00-23:00 local).
    # The Sunday prior matches half-hours on the wall clock, so it stays aligned across clock
    # changes.
    wall = pd.DatetimeIndex(pd.to_datetime(arrays["utc"]))
    holidays = pd.DatetimeIndex(pd.to_datetime(sorted(_holiday_set(range(2022, 2028)))))
    # Bank holidays only: the weekdays between Christmas and New Year ran like ordinary weekdays
    # (figures_priors.py, December 2025), so flagging them would mislead the model.
    flag = day.isin(holidays).astype("float32")

    special = STUDY / "special_days"
    issues = pd.read_parquet(special / "daily_issues.parquet")
    kinds = pd.read_csv(special / "calendar.csv", parse_dates=["day"])[["day", "calendar_kind"]]
    keys = issues.merge(kinds, on="day", how="left")
    keys = keys[keys.eligible].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    ordinary = keys.index[keys.calendar_kind.eq("ordinary day")].to_numpy()
    control = rng.choice(ordinary, size=CONTROL, replace=False)
    special = keys[keys.calendar_kind.isin(GROUPS[:2] + GROUPS[3:])]
    special = special.groupby("day", group_keys=False).apply(
        lambda d: d.sample(min(PER_DAY, len(d)), random_state=SEED)
    )
    keys = pd.concat([special, keys.loc[control]]).copy()
    keys["group"] = pd.Categorical(keys.calendar_kind, GROUPS, ordered=True)
    keys = keys.sort_values(["group", "day", "j"]).reset_index(drop=True)
    last = keys["last"].to_numpy()
    start = keys["first"].to_numpy() - last - 1
    count = keys.n.to_numpy()
    steps = start[:, None] + np.minimum(np.arange(50), count[:, None] - 1)
    horizon = int((start + count).max())
    assert start.min() >= 0 and horizon <= 64 * 16
    save_npz(
        out / "inputs.npz",
        hist=arrays["hist"],
        y=arrays["y"],
        flag=flag,
        sunday=np.asarray(wall.dayofweek == 6),
        slot=np.asarray(wall.hour * 2 + wall.minute // 30).astype("int16"),
        j=keys.j.to_numpy(),
        last=last,
        first=keys["first"].to_numpy(),
        n=count,
        steps=steps,
        horizon=np.array(horizon),
        group=keys.group.cat.codes.to_numpy(),
        day=keys.day.dt.strftime("%Y-%m-%d").to_numpy().astype(str),
        site=keys.site.to_numpy().astype(str),
    )
    summary = keys.groupby("group", observed=True).agg(rows=("j", "size"), days=("day", "nunique"))
    print(summary.to_string(), "\nhorizon", horizon, flush=True)


# ---------------------------------------------------------------- chronos3 environment


def pipeline():
    import torch
    from chronos import Chronos3Pipeline

    torch.set_num_threads(THREADS)
    root = Path.home() / ".cache/huggingface/hub/models--amazon--chronos-3-large/snapshots"
    if DEVICE == "cpu":
        return Chronos3Pipeline.from_pretrained(
            str(root / LARGE_REVISION), device_map="cpu", dtype=torch.float32
        )
    return Chronos3Pipeline.from_pretrained(
        str(root / LARGE_REVISION), device_map=DEVICE, dtype=torch.bfloat16
    )


def _window(series, last, length):
    steps = last[:, None] + np.arange(1 - length, 1)
    window = series[steps.clip(min=0)].astype("float32")
    window[steps < 0] = np.nan
    return window


def predict(variants, stop=None, chunk=8):
    import torch

    out = dest()
    with np.load(out / "inputs.npz") as a:
        hist, flag = a["hist"], a["flag"]
        j, last, steps, horizon = a["j"], a["last"], a["steps"], int(a["horizon"])
    model = pipeline()
    for variant in variants:
        folder = out / variant
        folder.mkdir(exist_ok=True)
        start = monotonic()
        for lo in range(0, min(stop or len(j), len(j)), chunk):
            path = folder / f"{lo:05d}.npz"
            # A lock file lets two processes share the chunks of one variant.
            lock = path.with_suffix(".lock")
            if path.exists() or lock.exists():
                continue
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                continue
            hi = min(lo + chunk, len(j))
            history = np.stack(
                [
                    _window(hist[:, s], last[i : i + 1], CONTEXT)[0]
                    for i, s in zip(range(lo, hi), j[lo:hi])  # noqa: B905
                ]
            )
            if variant == "uni":
                inputs, batch = history[:, None, :], 1
            else:
                past = _window(flag, last[lo:hi], CONTEXT)
                past[np.isnan(past)] = 0.0
                future = flag[last[lo:hi, None] + 1 + np.arange(horizon)]
                inputs = [
                    dict(target=h, past_covariates={"flag": p}, future_covariates={"flag": f})
                    for h, p, f in zip(history, past, future)  # noqa: B905
                ]
                batch = 2
            with torch.inference_mode():
                q, _ = model.predict_quantiles(
                    inputs,
                    prediction_length=horizon,
                    quantile_levels=LEVELS,
                    context_length=CONTEXT,
                    batch_size=batch,
                    cross_learning=False,
                    symmetric_averaging=False,
                )
            values = torch.stack([x[0] for x in q]).float().numpy()
            raw = np.take_along_axis(values, steps[lo:hi, :, None], axis=1)
            assert np.isfinite(raw).all()
            save_npz(path, lo=np.array(lo), raw=raw)
            lock.unlink()
            print(f"{variant}: {hi}/{len(j)} ({monotonic() - start:.0f} s)", flush=True)


# ---------------------------------------------------------------- project environment


def _forecasts(variant, rows):
    folder = dest() / variant
    grid = np.full((rows, 50, len(LEVELS)), np.nan)
    for path in sorted(folder.glob("*.npz")):
        with np.load(path) as a:
            lo = int(a["lo"])
            grid[lo : lo + len(a["raw"])] = a["raw"]
    return np.sort(grid, axis=-1)


def _sunday(a):
    """Empirical quantiles of the last six Sundays at the same local half-hour."""
    hist, sunday, slot = a["hist"], a["sunday"], a["slot"]
    j, last, first, n = a["j"], a["last"], a["first"], a["n"]
    grid = np.full((len(j), 50, len(LEVELS)), np.nan)
    for i in range(len(j)):
        past = np.flatnonzero(sunday[: last[i] + 1])
        for k in range(n[i]):
            t = first[i] + k
            same = past[slot[past] == slot[t]][-SUNDAYS:]
            values = hist[same, j[i]]
            values = values[np.isfinite(values)]
            if len(values):
                grid[i, k] = np.quantile(values, LEVELS)
        grid[i, n[i] :] = grid[i, n[i] - 1]  # padding, as the model forecasts (never scored)
    return grid


def _site_scores(q, a, rows):
    """CRPS (exact, piecewise-linear quantiles as uncertainty.crps), bias of the median and import,
    each summed over the readings of the site-day."""
    from uncertainty import crps

    j, first, n = a["j"], a["first"], a["n"]
    y = np.full((len(j), 50), np.nan)
    for i in range(len(j)):
        y[i, : n[i]] = a["y"][first[i] : first[i] + n[i], j[i]]
    ok = np.isfinite(y) & np.isfinite(q).all(-1) & (np.arange(50) < n[:, None])
    score = np.zeros_like(y)
    score[ok] = crps(y[ok], q[ok], np.array(LEVELS))
    bias = np.where(ok, q[..., 6] - np.nan_to_num(y), 0).sum(1)
    total = np.where(ok, np.nan_to_num(y), 0).sum(1)
    return pd.DataFrame(dict(crps=score.sum(1), bias=bias, total=total))[rows]


def _earlier(meta, model):
    """Site-day sums of a model from the earlier special-day study (lead 1, same readings)."""
    d = pd.read_parquet(STUDY / "special_days/dense_site_days.parquet")
    d = d[d.model == model].assign(day=lambda f: f.day.astype(str).str[:10])
    d = d.rename(columns=dict(crps_sum="crps", error_sum="bias", actual_sum="total"))
    out = meta.merge(d[["day", "site", "crps", "bias", "total"]], on=["day", "site"], how="left")
    return out.set_axis(meta.index)


def _scaled(frame):
    """Mean over sites of 100 x summed score / summed import (as SitePanel)."""
    g = frame.groupby("site")[["crps", "bias", "total"]].sum()
    g = g[g.total > 0]
    return 100 * (g.crps / g.total).mean(), 100 * (g.bias / g.total).mean()


def _paired(frame, ref, rng):
    """Change in site-scaled CRPS and bias; bootstrap whole days."""
    days = frame.day.unique()
    both = frame.assign(rc=ref.crps.to_numpy(), rb=ref.bias.to_numpy())

    def stat(f):
        g = f.groupby("site")[["crps", "bias", "rc", "rb", "total"]].sum()
        g = g[g.total > 0]
        return (
            100 * ((g.crps - g.rc) / g.total).mean(),
            100 * ((g.bias - g.rb) / g.total).mean(),
            float(((g.crps - g.rc) < 0).mean()),
        )

    point = stat(both)
    by_day = {d: both[both.day == d] for d in days}
    draws = np.array(
        [stat(pd.concat([by_day[d] for d in rng.choice(days, len(days))])) for _ in range(DRAWS)]
    )
    lo, hi = np.percentile(draws[:, 0], [2.5, 97.5])
    blo, bhi = np.percentile(draws[:, 1], [2.5, 97.5])
    return dict(
        change=point[0],
        lo=lo,
        hi=hi,
        bias_change=point[1],
        bias_lo=blo,
        bias_hi=bhi,
        sites_better=point[2],
    )


def score():
    out = dest()
    # Our own file; the first preparation stored day and site as object arrays.
    with np.load(out / "inputs.npz", allow_pickle=True) as a:
        a = {k: a[k] for k in a.files}
    a["day"], a["site"] = a["day"].astype(str), a["site"].astype(str)
    rows = len(a["j"])
    forecasts = {v: _forecasts(v, rows) for v in ("uni", "flag") if (out / v).exists()}
    forecasts["sunday"] = _sunday(a)
    if "uni" in forecasts:
        averaged = (forecasts["uni"] + forecasts["sunday"]) / 2  # quantile average
        holiday = a["group"] == 0
        forecasts["pool"] = np.where(holiday[:, None, None], averaged, forecasts["uni"])
    meta = pd.DataFrame(dict(group=np.array(GROUPS)[a["group"]], day=a["day"], site=a["site"]))
    done = {v: np.isfinite(q).all((1, 2)) for v, q in forecasts.items()}
    rng = np.random.default_rng(SEED)
    records, paired = [], []
    for group in GROUPS:
        sel = (meta.group == group).to_numpy() & done.get("uni", np.zeros(rows, bool))
        if not sel.any():
            continue
        frames = {}
        for v, q in forecasts.items():
            if not done[v][sel].all():
                continue
            frames[v] = meta[sel].join(_site_scores(q, a, sel).set_index(meta[sel].index))
            crps, bias = _scaled(frames[v])
            records.append(
                dict(
                    group=group,
                    variant=v,
                    rows=int(sel.sum()),
                    days=int(meta[sel].day.nunique()),
                    crps=crps,
                    bias=bias,
                )
            )
        for model, label in EARLIER.items():
            f = _earlier(meta[sel], model)
            if f.crps.notna().all():
                frames[label] = f
                crps, bias = _scaled(f)
                records.append(
                    dict(
                        group=group,
                        variant=label,
                        rows=int(sel.sum()),
                        days=int(meta[sel].day.nunique()),
                        crps=crps,
                        bias=bias,
                    )
                )
        for v, f in frames.items():
            if v != "uni":
                paired.append(
                    dict(group=group, variant=v, reference="uni", **_paired(f, frames["uni"], rng))
                )
        # The flagged foundation model against the trained model that knows the calendar.
        if "flag" in frames and "tree_calendar" in frames:
            paired.append(
                dict(
                    group=group,
                    variant="flag",
                    reference="tree_calendar",
                    **_paired(frames["flag"], frames["tree_calendar"], rng),
                )
            )
    scores, paired = pd.DataFrame(records), pd.DataFrame(paired)
    scores.to_csv(out / "scores.csv", index=False)
    paired.to_csv(out / "paired.csv", index=False)
    print(scores.round(2).to_string(index=False))
    print(paired.round(2).to_string(index=False))
    (out / "summary.json").write_text(
        json.dumps(dict(scores=records, paired=paired.to_dict("records")), indent=1, default=float)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("step", choices=("prepare", "predict", "score"))
    parser.add_argument("--variant", nargs="+", choices=("uni", "flag"), default=("uni", "flag"))
    parser.add_argument("--stop", type=int, help="forecast only the rows before this one")
    args = parser.parse_args()
    if args.step == "prepare":
        prepare()
    elif args.step == "predict":
        predict(args.variant, args.stop)
    else:
        score()
