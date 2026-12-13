"""Event prior and steering of Chronos-3 Large on bank holidays (protocol H5, exploratory).

    .venv/bin/python code/scripts/hospital_forecast_v2/steering.py prior     # prior table and arm C (CPU)
    CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 nice -n 19 /home/malzn/fm-envs/chronos3/bin/python \
        code/scripts/hospital_forecast_v2/steering.py gpu                    # arms D, E, F, E-text, B replay
    .venv/bin/python code/scripts/hospital_forecast_v2/steering.py score     # contrasts and summary (CPU)
    /home/malzn/fm-envs/chronos3/bin/python code/scripts/hospital_forecast_v2/steering.py test  # unit checks

Cases are the lead-1 event cases of inputs/events.parquet (holiday, after and placebo site-days). Arm A is
``large_c32768_none`` (history only) and arm B ``large_c32768_flag`` (history plus the bank-holiday flag as past and
future covariate), both from foundation.py: all history up to 32,768 slots from the site's first original reading,
cross-learning, symmetric averaging, trend differencing and context upsampling off, bfloat16.

Rules (pre-registered in protocol.html, row H5; fixed before any steered forecast was scored)

1. Prior, prequential. Band = target slots 16-35 (08:00-18:00 local). For a holiday case (site j, date d) use only
   arm-B holiday cases whose holiday date is strictly earlier than d. For each such case e,
   r_e = median over band slots with original readings of (y - B median) / L_e, where L_e is the mean of ``hist``
   over the 336 slots ending at e's issue row. Only readings available at d's issue enter: when e is the day before
   d (25 -> 26 December), its band slots after d's issue row (16:30-18:00) are left out. Site value = median of the
   site's earlier r (n_s cases); pooled = median of all earlier r; m = number of earlier holiday dates;
   pooled shrunk = pooled * m / (m + 2); shift = n_s / (n_s + 3) * site + 3 / (n_s + 3) * pooled shrunk (pooled
   shrunk alone when n_s = 0). No prior (arm = B unchanged) when m < 3 or |shift| < 0.01. Shift in kWh per band
   slot = shift * L of the target case.
2. Arm C (direct): B's quantiles + shift_kWh on band slots, floored at 0 and re-sorted.
3. Arm D (numeric covariates): B's inputs plus ``event_window`` (1 on band slots of bank holidays that have a prior:
   past entries for earlier holidays inside the context, future entries for the target) and ``event_shift`` (the
   shift ratio on those slots; for a past holiday the prior as computed at that holiday's own issue for this site;
   0 elsewhere). Same model, context and inference settings as B (``predict_quantiles``, batch 32 rows).
4. Arm E (text steering): B's inputs (flag past and future) plus one Chronos-3 ``level_shift`` statement over the
   band steps of the forecast window (step 0 = first slot after the last context timestamp; steps computed from the
   stored wall-clock timestamps, 31-50 for these lead-1 cases), written in the release's TEMPORARY level-shift form
   "a temporary [positive|negative] level shift, occurring at S steps into the forecast window, returning to the
   previous baseline S+20 steps into the forecast window, with a height about R of the context range." with
   R = |shift_kWh| / (max - min of the exact input window), two decimals (two significant digits if that would
   read 0.00); no statement when the range is 0. Run through ``predict_df`` with ``future_df`` (the flag) and
   ``text``; text forces cross-learning, symmetric averaging, trend differencing and upsampling off, B's setting.
   The same ``predict_df`` call without text (arm ``Breplay``) checks that this path reproduces B.
5. Arm F (placebo): arm E on the placebo cases (same weekday one week before a holiday) with that holiday's prior
   for the site (ratio of the grid prior at the holiday's own issue, times L of the placebo case).
6. Diagnostic ``Etext``: E without the flag (history plus text), compared with arm A.

Each forecast file has the full events.parquet row count; rows an arm does not cover are copies of B (of A for
Etext). Coverage: C, D, E, Etext and Breplay change only holiday cases with an applied prior; F only placebo cases
whose holiday prior is applied. Scores: event_scores (mean over dates of the equal-site mean scaled WIS, period-cluster
bootstrap with 3,999 draws, leave-one-period-out range).
"""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "4")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ISSUE_SLOT, LEVELS, MEDIAN, OUT, load_panel  # noqa: E402

EV_DIR = OUT / "forecasts" / "events_d01"
STEER = OUT / "steering"
BAND = np.arange(16, 36)  # 08:00-18:00 local
LEVEL_SLOTS = 336
SITE_K, POOL_K = 3, 2
MIN_DATES, MIN_SHIFT = 3, 0.01
CONTEXT = 32768
BATCH = 32
ARM_A, ARM_B = "large_c32768_none", "large_c32768_flag"
HALF_HOUR = np.timedelta64(30, "m")
LARGE = "7145d9f8c5e26d06b13dd03a26cb3276e22be9f6"
QLEVELS = [float(x) for x in LEVELS]  # foundation.py passes plain floats


# ----------------------------------------------------------------------------------------------- data and prior


def events():
    return pd.read_parquet(OUT / "inputs/events.parquet")


def load_arm(name):
    return np.load(EV_DIR / f"{name}.npy")


def save_arm(name, q):
    q = np.asarray(q, dtype="float32")
    assert q.ndim == 3 and q.shape[1:] == (48, len(LEVELS)) and np.isfinite(q).all(), q.shape
    q = np.maximum(np.sort(q, axis=-1), 0)
    tmp = EV_DIR / f"{name}.tmp.npy"
    np.save(tmp, q)
    tmp.replace(EV_DIR / f"{name}.npy")


def level(a, j, last):
    """Pre-issue weekly mean level: mean of the causal model input over the 336 slots ending at the issue row."""
    return float(a["hist"][last - LEVEL_SLOTS + 1 : last + 1, j].astype("float64").mean())


def first_rows(a):
    """First panel row of each stored local date."""
    days = pd.DatetimeIndex(pd.to_datetime(a["day"]))
    head = a["slot"] == 0
    return pd.Series(np.flatnonzero(head), index=days[head])


def origin(first_of, day):
    """Target day's first row and the issue row (slot labelled 16:00 of the day before) of a lead-1 case."""
    day = pd.Timestamp(day)
    return int(first_of[day]), int(first_of[day - np.timedelta64(1, "D")]) + ISSUE_SLOT


def holiday_residuals(a, ev, qB):
    """Band residuals of every arm-B holiday case, scaled by its own pre-issue level."""
    idx = np.flatnonzero(ev.group.eq("holiday").to_numpy())
    j = ev.j.to_numpy()[idx]
    first, last = ev["first"].to_numpy()[idx], ev["last"].to_numpy()[idx]
    rows = first[:, None] + BAND
    y = a["y"][rows, j[:, None]].astype("float64")
    L = np.array([level(a, jj, ll) for jj, ll in zip(j, last, strict=False)])
    with np.errstate(invalid="ignore", divide="ignore"):
        res = (y - qB[idx][:, BAND, MEDIAN].astype("float64")) / L[:, None]
    res[~(L > 0)] = np.nan
    return dict(
        idx=idx,
        day=pd.DatetimeIndex(pd.to_datetime(ev.day.to_numpy()[idx])).to_numpy(),
        j=j,
        rows=rows,
        res=res,
        level=L,
    )


def prior_at(H, j, day, cut):
    """The prequential prior for site j on holiday ``day`` issued at panel row ``cut``."""
    early = H["day"] < np.datetime64(pd.Timestamp(day))
    res = np.where(H["rows"][early] <= cut, H["res"][early], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r = np.nanmedian(res, axis=1) if len(res) else np.zeros(0)
    ok = np.isfinite(r)
    r, days, sites = r[ok], H["day"][early][ok], H["j"][early][ok]
    m = len(np.unique(days))
    pooled = float(np.median(r)) if len(r) else 0.0
    pooled_shrunk = pooled * m / (m + POOL_K)
    own = r[sites == j]
    n = len(own)
    site = float(np.median(own)) if n else np.nan
    shift = n / (n + SITE_K) * site + SITE_K / (n + SITE_K) * pooled_shrunk if n else pooled_shrunk
    return dict(
        m=m,
        n_s=n,
        site_ratio=site,
        pooled=pooled,
        pooled_shrunk=pooled_shrunk,
        shift_ratio=float(shift),
        applied=bool(m >= MIN_DATES and abs(shift) >= MIN_SHIFT),
    )


def prior_grid(a, ev, qB):
    """The prior of every roster site on every study holiday, as at that holiday's own issue."""
    H = holiday_residuals(a, ev, qB)
    first_of = first_rows(a)
    out = []
    for d in sorted(pd.to_datetime(ev.anchor.unique())):
        first, last = origin(first_of, d)
        for j in range(a["y"].shape[1]):
            out.append(dict(day=d, j=j, first=first, last=last, **prior_at(H, j, d, last)))
    return pd.DataFrame(out)


def prior_tables(a, ev, grid):
    """Per holiday case and per placebo case: the prior, whether it is applied, and the kWh shift per band slot."""
    keep = ["m", "n_s", "site_ratio", "pooled", "pooled_shrunk", "shift_ratio", "applied"]
    g = grid.set_index(["day", "j"])[keep]
    tables = {}
    for group, key in (("holiday", "day"), ("placebo", "anchor")):
        c = ev[ev.group.eq(group)]
        t = pd.DataFrame(
            {
                "row": c.index.to_numpy(),
                "day": c.day.to_numpy(),
                "anchor": c.anchor.to_numpy(),
                "j": c.j.to_numpy(),
                "first": c["first"].to_numpy(),
                "last": c["last"].to_numpy(),
                "split": c.split.to_numpy(),
                "period": c.period.to_numpy(),
            }
        )
        t = t.join(g, on=[key, "j"])
        assert t.m.notna().all()
        t["level_kwh"] = [level(a, j, last) for j, last in zip(t.j, t["last"], strict=False)]
        t["shift_kwh"] = t.shift_ratio * t.level_kwh
        t["applied"] = t.applied.astype(bool) & (t.level_kwh > 0)
        tables[group] = t.reset_index(drop=True)
    return tables


def arm_C(qB, table):
    q = qB.astype("float64").copy()
    for r in table[table.applied].itertuples():
        q[r.row, BAND] += r.shift_kwh
    return np.maximum(np.sort(q, axis=-1), 0)


def prior(args):
    a, _ = load_panel()
    ev = events()
    qB = load_arm(ARM_B)
    assert len(qB) == len(ev)
    first_of = first_rows(a)
    for r in ev.itertuples():  # the events' origins are the lead-1 origins this module assumes
        assert origin(first_of, r.day) == (r.first, r.last)
    grid = prior_grid(a, ev, qB)
    tables = prior_tables(a, ev, grid)
    STEER.mkdir(exist_ok=True)
    tables["holiday"].to_parquet(STEER / "prior.parquet", index=False)
    save_arm("steer_C", arm_C(qB, tables["holiday"]))
    t = tables["holiday"]
    print(
        t.groupby("split")
        .agg(cases=("row", "size"), applied=("applied", "sum"), shift=("shift_ratio", "median"))
        .to_string()
    )
    print(
        t.groupby("day")
        .agg(
            cases=("row", "size"),
            applied=("applied", "sum"),
            m=("m", "first"),
            shift=("shift_ratio", "median"),
        )
        .round(3)
        .to_string()
    )
    p = tables["placebo"]
    print("placebo applied", int(p.applied.sum()), "of", len(p))


# ----------------------------------------------------------------------------------------------- model inputs


def ratio_text(R):
    """R with two decimals, as the release writes a share of the context range; two significant digits below."""
    s = f"{R:.2f}"
    return s if s != "0.00" else f"{R:.2g}"


def steps_text(k):
    return f"{k} step" if k == 1 else f"{k} steps"


def band_steps(wall, first, last):
    """Forecast steps of the band slots, from the timestamps (step 0: the first slot after the last context one)."""
    steps = ((wall[first + BAND] - wall[last]) // HALF_HOUR).astype(int) - 1
    assert np.array_equal(steps, steps[0] + np.arange(len(BAND))), steps
    return steps


def make_statement(shift_kwh, window, steps):
    """The level_shift statement for a shift in kWh over ``steps``, sized by the range of the input window."""
    from chronos.chronos3.text import Statement

    rng = float(np.max(window) - np.min(window))
    if rng <= 0 or shift_kwh == 0:
        return None, np.nan, rng
    R = abs(shift_kwh) / rng
    s0, s1 = int(steps[0]), int(steps[-1])
    sentence = (
        f"a temporary {'positive' if shift_kwh > 0 else 'negative'} level shift, occurring at "
        f"{steps_text(s0)} into the forecast window, returning to the previous baseline "
        f"{steps_text(s1 + 1)} into the forecast window, with a height about {ratio_text(R)} of the "
        f"context range."
    )
    return (
        Statement(sentence=sentence, type="level_shift", variate="target", episodes=((s0, s1),)),
        R,
        rng,
    )


class Inputs:
    """Inputs of one case, exactly as foundation.py builds arm B's (plus the arms' additions)."""

    def __init__(self, a, grid=None):
        self.a = a
        self.wall = pd.to_datetime(a["wall"], unit="ns").to_numpy()
        self.start_of = np.argmax(np.isfinite(a["y"]), axis=0)
        self.first_of = first_rows(a)
        self.grid = None
        if grid is not None:
            g = grid[grid.applied]
            self.grid = {
                j: list(zip(pd.to_datetime(x.day), x.shift_ratio, strict=False))
                for j, x in g.groupby("j")
            }

    def window(self, j, last):
        begin = max(last - CONTEXT + 1, int(self.start_of[j]))
        return begin, self.a["hist"][begin : last + 1, j].astype("float32")

    def flag(self, begin, last, horizon):
        h = self.a["holiday"]
        return h[begin : last + 1].astype("float32"), h[last + 1 : last + 1 + horizon].astype(
            "float32"
        )

    def event_covariates(self, j, day, begin, last, horizon, ratio):
        """event_window and event_shift, past (earlier holidays with a prior, own-origin ratios) and future."""
        n = last - begin + 1
        win_p, sh_p = np.zeros(n, "float32"), np.zeros(n, "float32")
        for h, r in (self.grid or {}).get(j, []):
            if h >= pd.Timestamp(day):
                continue
            rows = int(self.first_of[h]) + BAND
            rows = rows[(rows >= begin) & (rows <= last)]
            win_p[rows - begin], sh_p[rows - begin] = 1.0, r
        first = int(self.first_of[pd.Timestamp(day)])
        steps = band_steps(self.wall, first, last)
        win_f, sh_f = np.zeros(horizon, "float32"), np.zeros(horizon, "float32")
        win_f[steps], sh_f[steps] = 1.0, ratio
        return (
            dict(event_window=win_p, event_shift=sh_p),
            dict(event_window=win_f, event_shift=sh_f),
        )


def load_pipeline():
    import torch
    from chronos import Chronos3Pipeline

    snap = Path.home() / ".cache/huggingface/hub/models--amazon--chronos-3-large/snapshots" / LARGE
    pipe = Chronos3Pipeline.from_pretrained(str(snap), device_map="cuda", dtype=torch.bfloat16)
    return pipe


def run_quantiles(pipe, items, horizon):
    """foundation.py's call: predict_quantiles on dict inputs, B's settings."""
    import torch

    with torch.inference_mode():
        q, _ = pipe.predict_quantiles(
            items,
            prediction_length=horizon,
            quantile_levels=QLEVELS,
            batch_size=BATCH,
            cross_learning=False,
            context_length=CONTEXT,
            symmetric_averaging=False,
            trend_differencing=False,
            context_upsampling=False,
        )
    return np.stack([x[0].float().cpu().numpy() for x in q])  # (n, horizon, levels)


def run_frame(pipe, inp, cases, horizon, flag, statements):
    """predict_df on long frames built from the same arrays; ``statements``: key -> Statement, or None (no text)."""
    import torch
    from chronos.chronos3.text import ForecastTexts, ItemTranslation

    frames, futures, items = [], [], {}
    for key, j, last in cases:
        begin, target = inp.window(j, last)
        d = pd.DataFrame(
            {"item_id": key, "timestamp": inp.wall[begin : last + 1], "target": target}
        )
        if flag:
            past, fut = inp.flag(begin, last, horizon)
            d["holiday"] = past
            futures.append(
                pd.DataFrame(
                    {
                        "item_id": key,
                        "timestamp": inp.wall[last + 1 : last + 1 + horizon],
                        "holiday": fut,
                    }
                )
            )
        frames.append(d)
        if statements is not None and statements.get(key) is not None:
            items[key] = ItemTranslation(
                cutoff=pd.Timestamp(inp.wall[last]), statements=(statements[key],)
            )
    text = None
    if statements is not None:
        text = ForecastTexts(freq="30min", prediction_length=horizon, text_version=1, items=items)
    with torch.inference_mode():
        out = pipe.predict_df(
            pd.concat(frames, ignore_index=True),
            future_df=pd.concat(futures, ignore_index=True) if flag else None,
            prediction_length=horizon,
            quantile_levels=QLEVELS,
            batch_size=BATCH,
            context_length=CONTEXT,
            cross_learning=False,
            freq="30min",
            text=text,
            trend_differencing=False,
            symmetric_averaging=False,
            context_upsampling=False,
        )
    keys = [k for k, _, _ in cases]
    assert list(pd.unique(out.item_id)) == keys
    return (
        out[[str(x) for x in QLEVELS]].to_numpy("float32").reshape(len(keys), horizon, len(LEVELS))
    )


def take_target(values, first, last):
    steps = (first - last - 1)[:, None] + np.arange(48)
    return np.take_along_axis(values, steps[:, :, None], axis=1)


# ----------------------------------------------------------------------------------------------- GPU arms


def gpu(args):
    import torch

    torch.set_num_threads(4)
    a, _ = load_panel()
    ev = events()
    qA, qB = load_arm(ARM_A), load_arm(ARM_B)
    grid = prior_grid(a, ev, qB)
    tables = prior_tables(a, ev, grid)
    stored = pd.read_parquet(
        STEER / "prior.parquet"
    )  # the prior the CPU step wrote (other pandas version)
    for col in ("row", "j", "m", "n_s", "applied"):
        np.testing.assert_array_equal(stored[col].to_numpy(), tables["holiday"][col].to_numpy())
    np.testing.assert_allclose(
        stored.shift_kwh.to_numpy(), tables["holiday"].shift_kwh.to_numpy(), rtol=1e-12
    )
    inp = Inputs(a, grid)
    horizon = int((ev["first"] + 48 - ev["last"] - 1).max())

    def by_length(t):  # longest context first, as predict() orders B's batches without text
        t = t[t.applied].copy()
        t["context"] = [
            r.last + 1 - max(r.last - CONTEXT + 1, int(inp.start_of[r.j])) for r in t.itertuples()
        ]
        return t.sort_values(
            ["context", "row"], ascending=[False, True], kind="stable"
        ).reset_index(drop=True)

    hol, pla = by_length(tables["holiday"]), by_length(tables["placebo"])
    first_all, last_all = ev["first"].to_numpy(), ev["last"].to_numpy()
    levels = np.array([level(a, j, last) for j, last in zip(ev.j, last_all, strict=False)])
    pipe = load_pipeline()
    summary_path = STEER / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    log = summary.setdefault("gpu", {})
    texts = []

    def statements_for(t):
        out = {}
        for r in t.itertuples():
            begin, window = inp.window(r.j, r.last)
            steps = band_steps(inp.wall, r.first, r.last)
            st, R, rng = make_statement(r.shift_kwh, window, steps)
            key = f"e{r.row:05d}"
            out[key] = st
            texts.append(
                dict(
                    row=r.row,
                    group="placebo" if r.day != r.anchor else "holiday",
                    key=key,
                    cutoff=str(pd.Timestamp(inp.wall[r.last])),
                    first_step=int(steps[0]),
                    last_step=int(steps[-1]),
                    context_slots=len(window),
                    range_kwh=rng,
                    shift_kwh=r.shift_kwh,
                    R=R,
                    sentence=None if st is None else st.sentence,
                    sha256=None if st is None else hashlib.sha256(st.sentence.encode()).hexdigest(),
                )
            )
        return out

    st_hol, st_pla = statements_for(hol), statements_for(pla)
    pd.DataFrame(texts).to_csv(STEER / "statements.csv", index=False)

    def frame_arm(name, t, base, flag, statements, chunk=64):
        if (EV_DIR / f"{name}.npy").exists() and not args.force:
            return
        if statements is not None:  # no statement (zero range): the case keeps the base forecast
            t = t[[statements.get(f"e{r:05d}") is not None for r in t.row]]
        q = base.copy()
        t0 = time.monotonic()
        for lo in range(0, len(t), chunk):
            part = t.iloc[lo : lo + chunk]
            cases = [(f"e{r.row:05d}", int(r.j), int(r.last)) for r in part.itertuples()]
            values = run_frame(pipe, inp, cases, horizon, flag, statements)
            rows = part.row.to_numpy()
            q[rows] = take_target(values, first_all[rows], last_all[rows])
            print(
                f"{name}: {min(lo + chunk, len(t))}/{len(t)} ({time.monotonic() - t0:.0f} s)",
                flush=True,
            )
        save_arm(name, q)
        log[name] = dict(cases=len(t), seconds=round(time.monotonic() - t0, 1))
        summary_path.write_text(json.dumps(summary, indent=1, default=float))

    def arm_D(chunk=64):
        name = "steer_D"
        if (EV_DIR / f"{name}.npy").exists() and not args.force:
            return
        q = qB.copy()
        t0 = time.monotonic()
        for lo in range(0, len(hol), chunk):
            part = hol.iloc[lo : lo + chunk]
            items = []
            for r in part.itertuples():
                begin, target = inp.window(r.j, r.last)
                fp, ff = inp.flag(begin, r.last, horizon)
                ep, ef = inp.event_covariates(r.j, r.day, begin, r.last, horizon, r.shift_ratio)
                items.append(
                    dict(
                        target=target,
                        past_covariates=dict(holiday=fp, **ep),
                        future_covariates=dict(holiday=ff, **ef),
                    )
                )
            rows = part.row.to_numpy()
            q[rows] = take_target(
                run_quantiles(pipe, items, horizon), first_all[rows], last_all[rows]
            )
            print(
                f"{name}: {min(lo + chunk, len(hol))}/{len(hol)} ({time.monotonic() - t0:.0f} s)",
                flush=True,
            )
        save_arm(name, q)
        log[name] = dict(cases=len(hol), seconds=round(time.monotonic() - t0, 1))
        summary_path.write_text(json.dumps(summary, indent=1, default=float))

    for arm in args.arms:
        if arm == "Breplay":  # predict_df without text, flag past and future: must reproduce B
            frame_arm("steer_Breplay", hol, qB, True, None)
        elif arm == "E":
            frame_arm("steer_E", hol, qB, True, st_hol)
        elif arm == "F":
            frame_arm("steer_F", pla, qB, True, st_pla)
        elif arm == "Etext":
            frame_arm("steer_Etext", hol, qA, False, st_hol)
        elif arm == "D":
            arm_D()
        elif arm == "Areplay":  # predict_df without text or flag on a sample: must reproduce A
            sample = hol.iloc[:: max(1, len(hol) // 64)]
            cases = [(f"e{r.row:05d}", int(r.j), int(r.last)) for r in sample.itertuples()]
            rows = sample.row.to_numpy()
            v = take_target(
                run_frame(pipe, inp, cases, horizon, False, None), first_all[rows], last_all[rows]
            )
            log["Areplay_sample"] = replay_check(
                np.maximum(np.sort(v, -1), 0), qA[rows], levels[rows]
            )
            summary_path.write_text(json.dumps(summary, indent=1, default=float))
        elif (
            arm == "Bchunk"
        ):  # foundation.py's first 256-case chunk, same batches, through predict_df
            rows = np.arange(min(256, len(ev)))
            cases = [(f"e{r:05d}", int(ev.j.iloc[r]), int(last_all[r])) for r in rows]
            v = take_target(
                run_frame(pipe, inp, cases, horizon, True, None), first_all[rows], last_all[rows]
            )
            log["Breplay_same_batches"] = replay_check(
                np.maximum(np.sort(v, -1), 0), qB[rows], levels[rows]
            )
            summary_path.write_text(json.dumps(summary, indent=1, default=float))
    if (EV_DIR / "steer_Breplay.npy").exists():
        rows = hol.row.to_numpy()
        log["Breplay_check"] = replay_check(load_arm("steer_Breplay")[rows], qB[rows], levels[rows])
    summary_path.write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(log, indent=1, default=float))


def replay_check(q, ref, levels):
    """Differences between a replay and stored forecasts: relative to each value and to the case's weekly level."""
    q, ref = q.astype("float64"), ref.astype("float64")
    diff = np.abs(q - ref)
    rel = diff / np.maximum(np.abs(ref), 1e-9)
    of_level = 100 * diff / levels[:, None, None]
    return dict(
        cases=len(q),
        max_rel=float(rel.max()),
        p999_rel=float(np.quantile(rel, 0.999)),
        median_rel=float(np.median(rel)),
        max_rel_where_ref_above_10pct_level=float(
            rel[np.abs(ref) >= 0.1 * levels[:, None, None]].max()
        ),
        max_abs_kwh=float(diff.max()),
        max_abs_pct_of_level=float(of_level.max()),
        mean_abs_pct_of_level=float(of_level.mean()),
        share_identical=float((diff == 0).mean()),
    )


# ----------------------------------------------------------------------------------------------- scores


def event_scores():
    """event_scores with the v2 score module (common.py puts the archive's score.py earlier on sys.path)."""
    import importlib.util

    here = Path(__file__).resolve().parent
    if Path(getattr(sys.modules.get("score"), "__file__", "")).resolve().parent != here:
        spec = importlib.util.spec_from_file_location("score", here / "score.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["score"] = module
        spec.loader.exec_module(module)
    import event_scores as es

    assert Path(es.__file__).resolve().parent == here, es.__file__
    return es


def score(args):
    es = event_scores()
    case_losses, estimate = es.case_losses, es.estimate

    a, roster = load_panel()
    ev = events()
    t = pd.read_parquet(STEER / "prior.parquet")
    summary_path = STEER / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    t_pl = prior_tables(a, ev, prior_grid(a, ev, load_arm(ARM_B)))["placebo"]
    names = {
        "A": ARM_A,
        "B": ARM_B,
        "C": "steer_C",
        "D": "steer_D",
        "E": "steer_E",
        "F": "steer_F",
        "Etext": "steer_Etext",
        "Breplay": "steer_Breplay",
    }
    have = {k: load_arm(v) for k, v in names.items() if (EV_DIR / f"{v}.npy").exists()}
    # primary: the whole target day; secondary: the 08:00-18:00 band the prior acts on
    band = dict(a)
    band["y"] = np.where(np.isin(a["slot"], BAND)[:, None], a["y"], np.nan)
    LS = {
        scope: {k: case_losses(q, ev, panel, roster) for k, q in have.items()}
        for scope, panel in (("day", a), ("band", band))
    }
    applied_hol = np.zeros(len(ev), bool)
    applied_hol[t.row[t.applied]] = True
    applied_pla = np.zeros(len(ev), bool)
    applied_pla[t_pl.row[t_pl.applied]] = True
    is_hol, is_pla = ev.group.eq("holiday").to_numpy(), ev.group.eq("placebo").to_numpy()
    splits = {
        "confirm": ev.split.eq("confirm").to_numpy(),
        "dev": ev.split.eq("dev").to_numpy(),
        "both": np.ones(len(ev), bool),
    }
    subsets = {
        "holiday_applied": applied_hol,
        "holiday_all": is_hol,
        "placebo_applied": applied_pla,
        "placebo_all": is_pla,
    }
    pairs = {
        "holiday": [
            ("C", "B"),
            ("D", "B"),
            ("E", "B"),
            ("E", "D"),
            ("E", "C"),
            ("Etext", "A"),
            ("Etext", "E"),
            ("Breplay", "B"),
            ("E", "Breplay"),
            ("B", "A"),
        ],
        "placebo": [("F", "B")],
    }
    rows, arms = [], []
    for scope, L in LS.items():
        for sub, mask in subsets.items():
            for split, smask in splits.items():
                m = mask & smask
                if not m.any():
                    continue
                cases = ev[m].reset_index(drop=True)
                for x, y in pairs[sub.split("_")[0]]:
                    if x not in L or y not in L:
                        continue
                    d = L[x].wis.to_numpy()[m] - L[y].wis.to_numpy()[m]
                    rows.append(
                        dict(
                            scope=scope,
                            subset=sub,
                            split=split,
                            contrast=f"{x}-{y}",
                            **estimate(d, cases),
                        )
                    )
                for k, losses in L.items():
                    if sub.startswith("placebo") and k not in ("A", "B", "F"):
                        continue
                    if sub.startswith("holiday") and k == "F":
                        continue
                    row = dict(scope=scope, subset=sub, split=split, arm=k)
                    for col in ("wis", "bias", "cover80"):
                        e = estimate(losses[col].to_numpy()[m], cases)
                        row[col] = e["estimate"]
                        if col == "wis":
                            row.update(
                                wis_lo=e["lo"], wis_hi=e["hi"], dates=e["dates"], cases=e["cases"]
                            )
                    arms.append(row)
    contrasts, arms = pd.DataFrame(rows), pd.DataFrame(arms)
    contrasts.to_csv(STEER / "contrasts.csv", index=False)
    arms.to_csv(STEER / "arms.csv", index=False)
    stmts = pd.read_csv(STEER / "statements.csv") if (STEER / "statements.csv").exists() else None
    summary.update(
        protocol="H5 event prior and steering (exploratory)",
        scopes={
            "day": "primary: all scored slots of the target day (event_scores)",
            "band": "secondary: band slots 16-35 (08:00-18:00) only",
        },
        prior={
            s: dict(
                holiday_cases=int((t.split == s).sum()),
                applied=int(t.applied[t.split == s].sum()),
                dates_applied=int(t.day[t.applied & (t.split == s)].nunique()),
                shift_ratio_median=float(t.shift_ratio[t.applied & (t.split == s)].median()),
            )
            for s in ("confirm", "dev")
        },
        placebo=dict(cases=len(t_pl), applied=int(t_pl.applied.sum())),
        coverage={
            "C, D, E, Etext, Breplay": "holiday cases with an applied prior (other rows: B; A for Etext)",
            "F": "placebo cases whose holiday prior is applied (other rows: B)",
        },
        statements=None
        if stmts is None
        else dict(
            written=int(stmts.sentence.notna().sum()),
            skipped_zero_range=int(stmts.sentence.isna().sum()),
            R_median=float(stmts.R.median()),
            R_min=float(stmts.R.min()),
            R_max=float(stmts.R.max()),
            below_0_005=int((stmts.R < 0.005).sum()),
        ),
        contrasts=contrasts.round(4).to_dict("records"),
        arms=arms.round(4).to_dict("records"),
    )
    summary_path.write_text(json.dumps(summary, indent=1, default=float))
    show = contrasts[
        [
            "scope",
            "subset",
            "split",
            "contrast",
            "estimate",
            "lo",
            "hi",
            "lopo_min",
            "lopo_max",
            "dates",
            "dates_better",
            "cases",
        ]
    ]
    with pd.option_context("display.width", 220, "display.max_rows", 300):
        print(show.round(3).to_string(index=False))
        print(arms.round(3).to_string(index=False))


# ----------------------------------------------------------------------------------------------- unit checks


def test(args):
    """Alignment, negative-control and no-look-ahead checks (chronos3 environment; no model weights)."""
    from chronos.chronos3.text import ForecastTexts, ItemTranslation, Statement
    from chronos.chronos3.text._position_rows import position_row
    from chronos.chronos3.text.encoding import _build_item_text

    # 1. the audit's synthetic alignment check
    cut = pd.Timestamp("2026-01-05 16:00")
    event = Statement(
        type="level_shift",
        variate="target",
        episodes=((31, 46),),
        sentence=(
            "a temporary negative level shift, occurring at 31 steps into the forecast window, "
            "returning to the previous baseline 47 steps into the forecast window, with a "
            "height about 0.10 of the context range."
        ),
    )
    notes = ForecastTexts(
        freq="30min",
        prediction_length=63,
        text_version=1,
        items={"demo": ItemTranslation(cutoff=cut, statements=(event,))},
    )
    notes.check_window(
        freq="30min", prediction_length=63, item_ids=np.array(["demo"]), cutoffs=np.array([cut])
    )
    z = position_row(event, context_length=672, prediction_length=63)
    np.testing.assert_array_equal(np.flatnonzero(z[672:]), np.arange(31, 47))

    # 2. real cases: band steps from timestamps, statement form, negative control (a half-hour later moves the row)
    a, _ = load_panel()
    ev = events()
    inp = Inputs(a)
    hol = ev[ev.group.eq("holiday")]
    for r in hol.itertuples():
        np.testing.assert_array_equal(band_steps(inp.wall, r.first, r.last), np.arange(31, 51))
    r = hol.iloc[len(hol) // 2]
    begin, window = inp.window(int(r.j), int(r.last))
    steps = band_steps(inp.wall, int(r["first"]), int(r["last"]))
    st, R, rng = make_statement(-0.1 * level(a, int(r.j), int(r["last"])), window, steps)
    assert st.sentence.startswith(
        "a temporary negative level shift, occurring at 31 steps into the forecast window,"
        " returning to the previous baseline 51 steps into the forecast window, with a "
        "height about "
    ), st.sentence
    n = len(window)
    row = position_row(st, context_length=n, prediction_length=63)
    np.testing.assert_array_equal(np.flatnonzero(row[n:]), np.arange(31, 51))
    moved = Statement(
        sentence=st.sentence, type="level_shift", variate="target", episodes=((32, 51),)
    )
    np.testing.assert_array_equal(
        np.flatnonzero(position_row(moved, context_length=n, prediction_length=63)[n:]),
        np.arange(32, 52),
    )
    it = _build_item_text(
        ItemTranslation(cutoff=pd.Timestamp(inp.wall[r["last"]]), statements=(st,)),
        columns=["target", "holiday"],
        n_targets=1,
        context_length=n,
        prediction_length=63,
    )
    assert it.texts[0] == "This is variate <variate_0>. " + st.sentence and it.texts[2].startswith(
        "This is <marker_0>"
    )
    assert it.scale_hints == [(), (), ()]  # a share of the context range states no value hint
    assert ratio_text(0.104) == "0.10" and ratio_text(0.0042) == "0.0042"

    # 3. no look-ahead: data after a case's issue row cannot change its prior, inputs or statement
    q = load_arm(ARM_B) if (EV_DIR / f"{ARM_B}.npy").exists() else load_arm(ARM_A)
    grid = prior_grid(a, ev, q)
    pick = hol[hol.day.eq(pd.Timestamp("2024-12-26"))].iloc[0]  # the day after another holiday
    j, d, last = int(pick.j), pick.day, int(pick["last"])
    H = holiday_residuals(a, ev, q)
    before = prior_at(H, j, d, last)
    b = {k: v.copy() for k, v in a.items()}
    for k in ("y", "hist"):
        b[k][last + 1 :] = b[k][last + 1 :] * 3 + 7
    H2 = holiday_residuals(b, ev, q)
    after = prior_at(H2, j, d, last)
    assert all(
        np.array_equal(before[k], after[k], equal_nan=isinstance(before[k], float)) for k in before
    ), "prior reads data after the issue"
    I1, I2 = Inputs(a, grid), Inputs(b, prior_grid(b, ev, q))
    g1 = grid[(grid.day < d) & (grid.j == j)]
    assert len(g1) and g1.equals(
        prior_grid(b, ev, q).pipe(lambda g: g[(g.day < d) & (g.j == j)])
    ), "grid look-ahead"
    for k in (0, 1):
        x1 = I1.event_covariates(j, d, *I1.window(j, last)[:1], last, 63, before["shift_ratio"])[k]
        x2 = I2.event_covariates(j, d, *I2.window(j, last)[:1], last, 63, before["shift_ratio"])[k]
        for name in x1:
            np.testing.assert_array_equal(x1[name], x2[name])
    np.testing.assert_array_equal(I1.window(j, last)[1], I2.window(j, last)[1])
    np.testing.assert_array_equal(
        I1.flag(I1.window(j, last)[0], last, 63)[0], I2.flag(I2.window(j, last)[0], last, 63)[0]
    )
    s1 = make_statement(before["shift_ratio"] * level(a, j, last), I1.window(j, last)[1], steps)[0]
    s2 = make_statement(before["shift_ratio"] * level(b, j, last), I2.window(j, last)[1], steps)[0]
    assert s1 == s2
    # the day-before holiday enters with its pre-issue band slots only
    prev = H["day"] == np.datetime64(pd.Timestamp(d) - np.timedelta64(1, "D"))
    assert prev.any() and (H["rows"][prev] > last).any()
    # past event covariates sit on earlier holidays' band slots only
    win = I1.event_covariates(j, d, I1.window(j, last)[0], last, 63, before["shift_ratio"])
    marked = np.flatnonzero(win[0]["event_window"]) + I1.window(j, last)[0]
    assert np.isin(a["slot"][marked], BAND).all() and (a["holiday"][marked] == 1).all()
    np.testing.assert_array_equal(np.flatnonzero(win[1]["event_window"]), np.arange(31, 51))
    print("all checks passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("what", choices=["prior", "gpu", "score", "test"])
    p.add_argument(
        "--arms", nargs="+", default=["Bchunk", "Breplay", "Areplay", "E", "F", "D", "Etext"]
    )
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    {"prior": prior, "gpu": gpu, "score": score, "test": test}[args.what](args)
