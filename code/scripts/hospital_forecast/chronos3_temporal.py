"""Chronos-3 on temporally aggregated meter readings, disaggregated and blended with the native
half-hourly forecast (temporal hierarchies: Athanasopoulos et al., 2017, IJF 33(1), 60-74,
doi:10.1016/j.ijforecast.2016.07.004; MAPA: Kourentzes et al., 2014, IJF 30(2), 291-302,
doi:10.1016/j.ijforecast.2013.09.006).

predict  Chronos-3 (Large or Base) on sums of k consecutive half-hours (k = 2: hourly, k = 4:
         two-hourly) or on local-day totals (k = 0). Blocks are aligned to the local target day:
         block t of the target day holds its half-hours k*t to k*t+k-1, and earlier blocks follow
         the same grid back in time (UTC rows are consecutive half-hours, and local midnight is a
         whole UTC hour, so the grid is DST-safe). The context holds only complete blocks that end
         at or before the last reading at issue (16:00 to 16:30 local), so with k = 2 and k = 4 the
         reading of 16:00 to 16:30 is not used; with k = 0 the context ends with the day before
         the issue day. A block with a missing half-hour is missing (Chronos masks it). Context:
         the calendar span of the native 32,768 half-hours (16,384 hours, 8,192 two-hour blocks,
         682 days). Saves, for each case and target slot, the 103 native quantiles of its block.
         Work units are (target date, lead) in a spread order (see spread_order), saved in
         chunks, so a run can stop at any time and resume.
collect  Joins the chunks of all shards into one file for each lead, with whole dates only.
score    Disaggregates to half-hours, forms the blends, scores them on the 13 benchmark levels with
         SitePanel against the native half-hourly forecast of the same model and cases, and saves
         the half-hourly grids for the combination study.

Inference: the Chronos 3.0.0 environment (/tmp/sense-c3-env), CPU unless a GPU is named.
Scoring: the project environment.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from horizon_design import LEADS, at_lead  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
DIR = ROOT / "results/experiments/hospital_forecast/main"
DEST = DIR / "temporal_blend"
NATIVE_CONTEXT = 32768
CHECKPOINTS = {
    "large": ("amazon/chronos-3-large", "7145d9f8c5e26d06b13dd03a26cb3276e22be9f6"),
    "base": ("amazon/chronos-3-base", "82143e8cca0640097599f53020829e66423e1f20"),
}
NATIVE_FILE = {"large": "large_c32768", "base": "chronos3_c32768"}


def panel():
    test = pd.read_parquet(DIR / "issues.parquet").query("split == 'test'").reset_index(drop=True)
    with np.load(DIR / "panel.npz") as a:
        arrays = {k: a[k] for k in ("utc", "hist", "y", "slot")}
    mask = test.scheduled.to_numpy() & np.logical_and.reduce(
        [at_lead(test, arrays, h).eligible for h in LEADS]
    )
    return test, arrays, mask


def local_days(arrays):
    """Index of the local day of each row (a new day starts at slot 0)."""
    return np.cumsum(arrays["slot"] == 0) - 1


def block_design(keys, arrays, k, context, align="clock"):
    """Context rows (cases x context x k, -1 = no row), the forecast step of each target slot,
    whether that slot's block lies inside the target day, and the block offset of slot 0.

    Blocks of k rows start at rows g + k*b: g is the first target row ("clock": blocks follow
    the local clock from midnight) or the row after the last reading at issue ("issue": the
    last context block ends at 16:30)."""
    first, last, n = (keys[c].to_numpy() for c in ("first", "last", "n"))
    slots = np.minimum(np.arange(50), n[:, None] - 1)
    if k:
        g = first if align == "clock" else last + 1
        b_last = (last - g + 1) // k - 1  # last complete block at issue
        b = b_last[:, None] + np.arange(1 - context, 1)
        rows = (g[:, None] + k * b)[:, :, None] + np.arange(k)
        b_target = (first[:, None] + slots - g[:, None]) // k
        step = b_target - b_last[:, None]
        start = g[:, None] + k * b_target - first[:, None]
        inside = (start >= 0) & (start + k - 1 < n[:, None])
        offset = (first - g) % k
    else:
        day = local_days(arrays)
        issue_day = day[last]
        target_day = day[first]
        starts = np.flatnonzero(arrays["slot"] == 0)
        lengths = np.diff(np.append(starts, len(day)))
        width = lengths.max()
        days = (issue_day - 1)[:, None] - np.arange(context)[::-1]
        if days.min() < 0:
            raise ValueError("Daily context reaches before the first day of the panel")
        rows = starts[days][:, :, None] + np.arange(width)
        rows = np.where(np.arange(width) < lengths[days][:, :, None], rows, -1)
        step = np.broadcast_to((target_day - issue_day + 1)[:, None], slots.shape)
        inside = np.ones(slots.shape, bool)
        offset = np.zeros(len(keys), int)
    assert (step >= 1).all()
    return rows, step, inside, offset


def history(arrays, keys, rows, k):
    """Block sums; a block with a missing half-hour (or before the panel) is missing. For daily
    blocks, -1 pads days shorter than the longest local day."""
    sites = keys.j.to_numpy()
    values = arrays["hist"][rows.clip(min=0), sites[:, None, None]]
    values = np.where(rows >= 0, values, 0.0 if k == 0 else np.nan)
    total = values.sum(-1)
    complete = np.isfinite(values).all(-1)
    return np.where(complete, total, np.nan).astype("float32")


def load_model(family, device):
    import torch
    from chronos import Chronos3Pipeline

    model_id, revision = CHECKPOINTS[family]
    return Chronos3Pipeline.from_pretrained(
        model_id,
        revision=revision,
        local_files_only=True,
        device_map=device,
        dtype=torch.float32 if device == "cpu" else torch.bfloat16,
    )


def spread_order(dates, shards):
    """Each shard's dates (round-robin over the sorted dates) in an order that covers the year
    early: first its earliest date, then, shard by shard in turn, the date of its own that lies
    farthest (in days of the year, around the calendar) from all dates taken so far."""
    doy = pd.DatetimeIndex(dates).day_of_year.to_numpy()
    left = [list(range(s, len(dates), shards)) for s in range(shards)]
    order = [[pool.pop(0)] for pool in left]
    while any(left):
        for s, pool in enumerate(left):
            if not pool:
                continue
            taken = [i for o in order for i in o]
            gap = np.abs(doy[pool][:, None] - doy[taken][None, :])
            gap = np.minimum(gap, 365 - gap).min(axis=1)
            order[s].append(pool.pop(int(np.argmax(gap))))
    return [[dates[i] for i in o] for o in order]


def chosen_keys(test, arrays, mask, lead, args):
    keys = at_lead(test, arrays, lead).loc[mask]
    if args.dates:
        chosen = list(np.sort(keys.day.unique())[:: args.dates])
        chosen += [pd.Timestamp(d) for d in args.include]
        keys = keys.loc[keys.day.isin(chosen)]
    return keys


def run_name(args):
    name = f"{args.family}_k{args.k}{'_issue' if args.align == 'issue' and args.k else ''}"
    return name + ("_pilot" if args.limit else "")


def predict(args):
    """Work units are (target date, lead): the shard's dates in spread order (the first date of
    each shard first), each date at every lead, so that an early stop leaves whole dates at all
    leads. Chunks are saved as they finish; a restart skips the rows already saved."""
    import torch

    torch.set_num_threads(args.threads)
    os.environ["HF_HUB_OFFLINE"] = "1"
    test, arrays, mask = panel()
    model = load_model(args.family, args.device)
    levels = list(model.quantiles)
    k = args.k
    context = NATIVE_CONTEXT // k if k else NATIVE_CONTEXT // 48
    name = run_name(args) + (f"_s{args.shard}" if args.shards > 1 else "")
    plans = {}
    for lead in args.leads:
        keys = chosen_keys(test, arrays, mask, lead, args)
        if args.limit:
            keys = keys.iloc[: args.limit]
        rows, step, inside, offset = block_design(keys, arrays, k, context, args.align)
        if step.max() > model.model_prediction_length:
            raise ValueError(f"Forecast length {step.max()} exceeds the model's native length")
        parts = DEST / "raw" / f"d{lead:02d}" / f"{name}_chunks"
        parts.mkdir(parents=True, exist_ok=True)
        done = set()
        for path in parts.glob("*.npz"):
            with np.load(path) as a:
                done.update(a["row"].tolist())
        plans[lead] = (keys, rows, step, parts, done)
    dates = np.sort(plans[args.leads[0]][0].day.unique())
    order = spread_order(dates, args.shards)[args.shard]
    mine = set(order)
    # one forecast length for each lead over the shard's cases
    horizons = {
        lead: int(plan[2][plan[0].day.isin(list(mine)).to_numpy()].max())
        for lead, plan in plans.items()
    }
    print(f"{name}: dates", [str(pd.Timestamp(d).date()) for d in order], flush=True)
    chunk = args.batch_size * 2
    t0, count = time.time(), 0
    for day in order:
        for lead in args.leads:
            keys, rows, step, parts, done = plans[lead]
            todo = np.flatnonzero((keys.day == day).to_numpy() & ~keys.index.isin(list(done)))
            for start in range(0, len(todo), chunk):
                idx = todo[start : start + chunk]
                x = history(arrays, keys.iloc[idx], rows[idx], k)
                with torch.inference_mode():
                    q, _ = model.predict_quantiles(
                        x[:, None, :],
                        prediction_length=horizons[lead],
                        quantile_levels=levels,
                        context_length=context,
                        batch_size=args.batch_size,
                        cross_learning=False,
                    )
                v = torch.stack([item[0] for item in q]).float().cpu().numpy()
                out = np.take_along_axis(v, step[idx, :, None] - 1, axis=1)
                path = parts / f"{pd.Timestamp(day):%Y%m%d}_{idx[0]:05d}.npz"
                with NamedTemporaryFile(dir=parts, delete=False) as tmp:
                    np.savez(tmp, row=keys.index.to_numpy()[idx], raw=out)
                Path(tmp.name).replace(path)
                count += len(idx)
                print(
                    f"{name} D{lead} {pd.Timestamp(day).date()}: {count} cases, "
                    f"{(time.time() - t0) / count:.2f} s per case",
                    flush=True,
                )
    print(f"{name}: all units done, {time.time() - t0:.0f} s", flush=True)


def collect(args):
    """Join the saved chunks of all shards into one file per lead, keeping only the target
    dates that are complete at every lead named (so that an early stop scores whole dates)."""
    test, arrays, mask = panel()
    k = args.k
    context = NATIVE_CONTEXT // k if k else NATIVE_CONTEXT // 48
    name = run_name(args)
    with np.load(DIR / "chronos3/native/d01" / f"{NATIVE_FILE[args.family]}.npz") as a:
        levels = a["levels"]
    found = {}
    for lead in args.leads:
        files = sorted((DEST / "raw" / f"d{lead:02d}").glob(f"{name}_s*_chunks/*.npz"))
        files += sorted((DEST / "raw" / f"d{lead:02d}").glob(f"{name}_chunks/*.npz"))
        ids, raw = [], []
        for path in files:
            with np.load(path) as a:
                ids.append(a["row"])
                raw.append(a["raw"])
        ids, raw = np.concatenate(ids), np.concatenate(raw)
        assert len(np.unique(ids)) == len(ids), "a row was saved twice"
        found[lead] = (ids, raw)
    complete = None
    for lead in args.leads:
        keys = chosen_keys(test, arrays, mask, lead, args)
        whole = pd.Series(keys.index.isin(found[lead][0]), index=keys.index).groupby(keys.day).all()
        days = set(whole.index[whole.to_numpy()])
        complete = days if complete is None else complete & days
    for lead in args.leads:
        keys = chosen_keys(test, arrays, mask, lead, args)
        keys = keys.loc[keys.day.isin(complete)]
        ids, raw = found[lead]
        pos = pd.Index(ids).get_indexer(keys.index)
        assert (pos >= 0).all()
        raw = raw[pos]
        _, _, inside, offset = block_design(keys, arrays, k, context, args.align)
        np.savez(
            DEST / "raw" / f"d{lead:02d}" / f"{name}.npz",
            row=keys.index.to_numpy(),
            levels=levels,
            raw=raw,
            forecast=np.maximum(0, np.sort(raw, axis=-1)),
            inside=inside,
            offset=offset,
            align=args.align,
            k=k,
            context=context,
            dates=np.asarray(sorted(complete), dtype="datetime64[D]"),
        )
        print(f"D{lead}: {len(keys)} cases on {len(complete)} whole dates", flush=True)


# ------------------------------------------------------------------------------------------
# Scoring (project environment)

WEIGHTS = np.round(np.arange(0, 1.01, 0.1), 2)
MIN_DATES = 4
#: Saved runs: file suffix, label, block size (0: local day).
VARIANTS = (
    ("k2", "hourly", 2),
    ("k2_issue", "hourly_issue", 2),
    ("k4", "two_hourly", 4),
    ("k0", "daily", 0),
)


def full_shape(rows, values, test_len, fill=np.nan):
    out = np.full((test_len, *values.shape[1:]), fill, dtype=values.dtype)
    out[rows] = values
    return out


def native_grid(family, lead, test_len):
    with np.load(DIR / "chronos3/native" / f"d{lead:02d}" / f"{NATIVE_FILE[family]}.npz") as a:
        return full_shape(a["row"], a["forecast"], test_len), a["levels"]


def block_members(n, k, offset):
    """For each case and slot: the target slots of its block (cases x 50 x k, -1 outside)."""
    slots = np.minimum(np.arange(50), n[:, None] - 1)
    if k == 0:
        members = np.broadcast_to(np.arange(50), (*slots.shape, 50))
        return np.where(members < n[:, None, None], members, -1)
    start = ((slots + offset[:, None]) // k) * k - offset[:, None]
    members = start[:, :, None] + np.arange(k)
    return np.where((members >= 0) & (members < n[:, None, None]), members, -1)


def block_sum(values, members):
    """Sum of values (cases x 50) over the members of each slot's block."""
    picked = np.take_along_axis(values[:, None, :], members.clip(min=0), axis=2)
    return np.where(members >= 0, picked, 0).sum(-1)


def profile_values(arrays, keys, test_len):
    """The site's mean reading in the same half-hour of the four latest same weekdays that had
    ended before the issue (rows a whole number of weeks before the target)."""
    first, last, n, j = (keys[c].to_numpy() for c in ("first", "last", "n", "j"))
    w_min = -(-(first + n - 1 - last) // 336)
    slots = np.minimum(np.arange(50), n[:, None] - 1)
    acc, cnt = np.zeros(slots.shape), np.zeros(slots.shape)
    for w in range(4):
        rows = first[:, None] + slots - 336 * (w_min[:, None] + w)
        v = arrays["hist"][rows.clip(min=0), j[:, None]]
        ok = np.isfinite(v) & (rows >= 0)
        acc += np.where(ok, v, 0)
        cnt += ok
    return full_shape(
        keys.index.to_numpy(), np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan), test_len
    )


def share(weights, members):
    """Each slot's share of its block; equal shares when the block total is zero."""
    total = block_sum(weights, members)
    size = (members >= 0).sum(-1)
    return np.where(total > 0, weights / np.where(total > 0, total, 1), 1 / np.maximum(size, 1))


def rolling_weights(days, lead, losses, site, y):
    """For each scored date: the blend weight with the lowest site-scaled CRPS on the earlier
    test dates whose readings had ended before the issue day (expanding window); 0 (the native
    forecast) with fewer than four such dates."""
    dates = np.unique(days)
    sites = site.max() + 1
    per_date = {}
    for d in dates:
        m = days == d
        num = np.stack([np.bincount(site[m], weights=v[m], minlength=sites) for v in losses])
        per_date[d] = (num, np.bincount(site[m], weights=y[m], minlength=sites))
    choice, used = {}, {}
    for d in dates:
        earlier = [e for e in dates if e <= d - np.timedelta64(lead + 1, "D")]
        used[d] = len(earlier)
        if len(earlier) < MIN_DATES:
            choice[d] = 0.0
            continue
        num = sum(per_date[e][0] for e in earlier)
        den = sum(per_date[e][1] for e in earlier)
        ok = den > 0
        choice[d] = float(WEIGHTS[int(np.argmin((num[:, ok] / den[ok]).mean(axis=1)))])
    return choice, used


def hour_panel(test, arrays, half):
    """SitePanel on the sums of the two half-hours of each clock hour (pairs inside the
    target day that the half-hourly panel scores)."""
    from design import positions
    from engineered_scores import SitePanel

    target, _ = positions(test)
    y = arrays["y"][target, test.j.to_numpy()[:, None]]
    first_half = (np.arange(50) % 2 == 0)[None, :]
    pair = half.mask & np.roll(half.mask, -1, axis=1) & first_half
    hp = SitePanel(test, arrays, selection=pair)
    hp.y = (y + np.roll(y, -1, axis=1))[hp.mask].astype("float64")
    hp.total = hp.collect(hp.y)
    hp.active = hp.total.sum(0) > 0
    norms = hp.draws @ hp.total[:, hp.active]
    hp.keep = (norms > 0).all(axis=1)
    hp.norms = norms[hp.keep]
    return hp


def evaluate_all(panel_, grids, reference, tag, records, paired, extra):
    blocks = {}
    for key, g in grids.items():
        g = np.where(panel_.mask[:, :, None], g, 0).astype("float64")
        result, blocks[key] = panel_.evaluate(np.sort(g, axis=-1))
        records.append(dict(**extra, target=tag, forecast=key, **result))
    for key in blocks:
        if key == reference:
            continue
        cells = {m: blocks[key][m] for m in ("site_ncrps", "site_nmae", "coverage80")}
        for row in panel_.compare(cells, blocks[reference]):
            paired.append(dict(**extra, target=tag, forecast=key, reference=reference, **row))


def score(args):
    from engineered_scores import SitePanel
    from spatial import LEVELS
    from uncertainty import crps

    test, arrays, mask = panel()
    out = DEST / "scores"
    out.mkdir(parents=True, exist_ok=True)
    records, paired, choices = [], [], []
    protocol = dict(
        family=args.family,
        checkpoint=dict(zip(("model", "revision"), CHECKPOINTS[args.family], strict=True)),
        reference=f"chronos3/native/dXX/{NATIVE_FILE[args.family]}.npz",
        blend_weights=WEIGHTS.tolist(),
        rolling_min_dates=MIN_DATES,
        intervals="paired 95%, 999 bootstrap draws of 14-day date blocks (SitePanel.compare)",
        leads={},
    )
    for lead in args.leads:
        keys_all = at_lead(test, arrays, lead)
        n_all = keys_all.n.to_numpy()
        native, levels = native_grid(args.family, lead, len(test))
        ids = [list(np.round(levels, 6)).index(round(v, 6)) for v in LEVELS]
        median = list(np.round(levels, 6)).index(0.5)
        nat13 = native[:, :, ids]
        nat_med = np.nan_to_num(native[:, :, median])
        prof = None
        paths = {
            suffix: DEST / "raw" / f"d{lead:02d}" / f"{args.family}_{suffix}.npz"
            for suffix, label, _ in VARIANTS
            if not args.variants or label in args.variants
        }
        paths = {suffix: path for suffix, path in paths.items() if path.exists()}
        common = None  # all variants are scored on the cases that every run covers
        for path in paths.values():
            with np.load(path) as a:
                common = a["row"] if common is None else np.intersect1d(common, a["row"])
        protocol["leads"][lead] = dict(
            scored_cases=int(len(common)),
            scored_dates=sorted({str(d.date()) for d in test.day.iloc[common]}),
            runs={},
        )
        for suffix, label, k in VARIANTS:
            if suffix not in paths:
                continue
            with np.load(paths[suffix]) as a:
                raw = {name: a[name] for name in a.files}
            np.testing.assert_allclose(raw["levels"], levels)
            protocol["leads"][lead]["runs"][label] = dict(
                block_half_hours=k or "local day",
                context=int(raw["context"]),
                align=str(raw.get("align", "clock")),
                cases_run=int(len(raw["row"])),
            )
            run = np.zeros(len(test), bool)
            run[common] = True
            panel_ = SitePanel(
                test, arrays, selection=test.scheduled.to_numpy()[:, None] & run[:, None]
            )
            block_q = full_shape(raw["row"], raw["forecast"][:, :, ids], len(test))
            inside = full_shape(raw["row"], raw["inside"], len(test), False)
            offset = np.zeros(len(test), int)
            offset[raw["row"]] = raw.get("offset", 0)
            members = block_members(n_all, k, offset)
            grids = {"native": nat13}
            if prof is None:
                prof = np.nan_to_num(profile_values(arrays, keys_all.loc[mask], len(test)))
            derived = {
                f"{label}_share": block_q * share(nat_med, members)[:, :, None],
                f"{label}_profile": block_q * share(prof, members)[:, :, None],
                f"{label}_level": nat13
                * (block_q[:, :, 6] / np.where((t := block_sum(nat_med, members)) > 0, t, np.nan))[
                    :, :, None
                ],
            }
            for key, g in derived.items():
                g = np.where(inside[:, :, None], g, nat13)
                grids[key] = np.sort(np.nan_to_num(g), axis=-1)
                grids[f"{key}_avg"] = 0.5 * (nat13 + grids[key])
            y, site = panel_.y, panel_.site
            days = test.day.to_numpy()[np.where(panel_.mask)[0]].astype("datetime64[D]")
            nat = nat13[panel_.mask]
            for key in derived:
                other = grids[key][panel_.mask]
                losses = [crps(y, (1 - w) * nat + w * other, np.asarray(LEVELS)) for w in WEIGHTS]
                choice, used = rolling_weights(days, lead, losses, site, y)
                w_row = np.array([choice[d] for d in days])
                blended = nat13.copy()
                blended[panel_.mask] = (1 - w_row)[:, None] * nat + w_row[:, None] * other
                grids[f"{key}_rolling"] = blended
                choices += [
                    dict(
                        family=args.family,
                        lead=lead,
                        forecast=key,
                        date=str(d),
                        weight=choice[d],
                        earlier_dates=used[d],
                    )
                    for d in np.unique(days)
                ]
            extra = dict(family=args.family, lead=lead, variant=label)
            evaluate_all(panel_, grids, "native", "half_hour", records, paired, extra)
            if label == "hourly":  # clock hours: the block is the target hour
                hp = hour_panel(test, arrays, panel_)
                hour = {
                    "native": nat13 + np.roll(nat13, -1, axis=1),
                    label: np.where(inside[:, :, None], block_q, np.nan),
                    f"{label}_share_avg": grids[f"{label}_share_avg"]
                    + np.roll(grids[f"{label}_share_avg"], -1, axis=1),
                }
                hour = {kk: np.nan_to_num(v) for kk, v in hour.items()}
                evaluate_all(hp, hour, "native", "hour", records, paired, extra)
            dest = DEST / f"d{lead:02d}"
            dest.mkdir(parents=True, exist_ok=True)
            saved = (
                f"{label}_share",
                f"{label}_share_avg",
                f"{label}_share_rolling",
                f"{label}_level",
                f"{label}_level_avg",
            )
            for key in saved if not args.tag else ():  # grids only from the main scoring
                g = grids[key].astype("float32").copy()
                g[~run] = np.nan
                np.save(dest / f"{args.family}_{key}.npy", g)
            print(
                f"D{lead} {label}: {int(panel_.mask.sum())} readings, {run.sum()} cases", flush=True
            )
    stem = f"{args.family}{args.tag}"
    pd.DataFrame(records).to_csv(out / f"{stem}_scores.csv", index=False)
    pd.DataFrame(paired).to_csv(out / f"{stem}_paired.csv", index=False)
    pd.DataFrame(choices).to_csv(out / f"{stem}_weights.csv", index=False)
    (DEST / f"protocol{args.tag}.json").write_text(json.dumps(protocol, indent=1) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("predict")
    q.add_argument("--family", choices=CHECKPOINTS, default="large")
    q.add_argument("--k", type=int, choices=(0, 2, 4), default=2, help="0: local-day totals")
    q.add_argument("--leads", type=int, nargs="+", choices=LEADS, default=[1])
    q.add_argument("--limit", type=int, default=0, help="Pilot: first cases only")
    q.add_argument("--dates", type=int, default=0, help="Keep every n-th test date")
    q.add_argument("--batch-size", type=int, default=16)
    q.add_argument("--threads", type=int, default=6)
    q.add_argument("--device", default="cpu")
    q.add_argument("--align", choices=("clock", "issue"), default="clock")
    q.add_argument("--include", nargs="*", default=[], help="Extra target dates (YYYY-MM-DD)")
    q.add_argument("--shard", type=int, default=0)
    q.add_argument("--shards", type=int, default=1)
    m = sub.add_parser("collect", help="Join the saved chunks of all shards (whole dates)")
    m.add_argument("--family", choices=CHECKPOINTS, default="large")
    m.add_argument("--k", type=int, choices=(0, 2, 4), default=2)
    m.add_argument("--leads", type=int, nargs="+", choices=LEADS, default=[1])
    m.add_argument("--align", choices=("clock", "issue"), default="clock")
    m.add_argument("--dates", type=int, default=0)
    m.add_argument("--include", nargs="*", default=[])
    m.add_argument("--limit", type=int, default=0)
    r = sub.add_parser("score")
    r.add_argument("--family", choices=CHECKPOINTS, default="large")
    r.add_argument("--leads", type=int, nargs="+", choices=LEADS, default=LEADS)
    r.add_argument("--variants", nargs="*", default=[], help="Labels to score (default: all)")
    r.add_argument("--tag", default="", help="Suffix of the score files; no grids are saved")
    args = p.parse_args()
    if args.command == "predict":
        predict(args)
    elif args.command == "collect":
        collect(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
