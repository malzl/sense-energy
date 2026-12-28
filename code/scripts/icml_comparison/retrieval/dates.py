"""Compare predicted next-day patterns with archived days at the same clock time.

CPU only. No weights or raw forecast arrays are saved. The archive is used for
evaluation, except for strictly historical placebo predictors.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = (HERE / "../../../..").resolve()
BASE = Path(os.environ.get("WIND_BASE", ROOT / "results/experiments/icml_comparison"))
DEST = BASE / "retrieval"
REV = "d3e7e720f4158eab03ebcb021f1cce779cd92acc"
DATA = Path(os.environ.get("WIND_DATA", Path.home() / ".cache/huggingface/hub"
                           / f"datasets--autogluon--fev_datasets/snapshots/{REV}"))
GROUPS = {"all": slice(None), "separated": slice(0, 11), "final": slice(11, None)}
os.umask(0o077)


def load():
    df = pq.read_table(DATA / "kdd_cup_2022/30T", columns=["id", "timestamp", "Patv", "Wspd"])
    df = df.to_pandas().sort_values("id")
    t = pd.DatetimeIndex(df.timestamp.iloc[0])
    assert len(t) == 11758 and len(df) == 134
    origin = np.r_[len(t) - 960 - 864 * np.arange(11, 0, -1), len(t) - 960 + 96 * np.arange(10)]
    # Day boundary at 23:30 as in the aligned archive. The first eight days
    # supply the common suffix and are never candidates for a match.
    days = np.arange(46, len(t), 48)
    assert (t[days].hour == 23).all() and (t[days].minute == 30).all()
    right = (origin - 46) // 48 + 1
    assert (days[right] == origin + 48).all()
    targets = {}
    for label, variable in [("power", "Patv"), ("speed", "Wspd")]:
        data = np.stack(df[variable]).astype(float)
        cube = data[:, 46:].reshape(134, -1, 48).transpose(1, 0, 2)
        counts = np.isfinite(cube).sum(1)
        means = np.nansum(cube, axis=1) / counts.clip(min=1)
        valid = (counts.min(axis=1) > 0) & (np.arange(len(days)) >= 8)
        assert valid[right].all()
        targets[label] = (cube, means, valid)
    return origin, right, targets


def norm(rows):
    a = rows - rows.mean(axis=-1, keepdims=True)
    return a / np.linalg.norm(a, axis=-1, keepdims=True).clip(min=1e-12)


def strict_cube(cube):
    """Keep only turbine intervals containing three observed ten-minute readings."""
    df = pq.read_table(DATA / "kdd_cup_2022/10T", columns=["id", "Patv"])
    fine = np.stack(df.to_pandas().sort_values("id").Patv)
    start = 2 + 46 * 3
    valid = np.isfinite(fine[:, start:start + cube.shape[0] * 144])
    mask = valid.reshape(134, -1, 48, 3).all(-1).transpose(1, 0, 2)
    counts = mask.sum(1)
    return np.where(mask, cube, 0).sum(1) / np.where(counts, counts, np.nan)


def strict_match(pred, means, right):
    # Compute Pearson correlations using the same available positions in each
    # candidate and forecast pair. One query day has only 45 valid changes.
    y = np.diff(means)
    x = np.diff(pred)
    valid = np.isfinite(y)
    score = np.zeros((len(x), len(y)))
    for mask in np.unique(valid, axis=0):
        if mask.sum() < 45:
            continue
        idx = (valid == mask).all(1)
        score[:, idx] = norm(x[:, mask]) @ norm(y[idx][:, mask]).T
    own = score[np.arange(len(right)), right]
    days = np.arange(len(y))
    keep = (days >= 8) & (valid.sum(1) >= 45)
    assert keep[right].all()
    pool = keep & ((days < right[:, None]-17) | (days >= right[:, None]))
    return pd.DataFrame(dict(strict_corr=own, strict_n=pool.sum(1),
                             strict_rank=((score >= own[:, None] - 1e-10) & pool).sum(1)))


def farm(pred, truth, valid, right):
    """Rank day-two profiles by shape. Each day starts at 23:30 in file time."""
    candidate = np.arange(len(truth))
    # Exclude every day contained in the true prefix. Remove the first forecast
    # day as well. Keep the 24-hour day of interest and the historical distractors.
    allowed = valid & ((candidate[None, :] < right[:, None] - 17)
                       | (candidate[None, :] >= right[:, None]))
    assert np.all(allowed[np.arange(len(right)), right])
    data = {}
    for order, name in [(0, "levels"), (1, "changes"), (2, "curvature")]:
        a = norm(np.diff(pred, n=order))
        b = norm(np.diff(truth, n=order))
        corr = a @ b.T
        own = corr[np.arange(len(right)), right]
        top = (corr >= own[:, None] - 1e-10)
        # A tie for the best match does not count as a unique hit.
        data[name] = own
        data[f"{name}_rank"] = np.sum(top & allowed, axis=1)
        data[f"{name}_n"] = allowed.sum(axis=1)
        for group, sl in GROUPS.items():
            idx = np.arange(len(right))[sl]
            data[f"{name}_rank_{group}"] = top[:, right[idx]].sum(1)
        data[f"{name}_off"] = (corr[:, right].sum(1) - own) / (len(right) - 1)
        shifts = np.column_stack([(a * np.roll(b[right], shift, axis=1)).sum(1)
                                  for shift in range(a.shape[1])])
        data[f"{name}_shift_rank"] = (shifts >= shifts[:, :1] - 1e-10).sum(1)
        data[f"{name}_shift_max"] = shifts[:, 1:].max(1)
    return pd.DataFrame(data)


def by_turbine(pred, y):
    """Measure own-turbine alignment after subtracting the farm average."""
    pc = pred - pred.mean(1, keepdims=True)
    yc = y - np.nanmean(y, axis=1, keepdims=True)
    output = []
    for order, name in [(0, "residual_levels"), (1, "residual_changes")]:
        # Retain only turbines observed in all 48 steps of this particular day.
        a, b = np.diff(pc, n=order), np.diff(yc, n=order)
        stats = []
        for u, v in zip(a, b, strict=True):
            keep = np.isfinite(v).all(1)
            if keep.sum() < 5:
                stats.append([np.nan] * 4)
                continue
            c = norm(u[keep]) @ norm(v[keep]).T
            m = len(c)
            diag = c.diagonal()
            rank = (c >= diag[:, None] - 1e-10).sum(1)
            off = (c.sum() - diag.sum()) / (m * (m-1))
            stats.append([diag.mean(), diag.mean() - off, (rank == 1).mean(), 1 / m])
        output.append(pd.DataFrame(stats, columns=[name + suffix for suffix in
                                                   ["", "_gap", "_hit", "_chance"]]))
    return pd.concat(output, axis=1)


def evaluate(key, x, right, targets):
    assert x.shape == (21, 134, 48) and np.isfinite(x).all()
    p = x.mean(axis=1)
    frames = []
    cube = targets["power"][0]
    resid = by_turbine(x, cube[right])
    for lab in ["power", "speed"]:
        _, truth, valid = targets[lab]
        a = farm(p, truth, valid, right)
        if lab == "power":
            a = pd.concat([a, resid, strict_match(p, targets["strict"], right)], axis=1)
        frames.append(a.assign(query=np.arange(1, 22), forecast=key, target=lab))
    return pd.concat(frames, ignore_index=True)


def summary(results):
    records = []
    for (forecast, target), data in results.groupby(["forecast", "target"]):
        for group, sl in GROUPS.items():
            d = data.iloc[sl]
            rec = dict(forecast=forecast, target=target, group=group, n=len(d),
                       min_candidates=int(d.levels_n.min()), max_candidates=int(d.levels_n.max()))
            for k in ["levels", "changes", "curvature"]:
                rec.update({
                    k: d[k].mean(), k + "_off": d[k + "_off"].mean(),
                    k + "_top": (d[k + "_rank"] == 1).sum(),
                    k + "_median_rank": d[k + "_rank"].median(),
                    k + "_group_top": (d[k + "_rank_" + group] == 1).sum(),
                    k + "_shift_top": (d[k + "_shift_rank"] == 1).sum(),
                })
            if target == "power":
                rec["strict_top"] = (d.strict_rank == 1).sum()
                rec["strict_corr"] = d.strict_corr.mean()
                for col in d.columns:
                    if col.startswith("residual_"):
                        rec[col] = d[col].mean()
            records.append(rec)
    return pd.DataFrame(records)


def run():
    DEST.mkdir(parents=True, exist_ok=True)
    origins, right, targets = load()
    cube = targets["power"][0]
    targets["strict"] = strict_cube(cube)
    past = pd.DataFrame(cube.transpose(0, 2, 1).reshape(-1, 134)).ffill().fillna(0)
    past = past.to_numpy().reshape(-1, 48, 134).transpose(0, 2, 1)
    forecasts = []
    for lag in (4, 7, 14):
        forecasts.append(evaluate(f"past_{lag}d", past[right-lag], right, targets))
    forecasts.append(evaluate("weekly_mean", (past[right-7]+past[right-14])/2, right, targets))
    forecasts.append(evaluate("suffix_only", past[np.full(len(right), 7)], right, targets))
    for file in sorted((BASE / "recall").glob("wind-*.npz")):
        if len(sys.argv) > 1 and not any(arg in file.stem for arg in sys.argv[1:]):
            continue
        with np.load(file) as v:
            np.testing.assert_array_equal(v["start"], origins)
            y = v["y"][..., 48:]
            np.testing.assert_allclose(np.nan_to_num(y), np.where(np.isnan(y), 0, cube[right]))
            x = v["q"][..., 48:, 4].astype(float)
        forecasts.append(evaluate(file.stem.removeprefix("wind-"), x, right, targets))
    data = pd.concat(forecasts, ignore_index=True)
    report = summary(data)
    data.to_csv(DEST / "dates.csv", index=False, float_format="%.9g")
    report.to_csv(DEST / "summary.csv", index=False, float_format="%.9g")
    print(report.query("target=='power' and group=='all'")[[
        "forecast", "levels", "levels_top", "changes", "changes_top", "changes_group_top",
        "changes_shift_top", "curvature", "curvature_top", "residual_changes", "residual_changes_hit"
    ]].round(3).to_string(index=False))


if __name__ == "__main__":
    run()
