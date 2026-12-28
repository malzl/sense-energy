"""Empirical weekday forecasts from compressed profiles. No model fits.

Run from the study root using the existing dated inputs, the frozen network
refits and their original training-period validation choices. Only aggregate
summaries are written. Report the 25% rule as exploratory, since its weight
was motivated by preliminary checks on half-hourly validation dates.
"""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.update(
    OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1"
)
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE))
TASKS = (
    "nhs",
    "electricity",
    "redset",
    "fev_entsoe_15T",
    "fev_redset_15T",
    "fev_redset_1H",
    "fev_solar_with_weather_15T",
    "fev_solar_with_weather_1H",
)
if len(sys.argv) > 1 and __name__ == "__main__":
    assert sys.argv[1] in TASKS
    os.environ["SPANS_SLOTS"] = str(
        np.load(BASE / "local" / sys.argv[1] / "train/y.npy", mmap_mode="r").shape[1]
    )

import budget  # noqa: E402
from data import LOCAL, OUT, load  # noqa: E402
from peak_spans import STEP, B, H, T, gap  # noqa: E402
from score import K, policy  # noqa: E402
from temporal_selection import (  # noqa: E402
    SEEDS,
    WEIGHTS,
    configure,
    fit_indices,
    measure,
    mix,
    split,
    values,
)
from temporal_test import comparisons, restore  # noqa: E402

D = B * STEP
POWER = np.arange(1, B + 1) * STEP
FORECASTS = ("weekday", "quarter", "selected")
REFS = ("history", "direct", "separate", "nested")


def decoded(y):
    """Vectorised span expansion. Every positive-width span adds its width to
    exactly those starts at which it fits. The prefix sum over starts gives
    min(D, G_W) for each trajectory. Tied observations add no width.
    """
    y = np.asarray(y, dtype=np.float64)
    assert np.isfinite(y).all() and (y >= 0).all()
    z = y.reshape(-1, T)
    rank = np.argsort(-z, axis=1, kind="stable")
    chain = np.take_along_axis(z, rank, axis=1)
    lev = np.minimum(chain[:, :1] - chain, D)
    delta = np.diff(lev, axis=1)
    left = np.minimum.accumulate(rank, axis=1)[:, :-1]
    right = np.maximum.accumulate(rank, axis=1)[:, :-1]
    ii, jj = np.nonzero((delta > 0) & (right - left < H))
    size = delta[ii, jj]
    a, b = left[ii, jj], right[ii, jj]
    result = {}
    error = 0.0
    for k in K:
        lo, hi = np.maximum(0, b - k + 1), np.minimum(a, T - k)
        ok = lo <= hi
        totals = np.zeros((len(z), T - k + 2))
        np.add.at(totals, (ii[ok], lo[ok]), size[ok])
        np.add.at(totals, (ii[ok], hi[ok] + 1), -size[ok])
        capped = totals[:, :-1].cumsum(axis=1)
        direct = np.minimum(D, gap(z, k))
        error = max(error, np.max(np.abs(capped - direct)))
        # Retain exactly the clipped fractions. Check all capacity levels
        # against the direct expression before averaging over the ensemble.
        v = np.minimum(capped[:, None, :] / POWER[None, :, None], 1.0)
        assert np.min(v) > -1e-12
        if y.ndim == 3:
            v = v.reshape(len(y), y.shape[1], B, -1).mean(1)
        result[k] = v
    return result, error


def reduced(task, phase, part, rows):
    raw = load(task, phase, part)
    chunks = []
    error = 0.0
    for offset in range(0, len(rows), 128):
        r = rows[offset : offset + 128]
        v, e = decoded(raw[r])
        direct = values(raw[r])
        error = max(error, e, *(np.max(np.abs(v[k] - direct[k])) for k in K))
        chunks.append(v)
    assert error < 1e-10
    return {k: np.concatenate([z[k] for z in chunks]) for k in K}, error


def prior(source, target, labels, base):
    # A missing series/weekday cell reverts to the issued history forecast.
    train = source.j.to_numpy() * 7 + source.week.to_numpy()
    keys = target.j.to_numpy() * 7 + target.week.to_numpy()
    forecast = {k: base[k].copy() for k in K}
    fallback = 0
    for key in np.unique(keys):
        dest = keys == key
        s = train == key
        if not s.any():
            fallback += int(dest.sum())
            continue
        for k in K:
            forecast[k][dest] = labels[k][s].mean(0)
    return forecast, fallback


def assess(v, truth, reward):
    scores = policy(v, truth)
    pred = [
        d * np.clip(v[k][:, d // 5 - 1], 0, 1)
        for k, d in zip(budget.WIDTH, budget.POWER, strict=True)
    ]
    z = budget.evaluate(pred, reward)
    scores.update({key: z[key] for key in ("joint", "joint_0", "joint_5")})
    return scores


def run(task):
    configure()
    metadata, fit, va = split(task)
    allowed = fit_indices(task, metadata)
    assert set(fit) <= set(allowed)
    lookup = np.full(len(metadata), -1)
    lookup[allowed] = np.arange(len(allowed))
    all_y, e1 = reduced(task, "train", "y", allowed)
    hist, e2 = reduced(task, "train", "daily", va)
    valid = metadata.iloc[va]
    observed = {k: all_y[k][lookup[va]] for k in K}
    source = {k: all_y[k][lookup[fit]] for k in K}
    weekday, missing = prior(metadata.iloc[fit], valid, source, hist)
    scores = [measure(valid, hist, weekday, observed, w) for w in WEIGHTS]
    best = WEIGHTS[int(np.argmax(scores))]
    grid = pd.DataFrame(
        dict(
            task=task,
            weight=WEIGHTS,
            validation_use=scores,
            fit=len(fit),
            validation=len(va),
            dates=valid.day.nunique(),
            series=valid.j.nunique(),
            fallback=missing,
            selected=[w == best for w in WEIGHTS],
        )
    )
    print(task, "validation", best, scores, flush=True)
    # No test values enter this choice. Refit the weekday distribution
    # once on all labels available by the first forecast origin.
    test = pd.read_csv(LOCAL / task / "test/index.csv")
    history, e3 = reduced(task, "test", "daily", np.arange(len(test)))
    weekday, nmiss = prior(metadata.iloc[allowed], test, all_y, history)
    y = load(task, "test", "y")
    truth = values(y)
    reward = budget.reductions(y)
    results = {"history": assess(history, truth, reward)}
    for name, w in zip(FORECASTS, (1.0, 0.25, best), strict=True):
        results[name] = assess(mix(history, weekday, w), truth, reward)
    # Check the final forecasts and choices against raw-profile calculations.
    direct = values(load(task, "train", "y")[allowed])
    e4 = 0.0
    for start in range(0, len(test), 512):
        sl = slice(start, min(len(test), start + 512))
        h = values(load(task, "test", "daily")[sl])
        ref, _ = prior(metadata.iloc[allowed], test.iloc[sl], direct, h)
        for name, w in zip(FORECASTS, (1.0, 0.25, best), strict=True):
            raw = mix(h, ref, w)
            for k in K:
                e4 = max(
                    e4, np.max(np.abs(raw[k] - ((1 - w) * history[k][sl] + w * weekday[k][sl])))
                )
            check = assess(raw, {k: truth[k][sl] for k in K}, [x[sl] for x in reward])
            for metric, vals in check.items():
                np.testing.assert_allclose(results[name][metric][sl], vals, rtol=0, atol=1e-8)
    grid["refit"] = len(allowed)
    grid["test"] = len(test)
    grid["test_fallback"] = nmiss
    grid["max_difference"] = max(e1, e2, e3, e4)
    assert grid.max_difference.max() < 1e-10
    grid.to_csv(HERE / ("grid_" + task + ".csv"), index=False)
    chk = (
        pd.read_csv(OUT / ("selected_" + task + ".csv"))
        .query('block_days==14 and ref=="history"')
        .set_index(["method", "metric"])
    )
    specs = pd.read_csv(OUT / ("validation_choice_" + task + ".csv"))
    xt = load(task, "test", "x")
    for rule in specs.itertuples():
        if rule.method not in REFS:
            continue
        rows = []
        for seed in SEEDS:
            v, p = restore(task, rule, seed, xt)
            rows.append(assess(mix(history, v, rule.weight), truth, reward))
            del v, p
        results[rule.method] = budget.average(rows)
    for name in REFS:
        for metric, vals in results[name].items():
            score = pd.Series(vals).groupby(test.j.to_numpy()).mean().mean()
            np.testing.assert_allclose(score, chk.loc[(name, metric), "mean"], rtol=0, atol=1e-8)
    paired = comparisons(task, test, results, 14)
    paired = paired[paired.method.isin(FORECASTS) & paired.ref.isin(REFS)]
    assert len(paired) == len(FORECASTS) * len(REFS) * 5
    paired["weight"] = paired.method.map(dict(weekday=1.0, quarter=0.25, selected=best))
    paired.to_csv(HERE / ("paired_" + task + ".csv"), index=False)
    print(
        task,
        paired.query('metric=="nine" and ref=="history"')[["method", "mean", "diff", "low", "high"]]
        .round(5)
        .to_string(index=False),
        flush=True,
    )


def worker(task):
    subprocess.run([sys.executable, "-Bu", __file__, task], check=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(sys.argv[1])
    else:
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(worker, TASKS))
        for kind in ("grid", "paired"):
            result = pd.concat(
                [pd.read_csv(HERE / (kind + "_" + task + ".csv")) for task in TASKS],
                ignore_index=True,
            )
            result.to_csv(HERE / (kind + ".csv"), index=False)
