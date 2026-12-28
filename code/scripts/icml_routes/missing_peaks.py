"""Public CPU feasibility check. Run with Python 3, numpy, pyarrow; no downloads.
Pass --snapshot PATH to the cached AutoGluon fev_datasets snapshot directory.

At midnight, two empirical ensembles replay four earlier daily or weekly
profiles. Score every sliding 3, 6, 12 and 24 hour maximum within the next
24 hours with equal weight per window. Remove only verification labels, never
the values available to the forecaster. Each hour occurs in exactly one day's
evaluation panel. The sharp interval covers the possible A minus B CRPS for
one common, arbitrary nonnegative completion per panel. Positive favors B.
This is a fixed-forecast sensitivity check, not a population confidence interval.
"""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REVISION = "d3e7e720f4158eab03ebcb021f1cce779cd92acc"
SNAPSHOT = (
    Path.home() / ".cache/huggingface/hub/datasets--autogluon--fev_datasets/snapshots" / REVISION
)


def windows(hours, widths):
    """Boolean matrix with one row per contiguous peak query."""
    ix = np.arange(hours)
    return np.stack([(ix >= i) & (ix < i + w) for w in widths for i in range(hours - w + 1)])


def peaks(mask, profiles):
    """[members, hours] -> [queries, members]. All values are nonnegative."""
    return np.where(mask[:, None, :], profiles[None, :, :], 0).max(axis=-1)


def crps(samples, outcome):
    """Empirical CRPS at [queries, evaluations] outcomes, not interpolated quantiles."""
    spread = np.abs(samples[:, :, None] - samples[:, None, :]).mean(axis=(1, 2))
    return np.abs(samples[:, None, :] - outcome[:, :, None]).mean(axis=2) - 0.5 * spread[:, None]


def bounds(mask, partial, a, b):
    """Joint lower, joint upper, independent lower, independent upper, complete-case mean."""
    missing = np.flatnonzero(np.isnan(partial))
    inside = mask[:, missing]
    active = inside.any(axis=1)
    floor = peaks(mask, np.nan_to_num(partial)[None])[:, 0]
    fixed = (crps(a, floor[:, None]) - crps(b, floor[:, None]))[~active]
    complete = float(fixed.mean()) if fixed.size else np.nan
    total = fixed.sum()
    if not active.any():
        return np.full(5, complete)

    # Gap is piecewise linear on every fixed ordering of missing values and
    # knots. Constant upper tails allow truncation. Some extremizer uses knots only.
    a, b, floor, inside = a[active], b[active], floor[active], inside[active]
    grid = np.unique(np.concatenate(([0.0], floor, a.ravel(), b.ravel())))
    outcome = np.maximum(grid[None, :], floor[:, None])
    gap = crps(a, outcome) - crps(b, outcome)
    lo, hi = gap.min(axis=1).sum(), gap.max(axis=1).sum()

    # Each query projects to a contiguous interval on sorted missing hours.
    # G[low,r] sums the gap curves of queries contained in [low,r].
    m = len(missing)
    left = np.argmax(inside, axis=1)
    right = m - 1 - np.argmax(inside[:, ::-1], axis=1)
    g = np.zeros((m, m, len(grid)))
    np.add.at(g, (left, right), gap)
    g = g[::-1].cumsum(axis=0)[::-1].cumsum(axis=1)
    # D[low,r,:,b] maximizes (-gap,+gap) subject to every missing hour <= grid[b].
    d = np.empty((m, m, 2, len(grid)))
    signs = np.array([[-1], [1]])
    for width in range(1, m + 1):
        for low in range(m - width + 1):
            r = low + width - 1
            best = np.full((2, len(grid)), -np.inf)
            for k in range(low, r + 1):
                # k attains the largest value in this subproblem. All queries
                # covering k see this value, capped below by their observed peak.
                cost = signs * g[low, r]
                if k > low:
                    cost += d[low, k - 1] - signs * g[low, k - 1]
                if k < r:
                    cost += d[k + 1, r] - signs * g[k + 1, r]
                np.maximum(best, cost, out=best)
            d[low, r] = np.maximum.accumulate(best, axis=1)
    lower, upper = signs[:, 0] * d[0, m - 1, :, -1]
    result = (total + np.array([lower, upper, lo, hi])) / len(mask)
    return np.append(result, complete)


def check():
    """Enumerate all assignments on a grid containing every possible knot."""
    rng = np.random.default_rng(108)
    mask = windows(6, (1, 2, 4, 6))
    for _ in range(40):
        y = rng.integers(0, 6, 6).astype(float)
        idx = rng.choice(6, 3, replace=False)
        y[idx] = np.nan
        a, b = [peaks(mask, rng.integers(0, 6, (3, 6))) for _ in range(2)]
        choices = np.tile(y, (6**3, 1))
        choices[:, idx] = list(itertools.product(range(6), repeat=3))
        maxima = peaks(mask, choices)
        z = crps(a, maxima) - crps(b, maxima)
        truth = z.mean(axis=0)
        expected = [truth.min(), truth.max(), z.min(axis=1).mean(), z.max(axis=1).mean()]
        np.testing.assert_allclose(bounds(mask, y, a, b)[:4], expected, atol=1e-12)
    print("40 exhaustive checks passed (216 completions each)")


def load(snapshot, dataset, start, end, rows):
    path = snapshot / dataset / "1H" / "train-00000-of-00001.parquet"
    table = pq.read_table(path, columns=["timestamp", "target"], use_threads=False)
    first, last = np.datetime64(start, "h"), np.datetime64(end, "h")
    begin = first - np.timedelta64(28, "D")
    for row in range(rows):
        clock = table["timestamp"][row].values.to_numpy().astype("datetime64[h]")
        value = table["target"][row].values.to_numpy(zero_copy_only=False).astype(float)
        j, k = np.searchsorted(clock, [begin, last])
        assert np.array_equal(clock[j:k], np.arange(begin, last, np.timedelta64(1, "h")))
        daily = value[j:k].reshape(-1, 24)
        # Freeze the scale before the first verification date.
        scale = np.nanmean(daily[:28])
        assert scale > 0 and np.nanmin(daily) >= 0
        yield daily * (100 / scale)


def pilot(snapshot, dataset, start, end, rows):
    rng = np.random.default_rng(20261225)
    mask = windows(24, (3, 6, 12, 24))
    records = []
    skipped = 0
    for series in load(snapshot, dataset, start, end, rows):
        days = []
        for t in range(28, len(series)):
            y = series[t]
            past = series[t - np.arange(1, 5)]
            weekly = series[t - 7 * np.arange(1, 5)]
            if not all(np.isfinite(v).all() for v in (past, weekly, y)):
                skipped += 1
                continue
            a, b = peaks(mask, past), peaks(mask, weekly)
            truth = peaks(mask, y[None])
            full = (crps(a, truth) - crps(b, truth)).mean()
            # Last stress test deliberately conditions missingness on the true peak.
            choices = rng.choice(24, 3, replace=False)
            outage = rng.integers(0, 22) + np.arange(3)
            peak = np.clip(np.argmax(y) - 1, 0, 21) + np.arange(3)
            cases = []
            for dropped in (choices[:1], choices, outage, peak):
                partial = y.copy()
                partial[dropped] = np.nan
                result = bounds(mask, partial, a, b)
                low, u, il, iu, cc = result
                assert (
                    il <= low + 1e-9 and low <= full + 1e-9 and full <= u + 1e-9 and u <= iu + 1e-9
                )
                cases.append(np.r_[full, result, mask[:, dropped].any(axis=1).mean()])
            days.append(cases)
        records.append(np.asarray(days))
    counts = [len(days) for days in records]
    assert all(counts)
    # Equal weight per series after equal weight per date within series.
    per_series = np.stack([days.mean(axis=0) for days in records])
    print(
        f"{dataset} {start} to {end} exclusive, {rows} series, {sum(counts)} days across series,"
        f" {skipped} skipped, {len(mask)} queries/day"
    )
    print("Gaps in percentage points of pre-period mean. Positive favors weekly.")
    for i, name in enumerate(("random_1", "random_3", "block_3", "peak_block_3")):
        avg = per_series[:, i]
        full, low, u, il, iu, cc, touched = avg.mean(axis=0)
        joint = (avg[:, 1] > 1e-9) | (avg[:, 2] < -1e-9)
        independent = (avg[:, 3] > 1e-9) | (avg[:, 4] < -1e-9)
        assert np.all(joint >= independent)
        print(
            f"{name:14s} affected={touched:.1%} full={full:+.4f} complete={cc:+.4f}"
            f" independent=[{il:+.4f},{iu:+.4f}] joint=[{low:+.4f},{u:+.4f}]"
            f" width_saved={1 - (u - low) / (iu - il):.2%}"
            f" certified_series={independent.sum()}->{joint.sum()}/{rows}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    snapshot = parser.parse_args().snapshot
    check()
    pilot(snapshot, "ercot", "2019-01-01", "2020-01-01", 8)
    pilot(snapshot, "LOOP_SEATTLE", "2015-09-01", "2016-01-01", 32)
