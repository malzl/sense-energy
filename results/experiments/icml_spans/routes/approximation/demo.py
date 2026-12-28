"""Synthetic, known-law representation checks. No fitting or external data.

Run with Python, NumPy and SciPy. Outputs are saved next to this file.
"""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
T, H, B = 288, 72, 20
D = 1.0
GRID = D * np.arange(1, B + 1) / B
M = H // 2
REPS = 64


def independent_endpoints():
    """Uniform product law in the lower-bound construction.

    All ordinary windows induce some pair of prefixes of length 0..M.
    All pairs with positive lengths are feasible, so this is exhaustive.
    """
    a = np.arange(1, M + 1) / M
    cdf = (a[:, None] * a[None, :])[..., None] * GRID
    rows = []
    for r in (6, 8, 10, 12):
        n = 2**r
        errors = {"iid triples": [], "iid profiles": [], "Sobol triples": []}
        for rep in range(REPS):
            seed = 121079 + 10_000 * r + rep
            iid = np.random.default_rng(seed).random((n, 3))
            sobol = qmc.Sobol(d=3, scramble=True, seed=seed).random_base2(r)
            for name, draws in (("iid triples", iid), ("Sobol triples", sobol)):
                ix = np.floor(draws * (M, M, B)).astype(int)
                atom = np.ravel_multi_index(ix.T, cdf.shape)
                counts = np.bincount(atom, minlength=cdf.size).reshape(cdf.shape)
                estimate = counts.cumsum(0).cumsum(1).cumsum(2) / n
                errors[name].append(error_stats(estimate - cdf))
                if name == "iid triples":
                    # Individual flat peaks persist to D. Integrate over s exactly.
                    profiles = estimate[..., -1:] * GRID
                    errors["iid profiles"].append(error_stats(profiles - cdf))
        for name, stats in errors.items():
            e, regret = np.asarray(stats).T
            rows.append(
                dict(
                    n=n,
                    method=name,
                    replicates=REPS,
                    mean_sup_error=e.mean(),
                    se_sup_error=e.std(ddof=1) / REPS**0.5,
                    mean_sup_regret=regret.mean(),
                    se_sup_regret=regret.std(ddof=1) / REPS**0.5,
                )
            )
    return rows


def error_stats(err):
    """Uniform value error and supremum regret under arbitrary action costs."""
    lo, hi = min(err.min(), 0), max(err.max(), 0)  # include abstention
    return max(-lo, hi), hi - lo


def encode_day(y, h=H, d_max=D):
    """Return successive (left, right, upper level) triples. The lower
    level of each span is the previous upper level (initially zero).
    Endpoints are zero-based and inclusive. d_max is in the units of y.
    """
    y = np.asarray(y, dtype=np.float64)
    if not (
        y.ndim == 1
        and np.isfinite(y).all()
        and (y >= 0).all()
        and 1 <= h < len(y)
        and 0 < d_max < np.inf
    ):
        raise ValueError("Check profile, maximum duration and capacity")
    gaps = y.max() - y
    start, stop, lower = len(y), -1, 0.0
    intervals = []
    for t in np.argsort(gaps, kind="stable"):
        upper = min(gaps[t], d_max)
        if upper > lower:
            intervals.append((start, stop, upper))
            lower = upper
        if upper == d_max:
            break
        start, stop = min(start, t), max(stop, t)
        if stop - start + 1 > h:
            break
    else:
        raise AssertionError("Full horizon must overflow for H < T.")
    # Interior readings need not change the span. Combine their consecutive levels.
    result = []
    for i, j, s in intervals:
        if result and result[-1][:2] == (i, j):
            result[-1] = i, j, s
        else:
            result.append((i, j, s))
    assert len(result) <= h
    return result


def reconstruction():
    """All windows, all capacities. Include tied peaks, plateaux and overflow."""
    x = np.arange(T)
    rng = np.random.default_rng(815)
    y = rng.random((28, T)) * 0.1
    for day, peak in zip(y, rng.integers(70, 220, len(y)), strict=True):
        day += np.exp(-(((x - peak) / 18) ** 2))
        day += 0.8 * np.exp(-(((x - peak - rng.integers(1, 100)) / 13) ** 2))
    y[0] = 1.0
    y[1] = np.where((x == 0) | (x == H - 1), D, 0.0)
    y[2] = np.where((x == 0) | (x == H), D, 0.0)
    y[3] = np.maximum(0.0, D - x / H)  # attains H distinct ordinary spans
    starts, ends = np.nonzero(np.triu(np.tri(T, k=H - 1)))
    assert len(starts) == T * H - H * (H - 1) // 2
    exact = np.zeros((len(starts), B))
    mass = np.zeros((T, T, B))
    counts = []
    for row in y:
        before = np.maximum.accumulate(np.r_[0.0, row])
        after = np.maximum.accumulate(np.r_[0.0, row[::-1]])[::-1]
        gap = row.max() - np.maximum(before[starts], after[ends + 1])
        exact += np.minimum(gap[:, None], GRID)
        atoms = encode_day(row)
        counts.append(len(atoms))
        lower = 0.0
        for i, j, upper in atoms:
            mass[i, j] += np.clip(GRID - lower, 0, upper - lower)
            lower = upper
    assert counts[:4] == [0, 1, 0, H]
    decoded = mass[::-1].cumsum(0)[::-1].cumsum(1)[starts, ends]
    err = np.abs(decoded - exact).max() / len(y)
    assert err < 1e-12
    return [
        dict(
            T=T,
            H=H,
            B=B,
            N=len(starts),
            values=exact.size,
            profiles=len(y),
            triples=sum(counts),
            bound=H * len(y),
            sup_error=err,
        )
    ]


if __name__ == "__main__":
    for filename, rows in (("chains.csv", reconstruction()), ("cube.csv", independent_endpoints())):
        with (HERE / filename).open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(filename)
        for row in rows:
            print(*row.values())
