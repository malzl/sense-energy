"""Exploratory extension to continuous member CDFs with threshold scores.

Analytic integration over the member sample, discrete temperature thresholds.
Contains ECMWF open data.
"""

import sys
from itertools import combinations
from math import perm

import numpy as np
from scipy.special import ndtr
from weather_contrast import SIZE, M, N
from weather_size import select
from weather_updates import paired_runs, splits, station_panel


def contrast(p, event, n):
    """Estimate the gap at size n using a sample of p.shape[-1] kernels.

    For orders 1 to 4, collect products according to their number of
    distinct indices. The ratio of falling factorials accounts for sampling.
    This gives an unbiased estimate when expanding, and an exact conditional
    expectation over all random subsets when reducing the ensemble size.
    """
    m = p.shape[-1]
    if n == m:
        u = p.mean(-1)
        return 4 * SIZE * (u - event) * u * (1 - u) * (2 * u - 1)
    w1, w2, w3, w4 = [perm(n, k) / perm(m, k) for k in range(1, 5)]
    a = p.sum(-1)
    q = p * p
    b = q.sum(-1)
    c = (q * p).sum(-1)
    d = (q * q).sum(-1)
    u = a / m
    u2 = (w1 * b + w2 * (a * a - b)) / n**2
    u3 = (w1 * c + w2 * 3 * (a * b - c) + w3 * (a**3 - 3 * a * b + 2 * c)) / n**3
    u4 = (
        w1 * d
        + w2 * (4 * a * c + 3 * b * b - 7 * d)
        + w3 * 6 * (a * a * b - 2 * a * c + 2 * d - b * b)
        + w4 * (a**4 - 6 * a * a * b + 3 * b * b + 8 * a * c - 6 * d)
    ) / n**4
    return 4 * SIZE * (-2 * u4 + (3 + 2 * event) * u3 - (1 + 3 * event) * u2 + event * u)


def check():
    rng = np.random.default_rng(42)
    p = rng.random((100, 8))
    event = rng.integers(2, size=len(p))
    for n in (4, 8):
        result = np.mean(
            [contrast(p[:, idx], event, n) for idx in combinations(range(8), 4)], axis=0
        )
        np.testing.assert_allclose(result, contrast(p, event, n), atol=1e-12)
    print("Both directions agree with enumeration on 100 synthetic cases.")


def evaluate(d, x):
    t = np.arange(-10.0, 36.0)
    y = d.y.to_numpy()
    small = select(d, x, 20261225)
    print("Sum of Brier gaps for 46 integer thresholds, sharp minus wide")
    print(
        "sigma  exact50 expected_naive4 one_naive4 one_corrected4 | signs different vs full in 6 groups, expected, naive, corrected"
    )
    for sigma in [0.0, 0.5, 1.0, 1.5, 2.0]:
        rows = []
        for start in range(0, len(d), 512):
            sl = slice(start, start + 512)
            z = (y[sl, None] <= t).astype(float)
            vals = []
            for sample, n1, n2 in ((x, N, M), (small, M, N)):
                diff = t[None, :, None] - sample[sl, None, :]
                p = ndtr(diff / sigma) if sigma else (diff >= 0).astype(float)
                vals.extend([contrast(p, z, n).sum(1) for n in (n1, n2)])
            rows.append(np.stack(vals, axis=-1))
        values = np.concatenate(rows)
        groups = np.array([values[g.index].mean(0) for _, g in d.groupby("group")])
        signs = np.sign(groups)
        print(sigma, values.mean(0).round(6), np.sum(signs[:, 1:] != signs[:, 0:1], axis=0))
        print(groups.round(6))


def repeat():
    # Selected after the five-width screen. Hold all cases and members fixed.
    d, x, _z = paired_runs("AIFS", *station_panel())
    d["group"] = d.lead + d.valid.dt.hour / 24
    t = np.arange(-10.0, 36.0)
    event = (d.y.to_numpy()[:, None] <= t).astype(float)
    cols = [g.index for _, g in d.groupby("group")]
    p = ndtr(t[None, :, None] - x[:, None, :])
    true = contrast(p, event, N).sum(1)
    oracle = np.array([true[col].mean() for col in cols])
    results = []
    for seed in range(1000, 1200):
        p4 = ndtr(t[None, :, None] - select(d, x, seed)[:, None, :])
        simple, exact = (contrast(p4, event, n).sum(1) for n in (M, N))
        estimates = [simple, exact, (simple + exact) / 2]
        results.append([[v[col].mean() for col in cols] for v in estimates])
    draws = np.array(results)
    wrong = (1 - np.sign(draws * oracle)) / 2
    print("AIFS, sigma=1, 200 new masks. Order is naive, corrected, half.")
    print("Oracle", oracle)
    print("Mean reversals", wrong.sum(2).mean(0))
    print("Reversal share by lead and hour", wrong.mean(0))
    print("Mean regret", (wrong * np.abs(oracle)).mean((0, 2)))
    print("Mean absolute error", np.abs(draws - oracle).mean((0, 2)))


if __name__ == "__main__":
    check()
    if "--repeat" in sys.argv:
        repeat()
    else:
        for _name, d, x, _z in splits():
            evaluate(d, x)
