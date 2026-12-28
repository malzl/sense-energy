"""Verify the resolution bounds and construct stratified forecasts of a triangle wave."""

from pathlib import Path

import numpy as np
import pandas as pd
from combine_paths import assign, crps, exact
from intervals import project, relax
from optimality.certificate import pairwise


def excess_uniform(y):
    # Integrated squared CDF difference from U[0,1] for samples indexed by axis one.
    m = y.shape[1]
    z = np.sort(y, axis=1)
    assert z.min() >= -1e-12 and z.max() <= 1 + 1e-12
    return 1 / (12 * m * m) + np.mean((z - ((np.arange(m) + 0.5) / m)[None, :, None]) ** 2, axis=1)


def wave(a):
    return 1 - np.abs(a % 2 - 1)


def check(m, N, repeat=24):
    grid = np.arange(N + 1) / N
    rng = np.random.default_rng(m * 10000 + N)
    v = wave(2 * rng.random((repeat, m, 1)) + grid)
    q = np.broadcast_to((np.arange(m) + 0.5)[None, :, None] / m, v.shape)
    lo = q - 0.5 / m
    hi = q + 0.5 / m
    phase = (2 * np.arange(m) + 0.5)[None, :, None] / m
    z = wave(phase + grid)
    assert np.all(np.sort(z, axis=1) >= lo[:1] - 1e-12) and np.all(
        np.sort(z, axis=1) <= hi[:1] + 1e-12
    )
    np.testing.assert_allclose(np.max(np.abs(np.diff(z, axis=-1)), axis=2), 1 / N, atol=1.0e-12)
    assert np.max(excess_uniform(z)) <= 1 / (3 * m * m) + 1.0e-12
    assert np.max(excess_uniform(abs(z[:, :, -1:] - z[:, :, :1]))) <= 1 / (3 * m * m) + 1.0e-12
    rank = assign(v, q)
    pairs = pairwise(v, exact(v, q), lam=4, sweeps=2)
    examples = {
        "rank": rank,
        "pairs": pairs,
        "constant": q,
        "strata": z,
        "relax": relax(v, pairs, lo, hi),
        "relax_rank": relax(v, rank, lo, hi),
        "project": project(v, lo, hi),
    }
    if m % N == 0:
        np.testing.assert_allclose(np.sort(z, axis=1), q[:1], atol=1.0e-12)
    results = []
    for name, p in examples.items():
        rate = N * np.max(np.abs(np.diff(p, axis=-1)), axis=-1, keepdims=True)
        loss = crps(rate, np.ones((len(p), 1)))
        drift = excess_uniform(np.abs(p[:, :, -1:] - p[:, :, :1]))
        moved = np.mean(rate > 1.0e-10, axis=1)
        if name in ["rank", "pairs", "constant"]:
            np.testing.assert_array_equal(np.sort(p, axis=1), q)
            assert np.all(loss >= moved**2 * max(N / m - 1, 0) - 1e-10)
            assert np.all(drift >= (1 - moved) ** 3 / 3 - 1e-10)
        if name == "rank" and m % 2 == 0:
            np.testing.assert_allclose(moved, 1)
        results.append(
            dict(
                N=N,
                m=m,
                method=name,
                rate_crps=loss.mean(),
                end_excess=drift.mean(),
                step_excess=excess_uniform(p).mean(),
                fraction_moving=moved.mean(),
            )
        )
    return results


if __name__ == "__main__":
    rows = [
        r
        for n in (2, 4, 8, 16, 24, 32, 48, 96, 288)
        for m in (4, 7, 8, 16, 32, 64)
        for r in check(m, n)
    ]
    df = pd.DataFrame(rows)
    df.to_csv(Path(__file__).with_suffix(".csv"), index=False, float_format="%.10g")
    print(df.query("N==96 and m==16").to_string(index=False))
