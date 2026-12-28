"""Numerical checks using public formulas and self-contained synthetic data only."""

import math

import numpy as np
import pytest
from baselines import (
    AR_GRID,
    GRID,
    ZGRID,
    _cost,
    adjacent_target,
    calibrate,
    history_rho,
    iqf,
    normal_grid,
    paths,
)
from baselines_extra import pit
from scipy.special import eval_hermitenorm, ndtri, roots_hermitenorm, stdtr


def test_grid_and_random_walk():
    levels = np.arange(1, 10) / 10
    s = np.sqrt(np.arange(1, 17))
    d = normal_grid(np.tile(ndtri(levels), (1, 16, 1)), levels)
    q = normal_grid(s[None, :, None] * ndtri(levels), levels)
    np.testing.assert_allclose(q, s[None, :, None] * ZGRID, rtol=1e-14)
    r = adjacent_target(q, d)
    expected = s[:-1] / s[1:]
    np.testing.assert_allclose(r[0], expected, atol=6e-10, rtol=0)
    np.testing.assert_allclose(calibrate(q, r), r, atol=5e-7, rtol=0)
    d[:, 0, :] *= 1000
    np.testing.assert_array_equal(adjacent_target(q, d), r)


def test_skew_calibration():
    # Compute independent scalar moments and bisection. The moment basis functions
    # here come from SciPy, the implementation uses NumPy's Vandermonde matrix.
    def coef(q):
        nodes, w = roots_hermitenorm(64)
        w = w / w.sum()
        v = np.interp(nodes, ZGRID, q)
        for k, m, tail in [(0, 1, nodes < ZGRID[0]), (-1, -2, nodes > ZGRID[-1])]:
            v[tail] += (nodes[tail] - ZGRID[k]) * (q[k] - q[m]) / (ZGRID[k] - ZGRID[m])
        c = [
            eval_hermitenorm(i, nodes) @ (v * w) / math.sqrt(math.factorial(i))
            for i in range(1, 13)
        ]
        return np.array(c) / np.sqrt(w @ (v - w @ v) ** 2)

    q = np.exp(np.array([[0.25, 0.84, 0.48, 1.3, -0.6]])[..., None] * ZGRID)
    q.sort(axis=-1)
    target = np.array([[0.55, -0.81, 0.94, -0.02]])
    latent = calibrate(q, target)
    for k, t in enumerate(target[0]):
        c = coef(q[0, k]) * coef(q[0, k + 1])

        def corr(v, c=c):
            return c @ (v ** np.arange(1, 13))

        lo, hi = (-0.99, 0) if t < 0 else (0, 0.999)
        for _ in range(48):
            m = (lo + hi) / 2
            if corr(m) < t:
                lo = m
            else:
                hi = m
        assert abs(latent[0, k] - m) < 5e-7
    assert np.abs(latent - target).max() > 0.05


def test_constant_limits():
    q = np.full((2, 4, 21), 4.0)
    d = q.copy()
    d[1] = ZGRID
    targets = adjacent_target(q, d)
    np.testing.assert_array_equal(targets, np.array([[0.0] * 3, [-0.99] * 3]))
    np.testing.assert_array_equal(calibrate(q, targets), targets)
    out = paths(np.full((2, 10), 4.0), q, d, GRID)
    for x in out.values():
        np.testing.assert_array_equal(x, np.full((2, 32, 4), 4.0))


def test_history_and_iqf():
    ctx = np.array(
        [[1.0, np.nan, 2.0, 4.0, 3.0, 5.0], [1, 1, 1, 1, 1, 1], [1, np.nan, 2, np.nan, 3, np.nan]]
    )
    expected = np.corrcoef([2.0, 4.0, 3.0], [4.0, 3.0, 5.0])[0, 1]
    np.testing.assert_allclose(history_rho(ctx), [expected, 0.0, 0.0])
    q = np.array([[[1.0, 2.0, 3.0, 4.0]]])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    z = iqf(q, p, np.array([[[0.05, 0.1, 0.15, 0.8, 0.95]]]))
    np.testing.assert_allclose(z, [[[0, 1, 1.5, 3, 5]]], atol=1e-14)


def test_pit_against_scalar_with_ties():
    q = np.tile([0, 0, 1, 1, 1, 2, 3, 3], (1, 8, 1))
    y = np.array([[-1.0, 0, 0.2, 1, 1.3, 2, 3.0, 4]])
    levels = np.linspace(0.005, 0.995, 8)
    expected = np.interp(y[0], q[0, 0], levels)
    np.testing.assert_allclose(pit(q, levels, y)[0], expected)


def test_iid_sampler_gaussian_walk():
    # Reference implementation of the Gaussian-chain case, with one shared chi-square per path.
    n = 8192
    seed = 4444
    h = 6
    context = np.array([[-50, 50.0]])
    sd = np.sqrt(np.arange(1, h + 1))
    q = sd[None, :, None] * ZGRID
    d = np.tile(ZGRID, (1, h, 1))
    a = paths(context, q, d, GRID, n=n, seed=seed, methods=["asktwice"])["asktwice"][0]
    rng = np.random.default_rng(seed)
    walk = rng.standard_normal((n, h)).cumsum(1) / sd
    t = walk / np.sqrt(rng.chisquare(8, size=(n, 1)) / 8)
    expected = ndtri(stdtr(8, t)) * sd
    np.testing.assert_allclose(a, expected, atol=0.0002, rtol=0)
    assert np.max(np.abs(np.std(a, axis=0) / sd - 1)) < 0.04


def test_ranked_and_extrema():
    rng = np.random.default_rng(42)
    b, n, h = 4, 32, 31
    q = np.sort(rng.normal(size=(b, h, len(GRID))), axis=-1)
    ctx = rng.normal(size=(b, 100))
    mask = np.array([np.ones(h, bool), np.arange(h) % 2 == 0])
    agg = np.tile(ZGRID, (b, 2, 3, 1))
    agg[:, :, 1] += 4
    agg[:, :, 2] -= 4
    results = paths(ctx, q, q, GRID, agg, mask, GRID, n=n, seed=4)
    for name in ("baron_rank", "implied_ar"):
        np.testing.assert_array_equal(
            np.sort(results[name], 1), np.sort(results["asktwice_rank"], 1)
        )
    u = (np.arange(n) + 0.5) / n
    ex = results["daily_extrema"]
    for k, fn in [(1, np.max), (2, np.min)]:
        expected = np.stack([np.interp(u, GRID, r) for r in agg[:, 0, k]])
        np.testing.assert_allclose(np.sort(fn(ex, axis=-1), axis=1), expected)


@pytest.mark.parametrize("h", [5, 48, 288])
def test_implied_matches_explicit_cost_and_search(h):
    rng = np.random.default_rng(211)
    b, n = 3, 16
    masks = np.stack(
        [np.arange(h) < k for k in range(1, h + 1)]
        + [np.arange(h) % 2 == 0, np.arange(h) % 3 == 0, np.arange(h) % max(h - 1, 1) == 0]
    )
    q = np.sort(rng.normal(size=(b, h, len(GRID))), axis=-1)
    a = np.sort(rng.normal(size=(b, len(masks), 3, len(GRID))), axis=-1)
    u = (np.arange(n) + 0.5) / n
    ref = np.apply_along_axis(lambda row: np.interp(u, GRID, row), -1, a).swapaxes(0, 1)
    ctx = rng.normal(size=(b, 100))
    z = np.apply_along_axis(lambda row: np.interp(u, GRID, row), -1, q).transpose(0, 2, 1)
    eps = np.random.default_rng(87).standard_normal(z.shape)
    costs = []
    candidates = []
    for rho in AR_GRID:
        g = eps.copy()
        for i in range(1, h):
            g[:, :, i] = rho * g[:, :, i - 1] + np.sqrt(1 - rho * rho) * eps[:, :, i]
        x = np.take_along_axis(z, g.argsort(1).argsort(1), axis=1)
        candidates.append(x)
        actual = np.zeros(b)
        for j, m in enumerate(masks):
            for k, fn in enumerate((np.sum, np.max, np.min)):
                diff = np.sort(fn(x[:, :, m], axis=-1), axis=1) - ref[j, :, k]
                if k == 0:
                    diff /= m.sum()
                actual += (diff * diff).sum(1)
        np.testing.assert_allclose(_cost(x, ref, masks, masks.sum(1)), actual, rtol=1e-11)
        costs.append(actual)
    result = paths(ctx, q, None, GRID, a, masks, GRID, n=n, seed=87, methods=["implied_ar"])
    best = np.asarray(candidates)[np.argmin(costs, axis=0), np.arange(b)]
    np.testing.assert_allclose(result["implied_ar"], best, atol=1e-12)
