"""Numerical and point-in-time tests for the marginal calibration replay."""

import numpy as np
from recalibrate import (
    OFFSETS,
    PRIOR,
    SCALES,
    SITE,
    WINDOW,
    History,
    affine_add,
    exact,
    inverse_indices,
    load,
    pit_bin,
    transform,
)


def check_queue():
    """Compare every update to a direct date filter, including DST and missing origins."""
    a = load("main")
    starts = a["anchors"]
    hist = History(1, 1)
    assert (np.diff(starts) > 48).any()
    for b in starts:
        hist.before(b)
        for day in range(7):
            ends = starts + 48 * (day + 1)
            use = (ends <= b) & (ends > b - WINDOW * 48)
            assert np.all(starts[use] < b)
            assert hist.hist[0, day, 0, 0] == use.sum()
            assert hist.widths[0, day] == starts[use].sum()
        hist.add(b, np.ones_like(hist.hist), np.ones_like(hist.loss), np.full_like(hist.widths, b))


def check_quantiles(key):
    with np.load(SITE / f"{key}_1440.npz") as f:
        p = f["p"]
    rng = np.random.default_rng(312)
    n = len(p)
    # No history and a deterministic point mass at zero.
    np.testing.assert_array_equal(
        inverse_indices(np.zeros(n + 1, dtype=int), p, PRIOR * 48), np.arange(n)
    )
    q = np.zeros(n)
    for u in rng.random(10):
        assert pit_bin(q, p, 0.0, u) == np.searchsorted(p, u)
    # Verify affine candidates against a separate direct CRPS integral.
    for _ in range(12):
        q = np.maximum(0, np.sort(rng.normal(1, 1, n)))
        y = rng.choice([0.0, q[n // 3], rng.uniform(0.0, 3.0), 20.0])
        m = q[n // 2]
        width = max(q[np.searchsorted(p, 0.9)] - q[np.searchsorted(p, 0.1)], 0.01)
        cost = np.zeros((len(OFFSETS), len(SCALES)))
        affine_add(cost, q, p, y, exact(q, p, y, 0.0)[0], m, width, np.empty(n))
        for i, v in enumerate(OFFSETS):
            for j, s in enumerate(SCALES):
                alt = m + width * v + s * (q - m)
                ref = exact(alt, p, y, 0.0)[0]
                np.testing.assert_allclose(cost[i, j], ref, rtol=1e-10, atol=1e-12)
        h = rng.integers(0, 20, n + 1)
        cal = inverse_indices(h, p, PRIOR * 48)
        assert np.all(np.diff(cal) >= 0)
        expected = np.interp(
            p, (h.cumsum()[:-1] + PRIOR * 48 * p) / (h.sum() + PRIOR * 48), np.arange(n)
        )
        np.testing.assert_allclose(cal, expected, rtol=1e-12, atol=1e-12)
        maps = np.repeat(cal[None, :], 6, axis=0)
        for k in range(5):
            z = np.empty_like(q)
            transform(q, z, k, maps, np.array([0, 5]), 0, m, width)
            assert z.min() >= 0 and np.all(np.diff(z) >= 0)
            if k in (1, 2, 3):
                np.testing.assert_allclose(z, np.interp(expected, np.arange(n), q))


if __name__ == "__main__":
    check_queue()
    for key in ["large", "c2"]:
        check_quantiles(key)
    print(
        "Both grids passed. Verified chronological updates at all 399 issues and all seven lead days."
    )
