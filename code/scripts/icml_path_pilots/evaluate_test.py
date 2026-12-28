"""Small analytic controls for the additional outcome and decision scores."""

import numpy as np
from evaluate import battery, crps, deliver, functionals, oracle, score
from prefix import prefix


def test_crps():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(8, 32, 12))
    y = rng.normal(size=(8, 12))
    expect = np.abs(x - y[:, None]).mean(1) - 0.5 * np.abs(x[:, :, None] - x[:, None]).mean((1, 2))
    np.testing.assert_allclose(crps(x, y), expect, atol=1e-12)


def test_ties_and_cutoff():
    y = np.array([[5.0, 3.0, 5.0, 4.5], [1.0, 2.0, 3.0, 4.0]])
    out = functionals(y, np.array([5.0, 2.0]), True)
    np.testing.assert_array_equal(out["time"], [1, 4])
    np.testing.assert_array_equal(out["duration"], [3, 1])
    np.testing.assert_array_equal(out["passage"], [5, 3])
    np.testing.assert_array_equal(out["ramp"], [2, 1])
    x = np.repeat(y[:, None], 32, axis=1)
    results = score(x, y, np.array([5.0, 2.0]), np.array([0.5, 2.0]), True)
    for k in ["step", "total", "ramp", "time", "duration", "peak", "passage", "storage"]:
        np.testing.assert_allclose(results[k], 0, atol=1e-12)


def test_battery():
    y = np.array([[1.0, 2.0, 1.0, 0.9] * 12, [1.0, 1.0, 1.0, 1.0] * 12, [1.0] + [0.0] * 47])
    c = oracle(y)
    np.testing.assert_allclose(c, [2 - 0.8 / 12, 1 - 0.8 / 48, 0.8])
    np.testing.assert_allclose([deliver(x, b) for x, b in zip(y, c, strict=True)], c)
    x = np.repeat(y[:, None], 32, axis=1)
    gain = battery(x, y)
    assert (gain >= 0).all() and (gain <= y.max(1) - c + 1e-10).all()
    assert ((y.max(1) - c) - gain < 0.2 / 63 + 1e-10).all()


def test_prefix():
    q = np.array([[[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]]])
    m = np.array([[1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 1, 0]], bool)
    a = np.stack([q[:, row].max(1) for row in m], 1)
    a = np.stack([a, a, a], 2)
    y = q[:, :, 0]
    levels = np.array([0.1, 0.9])
    np.testing.assert_allclose(prefix(q, a, m, np.array([2.0]), y, levels, levels), 0)
