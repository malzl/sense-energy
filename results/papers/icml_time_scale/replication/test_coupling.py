"""Numerical cross-check of the CRPS bounds with arbitrary rank dependence."""

import numpy as np
from coupling import measures


def score(a, y):
    return np.abs(a - y).mean() - 0.5 * np.abs(a[None] - a[:, None]).mean()


def test_arbitrary_dependence():
    rng = np.random.default_rng(815)
    for count in (1, 2, 3, 5):
        for _ in range(50):
            q = rng.normal(size=(count, 9)) * rng.lognormal(size=(count, 1))
            ranks = np.repeat(np.sort(q, axis=1), [3, 2, 2, 2, 2, 2, 2, 2, 3], axis=1)
            y = rng.normal() * rng.lognormal()
            lower, nominal, upper, mean_err = measures(q[None, None], np.array([[y]]))[0, 0]
            np.testing.assert_allclose(score(ranks.mean(0), y), nominal, atol=1e-12)
            np.testing.assert_allclose(abs(ranks.mean() - y), mean_err, atol=1e-12)
            for _ in range(12):
                samples = np.stack([rng.permutation(x) for x in ranks]).mean(0)
                assert lower - 1e-12 <= score(samples, y) <= upper + 1e-12


def test_point_forecasts():
    q = np.broadcast_to(np.array([1.0, 2.0, 3.0])[None, None, :, None], (1, 2, 3, 9))
    np.testing.assert_allclose(
        measures(q, np.array([[2.0, -3.0]])), [[[0] * 4, [5] * 4]], atol=1e-14
    )


if __name__ == "__main__":
    test_point_forecasts()
    test_arbitrary_dependence()
    print("Both checks passed, including 2,400 alternative rank permutations.")
