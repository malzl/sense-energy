"""Small exact checks for projection, certificate, coupling and scores."""

from itertools import product

import numpy as np
from projection import _batch, coupling, sample_paths, score
from scipy.optimize import minimize


def design(paths, bins):
    a = paths[:, :-1]
    b = paths[:, 1:]
    return (
        np.column_stack([paths, np.maximum(a, b), np.minimum(a, b)])[:, :, None] <= np.arange(bins)
    ).astype(float)


def test_solver():
    rng = np.random.default_rng(413)
    for h, bins in [(2, 4), (3, 3), (4, 2)]:
        path = np.array(list(product(np.arange(bins + 1), repeat=h)))
        B = design(path, bins)
        raw = np.sort(rng.random((8, 3 * h - 2, bins)), axis=-1)
        fit, info = _batch(raw, 16)
        for f, g, metric in zip(raw, fit, info, strict=True):
            change = (((f - B) ** 2 - (g - B) ** 2).sum((1, 2))).min()
            np.testing.assert_allclose(change, metric[0] - metric[1], atol=1e-10)
            assert change >= -1e-10
            # Explicit simplex projection via an independent solver.
            BM = B.reshape(len(path), -1)
            y = f.ravel()
            qp = minimize(
                lambda w, BM=BM, y=y: np.sum((w @ BM - y) ** 2),
                np.ones(len(BM)) / len(BM),
                jac=lambda w, BM=BM, y=y: 2 * BM @ (w @ BM - y),
                method="SLSQP",
                bounds=[(0.0, 1.0)] * len(BM),
                constraints=[
                    {"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)}
                ],
                options={"maxiter": 500, "ftol": 1e-12},
            )
            assert qp.success and -1e-8 <= metric[0] - qp.fun <= metric[1] + 1e-8
            for i in range(h - 1):
                for tie in [0.0, 0.5, 1.0]:
                    J = coupling(g[i], g[i + 1], g[h + i], tie)
                    assert J.min() >= -1e-10
                    np.testing.assert_allclose(J.sum(1).cumsum(), np.r_[g[i], 1.0], atol=1e-10)
                    np.testing.assert_allclose(J.sum(0).cumsum(), np.r_[g[i + 1], 1.0], atol=1e-10)
                    np.testing.assert_allclose(
                        J.cumsum(0).cumsum(1).diagonal(), np.r_[g[h + i], 1.0], atol=1e-10
                    )
        good = rng.dirichlet(np.ones(len(path))) @ B.reshape(len(path), -1)
        good = good.reshape(1, 3 * h - 2, bins)
        np.testing.assert_allclose(_batch(good, 16)[0], good, atol=1e-12)


def test_sampling():
    rng = np.random.default_rng(135)
    bins, h = 5, 4
    raw = np.sort(rng.random((4, 3 * h - 2, bins)), axis=-1)
    fit, info = _batch(raw, 16)
    grid = np.broadcast_to(np.arange(bins + 1, dtype=float), (len(raw), bins + 1))
    result = dict(raw=raw, fit=fit, grid=grid, info=info)
    draws = sample_paths(result, n=1024)
    for i in range(len(fit)):
        np.testing.assert_allclose(design(draws[i], bins).mean(0), fit[i], atol=0.01)
    # Continuous observations include tail events outside grid support.
    y = rng.uniform(-2, bins + 2, (len(raw), h))
    loss = score(result, y)
    truth = np.column_stack([y, np.maximum(y[:, 1:], y[:, :-1]), np.minimum(y[:, 1:], y[:, :-1])])
    p = np.diff(fit, axis=2, prepend=0.0, append=1.0)
    x = grid[0]
    check = (np.abs(truth[:, :, None] - x) * p).sum(2) - 0.5 * (
        (p @ np.abs(x[:, None] - x)) * p
    ).sum(2)
    np.testing.assert_allclose(loss["combined_fit"], check.mean(1), atol=1e-10)


def test_increment_coupling():
    from projection import increment_coupling

    rng = np.random.default_rng(855)
    for K in [4, 7, 17]:
        x = np.arange(K)
        delta = np.abs(x[:, None] - x)
        for _ in range(10):
            a = rng.exponential(size=(K, K))
            a = a / a.sum()
            u = a.sum(1).cumsum()[:-1]
            v = a.sum(0).cumsum()[:-1]
            z = a.cumsum(0).cumsum(1).diagonal()[:-1]
            target = np.sort(rng.random(K - 1))
            C = coupling(u, v, z)
            J = increment_coupling(u, v, z, target)
            assert J.min() >= -1e-10
            np.testing.assert_allclose(J.sum(1), a.sum(1), atol=1e-10)
            np.testing.assert_allclose(J.sum(0), a.sum(0), atol=1e-10)
            np.testing.assert_allclose(J.cumsum(0).cumsum(1).diagonal(), np.r_[z, 1.0], atol=1e-10)
            cdf_c = np.bincount(delta.ravel(), weights=C.ravel()).cumsum()[:-1]
            cdf_j = np.bincount(delta.ravel(), weights=J.ravel()).cumsum()[:-1]
            assert np.square(cdf_j - target).sum() <= np.square(cdf_c - target).sum() + 1e-10


def test_original_crps():
    from projection_reference import integrated
    from scipy.integrate import quad

    p = np.array([0.05, 0.1, 0.35, 0.5, 0.9, 0.99])
    q = np.array([-7.0, -2.0, -2.0, 0.0, 4.0, 7.0])
    for obs in [-9.0, -2.0, 0.7, 7.0, 13.0]:
        value = integrated(q[None, None, :], p, np.array([[obs]]))

        def loss(z, obs=obs):
            cdf = np.interp(z, q, p, left=0, right=1)
            return (cdf - (z >= obs)) ** 2

        numeric = quad(loss, -10.0, 14.0, points=np.unique(np.r_[q, obs]))[0]
        np.testing.assert_allclose(value, numeric, atol=1e-10)
