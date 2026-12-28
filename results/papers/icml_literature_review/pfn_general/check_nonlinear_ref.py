"""Stand-alone checks of the two conditioning comparators on synthetic draws."""

import time

import numpy as np
from nonlinear_ref import _aggregate, _inputs, _posterior, _shrink, paired, project, reconcile


def test_linear():
    # Compare UKF to an independent Gaussian conditioning calculation
    # with a diagonal covariance and partly overlapping constraints.
    M = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
    rng = np.random.default_rng(413)
    variances = np.arange(1.0, 6.0)
    # Antipodal, uncorrelated samples at each axis.
    u = np.r_[np.eye(5), -np.eye(5)] * np.sqrt(5 * variances)
    Y = rng.normal(size=(8, 1, 5)) + u
    x, a = Y[:, :, :3], Y[:, :, 3:]
    P = np.diag(variances[:3])
    R = np.diag(variances[3:])
    B = P @ M.T @ np.linalg.inv(M @ P @ M.T + R)
    mu = x.mean(1) + (a.mean(1) - x.mean(1) @ M.T) @ B.T
    sigma = P - B @ M @ P
    mean, cov = _posterior(x, a, M, [])
    np.testing.assert_allclose(mean, mu, rtol=1.0e-8, atol=1.0e-8)
    np.testing.assert_allclose(cov, np.broadcast_to(sigma, cov.shape), atol=1.0e-8)
    print(
        "Maximum errors vs analytic Gaussian update",
        np.abs(mean - mu).max(),
        np.abs(cov - sigma).max(),
    )


def test_mask():
    rng = np.random.default_rng(47)
    M = np.array([[0, 1, 1], [1, 1, 0], [1, 1, 1]], dtype=float)
    a = rng.normal(size=(32, 8, 9))
    kk = np.array([True] * 3 + [False, True, True] + [True, False, True])
    x, u, sums, groups = _inputs(a, M, kk)
    actual = _aggregate(x, sums, groups)
    f = np.stack([x[:, :, :2].sum(-1), x.sum(-1), x[:, :, 1:].max(-1), x.max(-1)], -1)
    np.testing.assert_allclose(actual, f)
    # With no upper forecasts retained both methods return the original draws.
    for method in (reconcile, paired, project):
        np.testing.assert_array_equal(method(a, M, np.arange(9) < 3), x)
        out = method(a, M, kk)
        assert np.isfinite(out).all() and out.shape == x.shape
        np.testing.assert_allclose(method(np.where(kk, a, np.nan), M, kk), out)
        np.testing.assert_allclose(method(a * 7, M, kk), out * 7, atol=1.0e-8)
        if method is not project:
            np.testing.assert_allclose(method(a * 0 + 0.1, M, kk), 0.1, atol=1.0e-10)
        else:
            # A projection changes a deterministic but incoherent ensemble.
            np.testing.assert_allclose(method(a * 0, M, kk), 0.0, atol=1.0e-10)
            p = method(a, M, kk)
            q = method(a, M, kk, steps=0)
            width = np.r_[np.ones(3), sums.sum(1), np.ones(len(groups))]
            var = a[:, :, kk].var(1)
            var += 0.001 * (var / width).mean(1, keepdims=True) * width

            def cost(z):
                resid = np.concatenate([z - x, _aggregate(z, sums, groups) - u], axis=-1)
                return (resid**2 / var[:, None]).sum(2)

            assert (cost(p) <= cost(q) + 1.0e-10).all() and (cost(q) <= cost(x) + 1.0e-10).all()
    # Shuffling the upper block leaves the independent UKF invariant,
    # including draw positions when the random seed is shared.
    b = a.copy()
    b[:, :, 3:] = b[:, ::-1, 3:]
    np.testing.assert_allclose(reconcile(a, M), reconcile(b, M), atol=1.0e-9)
    np.testing.assert_allclose(paired(a[:, ::-1], M), paired(a, M)[:, ::-1], atol=1.0e-8)
    coherent = np.concatenate([x, _aggregate(x, M, [np.flatnonzero(row) for row in M])], axis=2)
    np.testing.assert_allclose(paired(coherent, M), x)
    # A direct full-covariance implementation of the paired update.
    _, shrink = _shrink(np.concatenate([x, u], axis=2))
    ans = []
    for j in range(len(x)):
        Z = np.concatenate([x[j], actual[j], u[j]], axis=-1)
        V = np.cov(Z, rowvar=False, ddof=0)
        T = V.copy()
        T[:7, 7:] = T[7:, :7] = 0.0
        T[7:, 7:] = np.diag(np.diag(T[7:, 7:]))
        S = (1 - shrink[j]) * V + shrink[j] * T
        D = np.c_[np.zeros((4, 3)), np.eye(4), -np.eye(4)]
        C = D @ S @ D.T
        G = S[:3] @ D.T @ np.linalg.inv(C + np.eye(4) * C.diagonal().max() * 1.0e-10)
        ans.append(x[j] - (Z @ D.T) @ G.T)
    np.testing.assert_allclose(paired(a, M, kk), ans, atol=1.0e-8)


def test_sizes():
    rng = np.random.default_rng(117)
    for m, r, b, n in [(2, 1, 8, 4), (8, 4, 256, 8), (32, 13, 64, 16), (96, 37, 48, 64)]:
        M = rng.random((r, m)) < 0.3
        M[:, 0] = True
        a = rng.normal(size=(b, n, m + 2 * r))
        a[0, :, :] = 0.0
        # Ties, duplicates, noiseless observations, and n far below dimension.
        a[1, :, 1:] = a[1, :, :1]
        a[2, :, m:] = 0.0
        a[3, :, :m] = np.repeat([0.1], m)
        if r > 1:
            M[-1] = M[-2]
        for method in (reconcile, paired, project):
            start = time.monotonic()
            z = method(a, M)
            assert np.isfinite(z).all() and z.shape == (b, n, m)
            print(method.__name__, z.shape, round((time.monotonic() - start) * 1000, 1), "ms")


if __name__ == "__main__":
    test_linear()
    test_mask()
    test_sizes()
    print("All checks passed")
