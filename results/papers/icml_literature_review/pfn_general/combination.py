"""Fit a linear pool of empirical forecasts by minimising marginal CRPS.

Inspired by Zamo, Bel and Mestre (2021), https://doi.org/10.1111/rssc.12455.
This is a stand-alone batch quadratic optimisation. It does not reproduce
the sequential algorithms in that article. Fit on completed forecasts only.
"""

import numpy as np
from scipy.spatial.distance import cdist


def pieces(z, y, weights):
    """Return l and Q for the empirical CRPS w @ l + w @ Q @ w per case.

    z has shape (cases, forecasts, members, coordinates). y contains one
    realised vector per case. weights are fixed nonnegative coordinate weights.
    Each member of forecast k gets mass w[k]/members.
    """
    z = np.asarray(z, dtype=float)
    y = np.asarray(y, dtype=float)
    weights = np.asarray(weights, dtype=float)
    b, k, n, p = z.shape
    if y.shape != (b, p) or weights.shape != (p,) or min(k, n, p) < 1:
        raise ValueError("Check ensemble, target and coordinate dimensions")
    if (weights < 0).any() or not np.isclose(weights.sum(), 1):
        raise ValueError("Coordinate weights must be nonnegative and sum to one")
    if not np.isfinite(z).all() or not np.isfinite(y).all():
        raise ValueError("Retained forecasts and observations must be finite")
    # Translate first so all pairwise distances remain invariant even at large offsets.
    x = np.ascontiguousarray((z - y[:, None, None, :]) * weights)
    linear = np.abs(x).sum(axis=-1).mean(axis=-1)
    quadratic = np.empty((b, k, k))
    for j in range(b):
        a = x[j].reshape((k * n, p))
        # Sum over coordinates first, then over pairs of draws. No b*k*k*n*n*p tensor.
        distance = cdist(a, a, metric="cityblock")
        quadratic[j] = -0.5 * distance.reshape(k, n, k, n).mean((1, 3))
    return linear, quadratic


def fit(linear, quadratic):
    """Deterministic simplex minimiser for a single set of average score terms.

    On the simplex the score is w'Gw, with G the Gram matrix of integrated
    CDF residuals. Use an active-set solve and a numerical tie break.
    """
    a = np.asarray(linear, dtype=float)
    Q = np.asarray(quadratic, dtype=float)
    k = len(a)
    if a.shape != (k,) or k < 1 or Q.shape != (k, k):
        raise ValueError("Pass averages over cases to fit")
    if k == 1:
        return np.ones(1)
    G = 0.5 * (Q + Q.T + a[:, None] + a[None, :])
    if not np.isfinite(G).all():
        raise ValueError("Expected finite scores")
    w = np.full(k, 1.0 / k)
    scale = np.max(np.abs(G))
    if scale == 0 or np.all(G == G[0, 0]):
        return w
    G /= scale
    # The ridge is at most 1e-12 of the largest Gram entry in objective value.
    G.flat[:: k + 1] += 1.0e-12
    active = np.ones(k, dtype=bool)
    for _ in range(10 * k * k):
        idx = np.flatnonzero(active)
        sub = G[np.ix_(idx, idx)]
        rhs = np.ones(len(idx))
        # The equality-constrained optimum on the current face.
        try:
            v = np.linalg.solve(sub, rhs)
        except np.linalg.LinAlgError:
            v = np.linalg.lstsq(sub, rhs, rcond=None)[0]
        v /= v.sum()
        old = w[idx]
        if v.min() < -1.0e-12:
            ratio = np.divide(old, old - v, out=np.full_like(old, np.inf), where=v < 0)
            first = ratio.argmin()
            w[idx] = np.maximum(old + ratio[first] * (v - old), 0.0)
            active[idx[first]] = False
            w[idx[first]] = 0.0
            w /= w.sum()
            continue
        w[idx] = np.maximum(v, 0.0)
        w /= w.sum()
        score = G @ w
        # A feasible optimum has no unused forecast with a lower gradient.
        gap = w @ score - score
        if gap.max() <= 1.0e-10:
            return w
        active[gap.argmax()] = True
    raise ArithmeticError("Simplex solver did not reach stationarity")


def _check():
    from time import perf_counter

    rng = np.random.default_rng(411)
    for k, n, p in [(1, 1, 1), (3, 2, 4), (7, 8, 50), (11, 4, 8)]:
        b = 250 if k == 7 else 5
        z = rng.normal(size=(b, k, n, p))
        y = rng.normal(size=(b, p))
        c = rng.dirichlet(np.ones(p))
        start = perf_counter()
        a, Q = pieces(z, y, c)
        elapsed = perf_counter() - start
        w = fit(a.mean(0), Q.mean(0))
        for mix in (w, rng.dirichlet(np.ones(k))):
            # Independent verification by integrating squared CDF errors.
            atoms = np.r_[z[0].reshape(-1, p), y[:1]]
            mass = np.r_[np.repeat(mix / n, n), -1.0]
            ix = atoms.argsort(axis=0)
            widths = np.diff(np.sort(atoms, axis=0), axis=0)
            direct = (widths * mass[ix].cumsum(axis=0)[:-1] ** 2).sum(0) @ c
            np.testing.assert_allclose(mix @ a[0] + mix @ Q[0] @ mix, direct, atol=1.0e-11)
        for t, H in zip(a, Q):
            v = fit(t, H)
            assert v.min() >= 0 and abs(v.sum() - 1) < 1.0e-10
            grad = t + 2 * H @ v
            assert v @ grad - grad.min() < 1.0e-8
        print((b, k, n, p), round(elapsed * 1000, 2), "ms")
    # Identical experts, strictly optimal vertex and an interior solution.
    np.testing.assert_allclose(fit(np.zeros(7), np.zeros((7, 7))), np.full(7, 1.0 / 7))
    np.testing.assert_allclose(fit(np.ones(7), np.zeros((7, 7))), np.full(7, 1.0 / 7))
    empirical = np.array([[[[0.0]], [[1.0]]]])
    a, Q = pieces(empirical, np.zeros((1, 1)), [1.0])
    np.testing.assert_allclose(fit(a[0], Q[0]), [1.0, 0.0], atol=1.0e-9)
    np.testing.assert_allclose(fit(np.array([0.5, 0.5]), Q[0]), [0.5, 0.5], atol=1.0e-9)
    print("All checks passed")


if __name__ == "__main__":
    _check()
