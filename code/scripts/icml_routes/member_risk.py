"""Minimax additive estimator for a Brier contrast under independent thinning."""

import numpy as np
from scipy.optimize import minimize
from weather_budget import thin


def risk(channel, a, target, n):
    mean = channel @ a
    return (mean - target) ** 2 + ((channel @ (a * a)) - mean**2) / n


def robust_table(target, m, n):
    """Solve for the y=0 table, reflect for y=1. Zero error at the endpoints.

    For a fixed number of independent cases, minimize maximum MSE for the
    average over fixed populations. Check optimality by a dual lower bound.
    """
    np.testing.assert_allclose(target[:, 0], target[::-1, 1], atol=1e-14)
    np.testing.assert_allclose(target[[0, -1]], 0)
    d = target[:, 0]
    h = thin(len(d) - 1, m)[:, 1:-1]
    a = np.linalg.lstsq(h, d, rcond=None)[0]
    initial = np.r_[a, risk(h, a, d, n).max()]

    def grad(z):
        return 2 * (((1 - 1 / n) * (h @ z) - d)[:, None] * h + h * z / n)

    sol = minimize(
        lambda v: v[-1],
        initial,
        method="SLSQP",
        constraints=[
            dict(
                type="ineq",
                fun=lambda v: v[-1] - risk(h, v[:-1], d, n),
                jac=lambda v: np.column_stack((-grad(v[:-1]), np.ones(len(d)))),
            )
        ],
        options={"ftol": 1e-13, "maxiter": 500},
    )
    assert sol.success, sol.message
    z = sol.x[:-1]
    high = risk(h, z, d, n).max()
    # Any probability vector gives a lower bound via weighted least squares.
    w = np.maximum(sol.multipliers, 0)
    w /= w.sum()
    matrix = (1 - 1 / n) * h.T @ (w[:, None] * h) + np.diag(w @ h) / n
    opt = np.linalg.lstsq(matrix, h.T @ (w * d), rcond=None)[0]
    low = w @ risk(h, opt, d, n)
    assert -1e-12 < high - low < 1e-8
    print(
        "robust table for", n, "independent cases", "MSE bounds", low, high, "interior", z.round(7)
    )
    col = np.r_[0, z, 0]
    return np.column_stack((col, col[::-1]))
