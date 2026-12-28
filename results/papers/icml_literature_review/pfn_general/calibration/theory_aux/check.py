"""An exact-enumeration oracle and consistency checks for small horizon and support."""

import itertools

import numpy as np
from pilot import LIB, project
from scipy.optimize import Bounds, LinearConstraint, linprog, minimize


def paths(q):
    t, n = q.shape
    index = np.asarray(list(itertools.product(range(n), repeat=t)))
    values = q[np.arange(t)[None, :], index]
    r = np.abs(np.diff(values, axis=1)).max(-1)
    # Equality rows are independent including repeated marginal values.
    A = np.vstack(
        [
            np.ones(len(index)),
            *((index[:, i] == j).astype(float) for i in range(t) for j in range(n - 1)),
        ]
    )
    b = np.r_[1, np.ones(t * (n - 1)) / n]
    return A, b, r


def oracle(q, x):
    """Enumerate all paths and project onto the exact CDF polytope."""
    A, b, r = paths(q)
    grid = np.unique(np.r_[x, r])
    M = (r[None, :] <= grid[:-1, None]).astype(float)
    ref = (x[None, :] <= grid[:-1, None]).mean(1)
    w = np.diff(grid)

    def cost(p):
        return ((M @ p - ref) ** 2) @ w

    def grad(p):
        return ((M @ p - ref) * w * 2) @ M

    p0 = np.ones(len(r)) / len(r)
    fit = minimize(
        cost,
        p0,
        jac=grad,
        method="SLSQP",
        constraints=LinearConstraint(A, b, b),
        bounds=Bounds(0, 1),
        options=dict(ftol=1.0e-13, maxiter=500),
    )
    assert fit.success
    opt = fit.x
    np.testing.assert_allclose(A @ opt, b, atol=1.0e-8)
    # Verify the variational inequality against all conditional laws via an LP.
    lp = linprog(grad(opt), A_eq=A, b_eq=b, bounds=(0, None), method="highs")
    assert lp.success and lp.fun >= grad(opt) @ opt - 2.0e-6
    f = M @ opt
    return dict(cdf=f, grid=grid, distance=cost(opt), gap=grad(opt) @ opt - lp.fun)


def brute(q):
    """Enumerate all equally weighted deterministic assignments."""
    t, n = q.shape
    perms = np.asarray(list(itertools.permutations(range(n))))
    combos = np.asarray(list(itertools.product(range(len(perms)), repeat=t - 1)))
    assignments = np.concatenate(
        [np.broadcast_to(np.arange(n), (len(combos), 1, n)), perms[combos]], axis=1
    )
    x = q[np.arange(t)[None, :, None], assignments]
    return np.sort(np.abs(np.diff(x, axis=1)).max(axis=1), axis=1)


def check():
    rng = np.random.default_rng(873612)
    ntests = 0
    for t, n in [(2, 5), (3, 4), (4, 3), (7, 2)]:
        for i in range(50):
            q = np.ascontiguousarray(
                np.sort(rng.integers(-4, 8, size=(t, n)) if i < 25 else rng.normal(size=(t, n)), 1),
                dtype=float,
            )
            x = np.sort(rng.exponential(size=n))
            assignments = brute(q)
            k = np.unique(np.r_[assignments.flatten(), x])
            z = np.unique(np.r_[k, np.nextafter(k, -np.inf)])
            l = np.empty(len(z), np.int32)
            u = l.copy()
            LIB.bounds(t, n, q, len(z), z, l, u)
            counts = (assignments[:, :, None] <= z[None, None, :]).sum(1)
            np.testing.assert_array_equal(l, counts.min(0))
            np.testing.assert_array_equal(u, counts.max(0))
            constrained = project(q[None], x[None])[0]
            np.testing.assert_array_equal(
                constrained, x.clip(assignments.min(0), assignments.max(0))
            )
            if i < 4:
                A, b, r = paths(q)
                for k, th in enumerate(z):
                    indicator = (r <= th).astype(float)
                    for sign, v in [(1, l[k]), (-1, u[k])]:
                        lp = linprog(
                            sign * indicator, A_eq=A, b_eq=b, bounds=(0, None), method="highs"
                        )
                        assert lp.success
                        np.testing.assert_allclose(lp.fun, sign * v / n, atol=1.0e-8)
            ntests += 1
    # Infeasibility of simultaneous sharp threshold clipping.
    # Margins (0,1) and (0,2). Changes are either {0,1} or {1,2}.
    # The forecast {0,2} is within both bands but not jointly feasible.
    q = np.array([[0.0, 1.0], [0.0, 2.0]])
    x = np.array([0.0, 2.0])
    np.testing.assert_array_equal(project(q[None], x[None])[0], x)
    sol = oracle(q, x)
    np.testing.assert_allclose(sol["cdf"], [0.25, 0.75])
    np.testing.assert_allclose(sol["distance"], 0.125)
    print("Enumeration and LP checks passed:", ntests, "instances")
    print("Joint projection example:", sol)


if __name__ == "__main__":
    check()
