"""Exhaustive checks. Only generated arrays are used."""

from itertools import permutations, product

import numpy as np
from certificate import lower, objective, pairwise, prices
from tiny import dp


def choices(q):
    n = q.shape[1]
    inds = np.array(list(product(permutations(range(n)), repeat=q.shape[2])))
    return q[0, inds, np.arange(q.shape[2])[:, None]].transpose(0, 2, 1)


def run():
    x = np.array([[[0.0, 0.0], [1, 2], [2, 1]]])
    q = np.array([[[0.0, 0.0], [1, 3], [2, 5]]])
    y = np.array([[[0.0, 0.0], [1, 5], [2, 3]]])
    feasible = choices(q)
    costs = objective(x, feasible)
    changed = (feasible != y).any(1).sum(1)
    assert len(costs) == 36 and objective(x, y)[0] == 65 and costs[changed == 1].min() == 67
    assert costs.min() == 61
    # Spot-check the algebraic identity for the matching reduction.
    rng = np.random.default_rng(413)
    for lam in [0.25, 1.0, 4.0, 16.0]:
        a, b, c = rng.integers(1, 100, size=(3, 2048)).astype(float)
        z = lam * c / (1 + 2 * lam)
        lhs = (-a - z) ** 2 + (b + z) ** 2 + lam * (a + b + 2 * z) ** 2
        rhs = lam * (a + b + c) ** 2 + a * a + b * b - lam * c * c / (1 + 2 * lam)
        np.testing.assert_allclose(lhs, rhs)
    print("Matching reduction and local counterexample verified")
    count = 0
    for n, h in [(2, 8), (3, 3), (4, 2)]:
        for i in range(40):
            x = rng.normal(size=(1, n, h))
            q = np.sort(rng.normal(size=x.shape), axis=1)
            if i % 2 == 0:
                q = q.round()
            f = choices(q)
            for lam in [0.25, 1.0, 4.0, 16.0]:
                j = objective(x, f, lam)
                np.testing.assert_allclose(dp(x, q, lam=lam), j.min(), rtol=1.0e-10, atol=1.0e-9)
                y = f[rng.integers(len(f))][None]
                updated = pairwise(x, y, lam=lam, sweeps=2)
                assert objective(x, updated, lam)[0] <= objective(x, y, lam)[0] + 1e-8
                if n == 2:
                    np.testing.assert_allclose(objective(x, updated, lam)[0], j.min())
                lb = lower(x, q, updated, lam=lam, checkpoints=(0, 1, 2, 4, 8, 16))
                assert max(lb.values()) <= j.min() + 1e-8
                assert (np.diff(np.array(list(lb.values())).ravel()) >= 0).all()
                bd = prices(x, q, lam=lam, sweeps=16)
                assert bd.max() <= j.min() + 1.0e-8 and np.all(np.diff(bd, axis=1) >= 0)
                count += 1
    print(count, "exhaustive lower bound checks passed including 160 exact pairwise optima")
    # Upper and lower bound coincide for identical rank-aligned signal + shift.
    x = rng.normal(size=(5, 16, 24))
    q = np.sort(x + 0.4, axis=1)
    lb = lower(x, q, x + 0.4)
    np.testing.assert_allclose(lb[64], objective(x, x + 0.4))
    print("Attainable common shift bound verified")


if __name__ == "__main__":
    run()
