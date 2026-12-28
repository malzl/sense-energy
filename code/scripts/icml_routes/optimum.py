"""Numerically bracket the best guaranteed gain for one pair and one later target.

On unqueried branches the procedure may copy the update. No uniform advantage
from changing that update is possible there, since an adversary can return a
point mass on the outcome. The maximisation therefore uses just the known
reports. Verify each primal solution with an independently evaluated upper
bound from a joint distribution on (X, Y).
"""

import itertools

import numpy as np
from scipy.optimize import minimize
from updates import limited, repair, subset


def bracket(p, k, ids):
    c = p.shape[-1]
    m = c + 1
    x, y = np.indices((m, m)).reshape(2, -1)
    events = np.arange(c)[None, :] >= np.arange(m)[:, None]
    counts = np.column_stack([np.ones((m * m, 2)), x[:, None] == ids[None, :]])
    truth = np.stack([events[x]] + [events[y]] * (len(ids) + 1), axis=1).astype(float)
    ref = np.concatenate((p, k[ids]))
    old = (counts[:, :, None] * (ref - truth) ** 2).sum((1, 2))

    def constraints(v):
        z = v[:-1].reshape(ref.shape)
        errors = counts[:, :, None] * (z - truth) ** 2
        return old - errors.sum((1, 2)) - v[-1]

    def jacobian(v):
        z = v[:-1].reshape(ref.shape)
        d = 2 * counts[:, :, None] * (truth - z)
        return np.column_stack([d.reshape(m * m, -1), -np.ones(m * m)])

    # Optimise in unconstrained report space. Sorting and clipping the
    # resulting CDFs only improves the lower bound.
    initial = np.r_[ref.ravel(), 0.0]
    sol = minimize(
        lambda v: -v[-1],
        initial,
        jac=lambda v: np.r_[np.zeros(len(v) - 1), -1.0],
        constraints={"type": "ineq", "fun": constraints, "jac": jacobian},
        method="SLSQP",
        options={"ftol": 1e-10, "maxiter": 500},
    )
    assert sol.success, sol.message
    lower = sol.x[-1] + constraints(sol.x).min()
    # Any probability on outcome pairs upper-bounds the worst-case gain
    # by its expected gain from replacing every report by the Bayes CDF.
    prob = sol.multipliers[: m * m].clip(0)
    prob /= prob.sum()
    weight = (counts * prob[:, None]).sum(0)
    opt = np.einsum("s,sj,sjc->jc", prob, counts, truth) / weight[:, None].clip(1e-30)
    upper = np.sum(weight[:, None] * (ref - opt) ** 2)
    assert -1e-11 <= upper - lower < 1e-7, (upper, lower)
    return upper, upper - lower


def screen(n=100):
    rng = np.random.default_rng(413)
    for m in (2, 3, 5):
        c = m - 1
        table = []
        for _ in range(n):
            p = rng.dirichlet(np.ones(m), 2).cumsum(-1)[:, :-1]
            k = rng.dirichlet(np.ones(m), m).cumsum(-1)[:, :-1]
            mass = np.diff(p[0], prepend=0, append=1)
            pmf = np.diff(k, axis=1, prepend=0, append=1)
            current = np.diff(p[1], prepend=0, append=1)
            ordered = np.sort(mass[:, None] * pmf, axis=0)[::-1]
            witness = np.any(ordered.cumsum(0) > current + 1e-10, axis=1)
            for budget in sorted({1, m // 2, m}):
                ids = subset(p[None], budget)[0]
                seen = k[ids][None, :, None, :]
                _, _, floor = limited(p[None], ids[None], seen)
                if budget == m:
                    branches = np.zeros((1, m, 2, c))
                    branches[0, :, 0] = k
                    _, _, floor = repair(p[None], branches)
                gain, err = bracket(p, k, ids)
                assert floor[0] <= gain + 1e-8
                conflict = ((mass[ids, None] * pmf[ids]).sum(0) > current + 1e-10).any()
                assert conflict == (floor[0] > 1e-14)
                found = any(
                    ((mass[list(idx), None] * pmf[list(idx)]).sum(0) > current + 1e-10).any()
                    for idx in itertools.combinations(range(m), budget)
                )
                assert found == witness[budget - 1]
                table.append([budget, found, conflict, floor[0], gain, err])
        data = np.array(table)
        for budget in np.unique(data[:, 0]):
            _, oracle, found, floor, gain, err = data[data[:, 0] == budget].T
            print(
                f"states={m} budget={int(budget)} n={n} oracle_witness={oracle.sum():.0f} "
                f"top_mass_witness={found.sum():.0f} guaranteed={floor.mean():.7f} "
                f"optimal_bound={gain.mean():.7f} fraction={floor.sum() / gain.sum():.3f} "
                f"max_gap={err.max():.2g}",
                flush=True,
            )


if __name__ == "__main__":
    screen()
