"""Fit forecasts of nonlinear summaries, then recover a single fixed-marginal joint law.
Fit and inference are separate. No observed test level is visible to the rearrangement.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT.parent / "neural_load"))
sys.path.insert(0, str(ROOT.parent / "dependence"))
from joint_pool import *
import scalar, prior, run
from probes import probe, energy, NAMES
from variogram import variogram


@numba.njit
def touched(z, k, stat):
    mx = 0.0
    total = 0.0
    change = 0.0
    for j in range(z.shape[1]):
        val = z[k, j]
        mx = max(mx, val)
        total += val
        if j:
            change = max(change, abs(z[k, j - 1] - val))
    stat[0] = mx
    stat[1] = total / z.shape[1]
    stat[2] = change


@numba.njit
def swap(z, i, j, l, r):
    for a in range(l, r):
        z[i, a], z[j, a] = z[j, a], z[i, a]


@numba.njit
def project(h, knots, masses, scale, steps, seed):
    # Costs are exact increments of sum of integrated squared CDF distances.
    np.random.seed(seed)
    n, m, d = h.shape
    out = h.copy()
    work = np.empty((m, 3))
    u = np.empty(3)
    v = np.empty(3)
    gain = np.zeros(n)
    moves = np.zeros(n, np.int64)
    for a in range(n):
        z = out[a]
        for j in range(m):
            touched(z, j, work[j])
        for r in range(steps):
            i = np.random.randint(m)
            j = np.random.randint(m - 1)
            if j >= i:
                j += 1
            right = d
            if r % 2 == 0:
                left = np.random.randint(1, d)
            else:
                left = np.random.randint(0, d)
                right = np.random.randint(left + 1, d + 1)
            swap(z, i, j, left, right)
            touched(z, i, u)
            touched(z, j, v)
            change = 0.0
            for k in range(3):
                x, y = work[i, k], work[j, k]
                if (u[k] == x and v[k] == y) or (u[k] == y and v[k] == x):
                    continue
                risk = 0.0
                div = abs(u[k] - v[k]) - abs(x - y)
                for t in range(m):
                    f = knots[a, k, t]
                    risk += masses[a, k, t] * (
                        abs(u[k] - f) + abs(v[k] - f) - abs(x - f) - abs(y - f)
                    )
                    if t != i and t != j:
                        b = work[t, k]
                        div += abs(u[k] - b) + abs(v[k] - b) - abs(x - b) - abs(y - b)
                change += (risk - div / m) / m / scale[k]
            if change < -1.0e-11:
                work[i] = u
                work[j] = v
                gain[a] -= change / 3
                moves[a] += 1
            else:
                swap(z, i, j, left, right)
    return out, gain, moves


def check(p, h, z, q, m, scale, gain):
    np.testing.assert_array_equal(np.sort(p, axis=1), np.sort(h, axis=1))

    # Independent recomputation against teacher CDFs.
    def discrepancy(path):
        a = targets(path).transpose(0, 2, 1)
        pair = np.abs(a[:, :, :, None] - q[:, :, None, :])
        cross = (pair * m[:, :, None, :]).sum(3).mean(2)
        within = np.abs(a[:, :, :, None] - a[:, :, None, :]).mean((2, 3))
        return ((cross - 0.5 * within) / scale).mean(1)

    np.testing.assert_allclose(discrepancy(h) - discrepancy(p), gain, atol=2.0e-10, rtol=0.0)
    assert gain.min() >= 0 and np.all(m >= -1.0e-12)


def points(p, y):
    # Report targets used for training, held-out nonlinear functionals and multivariate scores.
    direct = crps(targets(p).transpose(0, 2, 1), targets(y))
    extra = crps(probe(p).transpose(0, 2, 1), probe(y))
    e = energy(p[:, None], y)[:, 0, 0]
    v = variogram(p[:, None], y)[:, 0, 0]
    return np.column_stack([direct, extra, e, v])


def fit(task):
    configure()
    if task in prior.TASKS and task != "electricity" or task == "electricity_neural":
        tr, te = prior.panels(task.replace("_neural", ""))
        train, test = tr[0], te[0]
        a, t, x, Q = run.compute(tr, True)
        Q = Q[:, :3]
        b, z, x1, R = run.compute(te, False)
        R = R[:, :3]
        h, y = te[1], te[-1]
    else:
        train, test, a, t, x, Q, b, z, x1, R = inputs(task)
        h = load(task, "test", "daily")
        y = load(task, "test", "y")
    m = mass(train)
    scale = np.einsum("i,ih->h", m, Q[:, :, 0, 0])
    mat = (Q / scale[None, :, None, None]).mean(1)
    seeds = (413, 103, 1709)
    w = np.mean([network(x, x1, mat, m, seed) for seed in seeds], axis=0)
    coupled = np.einsum("ij,ihjk,ik->ih", w, R, w)
    ranks = np.mean(
        [scalar.model(x, x1, a[:, :, 0], t, scale, m, seed, "ranks") for seed in seeds], axis=0
    )
    knots = b[:, :, 0]
    direct = scalar.evaluate(scalar.terms(knots, z), ranks)
    probs = np.diff(
        np.concatenate([np.zeros_like(ranks[:, :, :1]), ranks, np.ones_like(ranks[:, :, :1])], 2),
        axis=2,
    )
    assert np.allclose(probs.sum(2), 1.0)
    metrics = KEYS + NAMES + ("variogram",)
    results = {}

    def add(name, v):
        results[name] = {key: 100 * value for key, value in zip(metrics, v.T)}
        results[name]["scaled_mean"] = (v[:, :3] / scale).mean(1)

    add("direct", direct)
    add("nested", coupled)
    rows = []
    for steps in (0, 128, 2048):
        batch = []
        g = []
        k = []
        for i in range(0, len(y), 128):
            s = slice(i, i + 128)
            p, gain, moves = project(h[s], knots[s], probs[s], scale, steps, 104 + i)
            check(p, h[s], z[s], knots[s], probs[s], scale, gain)
            batch.append(points(p, y[s]))
            g.extend(gain)
            k.extend(moves)
        rows.append(
            dict(
                task=task,
                proposals=steps,
                accepted=mass(test) @ k,
                teacher_distance_reduction=mass(test) @ g,
            )
        )
        name = {0: "history", 128: "short", 2048: "fixed"}[steps]
        add(name, np.concatenate(batch))
    label = {"direct": "scalar", "nested": "adaptive", "fixed": "projected"}
    out = comparisons(task, test, results, 14).replace({"method": label, "ref": label})
    out["skill"] = 100 * (1 - out["mean"] / out["ref_mean"])
    if h.shape[-1] == 168:
        out["metric"] = out["metric"].replace({"peak_2h": "peak_14h", "ramp_2h": "ramp_14h"})
    out.to_csv(ROOT / (task + "_checks.csv"), index=False)
    pd.DataFrame(rows).to_csv(ROOT / (task + "_moves.csv"), index=False)
    print(
        task,
        out.query('ref=="history"')
        .pivot(index="method", columns="metric", values="skill")
        .round(3)
        .to_string(),
        flush=True,
    )


if __name__ == "__main__":
    fit(sys.argv[1])
