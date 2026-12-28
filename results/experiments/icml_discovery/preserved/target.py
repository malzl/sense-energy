"""Reconcile a scalar ramp distribution with all original time marginals and protected peaks.
Exchange only free values. Accept a swap iff the exact integrated squared CDF difference falls.
"""

from repair import *
import scalar

SEEDS = (413, 103, 1709)


@numba.njit
def ramp(z):
    r = -1.0
    idx = 0
    for i in range(len(z) - 1):
        a = abs(z[i] - z[i + 1])
        if a > r:
            r = a
            idx = i
    return r, idx


@numba.njit
def project(h, knots, masses, c, steps, seed):
    np.random.seed(seed)
    n, m, d = h.shape
    out = h.copy()
    gain = np.zeros(n)
    moves = np.zeros(n, np.int64)
    for a in range(n):
        z = out[a]
        cap = np.empty(m)
        R = np.empty(m)
        slot = np.empty(m, np.int64)
        for i in range(m):
            R[i], slot[i] = ramp(z[i])
            cap[i] = z[i].max() - c
        for r in range(steps):
            i = r % m
            j = np.random.randint(m - 1)
            if j >= i:
                j += 1
            if (r // m) % 3:
                left = slot[i] + np.random.randint(2)
            else:
                left = np.random.randint(d)
            right = min(d, left + 1 + (np.random.randint(5) if (r // m) % 4 == 2 else 0))
            ok = True
            for t in range(left, right):
                if max(z[i, t], z[j, t]) >= min(cap[i], cap[j]):
                    ok = False
                    break
            if not ok:
                continue
            for t in range(left, right):
                z[i, t], z[j, t] = z[j, t], z[i, t]
            u, ii = ramp(z[i])
            v, jj = ramp(z[j])
            x, y = R[i], R[j]
            inc = 0.0
            if (u != x or v != y) and (u != y or v != x):
                risk = 0.0
                div = abs(u - v) - abs(x - y)
                for t in range(m):
                    f = knots[a, t]
                    risk += masses[a, t] * (abs(u - f) + abs(v - f) - abs(x - f) - abs(y - f))
                    if t != i and t != j:
                        b = R[t]
                        div += abs(u - b) + abs(v - b) - abs(x - b) - abs(y - b)
                inc = (risk - div / m) / m
            if inc < -1.0e-12:
                R[i], R[j] = u, v
                slot[i], slot[j] = ii, jj
                gain[a] -= inc
                moves[a] += 1
            else:
                for t in range(left, right):
                    z[i, t], z[j, t] = z[j, t], z[i, t]
    return out, gain, moves


def features(data):
    meta, h, y = data
    g = targets(h)
    knots = np.sort(g[:, :, 2], axis=1)
    f = np.column_stack(
        [
            targets(h.mean(1)),
            targets(h.std(1)),
            g.mean(1),
            g.std(1),
            knots,
            probe(h.mean(1)),
            probe(h.std(1)),
            np.sort(g[:, :, 0], axis=1)[:, ::4],
        ]
    )
    return np.column_stack([np.log1p(f), np.eye(7)[meta.week.to_numpy()]]), knots, targets(y)[:, 2]


def teacher(tr, te):
    x, a, t = features(tr)
    xt, b, z = features(te)
    y = t[:, None]
    m = mass(tr[0])
    scale = np.array([m @ crps(a, t)])
    cdf = np.mean(
        [scalar.model(x, xt, a[:, None, :], y, scale, m, s, "ranks") for s in SEEDS], axis=0
    )[:, 0]
    probs = np.diff(np.column_stack([np.zeros(len(b)), cdf, np.ones(len(b))]), axis=1)
    assert np.all(probs >= -1.0e-12) and np.allclose(probs.sum(1), 1)
    return b, probs, z, cdf


def evaluate(task, src):
    tr, te = cached(task, src)
    meta, h, y = te
    q, p, z, cdf = teacher(tr, te)
    original = crps(q, z)
    direct = scalar.evaluate(scalar.terms(q[:, None], z[:, None]), cdf[:, None])[:, 0]
    out = []
    info = []
    for c in (0.0, 0.05, 0.2):
        result = {
            "history": {"ramp": 100 * original, "total": 100 * crps(h.mean(2), y.mean(1))},
            "fixed": {"ramp": 100 * direct},
        }

        def before(yy, w, k):
            cross = (np.abs(yy[:, :, None] - k[:, None, :]) * w[:, None, :]).sum(2).mean(1)
            return cross - 0.5 * np.abs(yy[:, :, None] - yy[:, None, :]).mean((1, 2))

        for steps in (28 * 60,):
            costs = []
            g = []
            k = []
            for i in range(0, len(y), 256):
                s = slice(i, i + 256)
                changed, gain, num = project(h[s], q[s], p[s], c, steps, 913 + i)
                checked(changed, h[s], c, i == 0)
                v = targets(changed)
                np.testing.assert_allclose(
                    before(q[s], p[s], q[s]) - before(v[:, :, 2], p[s], q[s]),
                    gain,
                    atol=1.0e-9,
                    rtol=0.0,
                )
                costs.append(crps(v.transpose(0, 2, 1), targets(y[s])))
                g.extend(gain)
                k.extend(num)
            score = np.concatenate(costs)
            result["direct"] = {"ramp": 100 * score[:, 2], "total": 100 * score[:, 1]}
            info.append(
                dict(
                    task=task,
                    source=src,
                    power=c,
                    accepted=mass(meta) @ k,
                    dist_reduction=mass(meta) @ g,
                )
            )
        mapper = {"direct": "projected", "fixed": "scalar"}
        tab = comparisons(task, meta, result, 14).replace({"method": mapper, "ref": mapper})
        tab["skill"] = 100 * (1 - tab["mean"] / tab["ref_mean"])
        tab["power"] = c
        tab["source"] = src
        out.append(tab)
    df = pd.concat(out, ignore_index=True)
    df.to_csv(ROOT / f"{task}_{src}_target.csv", index=False)
    pd.DataFrame(info).to_csv(ROOT / f"{task}_{src}_distance.csv", index=False)
    print(
        task,
        src,
        df.query('ref=="history" and metric=="ramp"')
        .pivot(index="power", columns="method", values="skill")
        .round(3)
        .to_string(),
        flush=True,
    )


if __name__ == "__main__":
    configure()
    for task in sys.argv[2:]:
        evaluate(task, sys.argv[1])
