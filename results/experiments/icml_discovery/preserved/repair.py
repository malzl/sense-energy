"""Reorder ensemble columns while retaining all upper readings of each member.
Every power-limited, nonnegative reduction therefore has exactly its original peak distribution.
"""

import sys, os
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT.parent / "multiscale"))
from moments import panels
from joint_pool import *
from probes import probe, energy, NAMES
from variogram import variogram
from peak_spans import gap

ROOT = Path(__file__).parent.resolve()
CACHE = Path(os.environ["RUN_CACHE"])
KEY = ("original", "light", "moderate", "smooth", "twice", "rough", "common", "partial", "strong")
CAPS = (0.0, 0.05, 0.20)


@numba.njit
def assign(values, preferred, cap):
    # For each descending value, select the largest available request that can receive it.
    n = len(values)
    ids = np.argsort(values)
    locked = values >= cap
    z = values.copy()
    for a in range(n - 1, -1, -1):
        v = values[ids[a]]
        if v >= cap[ids[a]]:
            continue
        pos = -1
        for b in range(n):
            if not locked[b] and cap[b] > v:
                if pos < 0 or preferred[b] > preferred[pos]:
                    pos = b
        assert pos >= 0
        z[pos] = v
        locked[pos] = True
    return z


@numba.njit
def step(x, cap, strength, niter, goal):
    # Total squared first differences, plus a quadratic cost for departures from x.
    n, m, d = x.shape
    p = x.copy()
    a = np.empty(m)
    for i in range(n):
        for epoch in range(niter):
            for parity in (0, 1):
                for t in range(parity, d, 2):
                    for j in range(m):
                        if strength < 0.0:
                            a[j] = goal[i, j, t]
                        else:
                            g = (p[i, j, t - 1] if t > 0 else 0.0) + (
                                p[i, j, t + 1] if t < d - 1 else 0.0
                            )
                            a[j] = g + strength * x[i, j, t]
                    p[i, :, t] = assign(p[i, :, t], a, cap[i])
    return p


def laws(x, power, seed):
    peak = x.max(-1)
    c = peak - power
    yield x
    yield step(x, c, 12.0, 1, x)
    yield step(x, c, 3.0, 1, x)
    v = step(x, c, 0.0, 1, x)
    yield v
    yield step(v, c, 0.0, 1, x)
    rng = np.random.default_rng(seed)
    yield step(x, c, -1.0, 1, rng.normal(size=x.shape))
    yield step(x, c, -1.0, 1, np.broadcast_to(peak[:, :, None], x.shape).copy())
    # Mix some of the original order with the common factor or local noise.
    yield step(x, c, -1.0, 1, x + 0.50 * rng.normal(size=x.shape) * x.std(1, keepdims=True))
    yield step(x, c, -1.0, 1, x + 1.50 * peak[:, :, None])


def checked(p, h, c, f):
    top = h.max(-1, keepdims=True)
    mask = h >= top - c
    assert np.array_equal(np.sort(p, 1), np.sort(h, 1))
    assert np.array_equal(mask, p >= top - c)
    assert np.array_equal(p[mask], h[mask])
    np.testing.assert_array_equal(p.argmax(-1), h.argmax(-1))
    if f:
        for k in (1, max(1, h.shape[-1] // 12), h.shape[-1] // 6, h.shape[-1] // 2):
            np.testing.assert_array_equal(np.minimum(c, gap(h, k)), np.minimum(c, gap(p, k)))
        r = np.random.default_rng(413)
        for _ in range(10):
            q = r.uniform(0.0, c, size=h.shape)
            np.testing.assert_array_equal((h - q).max(-1), (p - q).max(-1))


def cached(task, source):
    tag = source + "_" + task
    names = ["train", "test"]
    if not (CACHE / (tag + "_test_x.npz")).exists():
        for label, (meta, h, alt, y) in zip(names, panels(task, source), strict=True):
            np.savez(CACHE / (tag + "_" + label + "_x.npz"), h=h, y=y)
            meta.to_csv(CACHE / (tag + "_" + label + "_meta.csv"), index=False)
    res = []
    for label in names:
        z = np.load(CACHE / (tag + "_" + label + "_x.npz"))
        res.append((pd.read_csv(CACHE / (tag + "_" + label + "_meta.csv")), z["h"], z["y"]))
    return res


def build(data, c, train):
    meta, h, y = data
    pieces = []
    feat = []
    moves = []
    pres = []
    for lo in range(0, len(y), 96):
        sl = slice(lo, lo + 96)
        z = h[sl]
        obs = y[sl]
        paths = list(laws(z, c, lo + (413 if train else 1709)))
        for p in paths:
            checked(p, z, c, lo == 0)
        s = np.stack(paths, 1)
        if train:
            obj = targets(obs)
            val = targets(s)
        else:
            obj = np.concatenate([targets(obs), probe(obs)], -1)
            val = np.concatenate([targets(s), probe(s)], -1)
            moves.append((s != z[:, None]).mean((2, 3)))
            pres.append((z >= z.max(-1, keepdims=True) - c).mean((1, 2)))
        q = np.ascontiguousarray(val.transpose(0, 3, 1, 2))
        q.sort(-1)
        g = grams(q, obj)
        np.testing.assert_allclose(
            g.diagonal(axis1=-2, axis2=-1), crps(q, obj[:, :, None]), atol=1.0e-9, rtol=0.0
        )
        np.testing.assert_allclose(
            g[:, 0], np.broadcast_to(g[:, 0, :1, :1], g[:, 0].shape), atol=1.0e-11, rtol=0.0
        )
        if not train:
            extra = [energy(s, obs), variogram(s, obs)]
            g = np.concatenate([g, np.stack(extra, 1)], 1)
        pieces.append(g)
        summary = q[:, :3]
        feat.append(
            np.column_stack(
                [
                    targets(z.mean(1)),
                    targets(z.std(1)),
                    summary.mean(-1).reshape(len(z), -1),
                    summary.std(-1).reshape(len(z), -1),
                ]
            )
        )
    x = np.column_stack([np.log1p(np.concatenate(feat)), np.eye(7)[meta.week.to_numpy()]])
    return (
        np.concatenate(pieces),
        x,
        (np.concatenate(moves), np.concatenate(pres)) if not train else None,
    )


def fit(task, source, c, tr, te):
    Q, x, _ = build(tr, c, True)
    R, h, (moves, locks) = build(te, c, False)
    m = mass(tr[0])
    m1 = mass(te[0])
    A = np.einsum("i,ihjk->hjk", m, Q)
    scale = A[:, 0, 0]
    G = Q / scale[None, :, None, None]

    def dynamic(a):
        return np.mean([network(x, h, a, m, s) for s in (413, 103, 1709)], axis=0)

    # Both the ramp and total concern free slots. The peak is identical path by path.
    def chosen(a):
        w = solve(np.einsum("i,ijk->jk", m, a))
        return np.tile(w, (len(h), 1))

    mix = {
        "history": np.eye(len(KEY))[0][None, :].repeat(len(h), axis=0),
        "direct": chosen(G[:, 2]),
        "fixed": chosen(G[:, 1:].mean(1)),
        "nested": dynamic(G[:, 2]),
        "separate": dynamic(G[:, 1:].mean(1)),
    }
    label = {
        "direct": "ramp_fit",
        "fixed": "joint_fit",
        "nested": "ramp_network",
        "separate": "joint_network",
    }
    for j, key in enumerate(KEY[1:]):
        mix[key] = np.tile(np.eye(len(KEY))[j + 1], (len(h), 1))
    results = {}
    logs = []
    for name, w in mix.items():
        v = np.einsum("ij,ihjk,ik->ih", w, R, w)
        np.testing.assert_allclose(v[:, 0], R[:, 0, 0, 0], atol=1.0e-10, rtol=0.0)
        v[:, 0] = R[:, 0, 0, 0]
        results[name] = {
            metric: 100 * v[:, j] for j, metric in enumerate(KEYS + NAMES + ("variogram",))
        }
        results[name]["scaled_mean"] = (v[:, :3] / scale[None, :]).mean(1)
        logs.append(
            dict(
                task=task,
                source=source,
                power=c,
                method=label.get(name, name),
                protected=m1 @ locks,
                changed=m1 @ (moves * w).sum(1),
                **dict(zip(KEY, m1 @ w)),
            )
        )
    tab = comparisons(task, te[0], results, 14).replace({"method": label, "ref": label})
    tab["skill"] = 100 * (1 - tab["mean"] / tab["ref_mean"])
    tab["power"] = c
    tab["source"] = source
    if te[1].shape[-1] == 168:
        tab["metric"] = tab["metric"].replace({"peak_2h": "peak_14h", "ramp_2h": "ramp_14h"})
    print(
        task,
        source,
        c,
        tab.query(
            'ref=="history" and metric in ("ramp","total","scaled_mean","energy","rms_ramp") and method in ("ramp_fit","joint_fit","ramp_network","joint_network")'
        )
        .pivot(index="method", columns="metric", values="skill")
        .round(3)
        .to_string(),
        flush=True,
    )
    return tab, pd.DataFrame(logs)


if __name__ == "__main__":
    configure()
    source = sys.argv[1]
    for task in sys.argv[2:]:
        tr, te = cached(task, source)
        parts = []
        for c in CAPS:
            parts.append(fit(task, source, c, tr, te))
            for ix, key in enumerate(("scores", "weights")):
                pd.concat([r[ix] for r in parts], ignore_index=True).to_csv(
                    ROOT / f"{task}_{source}_{key}.csv", index=False
                )
