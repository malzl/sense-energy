"""When total energy is bounded, protect only values above the best feasible remaining peak."""

from repair import *
from pathlib import Path

C = 0.20


def floor(x, B, c=C):
    z = np.sort(x, axis=-1)[..., ::-1]
    heights = (np.cumsum(z, axis=-1) - B) / np.arange(1, z.shape[-1] + 1)
    return np.maximum.reduce([np.zeros_like(z[..., 0]), z[..., 0] - c, heights.max(-1)])


def clipped(x, B):
    return np.maximum(x, floor(x, B)[..., None])


def confirm(x, B, rng):
    lower = floor(x, B)
    u = np.maximum(0.0, x - lower[..., None])
    assert u.max() <= C + 1.0e-10 and u.sum(-1).max() <= B + 1.0e-10
    np.testing.assert_allclose((x - u).max(-1), lower, rtol=0.0, atol=1.0e-9)
    z = clipped(x, B)
    for j in range(x.shape[-1]):
        v = u.copy()
        v[..., j] = 0.0
        np.testing.assert_allclose((x - v).max(-1), z[..., j], rtol=0.0, atol=1.0e-9)
    for _ in range(8):
        v = rng.uniform(0.0, C, size=x.shape)
        v *= np.minimum(1.0, B / v.sum(-1, keepdims=True))
        np.testing.assert_allclose((x - v).max(-1), (z - v).max(-1), rtol=0.0, atol=1.0e-10)


def get_matrix(data, train):
    m, h, y = data
    B = C * 2 * (h.shape[-1] / 168 if h.shape[-1] == 168 else h.shape[-1] / 24)
    matrices = []
    X = []
    locked = []
    changed = []
    for lo in range(0, len(h), 96):
        sl = slice(lo, lo + 96)
        z = h[sl]
        obs = y[sl]
        F = floor(z, B)
        if lo == 0:
            confirm(z, B, np.random.default_rng(413))
        # Pass the floor directly via the existing power parameter and guard against
        # floating point cancellation at a protected atom by moving its threshold down.
        protect = np.nextafter(z.max(-1) - F, np.inf)
        s = []
        for p in laws(z, protect, lo + (413 if train else 1709)):
            np.testing.assert_array_equal(np.sort(p, 1), np.sort(z, 1))
            np.testing.assert_allclose(
                np.maximum(p, F[..., None]), np.maximum(z, F[..., None]), atol=1.0e-10, rtol=0.0
            )
            np.testing.assert_array_equal(p.argmax(-1), z.argmax(-1))
            if lo == 0:
                np.testing.assert_allclose(floor(p, B), F, atol=1.0e-10, rtol=0.0)
                for hours in (2, 4, 6):
                    k = int(hours * (B / 0.4))
                    c = B / k
                    np.testing.assert_allclose(
                        np.minimum(gap(p, k), c), np.minimum(gap(z, k), c), atol=1.0e-10, rtol=0.0
                    )
            s.append(p)
        s = np.stack(s, 1)
        if not train:
            locked.append((z >= F[..., None]).mean((1, 2)))
            changed.append((z[:, None] != s).mean((2, 3)))
        a = np.ascontiguousarray(targets(s).transpose(0, 3, 1, 2))
        a.sort(-1)
        t = targets(obs)
        q = grams(a, t)
        np.testing.assert_allclose(
            q.diagonal(axis1=-2, axis2=-1), crps(a, t[:, :, None]), atol=1.0e-9, rtol=0.0
        )
        np.testing.assert_allclose(
            q[:, 0], np.broadcast_to(q[:, 0, :1, :1], q[:, 0].shape), atol=1.0e-10, rtol=0.0
        )
        matrices.append(q)
        X.append(
            np.column_stack(
                [
                    targets(z.mean(1)),
                    targets(z.std(1)),
                    a.mean(-1).reshape(len(z), -1),
                    a.std(-1).reshape(len(z), -1),
                ]
            )
        )
    x = np.column_stack([np.log1p(np.concatenate(X)), np.eye(7)[m.week.to_numpy()]])
    return (
        np.concatenate(matrices),
        x,
        (np.concatenate(locked), np.concatenate(changed)) if not train else None,
    )


def fit_budget(task, src):
    tr, te = cached(task, src)
    Q, x, _ = get_matrix(tr, True)
    R, h, (locked, changed) = get_matrix(te, False)
    m = mass(tr[0])
    m1 = mass(te[0])
    scale = np.einsum("i,ih->h", m, Q[:, :, 0, 0])
    T = (Q / scale[None, :, None, None])[:, 1:].mean(1)
    w = solve(np.einsum("i,ijk->jk", m, T))
    v = np.mean([network(x, h, T, m, s) for s in (413, 103, 1709)], axis=0)
    weights = {
        "history": np.tile(np.eye(len(w))[0], (len(h), 1)),
        "direct": np.tile(w, (len(h), 1)),
        "nested": v,
    }
    res = {}
    details = []
    for name, p in weights.items():
        val = np.einsum("ij,ihjk,ik->ih", p, R, p)
        np.testing.assert_allclose(val[:, 0], R[:, 0, 0, 0], atol=1.0e-10, rtol=0.0)
        val[:, 0] = R[:, 0, 0, 0]
        res[name] = {key: 100 * val[:, j] for j, key in enumerate(KEYS)}
        res[name]["scaled_mean"] = (val / scale).mean(1)
        details.append(
            dict(
                task=task,
                source=src,
                method=name,
                protected=m1 @ locked,
                changed=m1 @ np.sum(changed * p, axis=1),
                **dict(zip(KEY, m1 @ p)),
            )
        )
    label = {"direct": "joint_fit", "nested": "joint_network"}
    table = comparisons(task, te[0], res, 14).replace({"method": label, "ref": label})
    table["source"] = src
    table["skill"] = 100 * (1 - table["mean"] / table["ref_mean"])
    table.to_csv(ROOT / f"{task}_{src}_budget.csv", index=False)
    pd.DataFrame(details).replace({"method": label}).to_csv(
        ROOT / f"{task}_{src}_budget_weights.csv", index=False
    )
    print(
        task,
        src,
        table.query('ref=="history"')
        .pivot(index="method", columns="metric", values="skill")
        .round(3)
        .to_string(),
        flush=True,
    )


if __name__ == "__main__":
    configure()
    for task in sys.argv[2:]:
        fit_budget(task, sys.argv[1])
