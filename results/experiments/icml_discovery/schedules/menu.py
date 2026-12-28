"""Protect residual peaks of an arbitrary menu, including schedules that recharge."""

from pathlib import Path
import sys
import numba
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "preserved"))
from repair import (
    KEY,
    KEYS,
    cached,
    configure,
    mass,
    solve,
    targets,
    grams,
    comparisons,
    assign,
    network,
    laws,
)
from budgeted import floor


def menu(n, charge):
    factor = 1 if n == 168 else 2
    choices = [(0, 0, 0, 0.0, 0.0)]
    for hours in (2, 4):
        k = hours * factor
        r = 4 * factor if charge else 0
        for t in range(n - k - r + 1):
            choices.append((t, t + k, t + k + r, 0.4 / hours, 0.1 / 0.9 if charge else 0.0))
    return np.array(choices)


def commands(n, choices):
    u = np.zeros((len(choices), n))
    for j, (a, b, c, p, q) in enumerate(choices):
        u[j, int(a) : int(b)] = p
        u[j, int(b) : int(c)] = -q
    return u


@numba.njit
def envelope(z, choices):
    """H_i=min_j(R_j + u_ji), computed without materialising a matrix per member."""
    n, m, d = z.shape
    out = np.empty_like(z)
    prefix = np.empty(d + 1)
    suffix = np.empty(d + 1)
    prefix[0] = 0.0
    suffix[d] = 0.0
    for i in range(n):
        for j in range(m):
            x = z[i, j]
            h = out[i, j]
            for t in range(d):
                prefix[t + 1] = max(prefix[t], x[t])
                suffix[d - t - 1] = max(suffix[d - t], x[d - t - 1])
            top = prefix[-1]
            h[:] = top
            for row in choices:
                a, b, c = int(row[0]), int(row[1]), int(row[2])
                p, q = row[3], row[4]
                r = max(prefix[a], suffix[c])
                for t in range(a, b):
                    r = max(r, x[t] - p)
                for t in range(b, c):
                    r = max(r, x[t] + q)
                if r < top:
                    for t in range(a):
                        h[t] = min(h[t], r)
                    for t in range(a, b):
                        h[t] = min(h[t], r + p)
                    for t in range(c, d):
                        h[t] = min(h[t], r)
                for t in range(b, c):
                    h[t] = min(h[t], r - q)
            # Retain exact and near ties. A change must stay strictly below h.
            for t in range(d):
                if h[t] <= x[t] + 1.0e-12:
                    h[t] = x[t]
    return out


@numba.njit
def sweep(x, cap, strength, goal):
    p = x.copy()
    n, m, d = p.shape
    a = np.empty(m)
    for i in range(n):
        for parity in (0, 1):
            for t in range(parity, d, 2):
                for j in range(m):
                    if strength < 0.0:
                        a[j] = goal[i, j, t]
                    else:
                        a[j] = strength * x[i, j, t]
                        if t > 0:
                            a[j] += p[i, j, t - 1]
                        if t < d - 1:
                            a[j] += p[i, j, t + 1]
                p[i, :, t] = assign(p[i, :, t], a, cap[i, :, t])
    return p


def alternatives(x, h, seed):
    yield x
    for a in (12.0, 3.0):
        yield sweep(x, h, a, x)
    v = sweep(x, h, 0.0, x)
    yield v
    yield sweep(v, h, 0.0, x)
    r = np.random.default_rng(seed)
    peak = x.max(-1, keepdims=True)
    for g in (
        r.normal(size=x.shape),
        np.broadcast_to(peak, x.shape).copy(),
        x + 0.5 * r.normal(size=x.shape) * x.std(1, keepdims=True),
        x + 1.5 * peak,
    ):
        yield sweep(x, h, -1.0, g)


def transformed(z, u):
    return np.maximum(0, (z[..., None, :] - u).max(-1))


def verify():
    rng = np.random.default_rng(413)
    for n in (48, 168):
        for charge in (False, True):
            choices = menu(n, charge)
            u = commands(n, choices)
            z = rng.integers(0, 21, (3, 6, n)) / 20
            z[0, 0] = 0
            h = envelope(z, choices)
            f = transformed(z, u)
            np.testing.assert_allclose(h, (f[..., None] + u).min(-2), atol=1.0e-13, rtol=0.0)
            np.testing.assert_allclose(transformed(h, u), f, atol=1.0e-13, rtol=0.0)
            np.testing.assert_allclose(
                abs(h[0] - h[1]).max(-1), abs(f[0] - f[1]).max(-1), atol=1.0e-13, rtol=0.0
            )
            for p in alternatives(z, h, 413):
                np.testing.assert_array_equal(np.sort(p, 1), np.sort(z, 1))
                np.testing.assert_allclose(transformed(p, u), f, atol=1.0e-13, rtol=0.0)
    # Arbitrary signed schedules and nonnegative paths
    for _ in range(500):
        u = rng.normal(size=(11, 9))
        x = rng.random((8, 9))
        f = transformed(x, u)
        h = (f[..., None] + u).min(-2)
        np.testing.assert_allclose(transformed(h, u), f, atol=1.0e-13, rtol=0.0)
        np.testing.assert_allclose(
            abs(h[:, None] - h).max(-1), abs(f[:, None] - f).max(-1), atol=1.0e-13, rtol=0.0
        )
    print("All checks passed for windows, recharge and 500 arbitrary signed menus.", flush=True)


def build(data, kind, train):
    m, x, y = data
    d = x.shape[-1]
    actions = menu(d, kind == "recharge")
    u = commands(d, actions)
    q = []
    feats = []
    locked = []
    moves = []
    for lo in range(0, len(y), 96):
        sl = slice(lo, lo + 96)
        z = x[sl]
        obs = y[sl]
        seed = lo + (413 if train else 1709)
        if kind in ("windows", "recharge"):
            h = envelope(z, actions)
            choices = list(alternatives(z, h, seed))
            for p in choices:
                assert np.array_equal(p[z >= h], z[z >= h])
                assert (p[z < h] < h[z < h]).all()
                np.testing.assert_array_equal(np.sort(p, 1), np.sort(z, 1))
                # Direct exhaustive check for every action in one sample of each batch.
                np.testing.assert_allclose(
                    transformed(p[:1], u), transformed(z[:1], u), atol=2.0e-12, rtol=0.0
                )
        elif kind == "budget":
            b = 0.4 if d == 168 else 0.8
            f = floor(z, b)
            h = f[..., None]
            choices = list(laws(z, np.nextafter(z.max(-1) - f, np.inf), seed))
        else:
            c = 0.2 if kind == "box" else -np.inf
            h = z.max(-1, keepdims=True) - c
            choices = list(laws(z, c, seed))
        vals = np.stack(choices, axis=1)
        if not train:
            locked.append((z >= h).mean((1, 2)))
            moves.append((vals != z[:, None]).mean((2, 3)))
        a = np.ascontiguousarray(targets(vals).transpose(0, 3, 1, 2))
        a.sort(-1)
        v = grams(a, targets(obs))
        if kind != "free":
            np.testing.assert_allclose(
                v[:, 0], np.broadcast_to(v[:, 0, :1, :1], v[:, 0].shape), atol=1.0e-10, rtol=0.0
            )
        q.append(v)
        feats.append(
            np.column_stack(
                [
                    targets(z.mean(1)),
                    targets(z.std(1)),
                    a.mean(-1).reshape(len(z), -1),
                    a.std(-1).reshape(len(z), -1),
                ]
            )
        )
    X = np.column_stack([np.log1p(np.concatenate(feats)), np.eye(7)[m.week.to_numpy()]])
    return np.concatenate(q), X, None if train else (np.concatenate(locked), np.concatenate(moves))


def fit(task, src):
    tr, te = cached(task, src)
    m, m1 = mass(tr[0]), mass(te[0])
    out = {}
    details = []
    for kind in ("box", "budget", "windows", "recharge", "free"):
        Q, x, _ = build(tr, kind, True)
        R, X, (locked, moves) = build(te, kind, False)
        scale = np.einsum("i,ih->h", m, Q[:, :, 0, 0])
        b = (Q / scale[None, :, None, None])[:, 1:].mean(1)
        w = solve(np.einsum("i,ijk->jk", m, b))
        weights = {kind: np.tile(w, (len(X), 1))}
        if kind == "box":
            weights["history"] = np.tile(np.eye(len(KEY))[0], (len(X), 1))
        if task in ("nhs", "sites", "trusts", "electricity"):
            weights[kind + "_net"] = np.mean(
                [network(x, X, b, m, s) for s in (413, 103, 1709)], axis=0
            )
        for name, p in weights.items():
            value = np.einsum("ij,ihjk,ik->ih", p, R, p)
            if kind != "free":
                value[:, 0] = R[:, 0, 0, 0]
            out[name] = {metric: 100 * value[:, j] for j, metric in enumerate(KEYS)}
            details.append(
                dict(
                    task=task,
                    source=src,
                    method=name,
                    protected=m1 @ locked,
                    changed=m1 @ np.sum(moves * p, axis=1),
                    **dict(zip(KEY, m1 @ p)),
                )
            )
        print(
            task,
            kind,
            "ramp CRPS",
            round(m1 @ out[kind]["ramp"], 4),
            "retained",
            round(m1 @ locked, 4),
            flush=True,
        )
    # comparisons includes a fixed list of named references. Remap names only while computing.
    mapping = {
        "box": "direct",
        "budget": "fixed",
        "windows": "nested",
        "recharge": "separate",
        "free": "alternative",
        "box_net": "rank_choice",
    }
    back = {v: k for k, v in mapping.items()}
    tab = comparisons(task, te[0], {mapping.get(k, k): v for k, v in out.items()}, 14).replace(
        {"method": back, "ref": back}
    )
    tab["skill"] = 100 * (1 - tab["mean"] / tab["ref_mean"])
    tab.to_csv(ROOT / f"{task}_{src}_scores.csv", index=False)
    pd.DataFrame(details).to_csv(ROOT / f"{task}_{src}_weights.csv", index=False)


if __name__ == "__main__":
    configure()
    if sys.argv[1] == "verify":
        verify()
    else:
        for t in sys.argv[2:]:
            fit(t, sys.argv[1])
