"""Two spline baselines inspired by Bellier et al. and Scheuerer & Hamill (2018)."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from zlib import crc32

import numpy as np
from controls import (
    HERE,
    LEVELS,
    Q13,
    assign,
    at,
    ev,
    exact,
    hospital,
    inputs,
    limits,
    pairwise,
    project,
    quantiles,
    relax,
    scores,
    tasks,
)


def modify(x, ordered, penalty=0.5):
    # Local adaptation of regularised linear spline mapping, Scheuerer & Hamill Eq. 5.
    k = x.shape[1]
    src = np.sort(x, axis=1).transpose(0, 2, 1).reshape(-1, k)
    dst = ordered.transpose(0, 2, 1).reshape(-1, k)
    out = np.empty_like(dst)
    for start in range(0, len(src), 512):
        sl = slice(start, start + 512)
        u = src[sl]
        y = dst[sl]
        s = u.std(1, keepdims=True)
        z = (u - u.mean(1, keepdims=True)) / np.where(s > 0, s, 1.0)
        # Fit an intercept, slope and one hinge per interior knot to the ordered values.
        A = np.empty((len(z), k, k))
        A[:, :, 0] = 1.0
        A[:, :, 1] = z
        A[:, :, 2:] = (z[:, :, None] - z[:, None, 1:-1]).clip(min=0.0)
        H = A.swapaxes(1, 2) @ A
        H[:, 1, 1] += s[:, 0] == 0
        i = np.arange(2, k)
        H[:, i, i] += penalty * z[:, 1:-1].clip(min=1)
        co = np.linalg.solve(H, A.swapaxes(1, 2) @ y[..., None])
        out[sl] = (A @ co)[:, :, 0]
    ranks = x.argsort(axis=1, kind="stable").argsort(axis=1)
    return np.take_along_axis(
        out.reshape(x.shape[0], x.shape[2], k).transpose(0, 2, 1), ranks, axis=1
    )


@lru_cache(maxsize=32)
def cubic(t):
    # Integrated squared curvature of a natural cubic spline through equally spaced data.
    D = np.diff(np.eye(t), n=2, axis=0)
    R = 4 * np.eye(t - 2) + np.eye(t - 2, k=1) + np.eye(t - 2, k=-1)
    d, B = np.linalg.eigh(6 * D.T @ np.linalg.solve(R, D))
    return np.maximum(d, 0.0), B


def acf(x):
    z = x - x.mean(-1, keepdims=True)
    s = (z * z).sum(-1)
    s = np.maximum(s, 1e-14)
    return np.stack(
        [
            ((z[..., :-lag] * z[..., lag:]).sum(-1) / s).mean(1)
            for lag in range(1, min(11, x.shape[2]))
        ],
        1,
    )


def ts(x, v):
    # Select a penalty per origin from forecast ACF differences only.
    d, B = cubic(x.shape[-1])
    target = acf(x)
    best = np.abs(acf(v) - target).mean(1)
    xf = v @ B
    ans = v.copy()
    for lam in (1.0e-3, 1.0e-2, 0.1, 1.0, 10.0, 100.0, 1000.0):
        a = (xf / (1 + lam * d)) @ B.T
        err = np.abs(acf(a) - target).mean(1)
        ans[err < best] = a[err < best]
        best = np.minimum(err, best)
    return ans


def one(x, raw, lv, y, fam, name="", dates=None):
    n = x.shape[1]
    lo, hi = limits(raw, lv, n)
    mid = quantiles(raw, n, lv)
    rank = assign(x, mid)
    p = pairwise(x, exact(x, mid), lam=4, sweeps=2)
    paths = {"native": x, "rank": rank, "pairs": p, "relax": relax(x, p, lo, hi)}
    g = (np.arange(n) + 1.0)[None, :, None] / (n + 1)
    q = at(raw, lv, g)
    paths["ecc_q"] = assign(x, q)
    for name2, v in [("mid", mid), ("q", q)]:
        a = assign(x, v)
        paths["spline_" + name2] = modify(x, v)
        paths["cubic_" + name2] = ts(x, a)
    for key in ["spline_mid", "spline_q", "cubic_mid", "cubic_q"]:
        paths[key + "_project"] = project(paths[key], lo, hi)
    if dates is not None:
        paths = {k: p.clip(min=0) for k, p in paths.items()}
    row = dict(n=len(y), name=name, family=fam, metrics={k: scores(v, y) for k, v in paths.items()})
    if dates is not None:
        row["dates"] = dates
    return row


def public(task):
    name, fam, x, q, _, y = inputs(task)
    v = x[:, np.random.default_rng(crc32(name.encode()) + 741).permutation(64)[:32]]
    return one(v, q[:, 0], LEVELS, y, fam, name)


def sense(g):
    i = g["subset"]
    kwargs = dict(x=g["path"], y=g["y"][i], fam=g["group"], name=g["name"], dates=g["dates"][i])
    return one(raw=g["q"][i, :48], lv=LEVELS, **kwargs), one(raw=g["mixed"][i], lv=Q13, **kwargs)


def report(rows, label):
    ev.OUT = HERE
    refs = ["native", "relax", "spline_mid", "spline_q", "cubic_mid", "cubic_q"]
    ev.report(rows, refs, label, details=False)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=2) as pool:
        report(list(pool.map(public, tasks())), "public_spline")
        a, b = zip(*pool.map(sense, hospital()))
        report(a, "nhs_spline")
        report(b, "nhs_weather_spline")
