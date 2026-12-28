"""Grouped probabilistic forecasts. All paths originate before the target.
Raw marginal quantiles are never summed. The total is the observed sample only.
"""

import multiprocessing as mp
import time

import numpy as np
from grid import END, SCHEDULE, load, save
from numba import njit
from run import order
from sklearn.covariance import LedoitWolf
from stream import RAM

METHODS = ["direct", "bottom", "independent", "ols", "wls", "mint"]
R = 31


def fit():
    n, a = load("nodes"), load("main")
    tr, te = a["split"][:2]
    s = n["s"].astype("d")
    y = n["y"]
    nm = s.shape[1]
    h = n["hist"][:, :nm] @ s.T
    scale = s @ np.nanmean(y[tr:te, :nm].astype(float), axis=0)
    # Conditional weekly AR on each direct aggregate, as well as each meter.
    w = h - np.roll(h, 336, axis=0)
    r = w[tr:te]
    phi = np.clip((r[:-1] * r[1:]).sum(0) / (r[:-1] ** 2).sum(0).clip(min=0.01), 0, 0.995)
    idx = np.arange(tr, te)
    # Covariance of one-step errors. Require all levels AND lagged terms observed.
    good = np.isfinite(y[idx, -1] + y[idx - 336, -1] + y[idx - 1, -1] + y[idx - 337, -1])
    good &= a["clock"][idx] == a["clock"][idx - 337]
    e = (w[idx] - phi * w[idx - 1])[good].astype("d")
    assert len(e) > 5000
    var = np.maximum(1e-8, e.var(0))
    sd = np.sqrt(var)
    shrink = LedoitWolf().fit(e / sd)
    sigma = shrink.covariance_ * sd[:, None] * sd[None, :]
    weights = {"ols": np.eye(len(s)), "wls": np.diag(var), "mint": sigma}
    G = {}
    for key, W in weights.items():
        precision = np.linalg.solve(W, s)
        g = np.linalg.solve(s.T @ precision, precision.T)
        np.testing.assert_allclose(g @ s, np.eye(nm), atol=2e-6)
        G[key] = g.astype("f")
    print("Joint earlier errors", len(e), "shrinkage", shrink.shrinkage_, flush=True)
    return dict(
        a=a, s=s.astype("f"), h=h, y=y, scale=scale.astype("f"), g=G, phi=phi, labels=n["labels"]
    )


def paths(f, b):
    # Earlier full seven-day innovation blocks with the same weekday and clock.
    # Choose the 31 best-covered blocks using estimation-period flags only.
    a, s, h, y, phi = (f[k] for k in ("a", "s", "h", "y", "phi"))
    tr, te = a["split"][:2]
    base = np.arange(b - 336, tr + 335, -336)
    base = base[base + 384 <= te]
    base = base[a["clock"][base + 383] == a["clock"][base - 337]]
    count = np.isfinite(y[:, : s.shape[1]]).sum(1).cumsum()
    complete = count[base + 383] - count[base - 337]
    starts = base[np.argsort(-complete, kind="stable")[:R]]
    assert len(starts) == R and (starts + 383 < te).all()
    # Joint innovations for a full path. Missing historical inputs are causally
    # filled at the meter, then summed. Future verification is always strict.
    i = starts[:, None] + np.arange(384)
    eps = h[i] - h[i - 336]
    ix = b + np.arange(48)
    lead = np.arange(384)
    k = ix[:, None] + lead
    week = k - 336 * (1 + lead // 336)
    assert (week < ix[:, None]).all()
    delta = h[ix - 1] - h[ix - 337]
    coeff = phi ** (lead[:, None] + 1)
    coeff[336:] += coeff[:48]
    point = h[week] + delta[:, None] * coeff
    # Remove predictable state at each historical issue. For leads beyond a
    # week add the previous weekly increment from the same historical path.
    pregap = h[starts[:, None] + np.arange(48) - 1] - h[starts[:, None] + np.arange(48) - 337]
    return point.astype("f"), eps, pregap, coeff.astype("f")


@njit(cache=True)
def score_one(y, sc, x):
    # Exact empirical-distribution CRPS for equiprobable joint paths.
    n = len(x)
    out = np.zeros((n, len(sc), 6), np.float32)
    for i in range(n):
        for j in range(len(sc)):
            z = y[i, j]
            if not np.isfinite(z):
                continue
            p = np.sort(x[i, j])
            v = 0.0
            for k in range(R):
                v += abs(p[k] - z) - (2 * k + 1 - R) * p[k] / R
            e = p[R // 2] - z
            out[i, j, 0] = 1.0
            out[i, j, 1] = max(v / R, 0.0) / sc[j]
            out[i, j, 2] = abs(e) / sc[j]
            out[i, j, 3] = e / sc[j]
            out[i, j, 4] = int(p[3] <= z <= p[27])
            out[i, j, 5] = (p[27] - p[3]) / sc[j]
    return out


@njit(cache=True)
def combine(loss):
    out = np.zeros((loss.shape[2], 6, 7, 6), np.float32)
    for d in range(48):
        for c, step in enumerate(SCHEDULE):
            u = (d // step) * step
            for h in range(336):
                for k in range(loss.shape[2]):
                    for j in range(6):
                        out[k, c, h // 48, j] += loss[u, d - u + h, k, j]
    return out


def reconcile(f, b, method, smoke=False):
    a, s, y, sc = (f[k] for k in ("a", "s", "y", "scale"))
    nm = s.shape[1]
    point, eps, gap, coeff = paths(f, b)
    loss = np.zeros((48, 384, len(s), 6), "f")
    rng = np.random.default_rng(20261221)
    shuffle = np.array([rng.permutation(R) for _ in range(nm)]).T
    for u in range(1 if smoke else 48):
        n = 384 - u
        noise = eps[:, u:].copy()
        if n > 336:
            noise[:, 336:] += eps[:, u : u + n - 336]
        x = point[u, :n] + noise - gap[:, u, None, :] * coeff[None, :n]
        np.maximum(0, x, out=x)
        if method != "direct":
            if method in ("bottom", "independent"):
                z = x[:, :, :nm]
                if method == "independent":
                    z = z[shuffle, :, np.arange(nm)].transpose(0, 2, 1)
            else:
                z = np.maximum(x @ f["g"][method].T, 0)
            x = z @ s.T
            if u == 0:
                np.testing.assert_allclose(x[:, :, -1], z.sum(2), rtol=3e-6, atol=0.001)
                for k in ["trust", "region", "cluster", "service", "site"]:
                    np.testing.assert_allclose(
                        x[:, :, f["labels"] == k].sum(2), x[:, :, -1], rtol=4e-6, atol=0.001
                    )
        i = b + u + np.arange(n)
        mask = (i >= a["split"][-2]) & (i < len(y))
        t = i.clip(max=len(y) - 1)
        mask &= a["clock"][t] == a["clock"][b - 1]
        truth = np.where(mask[:, None], y[t], np.nan)
        loss[u, :n] = score_one(truth, sc, np.ascontiguousarray(x.transpose(1, 2, 0)))
    return combine(loss)


def worker(task):
    method, part, count = task
    out = RAM / "hierarchy" / method
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    tic = time.time()
    for i, b in enumerate(order(FIT["a"])[part::count]):
        if time.time() > END - 180:
            break
        dst = out / f"{b}.npz"
        if dst.exists():
            continue
        save(dst, scores=reconcile(FIT, b, method))
        if i % 10 == 0:
            print(method, part, i + 1, round(time.time() - tic, 2), flush=True)


if __name__ == "__main__":
    import sys

    FIT = fit()
    if "--smoke" in sys.argv:
        for k in METHODS:
            z = reconcile(FIT, FIT["a"]["anchors"][2], k, True)
            print(k, z[:84, 0, 0, 0].sum(), z[:, 5, :, 1].sum(), flush=True)
    else:
        with mp.get_context("fork").Pool(6) as pool:
            pool.map(worker, [(m, 0, 1) for m in METHODS], chunksize=1)
