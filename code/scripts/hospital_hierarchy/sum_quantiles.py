"""How should a trust or a region add up the full distributions of its meters? Chronos-3 Large, 103 quantiles.

    direct        its own forecast for the sum
    same level    add the quantiles of the same level (99% + 99% + ...): as if all meters were high at the same time
    independent   the meters are drawn independently of each other
    correlated    drawn with the correlation of the errors in the validation period (as "bottom" in reconcile.py)

2,000 joint draws, so that the 1 and 99% quantiles of the sums rest on 20 draws. Exploratory, 28 December 2026.

    python sum_quantiles.py [--workers 8] [--run large_temperature]     writes hierarchy/sum_quantiles.csv
"""

import argparse
import multiprocessing as mp
import os

import numpy as np
import pandas as pd
from hierarchy_results import HOME
from nodes import hierarchy
from numba import njit
from reconcile import DAYS, Forecasts, eligible, truth
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

METHODS = ["direct", "same level", "independent", "correlated"]
LEVELS = np.array([0.01, 0.1, 0.5, 0.9, 0.99])
DRAWS = 2000


@njit(cache=True)
def add_up(p, q, u, kw, parts, x):
    """Quantiles of the sums [node, half-hour, level index] from draws u [meter, draw]; x: levels as ranks."""
    n, h, _ = q.shape
    out = np.zeros((len(parts), h, len(x)), np.float32)
    v = np.empty((n, u.shape[1]))
    for k in range(h):
        for i in range(n):
            v[i] = np.interp(u[i], p, q[i, k]) * kw[i]
        for j in range(len(parts)):
            z = np.zeros(u.shape[1])
            for i in range(n):
                if parts[j, i]:
                    z += v[i]
            z.sort()
            for a in range(len(x)):
                out[j, k, a] = z[min(int(x[a] * len(z)), len(z) - 1)]
    return out


def crps(p, q, y):
    """From the quantiles: twice the mean pinball loss, with the width of each level as its weight."""
    w = np.diff(np.r_[0, (p[1:] + p[:-1]) / 2, 1])
    e = y[..., None] - q
    return 2 * (np.maximum(p * e, (p - 1) * e) * w).sum(-1)


def one(b):
    p, q = F(b)
    y = truth(H_, OK, b)[UP]
    m, kw = S.shape[1], H_["scale"]
    out = np.full((4, len(UP), DAYS, 2 + len(LEVELS) + 2), np.nan)
    at = [int(np.abs(p - v).argmin()) for v in LEVELS]
    for d in range(DAYS):
        s = slice(48 * d, 48 * d + 48)
        now = q[:m, s].astype(float)
        same = np.einsum("jm,mkl->jkl", S[UP].astype(float), now * kw[:m, None, None])
        sets = [q[UP][:, s] * kw[UP][:, None, None], same]
        sets += [add_up(p, now, u, kw[:m], S[UP] > 0, p) for u in (ALONE, LEVEL[d])]
        for k, z in enumerate(sets):
            z = z / kw[UP][:, None, None]
            o = y[:, s]
            ok = np.isfinite(o)
            n = ok.sum(1)
            c = np.where(ok, crps(p, z, np.where(ok, o, 0)), 0)
            out[k, :, d, 0], out[k, :, d, 1] = n, c.sum(1) / np.maximum(n, 1)
            for i, l in enumerate(at):  # noqa: E741
                out[k, :, d, 2 + i] = (ok & (o <= z[..., l])).sum(1) / np.maximum(n, 1)
            out[k, :, d, 7] = np.where(ok, z[..., at[3]] - z[..., at[1]], 0).sum(1) / np.maximum(
                n, 1
            )
            out[k, :, d, 8] = np.where(ok, z[..., at[4]] - z[..., at[2]], 0).sum(1) / np.maximum(
                n, 1
            )
    out[:, (out[..., 0] == 0).any((0, 2))] = np.nan
    return b, out.astype("f")


def main():
    global F, H_, OK, S, UP, LEVEL, ALONE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--run", default="large_temperature")
    args = parser.parse_args()
    H_ = hierarchy()
    OK, S = eligible(H_), H_["S"]
    F = Forecasts(H_, *args.run.split("_"))
    UP = np.unique(np.concatenate([H_["levels"][k] for k in ("trust", "region", "total")]))
    m = S.shape[1]
    from nodes import RAM

    with np.load(RAM / f"weights_{args.run}.npz") as z:
        R = z["R"]
    e = ndtri(qmc.Sobol(m, seed=20261228).random(DRAWS).clip(1e-6, 1 - 1e-6)).T
    e = (e - e.mean(1, keepdims=True)) / e.std(1, keepdims=True)
    ALONE = ndtr(e)
    LEVEL = [ndtr(np.linalg.cholesky(r[:m, :m]) @ e) for r in R]
    anchors = [int(b) for b in H_["base"]["anchors"]]
    with mp.get_context("fork").Pool(args.workers) as pool:
        got = dict(pool.imap_unordered(one, anchors, chunksize=4))
    x = np.stack([got[b] for b in anchors])  # issue, method, node, day, score
    block = np.arange(len(anchors)) // 14
    w = np.random.default_rng(3).exponential(size=(2000, block.max() + 1))
    names = ["crps", *(f"below_{100 * v:g}" for v in LEVELS), "range80", "median_to_99"]
    rows = []
    for lev in ("trust", "region", "total"):
        v = np.nanmean(x[:, :, np.isin(UP, H_["levels"][lev])][..., 1:], axis=3)  # over lead days
        v = np.nanmean(v, axis=2) * 100
        ok = np.isfinite(v).all((1, 2))
        k = np.bincount(block[ok], minlength=w.shape[1])
        t = np.stack([v[ok & (block == b)].sum(0) for b in range(w.shape[1])])
        boot = np.einsum("db,bms->dms", w, t) / (w @ k)[:, None, None]
        mean = t.sum(0) / k.sum()
        for i, name in enumerate(names):
            for j, method in enumerate(METHODS):
                ratio = 100 * (boot[:, j, i] / boot[:, 3, i] - 1)
                rows.append(
                    (
                        args.run,
                        lev,
                        method,
                        name,
                        mean[j, i],
                        *np.percentile(boot[:, j, i], [2.5, 97.5]),
                        100 * (mean[j, i] / mean[3, i] - 1),
                        *np.percentile(ratio, [2.5, 97.5]),
                    )
                )
    r = pd.DataFrame(
        rows,
        columns=[
            "run",
            "level",
            "method",
            "score",
            "value",
            "lo",
            "hi",
            "against_correlated",
            "r_lo",
            "r_hi",
        ],
    )
    r.to_csv(HOME / "hierarchy/sum_quantiles.csv", index=False)
    print(
        r.pivot_table(index=["level", "method"], columns="score", values="value", sort=False)
        .round(2)
        .to_string()
    )
    print(
        r[r.score.isin(["crps", "range80", "median_to_99"])]
        .pivot_table(
            index=["level", "method"], columns="score", values="against_correlated", sort=False
        )
        .round(1)
        .to_string()
    )


if __name__ == "__main__":
    os.umask(0o077)
    main()
