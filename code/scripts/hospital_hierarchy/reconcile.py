"""Coherent probabilistic forecasts for meters, sites, trusts, regions and the total, and their CRPS at every level.

    python reconcile.py MODEL INPUTS [--workers 8] [--period test|val]

Every node of the hierarchy has its own ("direct") forecast. The direct forecasts do not add up. For each issue and lead
time, 400 joint draws of all nodes are made: the margins are the direct quantiles, the dependence is a normal copula with
the correlation of the validation errors of the same lead day (shrunk towards independence). Each draw is then projected
on the sums, x -> S G x:

    bottom   only the meters are used
    ols      all levels, equal weights
    wls      all levels, weights from the error variance of each node in the validation period
    mint     all levels, weights from the full error covariance (shrunk), "minimum trace"
    single   as mint, but the draws of the meters are independent and only the meters are used (what one gets when
             the dependence between sites is ignored)

All weights come from the validation period (February and March 2025). Scores are means over half-hours for each issue,
node and lead day: CRPS, 80% coverage, loss at the 99th percentile and bias, in % of the mean demand of the node.
"""

import argparse
import multiprocessing as mp
import os
import time

import numpy as np
from forecast_nodes import key_of
from nodes import HOURS, RAM, hierarchy, issues
from numba import njit
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

METHODS = ["direct", "bottom", "single", "ols", "wls", "mint"]
DRAWS, DAYS = 400, 7  # draws, lead days
SCORES = ["n", "crps", "cover80", "loss99", "bias"]


class Forecasts:
    """Direct quantiles of all nodes at one issue, as a share of the mean demand of the node."""

    def __init__(self, h, model, inputs):
        self.h, self.sums = h, RAM / "nodes" / f"{model}_{inputs}"
        fitted = model in ("lightgbm", "timexer")
        self.sites = RAM / "sites" / (f"{model}_{inputs}" if fitted else key_of(model, inputs))

    def ready(self, b):
        return (self.sums / f"{b}.npz").exists() and (
            self.full(b) or (self.sites / f"{b}.npz").exists()
        )

    def full(self, b):
        with np.load(self.sums / f"{b}.npz") as z:
            return len(z["nodes"]) == len(self.h["S"]) and not self.sites.name.startswith(
                ("lightgbm", "timexer")
            )

    def __call__(self, b):
        n = len(self.h["S"])
        with np.load(self.sums / f"{b}.npz") as z:
            p, ids = z["p"], z["nodes"]
            q = np.full((n, HOURS, len(p)), np.nan, "f")
            q[ids] = z["q"]
        path, twin = self.sites / f"{b}.npz", self.h["twin"]
        if path.exists():
            with np.load(path) as z:
                np.testing.assert_allclose(z["p"], p, atol=1e-6)
                q[twin >= 0] = z["q"][twin[twin >= 0]]
        return p, np.sort(np.maximum(q, 0), -1)


def truth(h, ok, b):
    a = h["base"]
    stop = a["split"][-1] if b >= a["split"][4] - 15 else a["split"][3]
    t = np.arange(b, b + HOURS)
    use = (t < stop) & (a["clock"][t.clip(max=len(a["clock"]) - 1)] == a["clock"][b - 1])
    y = np.where(use[:, None] & ok[b], h["y"][t.clip(max=len(h["y"]) - 1)], np.nan) / h["scale"]
    return y.T.astype("f")  # node, half-hour


def eligible(h):
    n = len(h["S"])
    count = np.vstack([np.zeros((1, n), np.int32), np.isfinite(h["y"]).cumsum(0, dtype=np.int32)])
    ok = np.zeros(h["y"].shape, bool)
    ok[336:] = (count[336:-1] - count[:-337] >= 269) & (count[336:-1] - count[288:-49] > 0)
    return ok


@njit(cache=True)
def place(p, q, y):
    """Probability level of the observation in the direct forecast."""
    n, m = y.shape
    out = np.full((n, m), np.nan, np.float32)
    for i in range(n):
        for k in range(m):
            if np.isfinite(y[i, k]):
                out[i, k] = np.interp(y[i, k], q[i, k], p)
    return out


@njit(cache=True)
def draw(p, q, u):
    """Values of the direct forecast at the levels u [node, draw]: node, half-hour, draw."""
    n, m, _ = q.shape
    out = np.empty((n, m, u.shape[1]), np.float32)
    for i in range(n):
        for k in range(m):
            out[i, k] = np.interp(u[i], p, q[i, k])
    return out


@njit(cache=True)
def score(x, y):
    """Sums over the half-hours of each lead day: [node, day, score]. x: node, half-hour, draw."""
    n, m, r = x.shape
    out = np.zeros((n, m // 48, 5), np.float64)
    lo, hi, top = int(0.1 * r), int(0.9 * r) - 1, int(0.99 * r)
    for i in range(n):
        for k in range(m):
            z = y[i, k]
            if not np.isfinite(z):
                continue
            s = np.sort(x[i, k])
            v = 0.0
            for j in range(r):
                v += abs(s[j] - z) - (2 * j + 1 - r) * s[j] / r
            o = out[i, k // 48]
            o[0] += 1
            o[1] += v / r
            o[2] += s[lo] <= z <= s[hi]
            o[3] += (0.99 if z > s[top] else -0.01) * (z - s[top])
            o[4] += s.mean() - z
    return out


def shrunk(z, w):
    """Correlation of the normal scores z [case, node] with weights for missing values, shrunk towards the identity.

    The intensity is the estimate of Schaefer and Strimmer, with issues as the independent cases (w: issue number)."""
    ok = np.isfinite(z)
    x = np.where(ok, z, 0).astype(float)
    x /= np.sqrt((x**2).sum(0) / ok.sum(0))
    groups = np.unique(w)
    a = np.stack([x[w == g].T @ x[w == g] for g in groups])
    n = np.stack([ok[w == g].T.astype(float) @ ok[w == g] for g in groups])
    r = a.sum(0) / np.maximum(n.sum(0), 1)
    var = ((a - r * n) ** 2).sum(0) / np.maximum(n.sum(0), 1) ** 2
    off = ~np.eye(len(r), dtype=bool)
    lam = float(np.clip(var[off].sum() / (r[off] ** 2).sum(), 0, 1))
    out = (1 - lam) * r
    np.fill_diagonal(out, 1)
    v, e = np.linalg.eigh(out)
    out = (e * np.maximum(v, 1e-4)) @ e.T
    d = np.sqrt(np.diag(out))
    return out / d / d[:, None], lam


def fit(h, ok, f):
    """Dependence and weights for every lead day from the daily issues of the validation period."""
    a = h["base"]
    b = [k for k in issues(a, *a["split"][2:4]) if f.ready(k)]
    Z, E = [], []
    for k in b:
        p, q = f(k)
        y = truth(h, ok, k)
        Z.append(ndtri(np.clip(place(p, q, y), 0.002, 0.998)))
        E.append((y - q[:, :, int(np.abs(p - 0.5).argmin())]) * h["scale"][:, None])
    Z, E = np.stack(Z), np.stack(E)  # issue, node, half-hour
    n, S = len(h["S"]), h["S"].astype(float)
    out = dict(R=[], G={k: [] for k in METHODS[1:]}, lam=[], sd=[])
    for d in range(DAYS):
        z = Z[:, :, 48 * d : 48 * d + 48].transpose(0, 2, 1).reshape(-1, n)
        e = E[:, :, 48 * d : 48 * d + 48].transpose(0, 2, 1).reshape(-1, n)
        w = np.repeat(np.arange(len(b)), 48)
        keep = np.isfinite(z).any(1)
        R, lam = shrunk(z[keep], w[keep])
        sd = np.sqrt(np.nanmean(e**2, 0))
        C, _ = shrunk(e[keep] / sd, w[keep])
        for name, W in [
            ("ols", np.eye(n)),
            ("wls", np.diag(sd**2)),
            ("mint", C * sd * sd[:, None]),
        ]:
            A = np.linalg.solve(W, S)
            G = np.linalg.solve(S.T @ A, A.T)
            np.testing.assert_allclose(G @ S, np.eye(S.shape[1]), atol=1e-5)
            out["G"][name].append(G)
        G = np.zeros((S.shape[1], n))
        G[:, : S.shape[1]] = np.eye(S.shape[1])  # the meters are the first nodes
        out["G"]["bottom"].append(G)
        out["G"]["single"].append(G)
        out["R"].append(R)
        out["lam"].append(lam)
        out["sd"].append(sd)
    np.testing.assert_array_equal(S[: S.shape[1]], np.eye(S.shape[1]))
    out["b"] = np.array(b)
    return out


def one(b):
    path = OUT / f"{b}.npz"
    if path.exists() or not F.ready(b):
        return 0
    p, q = F(b)
    y = truth(H_, OK, b)
    n = len(y)
    out = np.zeros((len(METHODS), n, DAYS, len(SCORES)))
    move = np.zeros((len(METHODS), n, DAYS))
    kw = H_["scale"][:, None, None]
    for d in range(DAYS):
        s = slice(48 * d, 48 * d + 48)
        x = draw(p, q[:, s], LEVEL[d])
        out[0, :, d] = score(x, y[:, s])[:, 0]
        for k, name in enumerate(METHODS[1:], 1):
            z = (draw(p, q[:, s], ALONE) if name == "single" else x) * kw
            z = PROJECT[name][d] @ z.reshape(n, -1)
            z = (np.maximum(z, 0).reshape(n, 48, DRAWS) / kw).astype("f")
            out[k, :, d] = score(z, y[:, s])[:, 0]
            move[k, :, d] = np.abs(np.median(z, 2) - np.median(x, 2)).mean(1)
    tmp = path.with_suffix(".part.npz")
    np.savez(tmp, scores=out.astype("f"), move=move.astype("f"))
    tmp.replace(path)
    return 1


def main():
    global F, H_, OK, OUT, LEVEL, ALONE, PROJECT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("inputs")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    os.umask(0o077)
    H_ = hierarchy()
    OK, F, tic = eligible(H_), Forecasts(H_, args.model, args.inputs), time.time()
    w = fit(H_, OK, F)
    name = f"{args.model}_{args.inputs}"
    print(
        name,
        "validation issues",
        len(w["b"]),
        "shrinkage by day",
        np.round(w["lam"], 2),
        round(time.time() - tic),
        "s",
        flush=True,
    )
    np.savez(
        RAM / f"weights_{name}.npz",
        R=np.stack(w["R"]),
        sd=np.stack(w["sd"]),
        lam=w["lam"],
        **{f"G_{k}": np.stack(v) for k, v in w["G"].items()},
    )
    n = len(H_["S"])
    e = ndtri(qmc.Sobol(n, seed=20261227).random(DRAWS).clip(1e-6, 1 - 1e-6)).T
    e = (e - e.mean(1, keepdims=True)) / e.std(1, keepdims=True)
    ALONE = ndtr(e)
    LEVEL = [ndtr(np.linalg.cholesky(R) @ e) for R in w["R"]]
    S = H_["S"].astype(float)
    PROJECT = {k: [S @ G for G in v] for k, v in w["G"].items()}
    OUT = RAM / "scores" / name
    OUT.mkdir(parents=True, exist_ok=True)
    with mp.get_context("fork").Pool(args.workers) as pool:
        done = sum(pool.imap_unordered(one, [int(b) for b in H_["base"]["anchors"]], chunksize=4))
    print(name, "scored", done, "issues", round(time.time() - tic), "s", flush=True)


if __name__ == "__main__":
    main()
