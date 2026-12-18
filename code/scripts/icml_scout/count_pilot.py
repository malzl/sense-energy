"""Exploratory CPU screen for probabilities of time above a threshold from Chronos-3 extrema.
Reads local caches only. Writes aggregate scores, never individual forecasts or identifiers.
Run with BLAS threads set to 1. This is separate from the manuscript experiments.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy.special import comb

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/experiments/icml_scout/tomography"
V2 = ROOT / "results/experiments/hospital_forecast_v2"

T = 48
QS = np.array([0.50, 0.80, 0.90, 0.95])
N = 64
DEST = OUT.parent / "count_pilot"


@njit
def inv(q, levels, thresholds):
    """Piecewise-linear quantiles with flat tails, right-continuous CDF at ties."""
    n, m, n_levels = q.shape
    cdf = np.empty((n, thresholds.shape[1], m))
    for i in range(n):
        for j in range(m):
            for h in range(thresholds.shape[1]):
                t = thresholds[i, h]
                low = 0
                high = n_levels
                while low < high:
                    k = (low + high) // 2
                    if q[i, j, k] <= t:
                        low = k + 1
                    else:
                        high = k
                if low == 0:
                    p = 0.0
                elif low == n_levels:
                    p = 1.0
                else:
                    frac = (t - q[i, j, low - 1]) / (q[i, j, low] - q[i, j, low - 1])
                    p = levels[low - 1] + frac * (levels[low] - levels[low - 1])
                cdf[i, h, j] = p
    return cdf


@njit
def pit(q, levels, truth):
    p = np.empty_like(truth, dtype=np.float64)
    for i, j in np.ndindex(truth.shape):
        p[i, j] = np.interp(truth[i, j], q[i, j], levels)
    return p


@njit
def pava(x):
    means = np.empty(T)
    size = np.empty(T, dtype=np.int64)
    y = np.empty_like(x)
    for i in range(len(x)):
        h = 0
        for j in range(T):
            means[h], size[h] = x[i, j], 1
            while h > 0 and means[h - 1] > means[h]:
                n = size[h - 1] + size[h]
                means[h - 1] = (means[h - 1] * size[h - 1] + means[h] * size[h]) / n
                size[h - 1] = n
                h -= 1
            h += 1
        k = 0
        for j in range(h):
            for _ in range(size[j]):
                y[i, k] = min(1.0, max(0.0, means[j]))
                k += 1
    return y


def constrain(f0, A, b, reg=0.025):
    """Ridge correction to the CDF then Euclidean projection onto nondecreasing CDFs."""
    A, b = np.array(A), np.stack(b, axis=-1)
    w = np.linalg.solve(A @ A.T + reg * np.eye(len(A)), A)
    f = f0 + (b - f0 @ A.T) @ w
    return pava(f.reshape(-1, T)).reshape(f.shape)


def poisson_binomial(c):
    f = np.zeros((*c.shape[:-1], T + 1))
    f[..., 0] = 1.0
    for j in range(T):
        p = c[..., j, None]
        f[..., 1 : j + 2] = p * f[..., 1 : j + 2] + (1.0 - p) * f[..., : j + 1]
        f[..., 0:1] *= p
    return f[..., :-1].cumsum(axis=-1)


def emp(z):
    m, h = z.shape[:2]
    off = (T + 1) * np.arange(m * h).reshape(m, h, 1)
    bins = np.bincount((z + off).ravel(), minlength=(T + 1) * m * h).reshape(m, h, T + 1)
    return bins[..., :-1].cumsum(axis=-1) / z.shape[-1]


def rank(x):
    return (np.argsort(np.argsort(x, axis=1), axis=1) + 0.5) / x.shape[1]


def query(c, sh, a, al, u, masks, sizes):
    """For uniform m-subsets, P(max<=u) = E[C(T-K,m)/C(T,m)], K = count above u.
    P(min<=u) = 1 - E[C(K,m)/C(T,m)]. Sum by parts to work on count CDFs.
    Use empirical path predictions on the same masks as a control variate for finite mask noise.
    """
    prob = inv(a.reshape(len(a), -1, len(al)), al, u).reshape(len(a), len(QS), -1, 2)
    A = [np.ones(T) / T]  # 1 - E[K]/T
    raw = [c.mean(-1)]
    fsh = emp(sh.sum(-1))
    adjusted = [raw[0]]
    for m in [T, 3, 6, 12]:
        chosen = sizes == m
        pred = prob[:, :, chosen, :].mean(-2)
        w = np.diff(comb(np.arange(T + 1), m) / comb(T, m))
        rows = np.stack((w[::-1], w))
        A.extend(rows)
        raw.extend([pred[..., 0], pred[..., 1]])
        correction = np.zeros_like(pred)
        if m < T:
            for mask in masks[chosen]:
                count = sh[..., mask].sum(-1)
                correction[..., 0] += (count == 0).mean(-1)
                correction[..., 1] += (count < m).mean(-1)
            correction = fsh @ rows.T - correction / chosen.sum()
        adj = pred + correction
        adjusted.extend([adj[..., 0], adj[..., 1]])
    return A, raw, adjusted


def evaluate_batch(idx, q, obs, ag, levels, al, masks, sizes, donors, pits, rho, rng):
    # Every donor day, including the last one, is complete by the forecast issue.
    hist = obs[donors].reshape(len(idx), -1)
    u = np.quantile(hist, QS, axis=1).T
    c = inv(q[idx], levels, u)
    truth = (obs[idx, None, :] > u[..., None]).sum(-1)
    target = np.arange(T) >= truth[..., None]
    sh = rank(pits[donors] + 1e-6 * rng.random(donors.shape + (T,)))[:, None] > c[:, :, None]
    fsh = emp(sh.sum(-1))
    fco = np.sort(c, axis=-1)
    find = poisson_binomial(c)
    A, b, adj = query(c, sh, ag, al, u, masks, sizes)
    scores = {}

    def score(key, f):
        assert (
            f.shape == target.shape
            and np.isfinite(f).all()
            and (np.diff(f, axis=-1) >= -1e-8).all()
        )
        scores[key] = ((f - target) ** 2).mean(-1)

    score("history_rank", fsh)
    score("independent", find)
    score("comonotone", fco)
    score("endpoint", constrain(fsh, A[:3], b[:3]))
    score("raw", constrain(fsh, A, b))
    score("adjusted", constrain(fsh, A, adj))
    # No error archive needed for these two priors.
    score("raw_independent", constrain(find, A, b))
    score("raw_comonotone", constrain(fco, A, b))
    if rho is not None:
        # Cached AR(1) parameters fitted to non-held mask outputs only. Draw larger ensembles.
        x = rng.standard_normal((len(idx), 256, T))
        prior = rho[idx, None]
        sd = np.sqrt(1 - prior**2)
        for t in range(1, T):
            x[:, :, t] = prior * x[:, :, t - 1] + sd * x[:, :, t]
        far = emp((rank(x)[:, None] > c[:, :, None]).sum(-1))
        score("implied_ar", far)
        score("ar_endpoint", constrain(far, A[:3], b[:3]))
        score("ar_raw", constrain(far, A, b))
        score("ar_adjusted", constrain(far, A, adj))
    return scores


def report(scores, cases, tag):
    trust = pd.read_csv(V2 / "roster.csv").set_index("j").trust
    g, gt = pd.factorize(cases.j.map(trust))
    assert min(g) >= 0
    d, dt = pd.factorize((cases.day - cases.day.min()).dt.days // 14)
    z = g * len(dt) + d
    rng = np.random.default_rng(7129)
    weights = (
        rng.multinomial(len(gt), np.ones(len(gt)) / len(gt), size=2000)[:, :, None]
        * rng.multinomial(len(dt), np.ones(len(dt)) / len(dt), size=2000)[:, None, :]
    ).reshape(2000, -1)

    def estimates(x):
        all_scores = np.column_stack((x, x.mean(1)))
        sums = np.zeros((weights.shape[1], len(QS) + 1))
        np.add.at(sums, z, all_scores)
        return all_scores.mean(0), weights @ sums

    refs = ["history_rank", "endpoint"] + (
        ["implied_ar", "ar_endpoint"] if "implied_ar" in scores else []
    )
    rows = []
    for name, x in scores.items():
        avg, samples = estimates(x)
        for ref in refs:
            base, base_samples = estimates(scores[ref])
            gain = 100 * (1 - avg / base)
            lo, hi = np.quantile(100 * (1 - samples / base_samples), [0.025, 0.975], axis=0)
            for i, lev in enumerate([*QS, "all"]):
                rows.append(
                    dict(
                        method=name,
                        ref=ref,
                        level=lev,
                        cases=len(cases),
                        sites=cases.j.nunique(),
                        trusts=len(gt),
                        periods=len(dt),
                        crps=avg[i],
                        gain=gain[i],
                        lo=lo[i],
                        hi=hi[i],
                    )
                )
    out = pd.DataFrame(rows)
    print(
        out[out.ref.eq("history_rank")]
        .pivot(index="method", columns="level", values="crps")
        .round(5)
    )
    print(
        out[out.level.eq("all") & out.ref.eq("history_rank")][["method", "gain", "lo", "hi"]].round(
            3
        )
    )
    DEST.mkdir(exist_ok=True)
    out.to_csv(DEST / (tag + ".csv"), index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="base", choices=["base", "large"])
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    name = f"{args.model}_c8192_test"
    root = OUT / "cache" / name
    c = pd.read_parquet(root / "cases.parquet")
    meta = pd.read_csv(root / "masks.csv")
    keep = meta.kind.eq("held_scatter") | meta["size"].eq(T)
    masks = np.load(root / "masks.npy")[keep]
    sizes = meta["size"].to_numpy()[keep]
    levels = np.load(root / "levels.npy")
    al = np.load(root / "agg_levels.npy")
    with np.load(V2 / "panel.npz") as data:
        obs = data["y"][c["first"].to_numpy()[:, None] + np.arange(T), c.j.to_numpy()[:, None]]
    full = np.isfinite(obs).all(1)
    donors = {}
    first, last = c["first"].to_numpy(), c["last"].to_numpy()
    for _, g in c.loc[full].groupby("j"):
        idx = g.sort_values("first").index.to_numpy()
        end = first[idx] + T - 1
        for i, k in zip(idx, np.searchsorted(end, last[idx], side="right"), strict=True):
            if k >= N:
                donors[i] = idx[k - N : k]
    idx = np.array(sorted(donors))
    if args.limit > 0:
        idx = idx[np.linspace(0, len(idx) - 1, args.limit).astype(int)]
    print(len(idx), "eligible", flush=True)
    rho = None
    path = OUT / f"scores_{name}_full.parquet"
    if path.exists():
        r = pd.read_parquet(path, columns=["case", "method", "implied"])
        rho = r[r.method.eq("_rho")].set_index("case").implied.reindex(c.index).to_numpy()
        assert np.isfinite(rho[idx]).all()
    q = np.empty((len(c), T, len(levels)), dtype=np.float32)
    ag = np.empty((len(idx), len(masks), 2, len(al)), dtype=np.float32)
    at = 0
    for p in sorted(root.glob("part_*.npz")):
        lo = int(p.stem.split("_")[1])
        assert at == lo
        with np.load(p) as data:
            block = data["q"]
            at = lo + len(block)
            q[lo:at] = block
            f = (idx >= lo) & (idx < at)
            if np.any(f):
                ag[f] = data["agg"][idx[f] - lo][:, keep, 1:, :]
    assert at == len(c)
    pits = pit(q, levels, obs)
    rng = np.random.default_rng(732)
    out = {}
    for s in range(0, len(idx), 256):
        a = idx[s : s + 256]
        d = np.stack([donors[i] for i in a])
        assert np.all(first[d] + T - 1 <= last[a, None])
        batch = evaluate_batch(
            a, q, obs, ag[s : s + 256], levels, al, masks, sizes, d, pits, rho, rng
        )
        for k, v in batch.items():
            out.setdefault(k, []).append(v)
        if s % 4096 == 0:
            print(s, "done", flush=True)
    report(
        {k: np.concatenate(v) for k, v in out.items()},
        c.iloc[idx],
        name + ("_sample" if args.limit else ""),
    )


if __name__ == "__main__":
    main()
