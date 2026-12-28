"""Forecast peak distributions for unqueried 12-hour intervals. All reports aggregate."""

import os

for k in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[k] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np
import pandas as pd
import time, sys

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[4] / "results/experiments"
CACHE = EXP / "icml_scout/tomography/cache/base_c8192_test"
V2 = EXP / "hospital_forecast_v2"
N = 12
start = time.monotonic()
starts = [0, 3, 6]
training = [(u, u + n) for n in (1, 2, 4, 12) for u in range(13 - n)]
target = [(u, u + 6) for u in starts]
windows = training + target
assert not set(target).intersection(training)
i, j = np.triu_indices(14, 1)
# Node 1 is the first 2-hour block. 0 and 13 are the sentinels.
A = np.array([(i <= a) & (j > b) for a, b in windows], float)
B = np.array([(i == a).astype(float) - (j == a).astype(float) for a in range(13)])


def solve_matrix(rho, penalty, ids):
    # Minimise .5(||Af-w||^2 + penalty ||f-f0||^2) subject to Bf=b, f>=0.
    H = A[ids].T @ A[ids] + (rho + penalty) * np.eye(len(i))
    Z = np.linalg.inv(np.block([[H, B.T], [B, np.zeros((13, 13))]]))[: len(i)]
    return Z[:, : len(i)].astype("f"), Z[:, len(i)].astype("f")


def prior(F):
    # Adjacent probabilities projected into the bivariate Frechet bounds
    # yield a binary Markov chain for the exceedance indicators.
    p = F[:, :12]
    q = F[:, 12:23].clip((p[:, :-1] + p[:, 1:] - 1).clip(0), np.minimum(p[:, :-1], p[:, 1:]))
    r = np.divide(q, p[:, :-1], out=np.zeros_like(q), where=p[:, :-1] > 0)
    # P(Prior block exceeded and this block quiet)
    enter = np.concatenate([p[:, :1], p[:, 1:] - q], 1)
    # P(Prior block exceeded and this block exceeded)
    same = np.concatenate([1 - p[:, :1], 1 - p[:, :-1] - p[:, 1:] + q], 1)
    f = np.zeros((len(F), len(i)), dtype="f")
    for t in range(12):
        ids = np.flatnonzero(i == t)
        f[:, ids[0]] = same[:, t]
        keep = np.concatenate([enter[:, t : t + 1], r[:, t:]], 1).cumprod(1)
        f[:, ids[1:-1]] = keep[:, :-1] - keep[:, 1:]
        f[:, ids[-1]] = keep[:, -1]
    f[:, -1] = 1 - p[:, -1]
    return np.maximum(f, 0)


def project(F, base, ids, rho=2.0, penalty=0.1, steps=48):
    R, c = solve_matrix(rho, penalty, ids)
    fixed = (F[:, ids] @ A[ids].astype("f") + penalty * base) @ R + c
    stage = R * rho
    z = base
    u = np.zeros_like(base)
    for k in range(steps):
        x = fixed + (z - u) @ stage
        temp = x + u
        z = np.maximum(temp, 0)
        u = temp - z
    # Normalize outgoing masses by the actual mass arriving at each node.
    # Route any stranded mass straight to the terminal node.
    for a in range(13):
        incoming = 1.0 if a == 0 else z[:, j == a].sum(1, keepdims=True)
        s = np.flatnonzero(i == a)
        part = z[:, s]
        part[:, -1] += part.sum(1) == 0
        z[:, s] = part * (incoming / part.sum(1, keepdims=True))
    assert np.abs(z @ B.T.astype("f") - np.eye(13)[0]).max() < 2.0e-5
    return z


def cdf(q, u, levels):
    k = (q[:, :, None, :] <= u[:, None, :, None]).sum(3)
    ix = k.clip(1, len(levels) - 1)
    a = np.take_along_axis(q, ix - 1, axis=2)
    b = np.take_along_axis(q, ix, axis=2)
    v = levels[ix - 1] + np.divide(u[:, None, :] - a, b - a, out=np.zeros_like(a), where=b > a) * (
        levels[ix] - levels[ix - 1]
    )
    return np.where(k == 0, 0, np.where(k == len(levels), 1, v)).astype("f")


def sample():
    c = pd.read_parquet(CACHE / "cases.parquet")
    sites = pd.read_csv(V2 / "roster.csv").set_index("j")
    valid = c[c.observed.eq(48) & ~c.clock_change]
    mask = np.load(CACHE / "masks.npy")
    kk = [
        np.flatnonzero((mask == ((np.arange(48) >= 4 * a) & (np.arange(48) < 4 * b))).all(1))[0]
        for a, b in windows
    ]
    levels = np.load(CACHE / "agg_levels.npy")
    q = np.full((len(c), len(windows), len(levels)), np.nan, dtype="f")
    for f in sorted(CACHE.glob("part_*.npz")):
        a = int(f.stem.split("_")[-1])
        with np.load(f) as d:
            raw = d["agg"][:, kk, 1]
            q[a : a + len(raw)] = raw
    assert np.isfinite(q).all()
    q.sort(axis=2)
    with np.load(V2 / "panel.npz") as d:
        y = d["y"][c["first"].to_numpy()[:, None] + np.arange(48), c.j.to_numpy()[:, None]].astype(
            "f"
        )
    d = []
    for j, g in valid.groupby("j", sort=True):
        g = g.sort_values("day")
        st = g["first"].to_numpy()
        end = np.searchsorted(st + 47, g["last"].to_numpy(), side="right")
        t = np.flatnonzero(end >= 28)
        a = end[t, None] + np.arange(-28, 0)
        assert np.all((st[a] + 47) <= g["last"].to_numpy()[t, None])
        ids = g.index.to_numpy()
        scale = sites.loc[j, "scale_kwh"]
        truth = y[ids] / scale
        qj = (q[ids] / scale).astype("f")
        h = truth.reshape(len(ids), 12, 4).max(2)
        pit = np.stack(
            [cdf(qj[:, k : k + 1], h[:, k : k + 1], levels)[:, 0, 0] for k in range(12)], 1
        )
        d.append(
            (
                qj[t],
                h[t],
                pit[a],
                np.repeat(j, len(t)),
                np.repeat(sites.loc[j, "trust"], len(t)),
                (g.day.iloc[t] - pd.Timestamp("2025-06-01")).dt.days.to_numpy(),
            )
        )
    return [np.concatenate(v) for v in zip(*d)], levels


def predict(q, h, pit, levels, K=40):
    n = len(h)
    # Equal spacing informed solely by 2-hour block marginals, with a tail allowance.
    low = q[:, :12, 0].min(1)
    high = q[:, :12, -1].max(1)
    high = high + 0.1 * (high - low)
    support = low[:, None] + (high - low)[:, None] * np.linspace(0, 1, K + 1, dtype="f")
    bounds = (support[:, 1:] + support[:, :-1]) * 0.5
    F = cdf(q, bounds, levels).transpose(0, 2, 1).reshape(n * K, -1)
    Aout = A[-3:].T.astype("f")
    g = prior(F)
    assert np.abs(g @ B.T.astype("f") - np.eye(13)[0]).max() < 3.0e-5
    preds = {"Direct": F[:, -3:], "Markov": g @ Aout}
    for name, lens in [("Flow", [1, 2, 4, 12]), ("Flow without day", [1, 2, 4])]:
        ids = [k for k, (a, b) in enumerate(training) if b - a in lens]
        z = project(F, g, ids)
        preds[name] = z @ Aout
    # Exclude the full day from the second fit. Use it as another target.
    Afull = A[len(training) - 1].astype("f")
    daypred = {"Direct": F[:, len(training) - 1], "Markov": g @ Afull, "Flow": z @ Afull}

    # Assume conditional independence of two groups of four with a common pair.
    def col(a, b):
        return F[:, training.index((a, b))]

    left = np.stack([col(a, a + 4) for a in starts], 1)
    right = np.stack([col(a + 2, a + 6) for a in starts], 1)
    shared = np.stack([col(a + 2, a + 4) for a in starts], 1)
    denom = np.maximum(shared, np.maximum(left, right))
    preds["Overlap"] = np.divide(left * right, denom, out=np.zeros_like(left), where=denom > 0)
    pair = np.stack([col(a, a + 4) for a in range(0, 9, 2)], 1)
    middle = np.stack([col(a, a + 2) for a in range(2, 9, 2)], 1)
    denom = np.maximum(middle, np.maximum(pair[:, :-1], pair[:, 1:]))
    daypred["Overlap"] = pair[:, 0] * np.divide(
        pair[:, 1:], denom, out=np.zeros_like(denom), where=denom > 0
    ).prod(1)
    preds["Perfect dependence"] = np.stack([F[:, a:b].min(1) for a, b in target], 1)
    preds["Independent"] = np.stack([F[:, a:b].prod(1) for a, b in target], 1)
    ranks = (
        (pit + np.random.default_rng(42).uniform(-1e-8, 1.0e-8, size=pit.shape))
        .argsort(1)
        .argsort(1)
    )
    c = F[:, :12].reshape(n, K, 12)
    z = (ranks[:, None] + 0.5) / 28 <= c[:, :, None]
    preds["Error shuffle"] = np.stack(
        [z[:, :, :, a:b].all(3).mean(2) for a, b in target], -1
    ).reshape(n * K, -1)
    daypred["Error shuffle"] = z.all(3).mean(2).ravel()
    daypred["Perfect dependence"] = F[:, :12].min(1)
    daypred["Independent"] = F[:, :12].prod(1)
    full = score_discrete(daypred, support, h.max(1, keepdims=True))
    partial = score_discrete(preds, support, np.stack([h[:, a:b].max(1) for a, b in target], 1))
    return partial, full


def score_discrete(preds, support, truth):
    n, K = support.shape[0], support.shape[1] - 1
    dist = np.abs(truth[:, None, :] - support[:, :, None])
    result = {}
    for key, p in preds.items():
        # Rearrange each scalar CDF in the threshold dimension.
        c = np.sort(p.reshape(n, K, -1).clip(0, 1), axis=1)
        score = (
            dist[:, -1, :]
            + (c * (dist[:, :-1] - dist[:, 1:])).sum(1)
            - (c * (1 - c) * np.diff(support, axis=1)[:, :, None]).sum(1)
        )
        assert score.min() > -1.0e-5
        result[key] = score.mean(1)
    return pd.DataFrame(result)


def aggregate(df, site, trust, day):
    scores = df.groupby(site).mean().to_numpy()
    idx = list(df.columns).index("Flow")
    t = pd.factorize(trust)[0]
    rng = np.random.default_rng(619)
    w = rng.exponential(size=(1999, t.max() + 1))
    v = rng.exponential(size=(1999, day.max() // 14 + 1))
    a = np.zeros((len(w), len(df.columns)))
    weight = np.zeros((len(v), 1))
    for j in np.unique(site):
        m = site == j
        z = v[:, day[m] // 14]
        p = w[:, t[m][0], None]
        a += p * np.log((z @ df.to_numpy()[m]) / z.sum(1, keepdims=True))
        weight += p
    a /= weight
    ci = np.percentile(100 * (1 - np.exp(a[:, idx, None] - a)), [2.5, 97.5], axis=0)
    avg = np.log(scores).mean(0)
    return pd.DataFrame(
        dict(
            method=df.columns,
            cases=len(df),
            sites=len(scores),
            relative_to_direct=100 * np.exp(avg - avg[0]),
            gain_for_flow=100 * (1 - np.exp(avg[idx] - avg)),
            lo=ci[0],
            hi=ci[1],
            wins=(scores[:, idx, None] < scores).sum(0),
        )
    )


if __name__ == "__main__":
    (q, h, pit, site, trust, day), levels = sample()
    print(len(q), "loaded", time.monotonic() - start, flush=True)
    K = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    data = [[], []]
    for a in range(0, len(q), 512):
        sl = slice(a, a + 512)
        p = predict(q[sl], h[sl], pit[sl], levels, K)
        for batch, x in zip(data, p):
            batch.append(x)
        if a % 4096 == 0:
            print(a, round(time.monotonic() - start, 2), flush=True)
    tables = []
    for hours, batch in zip([12, 24], data):
        out = aggregate(pd.concat(batch, ignore_index=True), site, trust, day)
        out["hours"] = hours
        out["support"] = K + 1
        print(out.round(3).to_string(index=False))
        tables.append(out)
    pd.concat(tables, ignore_index=True).to_csv(
        HERE / ("scores.csv" if K == 40 else "check_grid.csv"), index=False, float_format="%.7f"
    )
