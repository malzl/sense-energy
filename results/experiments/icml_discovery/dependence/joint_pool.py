"""Fit CRPS pools of fixed-margin 28-member laws. Write aggregate results only."""

# ruff: noqa: E402
# Restrict every numeric library before import.
import os

for t in ("OPENBLAS", "OMP", "MKL", "NUMEXPR", "NUMBA"):
    os.environ[t + "_NUM_THREADS"] = "1"
os.environ["SPANS_SLOTS"] = "48"
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import ndtri
from torch import nn

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "icml_spans"
sys.path.insert(0, str(BASE))
from data import LOCAL, load
from temporal_selection import configure, fit_indices, split
from temporal_test import comparisons

TASKS = (
    "nhs",
    "electricity",
    "redset",
    "fev_entsoe_15T",
    "fev_redset_15T",
    "fev_redset_1H",
    "fev_solar_with_weather_15T",
    "fev_solar_with_weather_1H",
)
KEYS = ("peak", "total", "ramp")
PATS = (
    "history",
    "levels",
    "comonotone",
    "independent",
    "gaussian",
    "blocks",
    "common",
    "smooth",
    "centred",
)
M = 28
GRID = (np.arange(M) + 0.5) / M
Z = ndtri(GRID)


def targets(a):
    return np.stack((a.max(-1), a.mean(-1), np.abs(np.diff(a, axis=-1)).max(-1)), axis=-1)


def crps(ens, y):
    # Last dimension indexes the equally weighted members
    m = ens.shape[-1]
    result = (
        np.abs(ens - y[..., None]).mean(-1)
        - (np.sort(ens, axis=-1) @ (2 * np.arange(m) + 1 - m)) / m**2
    )
    assert np.min(result) > -1e-10
    return result


def gather(a, order):
    return np.take_along_axis(a, order, axis=1)


def ranks(a):
    return a.argsort(1, kind="stable").argsort(1)


def candidates(hist, other, rng):
    # All rearrangements keep exactly the same 28 values per interval.
    # Stable ties preserve observed equality. Each proposal is a whole path.
    s = np.sort(hist, axis=1)
    n, m, t = s.shape
    orders = ranks(hist)
    latent = Z[orders]
    eye = np.broadcast_to(np.arange(m)[None, :, None], s.shape)
    yield hist
    yield gather(s, ranks(other))
    yield s
    yield gather(s, rng.permuted(eye, axis=1))
    noise = rng.normal(size=(n, m, m))
    yield gather(s, ranks(noise @ latent))
    order = rng.permuted(eye[:, :, : t // 4], axis=1)
    yield gather(hist, np.repeat(order, 4, axis=2))
    yield gather(s, ranks(latent + 1.5 * rng.normal(size=(n, m, 1))))
    pad = np.pad(latent, ((0, 0), (0, 0), (1, 1)), mode="edge")
    yield gather(s, ranks(0.5 * pad[:, :, :-2] + pad[:, :, 1:-1] + 0.5 * pad[:, :, 2:]))
    yield gather(s, ranks(latent - latent.mean(-1, keepdims=True)))


@numba.njit
def grams(a, y):
    """a[i,k,j,r] sorted scenarios. Q_ab=E|Xa-y|/2+E|Xb-y|/2-E|Xa-Xb|/2.
    Exact CRPS of a discrete mixture = w.T @ Q @ w for unit sum weights.
    Evaluate all pair distances by a two-sample scan after sorting.
    """
    n, h, p, m = a.shape
    Q = np.empty((n, h, p, p))
    for i in range(n):
        for k in range(h):
            ae = np.empty(p)
            for u in range(p):
                total = 0.0
                for j in range(m):
                    total += abs(a[i, k, u, j] - y[i, k])
                ae[u] = total / m
            for u in range(p):
                for v in range(u + 1):
                    j = 0
                    corr = 0.0
                    dist = 0.0
                    for r in range(m):
                        x = a[i, k, u, r]
                        while j < m and a[i, k, v, j] <= x:
                            corr += a[i, k, v, j]
                            j += 1
                        dist += (2 * j - m) * x - 2 * corr
                    for r in range(m):
                        dist += m * a[i, k, v, r]
                    f = 0.5 * (ae[u] + ae[v] - dist / (m * m))
                    Q[i, k, u, v] = f
                    Q[i, k, v, u] = f
    return Q


def dataset(task, part, ix, meta):
    hist, alt, y = (load(task, part, z) for z in ("daily", "alt", "y"))
    blocks = []
    rng = np.random.default_rng(413 if part == "train" else 1709)
    for start in range(0, len(ix), 256):
        pos = ix[start : start + 256]
        h = hist[pos]
        t = targets(y[pos])
        columns = []
        for c in candidates(h, alt[pos], rng):
            if start == 0:
                np.testing.assert_array_equal(np.sort(c, axis=1), np.sort(h, axis=1))
            columns.append(targets(c))
        a = np.ascontiguousarray(np.stack(columns, axis=1).transpose(0, 3, 1, 2))
        a.sort(axis=-1)
        avg = h.mean(1)
        std = h.std(1)
        feat = [targets(avg), targets(std), np.column_stack([std.mean(1), std.min(1), avg.min(1)])]
        for x in (h, alt[pos]):
            func = targets(x)
            feat.extend((func.mean(1), func.std(1)))
        feat.extend((a.mean(-1).reshape(len(h), -1), a.std(-1).reshape(len(h), -1)))
        blocks.append((a, t, np.column_stack(feat)))
    a, t, x = [np.concatenate(z) for z in zip(*blocks, strict=True)]
    x = np.column_stack([np.log1p(x), np.eye(7)[meta.week.to_numpy()]])
    Q = grams(a, t)
    np.testing.assert_allclose(
        Q.diagonal(axis1=-2, axis2=-1), crps(a, t[:, :, None]), atol=1.0e-10, rtol=0.0
    )
    # Validate direct equal-weight concatenation as an independent CRPS check.
    equal = a[:100].reshape(len(a[:100]), len(KEYS), -1)
    np.testing.assert_allclose(Q[:100].mean((2, 3)), crps(equal, t[:100]), atol=1.0e-10, rtol=0.0)
    return a, t, x, Q


def mass(meta):
    _, ii, cnt = np.unique(meta.j.to_numpy(), return_inverse=True, return_counts=True)
    return 1 / (len(cnt) * cnt[ii])


def solve(q):
    p = q.shape[-1]
    ans = minimize(
        lambda x: x @ q @ x,
        np.ones(p) / p,
        jac=lambda x: 2 * q @ x,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * p,
        constraints=[dict(type="eq", fun=lambda x: x.sum() - 1, jac=lambda x: np.ones_like(x))],
        options={"ftol": 1.0e-13, "maxiter": 250},
    )
    assert ans.success, ans.message
    return ans.x


def network(x, xt, mat, m, seed):
    torch.manual_seed(seed)
    norm = x.std(0).clip(0.01)
    mu = x.mean(0)

    def normed(z):
        return torch.tensor(((z - mu) / norm).clip(-5.0, 5.0), dtype=torch.float32)

    xx = normed(x)
    Q = torch.tensor(mat * m[:, None, None], dtype=torch.float32)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 24),
        nn.Tanh(),
        nn.Dropout(0.2),
        nn.Linear(24, len(PATS)),
        nn.Softmax(dim=-1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.025, weight_decay=0.03)
    for _ in range(100):
        v = net(xx)
        loss = (v.unsqueeze(1) @ Q @ v.unsqueeze(2)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    with torch.inference_mode():
        pred = net(normed(xt)).double().numpy()
    return pred / pred.sum(1, keepdims=True)


def empirical(a, t, b, train, test):
    # Standardised forecast errors. Quantiles at 28 midpoint levels.
    def parts(v):
        center = np.median(v, axis=-1)
        scale = np.maximum(v.std(-1), np.maximum(0.05 * center, 0.01))
        return center, scale

    x, s = parts(a)
    x1, s1 = parts(b)
    errors = (t - x) / s
    glob = np.quantile(errors, GRID, axis=0).T
    out = np.broadcast_to(glob, b.shape).copy()
    for j in np.unique(test.j):
        match = train.j.to_numpy() == j
        if not match.any():
            continue
        w = match.sum() / (match.sum() + 40.0)
        site = np.quantile(errors[match], GRID, axis=0).T
        out[test.j.to_numpy() == j] = (1.0 - w) * glob + w * site
    return [np.maximum(0.0, x1[:, :, None] + s1[:, :, None] * z) for z in (glob, out)]


def report(task, scores, test, scale, suffix):
    # Reuse the paired 14-day / cluster bootstrap of temporal_test.
    records = {}
    labels = {
        "empirical_site": "alternative",
        "pool": "fixed",
        "adaptive": "direct",
        "rank_cal": "separate",
        "rank_net": "nested",
        "affine_net": "rank_choice",
        "equal": "hindsight",
    }
    back = {v: k for k, v in labels.items()}
    for name, val in scores.items():
        name = labels.get(name, name)
        records[name] = {key: 100 * val[:, k] for k, key in enumerate(KEYS)}
        records[name]["scaled_mean"] = (val / scale).mean(1)
    out = comparisons(task, test, records, 14).replace({"method": back, "ref": back})
    out["skill"] = 100 * (1 - out["mean"] / out["ref_mean"])
    out.to_csv(HERE / (task + "_" + suffix + ".csv"), index=False)
    print(
        task,
        "CRPS reduction % vs history",
        out.query('ref=="history"')
        .pivot(index="method", columns="metric", values="skill")
        .round(3)
        .to_string(),
        flush=True,
    )


def inputs(task):
    meta, _, _ = split(task)
    allowed = fit_indices(task, meta)
    train = meta.iloc[allowed].reset_index(drop=True)
    test = pd.read_csv(LOCAL / task / "test/index.csv")
    offset = 365 if task == "nhs" else 0
    assert train.day.max() <= test.day.min() + offset - (1 if task.startswith("fev_") else 2)
    a, t, x, Q = dataset(task, "train", allowed, train)
    b, z, x1, R = dataset(task, "test", np.arange(len(test)), test)
    return train, test, a, t, x, Q, b, z, x1, R


def fit(task):
    configure()
    train, test, a, t, x, Q, b, z, x1, R = inputs(task)
    m = mass(train)
    G = np.einsum("i,ihjk->hjk", m, Q)
    scale = G[:, 0, 0]
    gram = (Q / scale[None, :, None, None]).mean(1)
    ag = (G / scale[:, None, None]).mean(0)
    wk = solve(ag)
    individual = np.stack([solve(q / s) for q, s in zip(G, scale, strict=True)])
    conditional = np.mean([network(x, x1, gram, m, seed) for seed in (413, 103, 1709)], axis=0)
    assert np.min(conditional) >= 0
    np.testing.assert_allclose(conditional.sum(1), 1.0, atol=1e-10, rtol=0)
    scores = {name: R[:, :, j, j] for j, name in enumerate(PATS)}
    scores["pool"] = np.einsum("j,ihjk,k->ih", wk, R, wk)
    scores["specific"] = np.einsum("hj,ihjk,hk->ih", individual, R, individual)
    scores["adaptive"] = np.einsum("ij,ihjk,ik->ih", conditional, R, conditional)
    for name, emp in zip(
        ("empirical", "empirical_site"),
        empirical(a[:, :, 0], t, b[:, :, 0], train, test),
        strict=True,
    ):
        scores[name] = crps(emp, z)
    from scalar import benchmark

    scores.update(benchmark(x, x1, a[:, :, 0], t, b[:, :, 0], z, scale, m, crps))
    scores["equal"] = R.mean((2, 3))
    scores["top_choice"] = np.take_along_axis(
        R.diagonal(axis1=-2, axis2=-1), conditional.argmax(1)[:, None, None], axis=2
    ).squeeze(-1)
    rows = []
    for name, w in [
        ("pool", wk),
        ("adaptive_test_mean", conditional.mean(0)),
        *zip(KEYS, individual, strict=True),
    ]:
        rows.append(dict(task=task, method=name, **dict(zip(PATS, w, strict=True))))
    tab = pd.DataFrame(rows)
    tab["train"] = len(train)
    tab["test"] = len(test)
    tab.to_csv(HERE / (task + "_weights.csv"), index=False)
    print(task, tab.round(2).to_string(index=False), flush=True)
    report(task, scores, test, scale, "dependence")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        fit(sys.argv[1])
    else:

        def worker(task):
            subprocess.run([sys.executable, "-Bu", __file__, task], check=True)

        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(worker, TASKS))
