"""Smallest probability of a violation over all couplings of adjacent span distributions."""

import sys

import numpy as np
import pandas as pd
import torch
from data import LOCAL, OUT, load
from fit import predict
from peak_spans import STEP, B, H, T, gap
from score import SEEDS


def deficit(diff):
    # diff[..., length - 1, start] = later minus earlier probability.
    h, t = diff.shape[-2:]
    v = np.zeros(diff.shape[:-2] + (h + 1,))
    prefix = np.cumsum(diff, axis=-2, dtype=np.float64)
    for i in range(t - 1, -1, -1):
        m = min(h, t - i)
        later = np.maximum.accumulate(v[..., ::-1], axis=-1)[..., ::-1]
        v[..., 0] = later[..., 0]
        v[..., 1 : m + 1] = later[..., :m] + prefix[..., :m, i]
        v[..., m + 1 :] = -np.inf
    return v.max(-1)


def verify():
    from itertools import product

    from scipy.optimize import linprog

    rng = np.random.default_rng(413)
    for t in range(2, 7):
        for h in range(1, t):
            intervals = [(i, i + k - 1) for k in range(1, h + 1) for i in range(t - k + 1)]
            intervals.append((0, t - 1))
            n = len(intervals)
            cost = np.array(
                [float(i < left or j > r) for (i, j), (left, r) in product(intervals, repeat=2)]
            )
            A = np.vstack((np.repeat(np.eye(n), n, axis=1), np.tile(np.eye(n), (1, n))))
            for _trial in range(4):
                p, q = rng.dirichlet(np.ones(n), 2)
                vals = np.zeros((h, t))
                for (i, j), val in zip(intervals[:-1], (q - p)[:-1], strict=True):
                    vals[j - i, i] = val
                ans = linprog(cost, A_eq=A, b_eq=np.r_[p, q], method="highs")
                assert ans.success
                np.testing.assert_allclose(ans.fun, deficit(vals), atol=1.0e-9)
    v = np.zeros((2, 4))
    v[0, [1, 3]] = -0.5
    v[1, [0, 1]] = 0.5
    assert deficit(v) == 0.5
    print(
        "60 minimum cost transport problems and the four-time counterexample verified.", flush=True
    )


def histlaw(paths):
    # Invert the average containment probabilities. Work in four independent bands.
    n = len(paths)
    prob = np.zeros((n, B, H, T))
    prev = np.zeros((n, B, T + 2))
    before = prev.copy()
    for k in range(1, H + 1):
        curr = np.zeros_like(prev)
        g = gap(paths, k) / STEP
        width = T - k + 1
        for b in range(B):
            curr[:, b, :width] = np.clip(g - b, 0, 1).mean(1)
        prob[:, :, k - 1, :width] = (
            curr[:, :, :width]
            - prev[:, :, :width]
            - prev[:, :, 1 : width + 1]
            + before[:, :, 1 : width + 1]
        )
        before, prev = prev, curr
    assert prob.min() > -1.0e-8 and prob.sum((2, 3)).max() < 1.0000001
    return prob


def report(d):
    x = load(d, "test", "x")
    meta = pd.read_csv(LOCAL / d / "test" / "index.csv")
    paths = load(d, "test", "daily")
    hist = []
    for i in range(0, len(paths), 256):
        a = histlaw(paths[i : i + 256])
        hist.append(np.diff(a, axis=1))
    hist = np.concatenate(hist)
    assert np.max(deficit(hist)) < 1e-6
    rows = []
    for kind in ["nested", "separate"]:
        for seed in SEEDS:
            p = predict(d, kind, seed, 100, x)
            p = p.astype("float64")
            p /= p.sum(2, keepdims=True)
            diff = np.diff(p[:, :, :-1].reshape(-1, B, H, T), axis=1)
            for tag, w in [("alone", diff), ("mix", (diff + hist) / 2)]:
                per = deficit(w)
                z = per.max(1)
                if kind == "nested":
                    assert z.max() < 1.0e-5
                stat = (
                    pd.DataFrame(
                        dict(
                            mean_adjacent=100 * per.mean(1),
                            mean=100 * z,
                            over1=100 * (z > 0.01),
                            over5=100 * (z > 0.05),
                            over10=100 * (z > 0.1),
                        )
                    )
                    .groupby(meta.j)
                    .mean()
                    .mean()
                )
                rows.append(dict(domain=d, model=kind, seed=seed, variant=tag, **stat.to_dict()))
            del p, diff
    f = pd.DataFrame(rows)
    f.to_csv(OUT / (d + "_compatibility.csv"), index=False)
    print(
        d, f.groupby(["model", "variant"]).mean(numeric_only=True).round(5).to_string(), flush=True
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    verify()
    for d in sys.argv[1:]:
        report(d)
