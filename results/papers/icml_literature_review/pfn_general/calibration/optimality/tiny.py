"""A small exact solution on matched, four-member subsets of real forecasts."""

from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from certificate import lower, objective, pairwise, prices
from run import assign, exact, hospital, public, quantiles


def dp(x, q, lam=4.0):
    b, n, t = x.shape
    assert n <= 5
    perm = np.array(list(permutations(range(n))))
    s = q[:, perm, 0] - x[:, None, :, 0]
    prev = (s * s).sum(-1)
    for k in range(1, t):
        r = q[:, perm, k] - x[:, None, :, k]
        # All previous states compete for each of the current n! permutations.
        r2 = (r * r).sum(-1)
        c = (s * s).sum(-1)[:, None, :] + r2[:, :, None] - 2 * r @ s.transpose(0, 2, 1)
        prev = (prev[:, None, :] + lam * c).min(-1) + r2
        s = r
    return prev.min(-1)


def calc(g):
    idx = g["subset"]
    n = 4
    rng = np.random.default_rng(411)
    x = g["path"][:, rng.permutation(g["path"].shape[1])[:n]]
    q = quantiles(g["q"][idx], n)[:, :, : x.shape[-1]]
    rank = assign(x, q)
    base = exact(x, q)
    pair = pairwise(x, base, sweeps=2)
    opt = dp(x, q)
    fast = lower(x, q, pair)[64]
    best = np.maximum(fast, prices(x, q, sweeps=12)[:, -1])
    assert np.all(best <= opt + 1.0e-7 * np.maximum(1, opt))
    assert np.all(opt > 0)
    out = {}
    for k, p in [("ranks", rank), ("base", base), ("pair", pair)]:
        cost = objective(x, p)
        np.testing.assert_array_less(opt, cost + 1.0e-7 * np.maximum(1, cost))
        out[k] = 100 * (1 - opt / cost)
    out["relax"] = 100 * (1 - best / opt)
    return pd.DataFrame(out)


if __name__ == "__main__":
    rows = []
    for src in [public, hospital]:
        a = pd.concat([calc(g) for g in src()])
        r = dict(dataset=src.__name__, cases=len(a))
        for k in a.columns:
            r[k + "_median"] = a[k].median()
            r[k + "_p90"] = a[k].quantile(0.90)
            r[k + "_hits"] = (a[k] < 1.0e-5).sum()
        print(r, flush=True)
        rows.append(r)
    pd.DataFrame(rows).to_csv(
        Path(__file__).with_name("tiny.csv"), index=False, float_format="%.7f"
    )
