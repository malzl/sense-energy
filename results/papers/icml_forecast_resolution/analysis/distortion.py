"""Can interval assignment preserve individual increments better than ANY permutation?"""

import itertools
from concurrent.futures import ThreadPoolExecutor
from zlib import crc32

import numpy as np
import pandas as pd
from grid_theory.experiment import minimax
from intervals import relax
from operations import HERE, assign
from replication import profiles


def worst(z):
    return abs(np.diff(z, axis=-1)).max(-1)


def lower(x, q):
    # Minimise the worst increment error independently for each original path.
    # Dropping the requirement to use each quantile only once gives a lower bound.
    a = np.diff(x, axis=-1)
    v = np.zeros(x.shape[:2] + (q.shape[1],))
    for j in range(1, x.shape[2]):
        step = q[:, None, :, j] - q[:, :, None, j - 1]
        cost = abs(step[:, None] - a[:, :, j - 1, None, None])
        v = np.maximum(cost, v[..., None]).min(2)
    return v.min(2)


def test():
    r = np.random.default_rng(42)
    x = r.normal(size=(6, 4, 5))
    q = r.normal(size=(6, 3, 5))
    brute = np.full(x.shape[:2], np.inf)
    for k in itertools.product(range(3), repeat=5):
        z = q[:, list(k), np.arange(5)]
        brute = np.minimum(brute, worst(z[:, None] - x))
    np.testing.assert_allclose(lower(x, q), brute)


def compute(spec):
    meta, x, y, idx, _ = profiles.data(spec)
    n = meta["native"]
    m = 8
    z = np.sort(x, axis=1)
    midgrid = np.quantile(
        x, (np.arange(m) + 0.5) / m, method="averaged_inverted_cdf", axis=1
    ).transpose(1, 0, 2)
    edges = np.quantile(x, np.arange(m + 1) / m, method="averaged_inverted_cdf", axis=1).transpose(
        1, 0, 2
    )
    sub = np.stack(
        [
            np.random.default_rng(crc32(meta["series"].encode()) + seed).permuted(
                np.broadcast_to(np.arange(64), idx.shape), axis=1
            )[:, :m]
            for seed in range(10)
        ],
        axis=1,
    )
    orig = np.take_along_axis(x, sub.reshape(len(x), -1, 1), axis=1)
    grid = orig.reshape(-1, m, n + 1)
    updates = relax(
        grid,
        assign(grid, midgrid.repeat(10, 0)),
        edges[:, :-1].repeat(10, 0),
        edges[:, 1:].repeat(10, 0),
    )
    v = minimax(grid, updates, edges[:, :-1].repeat(10, 0), edges[:, 1:].repeat(10, 0))[0]
    r = worst(v - grid).reshape(len(x), 10, m)
    out = []
    for name, q in [("ecc", z[:, np.arange(1, m + 1) * 64 // (m + 1)]), ("rank", midgrid)]:
        d = lower(x, q)
        d = np.take_along_axis(d, sub.reshape(len(x), -1), axis=1).reshape(len(x), 10, m)
        e = worst(assign(grid, q.repeat(10, 0)) - grid).reshape(len(x), 10, m)
        assert np.all(e >= d - 1e-10)
        out.append(
            dict(
                group=meta["task"],
                series=meta["series"],
                grid=name,
                n=len(x),
                proposed=r.mean(),
                bound=d.mean(),
                rank=e.mean(),
                draws_better=(r.mean(2) < d.mean(2) - 1e-9).sum(),
                days_better=(r.mean((1, 2)) < d.mean((1, 2)) - 1e-9).sum(),
                all_draws_better=np.all(r.mean(2) < d.mean(2) - 1e-9, axis=1).sum(),
                paths_better=np.sum(r < d - 1e-9),
            )
        )
    return out


if __name__ == "__main__":
    test()
    with ThreadPoolExecutor(max_workers=4) as pool:
        a = pd.DataFrame([r for part in pool.map(compute, profiles.SERIES) for r in part])
    a.to_csv(HERE / "distortion.csv", index=False, float_format="%.11g")
    b = a.groupby(["group", "grid"]).sum(numeric_only=True)
    b["ratio"] = b.proposed / b.bound
    print(b.round(5).to_string())
