"""Score certificates on observed and archive targets, with the same ten input draws."""

from concurrent.futures import ThreadPoolExecutor
from zlib import crc32

import numpy as np
import pandas as pd
from attainable import check, floor, largest, profiles
from grid_theory.experiment import minimax
from intervals import relax
from operations import HERE, assign, crps
from repeats import error


def bound(grid, y):
    # For rank j, any feasible value is at least d_j and is an adjacent difference.
    d = floor(grid)
    a = np.abs(grid[:, None, :, 1:] - grid[:, :, None, :-1])
    v = a.reshape(len(a), -1)
    assert np.all(np.sort(largest(grid), 1) >= d - 1e-10)
    ahead = v.copy()
    ahead[v < y[:, None]] = np.inf
    behind = v.copy()
    behind[v > y[:, None]] = -np.inf
    up = np.maximum(d, ahead.min(1)[:, None])
    down = behind.max(1)[:, None]
    p = (np.arange(grid.shape[1]) + 0.5) / grid.shape[1]
    s = 2 * np.minimum(
        np.where(d <= down, (y[:, None] - down) * p, np.inf), (up - y[:, None]) * (1 - p)
    )
    assert np.all(np.isfinite(s)) and np.all(s >= 0)
    return d, s.mean(1)


def compute(spec):
    meta, x, y, idx, _ = profiles.data(spec)
    m = 8
    obs = largest(y)
    z = np.sort(x, axis=1)
    archive = largest(x)
    mid = np.quantile(archive, (np.arange(m) + 0.5) / m, method="averaged_inverted_cdf", axis=1).T
    midgrid = np.quantile(
        x, (np.arange(m) + 0.5) / m, method="averaged_inverted_cdf", axis=1
    ).transpose(1, 0, 2)
    edges = np.quantile(x, np.arange(m + 1) / m, method="averaged_inverted_cdf", axis=1).transpose(
        1, 0, 2
    )

    def score(v):
        return crps(v[..., None], obs[:, None])[:, 0], profiles.score(v, obs, archive)[1]

    ref = error(archive[..., None], obs[:, None], m)
    comp = []
    for seed in range(10):
        sub = np.random.default_rng(crc32(meta["series"].encode()) + seed).permuted(
            np.broadcast_to(np.arange(64), idx.shape), axis=1
        )
        orig = np.take_along_axis(x, sub[:, :m, None], axis=1)
        updates = relax(orig, assign(orig, midgrid), edges[:, :-1], edges[:, 1:])
        v = minimax(orig, updates, edges[:, :-1], edges[:, 1:])[0]
        comp.append(score(largest(v)))
    arr = np.array(comp)
    res = []
    for name, q in [("ecc", z[:, np.arange(1, m + 1) * 64 // (m + 1)]), ("rank", midgrid)]:
        d, minscore = bound(q, obs)
        minexcess = score(np.maximum(d, mid))[1]
        assert np.all(minscore <= score(largest(q))[0] + 1e-8)
        row = dict(
            group=meta["task"],
            series=meta["series"],
            grid=name,
            n=len(obs),
            random=ref.sum(),
            actual=arr[:, 0].sum() / 10,
            lower=minscore.sum(),
            reference=arr[:, 1].sum() / 10,
            reference_lower=minexcess.sum(),
            direct=score(mid)[1].sum(),
        )
        for j, (k, lower) in enumerate([("obs", minscore), ("archive", minexcess)]):
            row[k + "_mean"] = np.sum(arr[:, j].mean(0) < lower - 1e-9)
            row[k + "_all"] = np.sum(arr[:, j].max(0) < lower - 1e-9)
            row[k + "_draws"] = np.sum(arr[:, j] < lower - 1e-9)
        res.append(row)
    return res


if __name__ == "__main__":
    check()
    with ThreadPoolExecutor(max_workers=4) as pool:
        a = pd.DataFrame([r for part in pool.map(compute, profiles.SERIES) for r in part])
    a.to_csv(HERE / "limits.csv", index=False, float_format="%.11g")
    b = a.groupby(["group", "grid"]).sum(numeric_only=True)
    b["lower_ratio"] = b.lower / b.random
    b["observed_ratio"] = b.actual / b.random
    b["excess_ratio"] = b.reference_lower / b.direct
    print(b.round(5).to_string())
