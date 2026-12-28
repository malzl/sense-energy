"""Public covariates in fev-bench. Extra evaluation dates and pooled fits are a separate experiment."""

import numpy as np
import pyarrow.parquet as pq
from data import FEV, finish, synthetic

EPF = ["epf_be", "epf_de", "epf_fr", "epf_np", "epf_pjm"]


def read(name):
    return pq.read_table(next((FEV / name).glob("*.parquet")))


def public(name, seed):
    rng = np.random.default_rng(83298)
    if name == "epf":
        # Load forecasts first, alternative generation or zonal forecasts second.
        src = []
        for market in EPF:
            f = read(market)
            ts = np.array(f["timestamp"][0].as_py(), dtype="datetime64[h]")
            assert (
                np.all(np.diff(ts) == np.timedelta64(1, "h")) and int(ts[0].astype(int)) % 24 == 0
            )
            load = next(
                k
                for k in f.schema.names
                if k in ["System load forecast", "Ampirion Load Forecast", "Grid load forecast"]
            )
            other = next(k for k in f.schema.names[3:] if k != load)
            src.append([f[k][0].values.to_numpy() for k in ("target", load, other)])
        y, real, alt = np.stack(src, axis=1)
        ctx = 168
        H = 24
        lag = 28 * 24
        test = 365
        off = 24
        train_k = 168
        hold_k = 40
        group = np.arange(len(y))
    elif name == "store":
        # Keep stores with all daily observations. Future customer counts are excluded.
        f = read("rossmann/1D")

        def var(k):
            return np.stack([s.values.to_numpy(zero_copy_only=False) for s in f[k]])

        y, real, alt = map(var, ("Sales", "Promo", "SchoolHoliday"))
        keep = np.isfinite(y).all(1)
        y, real, alt = [x[keep] for x in (y, real, alt)]
        assert len(y) == 934
        ctx = 56
        H = 48
        lag = 28
        test = 10
        off = 1
        train_k = 3
        hold_k = 1
        group = np.arange(len(y))
    else:
        raise ValueError(name)
    cut = y.shape[1] - test * H
    scale = np.abs(y[:, :cut]).mean(1)
    assert np.isfinite(scale).all() and scale.min() > 0
    fits = []
    excl = []
    later = []
    for j in range(len(y)):
        feasible = np.arange(ctx + lag, cut - H + 1, off)
        hop = (ctx + H) // off
        grid = [feasible[k::hop] for k in range(hop)]
        good = [g for g in grid if len(g) >= train_k + hold_k]
        pool = rng.permutation(good[rng.integers(len(good))])
        fits.extend([(j, i) for i in pool[:train_k]])
        excl.extend([(j, i) for i in pool[train_k : train_k + hold_k]])
        later.extend([(j, i) for i in range(cut, y.shape[1], H)])
    site, start = np.array(fits + excl + later).T
    pos = start[:, None] + np.arange(-ctx, H)
    n = len(fits)
    nn = len(excl)
    assert np.max(pos[:n]) < np.min(start[n + nn :])
    original = real[site[:, None], pos]
    fake, redraw = synthetic(original[:n], site, seed + 965)
    new = synthetic(original[:n], site, seed + 1342)[0]
    channels = [
        y[site[:, None], pos],
        original,
        fake,
        redraw,
        real[site[:, None], pos - lag],
        np.zeros_like(original),
        alt[site[:, None], pos],
        new,
    ]
    return finish(channels, ctx, n, nn, site, start // off, group[site], scale[site], seed)


if __name__ == "__main__":
    for name in ("epf", "store"):
        d = public(name, 21)
        print(
            name,
            d["X"].shape,
            np.bincount(d["fold"]),
            np.corrcoef(d["X"][:, 1:3, -24:].mean(2).T)[0, 1],
        )
