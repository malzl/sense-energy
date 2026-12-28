"""Previous-day forecasts of one day of imports. Returns no identifiers to the reporting code."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4] / "results/experiments"
CACHE = ROOT / "icml_scout/tomography/cache"
V2 = ROOT / "hospital_forecast_v2"


def read(trust=False):
    d = CACHE / ("base_c8192_test_trust" if trust else "base_c8192_test")
    c = pd.read_parquet(d / "cases.parquet")
    metadata = pd.read_csv(d / "masks.csv")
    ids = np.flatnonzero(
        (metadata.kind == "window") & (metadata["size"] == 8) & (metadata.start % 8 == 0)
    )
    idx = np.r_[np.flatnonzero(metadata["size"] == 48), ids]
    np.testing.assert_equal(
        np.load(d / "masks.npy")[idx[1:]], np.repeat(np.eye(6, dtype=bool), 8, axis=1)
    )
    # Piecewise-linear integral, constant outside the first and last quantiles.
    q = np.load(d / "agg_levels.npy").astype(float)
    weight = np.diff(np.r_[0, (q[:-1] + q[1:]) * 0.5, 1.0])
    f = np.full((len(c), 7), np.nan)
    for path in sorted(d.glob("part_*.npz")):
        start = int(path.stem.split("_")[-1])
        with np.load(path) as a:
            val = a["agg"][:, idx, 0].astype(float) @ weight
        f[start : start + len(val)] = val
    assert np.isfinite(f).all()
    return c, f


def windows(group):
    # At local 16:30, a whole issue day cannot be used as an earlier error.
    start = group["first"].to_numpy()
    last = group["last"].to_numpy()
    assert np.all(np.diff(start) > 0) and np.all(start - last == 16)
    n = np.searchsorted(start + 47, last, side="right")
    targets = np.flatnonzero(n >= 32)
    pos = n[targets, None] + np.arange(-32, 0)
    assert (start[pos] + 47 <= last[targets, None]).all() and len(targets) > 0
    return np.c_[pos, targets]


def batches():
    sites, forecasts = read()
    trusts, ft = read(True)
    ro = pd.read_csv(V2 / "roster.csv").set_index("j")
    with np.load(V2 / "panel.npz") as data:
        raw = data["y"]
        clock = data["clock_change"][::48]
    obs = raw[
        sites["first"].to_numpy()[:, None] + np.arange(48), sites.j.to_numpy()[:, None]
    ].astype(float)
    blocks = obs.reshape(len(sites), 6, 8).sum(-1)
    records = np.c_[obs.sum(-1), blocks]
    days = sites[sites.clock_change].day
    sites = sites.loc[(sites.observed == 48) & ~sites.clock_change]
    loc = {(r.j, r.day): r.Index for r in sites.itertuples()}
    for j, g in trusts[~trusts.day.isin(days)].groupby("j"):
        g = g.sort_values("day")
        idx = windows(g)
        members = g.members.iloc[0]
        ids = np.array([[loc[k, r.day] for k in members] for r in g.itertuples()])
        assert (g.members.map(tuple) == tuple(members)).all()
        f = np.c_[ft[g.index, 0], forecasts[ids, 0]]
        y = records[ids, 0]
        y = np.c_[y.sum(-1), y]
        s = ro.loc[members, "scale_kwh"].to_numpy() * 48
        support = np.broadcast_to(np.r_[s.sum(), s], (len(idx), len(s) + 1))
        yield "SENSE trusts", str(j), str(j), f[idx], y[idx], support
        # Two sensitivity checks with different forecasters by level. Every
        # seasonal forecast uses the latest fully observed matching weekday.
        days0 = g["first"].to_numpy() // 48
        values = raw.reshape(-1, 48, raw.shape[-1])[:, :, members].sum(1, dtype=float)
        usable = np.isfinite(values).all(1) & ~clock
        donors = np.array([v - 7 - 7 * np.flatnonzero(usable[v - 7 :: -7])[0] for v in days0])
        assert (donors * 48 + 47 <= g["last"].to_numpy()).all()
        naive = values[donors]
        yield "Seasonal total", str(j), str(j), np.c_[naive.sum(1), f[:, 1:]][idx], y[idx], support
        yield "Seasonal sites", str(j), str(j), np.c_[f[:, 0], naive][idx], y[idx], support
    for j, g in sites.groupby("j"):
        g = g.sort_values("day")
        idx = g.index.to_numpy()[windows(g)]
        support = np.broadcast_to(
            ro.loc[j, "scale_kwh"] * np.r_[48, np.repeat(8, 6)], (len(idx), 7)
        )
        yield "SENSE time", str(j), ro.loc[j, "trust"], forecasts[idx], records[idx], support
