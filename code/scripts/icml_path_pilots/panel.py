"""Common pilot selection. Forecast origins exclude all subsequent observations."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RESULT = ROOT / "results/experiments/icml_path_pilots"
SCOUT = RESULT.parent / "icml_scout"
CLINICAL = RESULT.parent / "hospital_forecast_v2"
PUBLIC = SCOUT / "public"
CACHE = SCOUT / "tomography/cache/base_c8192_test"
HUB = Path.home() / ".cache/huggingface/hub"
MODELS = {
    "base": HUB
    / "models--amazon--chronos-3-base/snapshots/82143e8cca0640097599f53020829e66423e1f20",
    "chronos2": HUB
    / "models--amazon--chronos-2/snapshots/29ec3766d36d6f73f0696f85560a422f50e8498c",
}


EXTRA = [
    "entsoe_15T",
    "entsoe_30T",
    "solar_with_weather_15T",
    "kdd_cup_2022_30T",
    "ETT_15T",
    "jena_weather_10T",
    "bizitobs_l2c_5T",
]


def sources():
    return ["sense"] + sorted(f.stem for f in (PUBLIC / "data").glob("*.npz"))


def eligible(all_cases=False):
    c = pd.read_parquet(CACHE / "cases.parquet")
    start, last, j = (c[key].to_numpy(dtype=int) for key in ["first", "last", "j"])
    assert (start - last == 16).all()
    with np.load(CLINICAL / "panel.npz") as p:
        y = p["y"]
        obs = y[start[:, None] + np.arange(48), j[:, None]]
    full = np.isfinite(obs).all(1)
    donors = {}
    for site in np.unique(j):
        a = np.flatnonzero(full & (j == site))
        a = a[start[a].argsort()]
        end = start[a] + 47
        for i, k in zip(a, np.searchsorted(end, last[a], side="right"), strict=True):
            if k >= 64:
                donors[i] = a[k - 64 : k]
    pool = np.array(sorted(donors))
    assert len(pool) == 18535
    ids = pool if all_cases else pool[np.linspace(0, len(pool) - 1, 2048).round().astype(int)]
    history = np.stack([donors[i] for i in ids])
    assert (start[history] + 47 <= last[ids, None]).all() and (j[history] == j[ids, None]).all()
    return c, obs, ids, history


def inputs(source, full=False):
    if source in EXTRA:
        with np.load(RESULT / "extra" / (source + ".npz")) as f:
            d = {key: f[key] for key in ["ids", "ctx", "y", "tau", "se", "window", "dim"]}
        assert np.isfinite(d["y"]).all() and (d["se"] > 0).all()
        return dict(gap=0, **d)
    if source != "sense":
        with np.load(PUBLIC / "data" / (source + ".npz")) as f:
            y, ctx, tau, se = f["y"], f["ctx"], f["tau"], f["se"]
            ok = np.isfinite(y).all(1) & np.isfinite(tau) & np.isfinite(se) & (se > 0)
            ids = np.flatnonzero(ok & np.isfinite(ctx[:, -1]))
            if len(ids) > 256:
                ids = ids[np.linspace(0, len(ids) - 1, 256).round().astype(int)]
            d = dict(ctx=ctx[ids], y=y[ids], tau=tau[ids], se=se[ids], window=f["window"][ids])
        assert (d["se"] > 0).all() and np.isfinite(d["y"]).all() and np.isfinite(d["tau"]).all()
        return dict(ids=ids, gap=0, **d)
    c, obs, ids, _ = eligible(full)
    j = c.j.to_numpy()[ids]
    last = c["last"].to_numpy()[ids]
    with np.load(CLINICAL / "panel.npz") as f:
        start_of = np.isfinite(f["y"]).argmax(axis=0)
        hist = f["hist"]
    t = last[:, None] + np.arange(-8191, 1)
    ctx = np.where(t >= start_of[j, None], hist[t.clip(0), j[:, None]], np.nan).astype("float32")
    roster = pd.read_csv(CLINICAL / "roster.csv").set_index("j")
    trust = pd.factorize(roster.trust)[0][j]
    block = (c.day.iloc[ids] - c.day.iloc[ids].min()).dt.days.to_numpy() // 14
    scale = roster.scale_kwh.to_numpy()[j]
    assert (scale > 0).all() and len(np.unique(j)) == 77 and len(np.unique(trust)) == 18
    return dict(
        ids=ids,
        gap=15,
        ctx=ctx,
        y=obs[ids],
        se=scale,
        tau=np.nanmax(ctx[:, -48:], axis=1),
        window=block,
        j=j,
        trust=trust,
    )


if __name__ == "__main__":
    n = 0
    for s in sources():
        d = inputs(s)
        print(s, len(d["ids"]), d["y"].shape[1], flush=True)
        if s != "sense":
            n += len(d["ids"])
    assert n == 7075
