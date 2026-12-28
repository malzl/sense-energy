"""Read the public temperature stream, join to local arrays and print only aggregate diagnostics."""

import io
import sys
from argparse import ArgumentParser
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "results/experiments/icml_discovery/revision/lift")

from transport import crps, inputs, mapindex, mass, prepare, quant, weighted

p = ArgumentParser()
p.add_argument("--data", type=Path, required=True)
p.add_argument("--paths", type=Path, required=True)
args = p.parse_args()
args.contexts = args.paths
args.model = "pathfm"
args.n = 112
v = Path("results/experiments/hospital_forecast_v2")
roster = pd.read_csv(v / "roster.csv").sort_values("j")
assert np.array_equal(roster.j, np.arange(len(roster)))
geo = pd.read_parquet("code/data/geo/sites_geo.parquet").set_index("site_code").reindex(roster.site)
assert not geo[["latitude", "longitude"]].isna().any().any()
day = pd.DatetimeIndex(np.load(v / "panel.npz")["day"][::48])


def get():
    n = int.from_bytes(sys.stdin.buffer.read(8), "little")
    assert 0 < n < 8000000
    return np.load(io.BytesIO(sys.stdin.buffer.read(n)), allow_pickle=False)


dates, latitude, longitude, hours = [get() for i in range(4)]
i = np.abs(geo.latitude.to_numpy()[:, None] - latitude).argmin(1)
j = np.abs(geo.longitude.to_numpy()[:, None] - longitude).argmin(1)
assert np.all(np.abs(geo.latitude.to_numpy() - latitude[i]) <= 0.126) and np.all(
    np.abs(geo.longitude.to_numpy() - longitude[j]) <= 0.126
)
runs = {}
for date in dates:
    x = get()
    assert x.shape == (len(hours), 51, 32, 32)
    runs[pd.Timestamp(date).normalize().as_unit("ns")] = x[:, :, i, j].transpose(2, 0, 1).copy()
print(
    "Grid cells",
    len(set(zip(i, j))),
    "complete grid samples",
    sum(np.isfinite(x).all() for x in runs.values()),
    "of",
    len(runs),
    flush=True,
)
dset = []
for part in ["train", "test"]:
    d = inputs(args, "sites", part)
    prepare(d)
    del d["x"]
    labels = pd.read_csv(args.data / ("chronos_sites_" + part + "_meta.csv"))
    wd = day[labels.day.to_numpy()]
    assert (wd.weekday == 0).all() and (d["series"] == labels.j).all()
    raw = np.stack([runs[dt - timedelta(days=1)][s] for dt, s in zip(wd, d["series"])])
    # Monday 00 UTC through Sunday 18 UTC, all six-hourly points inside the target week.
    tmp = raw[:, (hours >= 24) & (hours < 192), :]
    ok = np.isfinite(tmp).all((1, 2))
    print(
        part,
        len(wd),
        "rows,",
        ok.sum(),
        "complete from",
        wd[ok].nunique(),
        "of",
        wd.nunique(),
        "dates",
    )
    assert ok.mean() > 0.90
    mean = tmp.mean(2)
    d["temp"] = mean.mean(1)
    d["spread"] = tmp.std(2, ddof=1).mean(1)
    d["demand"] = quant(d["m"], 0.90) - quant(d["m"], 0.50)
    d["day"] = wd.to_numpy()
    dset.append({k: np.asarray(z)[ok] for k, z in d.items()})
tr, te = dset
# Define strata exclusively from earlier forecasts within each series.
for key in ("demand", "temp", "spread"):
    pooled = np.median(tr[key])
    med = {s: np.median(tr[key][tr["series"] == s]) for s in np.unique(tr["series"])}
    for d in dset:
        d[key + "_hi"] = d[key] > np.array([med.get(s, pooled) for s in d["series"]])
print(
    "Earlier median weekly member SD and mean temperature",
    np.median(tr["spread"]),
    np.median(tr["temp"]),
)
w = mass(te)
W = weighted(te)
s = np.sort(te["m"], 1)
z = te["ymin"]
k = int(np.ceil(0.90 * s.shape[1])) - 1
original = mapindex(tr, te)
limit = s[np.arange(len(s)), original[:, k]]
print("Pooled rank", np.unique(original[:, k] + 1), "exceedance %", 100 * (w @ (z > limit)))
print("Comparison within same sites. Marginal coverage rule.")
# Compare low and high weather spread, conditional on narrow/wide demand spread.
for wide in [False, True]:
    valid = te["demand_hi"] == wide
    high = te["spread_hi"]
    groups = [valid & ~high, valid & high]
    both = np.intersect1d(te["series"][groups[0]], te["series"][groups[1]])
    print(
        "wide demand?",
        wide,
        "sites",
        len(both),
        "counts",
        [int((np.isin(te["series"], both) & g).sum()) for g in groups],
    )
    pairs = np.zeros((4000, 2))
    denom = np.zeros(4000)
    weights = np.vstack([w, W])
    for u in both:
        idx = te["series"] == u
        tot = weights[:, idx].sum(1)
        denom += tot
        for h, g in enumerate(groups):
            sub = idx & g
            ww = weights[:, sub]
            pairs[:, h] += tot * (ww @ (100.0 * (z[sub] > limit[sub]))) / ww.sum(1)
    pairs /= denom[:, None]
    dif = pairs[:, 1] - pairs[:, 0]
    print(
        "Exceedance low/high",
        pairs[0].round(3),
        "high-low",
        dif[0].round(3),
        np.percentile(dif[1:], [2.5, 97.5]).round(3),
    )


def assign(d, terms):
    return sum((1 << j) * d[k + "_hi"].astype(int) for j, k in enumerate(terms))


pred = {}
for keys in [("demand",), ("demand", "spread"), ("demand", "temp"), ("demand", "temp", "spread")]:
    a = assign(tr, keys)
    b = assign(te, keys)
    out = np.empty_like(s)
    for h in np.unique(b):
        idx = a == h
        sub = {key: tr[key][idx] for key in ["series", "m", "ymin"]}
        ranks = mapindex(sub, sub)[0]
        out[b == h] = s[b == h][:, ranks]
    q = out[:, k]
    metrics = np.stack(
        [crps(out, z), 100 * q, 100 * (z > q), np.maximum(90 * (z - q), 10 * (q - z))], axis=1
    )
    pred[keys] = metrics
    print(keys, "CRPS, limit, failure, pinball", np.round(w @ metrics, 4))
    if keys[-1] == "spread":
        md = metrics - pred[keys[:-1]]
        print("Additional weather spread, difference, confidence limits")
        print(np.round(np.stack([w @ md, *np.percentile(W @ md, [2.5, 97.5], axis=0)], axis=1), 4))
