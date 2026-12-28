"""Seven days of the 30 June 2025 00 UTC ECMWF ensemble at four grid points of the study sites.

Reads the benchmark's copy of the Dynamical archive (hospital_rolling/stream.py): 51 members,
three-hourly to 144 h, then six-hourly. Each point serves at least four study sites. Percentiles
go to fig5_weather/data/forecast_places.csv, coordinates to private/ only.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
HOME = ROOT / "results/experiments/clinical_review/profiles/figure_agent/current/fig5_weather"
sys.path.insert(0, str(ROOT / "code/scripts/hospital_rolling"))
from stream import DAYS, PREFIX, RAM, STEP, grid  # noqa: E402

PLACES = {"tp": (53.5, -2.25), "wind": (50.75, -3.5), "ssrd": (52.75, 1.25), "t": (51.75, -0.25)}
PCT = (10, 25, 50, 75, 90)

ix, inv = grid()
lat, lon = 58 - 0.25 * ix[:, 0], -4 + 0.25 * ix[:, 1]
i = DAYS.get_loc("2025-06-30")
path = RAM / "source" / f"{i:04d}.npz"
with np.load(path if path.exists() else PREFIX / path.name) as f:
    z = f["values"][:, STEP <= 168].astype(float)  # field, step, member, point
ends = STEP[STEP <= 168].astype(float)
rows = []
for v, (la, lo) in PLACES.items():
    j = np.flatnonzero((lat == la) & (lon == lo)).item()
    sites = int((inv[:77] == j).sum())
    assert sites >= 4
    t, _, u, w, r, s = z[:, :, :, j]
    a = {"t": t, "wind": np.hypot(u, w), "ssrd": s, "tp": 3600 * r}[v]
    x = ends
    if v in ("ssrd", "tp"):  # means over the preceding step, placed at its middle
        a, x = a[1:], (ends[1:] + ends[:-1]) / 2
    assert np.isfinite(a).all()
    q = np.percentile(a, PCT, axis=1)
    rows.append(
        pd.DataFrame(q.T, columns=[f"p{p}" for p in PCT]).assign(variable=v, hour=x, sites=sites)
    )
d = pd.concat(rows)
d.to_csv(HOME / "data/forecast_places.csv", index=False, float_format="%.6g")
(HOME / "private/forecast_places.json").write_text(json.dumps(PLACES))
print(
    d.groupby("variable")[["p10", "p50", "p90"]].agg(["min", "max"]).round(2),
    d.groupby("variable").sites.first(),
)
print(d[(d.variable == "t") & (d.hour == 36)])
