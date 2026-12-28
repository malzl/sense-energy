"""How far the six-hourly temperature input lies from the three-hourly forecast it came from.

Control member, 40 grid points, days 1 to 6 (three-hourly steps end at 144 h). Every tenth run.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hospital_rolling"))
from stream import DAYS, PREFIX, RAM  # noqa: E402

fine, coarse = np.arange(0, 145, 3), np.arange(0, 145, 6)
half = np.arange(24, 144, 0.5)
gap = []
for i in range(5, len(DAYS), 10):
    p = RAM / "source" / f"{i:04d}.npz"
    with np.load(p if p.exists() else PREFIX / p.name) as f:
        t = f["values"][0, :49, 0]  # control, steps x points
    if np.isfinite(t).all():
        a = np.stack([np.interp(half, fine, c) for c in t.T])
        b = np.stack([np.interp(half, coarse, c[::2]) for c in t.T])
        gap.append(
            (b - a).mean(0).reshape(5, 48).mean(0).tolist() + [np.abs(b - a).mean(), DAYS[i].month]
        )
        gap[-1].append(np.abs(b.reshape(40, 5, 48).max(2) - a.reshape(40, 5, 48).max(2)).mean())
g = np.array(gap)
m = g[:, 49]
for name, s in (("all", m > 0), ("Jun-Aug", (m > 5) & (m < 9)), ("Dec-Feb", (m == 12) | (m < 3))):
    print(
        name,
        s.sum(),
        "runs; mean |difference|",
        g[s, 48].mean().round(2),
        "C; daily maximum",
        g[s, 50].mean().round(2),
        "C; mean difference at 03, 09, 15, 21 UTC",
        g[s][:, [6, 18, 30, 42]].mean(0).round(2),
    )
