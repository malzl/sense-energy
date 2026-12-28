"""Second check of Fig. 5i: daily maxima above the forecast 99th percentile, Chronos-3 Base.

Also Chronos-3 Large with a seasonal-average temperature (``normal``) and with irradiance added
(``solar``): does the forecast itself matter, or only the presence of a temperature input?
Writes fig5_weather/data/exceed99_check.csv (77 sites, equal weights).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
HOME = ROOT / "results/experiments/clinical_review/profiles/figure_agent/current/fig5_weather/data"
sys.path.insert(0, str(ROOT / "code/scripts/hospital_rolling"))
from grid import P, load  # noqa: E402
from stream import RAM  # noqa: E402

a = load("main")
k99, last = int(np.abs(P - 0.99).argmin()), a["split"][-1] // 48
top = np.where(a["clock_change"][::48, None], np.nan, a["y"].reshape(-1, 48, 77).max(1))
rows = []
for run in sys.argv[1:]:
    count = np.zeros((77, 7, 2))
    for b in a["anchors"]:
        with np.load(RAM / "native" / run / str(b) / "00.npz") as f:
            q = f["daily"][:, :, 1, k99]
        for k in range(7):
            day = (b + 47) // 48 + k
            if day < last and a["clock"][48 * day + 47] == a["clock"][b - 1]:
                y = np.where(a["ok"][b], top[day], np.nan)
                count[:, k] += np.c_[np.isfinite(y), y > q[:, k]]
    v = 100 * count[..., 1] / count[..., 0]
    rows += [
        dict(run=run, day=k + 1, above_pct=v[:, k].mean(), cases=int(count[:, k, 0].sum()))
        for k in range(7)
    ]
d = pd.DataFrame(rows)
d.to_csv(HOME / f"exceed99_check_{sys.argv[1]}.csv", index=False, float_format="%.8g")
print(d.pivot(index="run", columns="day", values="above_pct").round(2).to_string())
