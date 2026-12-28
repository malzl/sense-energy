"""Audit the tuned correlation and compare the fixed choices with no tuning."""

from pathlib import Path

import numpy as np
import pandas as pd

src = Path("results/experiments/icml_scout/tomography")
cases = pd.read_parquet(src / "cache/base_c8192_test/cases.parquet")
s = pd.read_parquet(src / "scores_base_c8192_test_full.parquet")
v = pd.read_parquet(src / "scores_variants_base_c8192_test_full.parquet")
ar = s[s.method.str.startswith("ar_")].copy()
out = []
for site, c in cases.groupby("j"):
    c = c[c.index.isin(ar.case)].sort_values("first")
    if not len(c):
        continue
    chosen = ar[ar.case.isin(c.index)]
    cols = ["peak_q", "energy_q", "trough_q"]
    A = chosen.pivot(index="case", columns="method", values=cols).loc[c.index]
    grid = A["peak_q"].columns
    mat = A.to_numpy().reshape(len(A), 3, -1).astype(float)
    hist = np.concatenate([np.zeros((1, 3, len(grid))), mat.cumsum(0)])
    ends = c["first"].to_numpy() + 47
    ix = np.searchsorted(ends, c["last"].to_numpy(), side="right")
    past = hist[ix]
    denom = past.mean(2, keepdims=True)
    opt = (past / np.maximum(denom, 1e-10)).sum(1).argmin(1)
    opt[ix == 0] = list(grid).index("ar_0.95")
    out.append(pd.DataFrame({"case": c.index, "method": grid.to_numpy()[opt]}))
a = pd.concat(out).merge(ar, validate="1:1")
a.method = "available_AR"
v = v[v.method.isin(["tomo", "recon"])]
d = pd.concat([ar, a, v, s[s.method == "implied_ar"]])
d["site"] = d.case.map(cases.j)
print(
    (
        d.groupby(["method", "site"])[
            ["peak", "ramp", "shaved", "range", "broad", "tpeak", "energy_score", "variogram"]
        ]
        .mean()
        .groupby("method")
        .mean()
        * 100
    )
    .round(3)
    .to_string()
)
