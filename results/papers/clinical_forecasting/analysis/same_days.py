"""Verify half-hour and peak calibration on identical site-days and the same weights."""

import numpy as np
import pandas as pd
from common import load_panel
from common_paper import OUT, D
from score import Panel, crps13, test_cases

a, r = load_panel()
c = test_cases(1)
ids = []
for _, g in c[c.observed.eq(48) & ~c.clock_change].groupby("j"):
    d = (g.day - c.day.min()).dt.days.to_numpy()
    end = np.searchsorted(d, d - 2, side="right")
    ids.extend(g.index[end >= 28])
assert len(ids) == 21240
p = Panel(c.iloc[ids].reset_index(drop=True), a, r)
v = []
for m in (
    "lgb_long",
    "lgb_long_temp",
    "lgb_long_tempclim",
    "large_c32768_none",
    "large_c32768_flag",
    "large_c32768_tempclim",
    "large_c32768_temp",
):
    q = np.load(D / "forecasts/d01" / f"{m}.npy", mmap_mode="r")[ids][p.mask].astype(float)
    obs = p.y
    cover = ((q[:, 1] <= obs) & (obs <= q[:, -2])).astype(float)
    v.append(
        dict(
            model=m,
            crps=p.scaled(crps13(obs, q)),
            cover=100 * p.site_means(cover).mean(),
            days=len(ids),
        )
    )
df = pd.DataFrame(v)
df.to_csv(OUT / "analysis" / "matched_profiles.csv", index=False)
print(df.round(4))
