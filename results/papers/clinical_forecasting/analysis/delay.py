"""Rescore forecasts when readings are available only through the previous midnight."""

import numpy as np
import pandas as pd
from common import load_panel
from common_paper import OUT, D
from score import Panel, crps13, test_cases

a, r = load_panel()
t = test_cases(1)
d = pd.read_parquet(D / "inputs/delay.parquet")
k = (
    t[["day", "j"]]
    .reset_index()
    .merge(
        d[["day", "j"]].reset_index(), on=["day", "j"], suffixes=("_now", "_late"), validate="1:1"
    )
)
c = t.iloc[k.index_now].reset_index(drop=True)
p = Panel(c, a, r)
rows = []
for m in ("large_c32768_none", "lgb_calendar"):
    losses = []
    for src, ids in [("d01", k.index_now), ("delay_d01", k.index_late)]:
        q = np.load(D / "forecasts" / src / (m + ".npy"), mmap_mode="r")[ids][p.mask]
        assert np.isfinite(q).all() and (np.diff(q, axis=1) >= -1e-6).all()
        losses.append(crps13(p.y, q))
    now, late = losses
    rows.append(
        dict(
            model=m,
            days=len(c.loc[~c.clock_change & c.observed.gt(0)]),
            n=len(p.y),
            now=p.scaled(now),
            late=p.scaled(late),
            **p.paired(late, now),
        )
    )
df = pd.DataFrame(rows)
df.to_csv(OUT / "analysis" / "delay.csv", index=False)
print(df.round(4).to_string(index=False))
