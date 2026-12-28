"""Sites at which each of the eleven meter-only methods has the lowest CRPS on days 1 and 7.

The published count over ten methods (fig5d_lowest.csv) has only the two Chronos-3 sizes on these
days, so TimeXer needs comparing with those two alone. Writes fig3_benchmark/data/lowest.json.
"""

import json

import numpy as np
import pandas as pd
from data import HOME
from testscore import SCORES

with np.load(SCORES / "timexer_history.npz") as f:
    t = f["totals"].sum(0)  # site, day, (n, crps, ...)
site = {"TimeXer": t[..., 1] / t[..., 0]}
for key, name in {"large": "Chronos-3 Large", "base": "Chronos-3 Base"}.items():
    with np.load(HOME.parent / f"fig4_peaks/private/{key}.npz") as f:
        h = f["total"].sum(0).reshape(77, 7, 48, -1).sum(2)
    site[name] = h[..., 1] / h[..., 0]
assert site["TimeXer"].shape == (77, 7)
names = list(site)
x = np.stack([site[n] for n in names])
old = np.sort(x[1:], axis=0)
gap = 100 * np.median(old[1] - old[0], axis=0)
low = x.argmin(0)
out = {
    f"day_{d + 1}": {
        n: int((low[:, d] == i).sum()) for i, n in enumerate(names) if (low[:, d] == i).any()
    }
    for d in (0, 6)
}
before = {f"day_{d + 1}": int((x[1:].argmin(0)[:, d] == 0).sum()) for d in (0, 6)}
assert before == {"day_1": 60, "day_7": 41}, before
published = pd.read_csv(HOME.parent / "data/24h/fig5d_lowest.csv")
print(published.to_string(index=False)[:1500])
sites = [int((low[:, d] == 0).sum()) for d in range(7)]
out |= {
    "timexer_lowest_by_day": sites,
    "median_gap_day1_day7": [round(gap[0], 3), round(gap[6], 3)],
}
out["methods_lowest_anywhere"] = 3 + int(any(sites))
(HOME / "data/lowest.json").write_text(json.dumps(out, indent=1) + "\n")
print(out)
