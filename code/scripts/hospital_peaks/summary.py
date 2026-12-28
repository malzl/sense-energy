"""Group summaries behind Figure 4c and its text: upper-weighted CRPS by day, tail coverage.

Writes fig4_peaks/data/upper_by_day.csv and tail_by_day.csv (aggregate values only).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/scripts/hospital_rolling"))
from grid import load  # noqa: E402

HOME = ROOT / "results/experiments/clinical_review/profiles/figure_agent/current/fig4_peaks"
NAMES = {
    "cpu_lastweek": "Previous week",
    "cpu_ewma": "Eight-week weighted mean",
    "cpu_uni": "LightGBM",
    "c2": "Chronos-2",
    "base": "Chronos-3 Base",
    "large": "Chronos-3 Large",
}
service = np.asarray(load("main")["service"])
groups = {"All": service >= 0, "Acute": service == 0}
groups |= {"Other inpatient": service == 1, "Other clinical": service == 2}
draws = np.random.default_rng(20261221).exponential(size=(3999, 29))
rows, tail = [], []


def interval(x):
    return np.quantile(x, [0.025, 0.975])


for key, name in NAMES.items():
    with np.load(HOME / f"private/{key}.npz") as f:
        t = f["total"].reshape(29, 77, 7, 48, 8).sum(3)[..., :3]
    site = 100 * t.sum(0)[..., 1:] / t.sum(0)[..., :1]
    w = np.einsum("bg,gsdk->bsdk", draws, t)
    w = 100 * w[..., 1:] / w[..., :1]
    for group, m in groups.items():
        v, b = site[m].mean(0), w[:, m].mean(1)
        for d in range(7):
            r = dict(method=name, group=group, sites=int(m.sum()), lead_day=d + 1)
            r |= dict(crps_pct=v[d, 0], upper_pct=v[d, 1])
            r["upper_lo95"], r["upper_hi95"] = interval(b[:, d, 1])
            r["upper_ratio_to_day1"] = v[d, 1] / v[0, 1]
            r["ratio_lo95"], r["ratio_hi95"] = interval(b[:, d, 1] / b[:, 0, 1])
            rows.append(r)
    path = HOME / f"private/levels_{key}.npz"
    if not path.is_file():
        continue
    with np.load(path) as f:
        p, t = f["p"], f["total"][..., [0, 3]]
    for level in (0.9, 0.95, 0.99):
        x = t[:, :, :, np.abs(p - level).argmin()]
        v = (100 * x[..., 1].sum(0) / x[..., 0].sum(0)).mean(0)
        b = np.einsum("bg,gsdk->bsdk", draws, x)
        b = (100 * b[..., 1] / b[..., 0]).mean(1)
        for d in range(7):
            lo, hi = interval(b[:, d])
            r = dict(method=name, level=level, lead_day=d + 1, above_pct=v[d], lo95=lo, hi95=hi)
            tail.append(r)
(HOME / "data").mkdir(exist_ok=True)
rows, tail = pd.DataFrame(rows), pd.DataFrame(tail)
rows.round(8).to_csv(HOME / "data/upper_by_day.csv", index=False)
tail.round(8).to_csv(HOME / "data/tail_by_day.csv", index=False)
print(
    rows[(rows.method == "Chronos-3 Large") & rows.lead_day.isin([1, 7])]
    .round(2)
    .to_string(index=False)
)
print(tail[(tail.level == 0.99) & tail.lead_day.isin([1, 7])].round(2).to_string(index=False))
