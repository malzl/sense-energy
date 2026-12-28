"""Numbers behind Fig. 4c,d: peak CRPS by full date after issue, and its link to earlier variation.

Uses private/peak_large.npz and private/peak_drivers.csv (drivers.py). Writes data/peak_by_day.csv
and data/peak_drivers.json (group values and correlations only).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HOME = Path(__file__).resolve().parents[3]
HOME /= "results/experiments/clinical_review/profiles/figure_agent/current/fig4_peaks"
s = pd.read_csv(HOME / "private/peak_drivers.csv")
with np.load(HOME / "private/peak_large.npz") as f:
    t = f["total"][..., :2]
w = np.random.default_rng(20261221).exponential(size=(3999, 29))
acute = s.service.eq(0)
groups = {
    "All": s.service.ge(0),
    "Acute, CHP reported": acute & s.chp.eq("Reported units"),
    "Acute, no CHP reported": acute & s.chp.eq("Reported zero"),
    "Other inpatient": s.service.eq(1),
    "Other clinical": s.service.eq(2),
}
v = 100 * t.sum(0)[..., 1] / t.sum(0)[..., 0]
b = np.einsum("bg,gsdk->bsdk", w, t)
b = 100 * b[..., 1] / b[..., 0]
rows = []
for name, m in groups.items():
    m = m.to_numpy()
    lo, hi = np.quantile(b[:, m].mean(1), [0.025, 0.975], axis=0)
    for d in range(7):
        r = dict(group=name, sites=int(m.sum()), day=d + 1, crps_pct=v[m, d].mean())
        rows.append(r | dict(lo95=lo[d], hi95=hi[d], forecasts=int(t[:, m, d, 0].sum())))
pd.DataFrame(rows).to_csv(HOME / "data/peak_by_day.csv", index=False, float_format="%.8g")


def spearman(x, y):
    x, y = rankdata(x), rankdata(y)
    return float(np.corrcoef(x, y)[0, 1])


def share(columns, y):
    """Share of the variance in the ranks of y explained by a linear fit."""
    x = np.column_stack([np.ones(len(y)), *columns])
    y = rankdata(y)
    e = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    return float(1 - e.var() / y.var())


week = np.einsum("bg,gsk->bsk", w, t.sum(2))
week = week[..., 1] / week[..., 0]
out = {}
for k in ("peak_cv", "peak_to_mean"):
    q = np.quantile([spearman(s[k], x) for x in week], [0.025, 0.975])
    out[k] = dict(spearman=spearman(s[k], s.crps), lo95=q[0], hi95=q[1])
out["peak_cv"]["without_acute"] = spearman(s.peak_cv[~acute], s.crps[~acute])
service = [s.service.eq(0), s.service.eq(1)]
known = [s.chp.eq("Reported units"), s.chp.eq("Reported zero")]
out["rank_variance_explained"] = {
    "variation": share([rankdata(s.peak_cv)], s.crps),
    "service": share(service, s.crps),
    "chp": share(known, s.crps),
    "service_and_chp": share([*service, *known, acute & known[0]], s.crps),
}
out["peak_to_mean_by_service"] = s.groupby("service").peak_to_mean.mean().round(3).tolist()
out["peak_cv_by_group"] = {k: round(float(s.peak_cv[m].mean()), 2) for k, m in groups.items()}
(HOME / "data/peak_drivers.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
print(pd.DataFrame(rows).query("day in (1, 7)").round(2).to_string(index=False))
