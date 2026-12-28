"""Paired differences between Chronos-3 Large and the two models fitted across sites.

Chronos-3 Large minus the fitted model, by service and lead window, on the same sites, issues and
half-hours. The published differences from LightGBM must be reproduced first.
Writes fig3_benchmark/data/fitted_differences.csv.
"""

import numpy as np
import pandas as pd
from data import HOME
from testscore import SCORES

from grid import load  # isort: skip

service = np.asarray(load("main")["service"])
groups = {"All": service >= 0, "Acute": service == 0}
groups |= {"Other inpatient": service == 1, "Other clinical": service == 2}
w = np.random.default_rng(20261221).exponential(size=(3999, 29))


def shared(key):
    with np.load(HOME.parent / f"fig4_peaks/private/{key}.npz") as f:
        return f["total"].reshape(29, 77, 7, 48, -1).sum(3)[..., :2]


with np.load(SCORES / "timexer_history.npz") as f:
    t = {"TimeXer": f["totals"][..., :2]}
t |= {"LightGBM": shared("cpu_uni"), "Chronos-3 Large": shared("large")}
rows = []
windows = {"day_1": [0], "day_7": [6], "week": list(range(7))}
for window, days in windows.items():
    x = {k: v[:, :, days].sum(2) for k, v in t.items()}
    n = {k: v[..., 0].sum() for k, v in x.items()}
    assert len(set(n.values())) == 1, n
    point = {k: 100 * v[..., 1].sum(0) / v[..., 0].sum(0) for k, v in x.items()}
    boot = {k: np.einsum("bg,gsk->bsk", w, v) for k, v in x.items()}
    boot = {k: 100 * v[..., 1] / v[..., 0] for k, v in boot.items()}
    for name in ("LightGBM", "TimeXer"):
        d, b = (z["Chronos-3 Large"] - z[name] for z in (point, boot))
        for g, m in groups.items():
            lo, hi = np.quantile(b[:, m].mean(1), [0.025, 0.975])
            r = dict(minus=name, lead_window=window, service=g, sites=int(m.sum()))
            r |= dict(
                difference_pp=d[m].mean(), lo95=lo, hi95=hi, sites_lower=int((d[m] < 0).sum())
            )
            rows.append(r)
d = pd.DataFrame(rows)
known = d[d.minus.eq("LightGBM") & d.lead_window.eq("week")].set_index("service")
for g, v in {"All": (-2.88, -3.22, -2.64), "Acute": (-5.09, -5.82, -4.43)}.items():
    got = known.loc[g, ["difference_pp", "lo95", "hi95"]].astype(float)
    assert np.allclose(got, v, atol=0.0051), (g, got.tolist())
d.to_csv(HOME / "data/fitted_differences.csv", index=False, float_format="%.8g")
print(d.round(2).to_string(index=False))
