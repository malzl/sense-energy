"""How often demand, and the daily peak, exceed the 99th percentile forecast by Chronos-3 Large.

Half-hours: each reading against its own forecast 0.99 quantile, by day after issue.
Peaks: the maximum of each full date against the 0.99 quantile of the direct forecast of that
maximum. Writes fig4_peaks/data/exceed99.csv (site means, equal weights, 95% intervals).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
CURRENT = ROOT / "results/experiments/clinical_review/profiles/figure_agent/current"
sys.path.insert(0, str(ROOT / "code/scripts/hospital_rolling"))
from grid import P, load  # noqa: E402
from stream import RAM  # noqa: E402

sys.path[:0] = [str(CURRENT / "fig4_peaks"), str(CURRENT / "fig5"), str(CURRENT)]
from fig4_peaks import generation  # noqa: E402

a = load("main")
service, anchors = np.asarray(a["service"]), a["anchors"]
with np.load(CURRENT / "fig4_peaks/private/large.npz") as f:
    chp = generation(service, f["total"])
k99 = int(np.abs(P - 0.99).argmin())
with np.load(CURRENT / "fig4_peaks/private/levels_large.npz") as f:
    half = f["total"][:, :, :, int(np.abs(f["p"] - 0.99).argmin())][..., [0, 3]]
days = a["y"].reshape(-1, 48, 77)
top = np.where(a["clock_change"][::48, None], np.nan, days.max(1))  # NaN if a reading is missing
peak = np.zeros((29, 77, 7, 2))
last = a["split"][-1] // 48
for g, b in zip((anchors - anchors[0]) // (48 * 14), anchors, strict=True):
    with np.load(RAM / "native/large" / str(b) / "00.npz") as f:
        q = f["daily"][:, :, 1, k99]
    for k in range(7):
        d = (b + 47) // 48 + k
        if d < last and a["clock"][48 * d + 47] == a["clock"][b - 1]:
            y = np.where(a["ok"][b], top[d], np.nan)
            peak[g, :, k, 0] += np.isfinite(y)
            peak[g, :, k, 1] += y > q[:, k]
with np.load(CURRENT / "fig4_peaks/private/peak_large.npz") as f:
    assert peak[..., 0].sum() == f["total"][..., 0].sum()  # same site-days as the peak scores
w = np.random.default_rng(20261221).exponential(size=(3999, 29))
acute = service == 0
groups = {"All": service >= 0, "Acute, CHP reported": acute & (chp == "Reported units")}
groups |= {"Acute, no CHP reported": acute & (chp == "Reported zero")}
groups |= {"Other inpatient": service == 1, "Other clinical": service == 2}
rows = []
for what, t in {"half-hours": half, "daily peak": peak}.items():
    v = 100 * t.sum(0)[..., 1] / t.sum(0)[..., 0]
    b = np.einsum("bg,gsdk->bsdk", w, t)
    b = 100 * b[..., 1] / b[..., 0]
    for name, m in groups.items():
        lo, hi = np.quantile(b[:, m].mean(1), [0.025, 0.975], axis=0)
        for d in range(7):
            r = dict(
                target=what, group=name, sites=int(m.sum()), day=d + 1, above_pct=v[m, d].mean()
            )
            rows.append(r | dict(lo95=lo[d], hi95=hi[d], cases=int(t[:, m, d, 0].sum())))
d = pd.DataFrame(rows)
d.to_csv(CURRENT / "fig4_peaks/data/exceed99.csv", index=False, float_format="%.8g")
print(d.pivot(index=["target", "group"], columns="day", values="above_pct").round(2).to_string())
print(d[d.group.eq("All")].round(2).to_string(index=False))
