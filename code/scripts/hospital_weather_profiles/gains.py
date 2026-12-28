"""Chronos-3 Large with and without the calendar and temperature: weekly CRPS and daily peaks.

Half-hourly scores come from the April benchmark (data/24h/input_comparisons.csv). Daily maxima
come from ``hospital_peaks/weighted.py --peak large flag temperature`` (block sums per site).
Exceedance counts readings and maxima above the forecast 99th percentile. Block weights as in the
paper: 3,999 draws on 29 fortnights, seed 20261221. Writes fig5_weather/data/gains.csv,
peak_gains.csv, exceed99_inputs.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
CURRENT = ROOT / "results/experiments/clinical_review/profiles/figure_agent/current"
HOME = CURRENT / "fig5_weather/data"
sys.path.insert(0, str(ROOT / "code/scripts/hospital_rolling"))
from grid import P, load  # noqa: E402
from stream import RAM  # noqa: E402

RUNS = {"large": "Meter history", "flag": "Calendar", "temperature": "Calendar and temperature"}
GROUPS = {"All": (0, 1, 2), "Acute": (0,), "Other inpatient": (1,), "Other clinical": (2,)}
a = load("main")
service = np.asarray(a["service"])
w = np.random.default_rng(20261221).exponential(size=(3999, 29))

d = pd.read_csv(CURRENT / "data/24h/input_comparisons.csv")
d = d[d.panel.eq("main") & d.model.eq("Chronos-3 Large")]
rows = []
for ref, run in (("large", "flag"), ("flag", "temperature")):
    x = d[d.reference.eq(ref) & d.run.eq(run)]
    base = dict(lead_window=x.lead_window, service=x.service, sites=x.sites)
    if ref == "large":
        rows.append(
            pd.DataFrame(
                base
                | dict(
                    run=ref,
                    crps_pct=x.reference_crps_pct,
                    lo95=x.reference_crps_lo95,
                    hi95=x.reference_crps_hi95,
                )
            )
        )
    rows.append(
        pd.DataFrame(
            base
            | dict(
                run=run,
                crps_pct=x.crps_pct,
                lo95=x.crps_lo95,
                hi95=x.crps_hi95,
                change_pp=x.difference_pp,
                change_lo95=x.difference_lo95,
                change_hi95=x.difference_hi95,
                sites_improved=x.sites_improved,
            )
        )
    )
g = pd.concat(rows)
g.insert(3, "inputs", g.run.map(RUNS))
g.to_csv(HOME / "gains.csv", index=False, float_format="%.8g")


def boot(t):
    b = np.einsum("bg,gs...k->bs...k", w, t)
    return 100 * b[..., 1] / b[..., 0]


peak = {}
for run in RUNS:
    with np.load(CURRENT / f"fig4_peaks/private/peak_{run}.npz") as f:
        t = f["total"][..., :2]
    peak[run] = np.concatenate([t, t.sum(2, keepdims=True)], 2)  # days 1-7, then all seven
rows = []
draws = {run: boot(t) for run, t in peak.items()}
point = {run: 100 * t.sum(0)[..., 1] / t.sum(0)[..., 0] for run, t in peak.items()}
for run in RUNS:
    for name, m in GROUPS.items():
        i = np.isin(service, m)
        lo, hi = np.quantile(draws[run][:, i].mean(1), [0.025, 0.975], axis=0)
        ref = {"flag": "large", "temperature": "flag"}.get(run)
        for k in range(8):
            r = dict(
                run=run,
                inputs=RUNS[run],
                service=name,
                sites=int(i.sum()),
                day=k + 1 if k < 7 else "all",
                crps_pct=point[run][i, k].mean(),
                lo95=lo[k],
                hi95=hi[k],
            )
            if ref:
                q = np.quantile((draws[run] - draws[ref])[:, i, k].mean(1), [0.025, 0.975])
                c = (point[run] - point[ref])[i, k]
                r |= dict(
                    change_pp=c.mean(),
                    change_lo95=q[0],
                    change_hi95=q[1],
                    sites_improved=int((c < 0).sum()),
                )
            rows.append(r)
p = pd.DataFrame(rows)
p.to_csv(HOME / "peak_gains.csv", index=False, float_format="%.8g")

anchors = a["anchors"]
k99, last = int(np.abs(P - 0.99).argmin()), a["split"][-1] // 48
top = np.where(a["clock_change"][::48, None], np.nan, a["y"].reshape(-1, 48, 77).max(1))
rows = []
for run in RUNS:
    count = np.zeros((29, 77, 7, 2))
    for block, b in zip((anchors - anchors[0]) // (48 * 14), anchors, strict=True):
        with np.load(RAM / "native" / run / str(b) / "00.npz") as f:
            q = f["daily"][:, :, 1, k99]
        for k in range(7):
            day = (b + 47) // 48 + k
            if day < last and a["clock"][48 * day + 47] == a["clock"][b - 1]:
                y = np.where(a["ok"][b], top[day], np.nan)
                count[block, :, k] += np.c_[np.isfinite(y), y > q[:, k]]
    assert count[..., 0].sum() == 186_316
    count = np.concatenate([count, count.sum(2, keepdims=True)], 2)
    b, v = boot(count), 100 * count.sum(0)[..., 1] / count.sum(0)[..., 0]
    for name, m in GROUPS.items():
        i = np.isin(service, m)
        lo, hi = np.quantile(b[:, i].mean(1), [0.025, 0.975], axis=0)
        for k in range(8):
            rows.append(
                dict(
                    run=run,
                    inputs=RUNS[run],
                    service=name,
                    day=k + 1 if k < 7 else "all",
                    above_pct=v[i, k].mean(),
                    lo95=lo[k],
                    hi95=hi[k],
                )
            )
e = pd.DataFrame(rows)
e.to_csv(HOME / "exceed99_inputs.csv", index=False, float_format="%.8g")
print(p[p.day.isin([1, 7, "all"])].round(2).to_string())
print(e.pivot(index=["service", "run"], columns="day", values="above_pct").round(2).to_string())
print(
    g[g.service.eq("All") & g.lead_window.str.fullmatch(r"day_\d|week")]
    .pivot(index="lead_window", columns="run", values="change_pp")
    .round(2)
    .to_string()
)
