"""Reproduce the sample size, daily profiles, peak timing and matched forecasts.

Run from the project root using the project Python environment. Only aggregate
statistics are printed. No data are changed and no forecast model is fitted.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path("code/scripts/hospital_forecast_v2").resolve()))
from common import OUT, load_panel
from score import Panel, crps13, test_cases

a, sites = load_panel()
sites = sites.sort_values("j")
assert np.array_equal(sites.j, np.arange(len(sites)))
obs = np.isfinite(a["y"])
days = pd.DatetimeIndex(a["day"])
print("Record", str(days.min().date()), str(days.max().date()), days.nunique(), "dates")
print(
    "Meters, sites, trusts, regions",
    int(sites.meters.sum()),
    len(sites),
    sites.trust.nunique(),
    sites.region.nunique(),
)
print("Observed site totals, possible, percentage", obs.sum(), obs.size, 100 * obs.mean())
assert np.isfinite(a["y"]).sum() == 4434289
acute = sites.acute.to_numpy()
inpatient = sites.inpatient.to_numpy()
print(
    "Acute, other inpatient, other clinical",
    acute.sum(),
    (inpatient & ~acute).sum(),
    (~inpatient).sum(),
)
assert np.all(~acute | inpatient)
# Daily profiles and timing in Figs. 2 and 3. Each site receives equal weight.
days = days[::48]
y = a["y"].reshape(len(days), 48, -1).astype(float)
period = (days >= "2023-06-01") & (days < "2025-06-01")
regular = period & ~a["clock_change"][::48].astype(bool)
wd = regular & (days.weekday < 5) & ~a["holiday"][::48].astype(bool)
we = regular & (days.weekday >= 5)
daytime = slice(16, 36)
reduction = 100 * (
    1 - np.nanmean(y[we, daytime], axis=(0, 1)) / np.nanmean(y[wd, daytime], axis=(0, 1))
)
holiday = regular & (days.weekday < 5) & a["holiday"][::48].astype(bool)
assert (wd.sum(), we.sum(), holiday.sum()) == (506, 205, 16)
holiday_reduction = 100 * (
    1 - np.nanmean(y[holiday, daytime], axis=(0, 1)) / np.nanmean(y[wd, daytime], axis=(0, 1))
)
for name, group in [
    ("Acute hospitals", acute),
    ("Other inpatient", inpatient & ~acute),
    ("Other clinical", ~inpatient),
    ("All inpatient", inpatient),
]:
    print(
        name,
        int(group.sum()),
        "median reductions (%) at weekends and on bank holidays",
        np.median(reduction[group]),
        np.median(holiday_reduction[group]),
    )
p = np.nanmean(y[period], axis=(0, 1))
print("Acute share of mean imports", 100 * p[acute].sum() / p.sum())
z = y[wd][:, :, acute]
peak = z == z.max(axis=1, keepdims=True)
weights = peak / np.maximum(1, peak.sum(axis=1, keepdims=True))
print(
    "Morning peak share",
    100 * (weights[:, 16:24].sum(axis=(0, 1)) / weights.sum(axis=(0, 1))).mean(),
)
# Compare exactly the same observations and fixed scaling factors as Table 2.
panel = Panel(test_cases(1), a, sites)
print("One-day test observations", len(panel.y))
loss = {}
for variant in ["none", "flag", "temp"]:
    q = np.load(OUT / "forecasts/d01" / f"large_c32768_{variant}.npy", mmap_mode="r")
    loss[variant] = crps13(panel.y, q[panel.mask].astype(float))
    print(variant, "mean scaled CRPS", panel.scaled(loss[variant]))
for base in ("none", "flag"):
    ref, alt = loss[base], loss["temp"]
    print(
        base, "to temp, relative reduction (%)", 100 * (1 - panel.scaled(alt) / panel.scaled(ref))
    )
    result = panel.paired(alt, ref)
    print(
        "Reduction, lower and upper limits (percentage points)",
        -result["change"],
        -result["hi"],
        -result["lo"],
    )
    print("Sites with lower CRPS", result["sites_better"], "of", result["sites"])
