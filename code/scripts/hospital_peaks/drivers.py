"""What makes the daily peak hard to forecast? First look.

Error: CRPS of the direct Chronos-3 Large forecast of the daily maximum, test period, by full date
after issue. Site traits come from the estimation period only: how far the peak rises above the
day's mean, how much the peak varies from weekday to weekday, size, service, CHP.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
CURRENT = ROOT / "results/experiments/clinical_review/profiles/figure_agent/current"
sys.path.insert(0, str(ROOT / "code/scripts/hospital_rolling"))
from grid import load  # noqa: E402

sys.path[:0] = [str(CURRENT / "fig4_peaks"), str(CURRENT / "fig5"), str(CURRENT)]
from fig4_peaks import generation  # noqa: E402

a = load("main")
service = np.asarray(a["service"])
with np.load(CURRENT / "fig4_peaks/private/large.npz") as f:
    half = f["total"]
with np.load(CURRENT / "fig4_peaks/private/peak_large.npz") as f:
    peak = f["total"]
chp = generation(service, half)
y = a["y"].reshape(-1, 48, 77) / a["scale"]
tr, te = a["split"][0], a["split"][1]
d = np.arange(len(y))
est = (d * 48 >= tr) & (d * 48 + 48 <= te)
work = (a["weekday"][::48] < 5) & (a["holiday"][::48] == 0)
full = np.isfinite(y).all(1)
top, mean = np.where(full, y.max(1), np.nan), np.where(full, y.mean(1), np.nan)
use = (est & work)[:, None] & full
top, mean = np.where(use, top, np.nan), np.where(use, mean, np.nan)
s = pd.DataFrame(dict(service=service, chp=chp))
s["peak_level"] = 100 * np.nanmean(top, 0)
s["peak_to_mean"] = np.nanmedian(top / mean, 0)
s["peak_cv"] = 100 * np.nanstd(top, 0) / np.nanmean(top, 0)
step = np.abs(np.diff(np.where(use[:, None], y, np.nan), axis=1))
s["roughness"] = 100 * np.nanmean(step, (0, 1))
s["scale"] = a["scale"]
t = 100 * peak.sum(0)[..., 1] / peak.sum(0)[..., 0]
for k in range(7):
    s[f"crps_{k + 1}"] = t[:, k]
s["crps"] = 100 * peak.sum((0, 2))[:, 1] / peak.sum((0, 2))[:, 0]
s["crps_of_peak"] = 100 * s.crps / s.peak_level
s["half_crps"] = 100 * half.sum((0, 2))[:, 1] / half.sum((0, 2))[:, 0]
s["growth"] = s.crps_7 - s.crps_1
print("spearman over 77 sites")
for v in ("crps", "crps_of_peak", "growth"):
    print(
        " ",
        v,
        {
            k: round(spearmanr(s[k], s[v])[0], 2)
            for k in ("peak_to_mean", "peak_cv", "roughness", "scale", "half_crps")
        },
    )
show = [
    "peak_level",
    "peak_to_mean",
    "peak_cv",
    "roughness",
    "crps_1",
    "crps_3",
    "crps_7",
    "crps",
    "crps_of_peak",
]
print(s.groupby("service")[show].mean().round(2).to_string())
print(s.groupby("chp")[show].mean().round(2).to_string())
print(
    s.groupby(["service", "chp"])[show]
    .agg("mean")
    .round(2)
    .assign(n=s.groupby(["service", "chp"]).size())
    .to_string()
)
r = s[["crps_of_peak", "peak_cv", "peak_to_mean", "scale"]].rank()
x = np.c_[
    np.ones(77),
    r.peak_cv,
    r.peak_to_mean,
    r.scale,
    service == 0,
    service == 1,
    chp == "Reported units",
]
for name, cols in {
    "cv": [0, 1],
    "peak/mean": [0, 2],
    "size": [0, 3],
    "service": [0, 4, 5],
    "chp": [0, 6],
    "all": range(7),
    "all but cv": [0, 2, 3, 4, 5, 6],
}.items():
    b = np.linalg.lstsq(x[:, list(cols)], r.crps_of_peak, rcond=None)[0]
    e = r.crps_of_peak - x[:, list(cols)] @ b
    print(f"  rank R2 {name:11s} {1 - e.var() / r.crps_of_peak.var():.2f}")
s.to_csv(CURRENT / "fig4_peaks/private/peak_drivers.csv", index=False)
