"""Does the error for half-hours grow faster with lead than the error for the daily peak?

Compares both on the same six complete dates after each 16:30 issue: two Chronos-3 sizes, the
upper-weighted and the plain CRPS, ratios and percentage points, leaving out one trust at a time.
Writes group results to fig4_peaks/data/growth_checks.csv and prints the site counts.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/scripts/hospital_rolling"))
from grid import load  # noqa: E402

HOME = ROOT / "results/experiments/clinical_review/profiles/figure_agent/current/fig4_peaks"
START, DATES, SCORE = 15, 6, {"crps": 1, "upper": 2}
a = load("main")
service, chp, trust = (np.asarray(a[k]) for k in ("service", "chp", "trust"))
chp = chp.astype(int) == 1
draws = np.random.default_rng(20261221).exponential(size=(3999, 29))
groups = {
    "All": service >= 0,
    "Acute": service == 0,
    "Other inpatient": service == 1,
    "Other clinical": service == 2,
    "Acute, CHP reported": (service == 0) & chp,
    "Acute, no CHP reported": (service == 0) & ~chp,
}
rows = []
for model in ("large", "base"):
    with np.load(HOME / f"private/{model}.npz") as f:
        h = f["total"]
    with np.load(HOME / f"private/peak_{model}.npz") as f:
        peak = f["total"][:, :, [0, DATES - 1]]
    at = [START, START + 48 * (DATES - 1)]
    half = np.stack([h[:, :, i : i + 48].sum(2) for i in at], 2)
    for score, k in SCORE.items():
        site = [100 * t.sum(0)[..., k] / t.sum(0)[..., 0] for t in (half, peak)]
        ratio = (site[0][:, 1] / site[0][:, 0]) / (site[1][:, 1] / site[1][:, 0])
        big = ratio > 1.2
        print(
            model,
            score,
            "sites above 1.2:",
            big.sum(),
            "acute with CHP:",
            (big & chp & (service == 0)).sum(),
        )
        w = [np.einsum("bg,gsdk->bsdk", draws, t[..., [0, k]]) for t in (half, peak)]
        w = [100 * x[..., 1] / x[..., 0] for x in w]
        for name, m in groups.items():
            v, b = [s[m].mean(0) for s in site], [x[:, m].mean(1) for x in w]
            r = dict(model=model, score=score, group=name, sites=int(m.sum()))
            r |= dict(
                half_first=v[0][0], half_sixth=v[0][1], peak_first=v[1][0], peak_sixth=v[1][1]
            )
            for what, f in {
                "half_ratio": lambda z: z[0][..., 1] / z[0][..., 0],
                "peak_ratio": lambda z: z[1][..., 1] / z[1][..., 0],
                "ratio_of_ratios": lambda z: (
                    z[0][..., 1] / z[0][..., 0] * z[1][..., 0] / z[1][..., 1]
                ),
                "half_increase": lambda z: z[0][..., 1] - z[0][..., 0],
                "peak_increase": lambda z: z[1][..., 1] - z[1][..., 0],
                "increase_difference": lambda z: (
                    z[0][..., 1] - z[0][..., 0] - z[1][..., 1] + z[1][..., 0]
                ),
            }.items():
                r[what] = f(v)
                r[what + "_lo95"], r[what + "_hi95"] = np.quantile(f(b), [0.025, 0.975])
            out = [
                f_[0]
                for f_ in [
                    [(s0[1] / s0[0]) / (s1[1] / s1[0])]
                    for t in np.unique(trust[m])
                    if (m & (trust != t)).any()
                    for s0, s1 in [[s[m & (trust != t)].mean(0) for s in site]]
                ]
            ]
            r["leave_one_trust_min"], r["leave_one_trust_max"] = (
                (min(out), max(out)) if out else (np.nan,) * 2
            )
            r["forecasts_half"], r["forecasts_peak"] = (
                int(t[:, m][..., 0].sum()) for t in (half, peak)
            )
            rows.append(r)
d = pd.DataFrame(rows)
(HOME / "data").mkdir(exist_ok=True)
d.round(8).to_csv(HOME / "data/growth_checks.csv", index=False)
show = [
    "model",
    "score",
    "group",
    "half_first",
    "half_sixth",
    "peak_first",
    "peak_sixth",
    "half_ratio",
    "peak_ratio",
    "ratio_of_ratios",
    "ratio_of_ratios_lo95",
    "ratio_of_ratios_hi95",
    "leave_one_trust_min",
    "leave_one_trust_max",
    "increase_difference",
    "increase_difference_lo95",
    "increase_difference_hi95",
]
print(d[show].round(2).to_string(index=False))
