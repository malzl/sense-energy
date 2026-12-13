"""Generate the tables using unrounded CRPS and coverage."""

from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
N = H.parent
src = N.parent / "advance_information_ncomms/figures/fig2_scores/summary.csv"
labels = [
    "Latest reading",
    "Historical mean by weekday and half-hour",
    "Latest matching weekday and half-hour",
    "Weighted mean over eight weeks",
    "Seasonal ARIMA",
    "Regression by half-hour (LEAR)",
    "Kernel density by day of week",
    "Kernel density with holidays as Sundays",
    "Recent readings",
    "Recent readings and calendar",
    "Additional predictors from 52 weeks",
    "Same predictors, refitted every 28 days",
    "Chronos-2, 672 half-hours",
    "Chronos-2, 8,192 half-hours",
    "Chronos-3 Base, 32,768 half-hours",
    "Chronos-3 Large, 672 half-hours",
    "Chronos-3 Large, 8,192 half-hours",
    "Chronos-3 Large, 32,768 half-hours",
]
parts = {
    0: "Reference forecasts",
    4: "Statistical models fitted to each site",
    8: "LightGBM fitted across sites",
    12: "Pretrained models with meter readings alone",
}
s = pd.read_csv(src)
b = pd.read_csv(H / "benchmark.csv")
x = s[s.lead == 1].set_index("model")
rows = [
    r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr}",
    r"\toprule",
    r"&\multicolumn{4}{c}{CRPS (\%)}&\multicolumn{2}{c}{80\% interval at one day}\\",
    r"\cmidrule(lr){2-5}\cmidrule(l){6-7}",
    r"Forecast & 1 day & 2 days & 7 days & 14 days & Coverage (\%) & Width (kWh)\\",
    r"\midrule",
]
for i, (label, m) in enumerate(zip(labels, x.index, strict=True)):
    if i in parts:
        if i:
            rows.append(r"\addlinespace[5pt]")
        rows.append(r"\multicolumn{7}{@{}l}{\emph{" + parts[i] + r"}}\\")
    data = b[b.model == m].set_index("lead").crps.reindex([1, 2, 7, 14])
    vals = ["--" if pd.isna(v) else f"{v:.2f}" for v in data] + [
        f"{x.loc[m, 'cover80']:.1f}",
        f"{x.loc[m, 'width80_kwh']:.1f}",
    ]
    rows.append(label + " & " + " & ".join(vals) + r"\\")
rows += [r"\bottomrule", r"\end{tabular*}"]
(N / "table1.tex").write_text("\n".join(rows) + "\n")
site = pd.read_csv(H / "site_peaks.csv").query("method=='historical'").set_index("model")
trust = pd.read_csv(N / "hierarchy/scores.csv").set_index(["model", "arm", "method", "target"])
profile = pd.read_csv(H / "matched_profiles.csv").set_index("model")
temp = pd.read_csv(H / "temperatures.csv").query("period=='test'").set_index("model")
models = [
    ("LightGBM", "Calendar", "lgb_long", "trees", "tree", "flag"),
    (
        "LightGBM",
        "Typical temperature",
        "lgb_long_tempclim",
        "trees_typical",
        "tree",
        "climatology",
    ),
    ("LightGBM", "Daily temperature", "lgb_long_temp", "trees_temp", "tree", "temperature"),
    ("Chronos-3 Large", "Meter readings", "large_c32768_none", "history", "chronos", "history"),
    ("Chronos-3 Large", "Calendar", "large_c32768_flag", "calendar", "chronos", "flag"),
    (
        "Chronos-3 Large",
        "Typical temperature",
        "large_c32768_tempclim",
        "typical",
        "chronos",
        "climatology",
    ),
    (
        "Chronos-3 Large",
        "Daily temperature",
        "large_c32768_temp",
        "temperature",
        "chronos",
        "temperature",
    ),
]
rows = [
    r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrr}",
    r"\toprule",
    r"& &\multicolumn{2}{c}{All half-hours}&\multicolumn{2}{c}{Daily peak at site}&\multicolumn{2}{c}{Peak across sites}\\",
    r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
    r"Model & Information & CRPS & Coverage & CRPS & Coverage & CRPS & Coverage\\",
    r"\midrule",
]
for i, (lab, kind, m, key, fam, arm) in enumerate(models):
    t = trust.loc[(fam, arm, "empirical", "daily_peak")]
    p = site.loc[key]
    val = temp.loc[m]
    assert np.isfinite(profile.loc[m].crps)
    if i == 3:
        rows.append(r"\addlinespace[5pt]")
    rows.append(
        " & ".join(
            [
                lab if i in [0, 3] else "",
                kind,
                f"{val.crps:.2f}",
                f"{val.cover80:.1f}",
                f"{p.crps:.2f}",
                f"{p.coverage:.1f}",
                f"{t.crps:.2f}",
                f"{t.coverage80:.1f}",
            ]
        )
        + r"\\"
    )
rows += [r"\bottomrule", r"\end{tabular*}"]
(N / "table2_body.tex").write_text("\n".join(rows) + "\n")
