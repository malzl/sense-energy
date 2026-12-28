"""Combine paired comparisons on the common set of complete peak forecasts."""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
A = HERE.parent
labels = {
    "historical": "Chronos-3, historical ranks",
    "gaussian_rolling_flat": "Chronos-3, Gaussian copula",
    "chronos_daily": "Chronos-3, daily maxima",
    "direct_lightgbm": "LightGBM, direct",
    "direct_lightgbm_refit": "LightGBM, direct with refits",
    "historical_refit": "LightGBM, historical ranks with refits",
    "gilbert_refit": "Gilbert et al., with refits",
    "amara_ouali": "Amara-Ouali et al., daily model",
}
tail = pd.read_csv(HERE / "high_peaks.csv")
all_scores = tail[tail.group == "All"]
points = all_scores[all_scores.threshold == 0].set_index("model")
high = all_scores[all_scores.threshold == 0.95].set_index("model")
summary = pd.concat([pd.read_csv(A / folder / "scores.csv") for folder in ["direct", "published"]])
summary = pd.concat(
    [summary, pd.read_csv(A / "dependence/scores.csv").query("period=='test' and block==14")]
)
summary = summary.drop_duplicates("model").set_index("model")
rows = []
for k, label in labels.items():
    if k not in points.index or k not in summary.index:
        print("Missing", k)
        continue
    r = points.loc[k]
    s = summary.loc[k]
    u = high.loc[k]
    assert abs(r.score - s.crps) < 1.0e-6 and r.n == s.site_days == 21240
    rows.append(
        dict(
            method=label,
            crps=r.score,
            change=r.change,
            lo=r.lo,
            hi=r.hi,
            coverage=s.coverage,
            width=s.width,
            high_score=u.score,
            high_change=u.change,
            high_lo=u.lo,
            high_hi=u.hi,
        )
    )
out = pd.DataFrame(rows)
print(out.round(3).to_string(index=False))
out.to_csv(HERE / "benchmark.csv", index=False)
with open(HERE / "table.tex", "w") as f:
    for m in out.itertuples():
        delta = "Reference" if m.Index == 0 else f"{m.change:+.2f} [{m.lo:+.2f}, {m.hi:+.2f}]"
        print(
            f"{m.method} & {m.crps:.2f} & {delta} & {m.coverage:.1f} & {m.width:.1f} & {m.high_score:.2f}"
            + r"\\",
            file=f,
        )
