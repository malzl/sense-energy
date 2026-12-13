"""Reproduce the weather table, using the same refitted tree model for all targets."""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
P = HERE.parent / "focused"
x = pd.read_csv(HERE / "temperatures.csv").set_index("model")
y = (
    pd.read_csv(HERE / "refit_peaks/analysis/site_peaks.csv")
    .query("method=='historical'")
    .set_index("model")
)
z = pd.read_csv(HERE / "refit_peaks/coincident.csv").set_index("arm")
s = (HERE.parent / "table2_body.tex").read_text()
a = s.index("LightGBM & Calendar")
b = s.index(r"\addlinespace", a)
rows = []
for label, half, site, trust in [
    ("LightGBM & Calendar", "lgb_long_refit", "trees", "flag"),
    (" & Typical temperature", "lgb_long_tempclim_refit", "trees_typical", "climatology"),
    (" & Daily temperature", "lgb_long_temp_refit", "trees_temp", "temperature"),
]:
    assert x.loc[half, "slots"] == 1199016
    assert y.loc[site, "site_days"] == 21240
    row = [label]
    for m, key, score, cov in [
        (x, half, "crps", "cover80"),
        (y, site, "crps", "coverage"),
        (z, trust, "score", "coverage"),
    ]:
        row.extend([f"{m.loc[key, score]:.2f}", f"{m.loc[key, cov]:.1f}"])
    rows.append(" & ".join(row) + r"\\")
print(*rows, sep="\n")
(P / "table2_body.tex").write_text(s[:a] + "\n".join(rows) + "\n" + s[b:])
