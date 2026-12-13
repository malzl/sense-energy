"""Write an aggregate table for the supplement only after independent model verification."""

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
S = HERE / "shap"
check = json.loads((S / "checks.json").read_text())
assert check["archive_reproduced"] and check["max_abs_additivity_residual_kwh"] < 1e-8
t = pd.read_csv(S / "groups.csv").set_index(["subset", "name"])
rows = []
for name, label in [
    ("Meter history", "Meter readings (20)"),
    ("Clock and weekday", "Time of day and weekday (5)"),
    ("Holiday indicators", "Bank holiday indicators (3)"),
    ("Earlier holiday imports", "Earlier bank holiday imports (1)"),
    ("Temperature", "Temperature (8)"),
]:
    values = []
    for category in ["All", "Ordinary weekday", "Weekend", "Bank holiday", "Cold", "Middle", "Hot"]:
        row = t.loc[category, name]
        values.append(f"{row.mean_abs_pct:.2f}")
    rows.append(label + " & " + " & ".join(values) + r"\\")
print("\n".join(rows))
(HERE.parent / "focused/shap_rows.tex").write_text(
    r"\newcommand{\shaprows}{%" + "\n" + "\n".join(rows) + "\n}\n"
)
print(
    t.loc[
        (slice(None), "Temperature"), ["mean_abs_pct", "sample_se_abs_pct", "mean_signed_pct"]
    ].round(4)
)
