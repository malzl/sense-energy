"""Populate the matched intraday table after the long-history run concludes."""

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).parent.resolve()
S = ROOT.parent / "update/scores"
v = pd.read_csv(S / "long_coverage.csv").iloc[0]
q = pd.read_csv(S / "nhs_long.csv").query('ref=="issued" and metric=="crps"').set_index("method")
d = pd.read_csv(S / "nhs_long.csv").query('ref=="residual" and metric=="crps"').set_index("method")
assert v.matched_issues == 5 * v.matched_days and v.computed >= v.matched_issues
assert q.N.eq(v.matched_days).all() and q.series.eq(v.matched_series).all()
assert v.original_issues == 106200 and v.matched_series == 77
r = d.loc["new_32768"]
np.testing.assert_allclose(r["mean"] - r.ref_mean, r["diff"], atol=1.0e-10, rtol=0.0)
assert r.high < 0 and d.loc["new_1344", "low"] > 0
models = {
    "issued": "Original Chronos-3 Large",
    "copula": "Conditional copula",
    "tree_x": "LightGBM update",
    "residual": "Neural correction to the original median",
    "transport": "Neural correction with three candidate levels",
    "new_1344": "Chronos-3 Large with 28 days of readings",
    "new_32768": "Chronos-3 Large with up to 32,768 half hours",
}
tab = []
for k, label in models.items():
    a = q.loc[k]
    gain = f"{100 * (1 - a['mean'] / a.ref_mean):.1f}" if k != "issued" else "---"
    tab.append(f"{label} & {a['mean']:.3f} & {gain}" + r" \\")
(ROOT / "intraday_rows.tex").write_text("\n".join(tab) + "\n")
msg = (
    f"The longer history reversed the comparison. With four weeks of readings, a new Chronos-3 forecast scored worse than the correction to the original median. With up to 32,768 half hours of readings, Chronos-3 scored better at {int(r.negative)} of {int(v.matched_series)} sites. The paired difference in CRPS was "
    + "$"
    + f"{r['diff']:.3f}$ (95\\% interval $[{r.low:.3f},{r.high:.3f}]$). "
    + "The improvement was present at each of the three leads. The results support an update with a long meter history. They provide little evidence for a new neural correction."
)
(ROOT / "long_result.tex").write_text(msg + "\n")
print(msg)
