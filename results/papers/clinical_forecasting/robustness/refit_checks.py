"""Recalculate the temperature contrasts after refitting the trees every 28 days."""

from pathlib import Path

import numpy as np
import pandas as pd
from bounds import compute_bounds as b
from weighting import weighting as w

root = Path(__file__).resolve().parent
T = "lgb_long_temp_refit"
cases = [
    ("refitted_with_calendar", T, w.RF),
    ("refitted_typical", T, "lgb_long_tempclim_refit"),
    ("daily_refitted", w.W, T),
]
roster, y, weights = w.load()
counts, loss = w.totals(1, roster, y, cases)
comparisons = pd.DataFrame(w.estimate(1, roster, weights, counts, loss, cases)[0])
matches = pd.read_csv(root / "temperature_pairs.csv").set_index(["model", "reference"])
for row in comparisons.query("weight=='site' and quantiles==13 and block_days==14").itertuples():
    ref = matches.loc[row.model, row.reference]
    np.testing.assert_allclose(
        [row.delta_pp, row.lo_pp, row.hi_pp], [ref.change, ref.lo, ref.hi], atol=1.0e-7, rtol=0.0
    )
comparisons.to_csv(root / "refit_weights.csv", index=False)
print(
    comparisons.query("block_days==14 and quantiles==13 and weight in ('site','import','trust')")[
        ["pair", "weight", "delta_pp", "lo_pp", "hi_pp"]
    ]
    .round(5)
    .to_string(index=False)
)
b.check_extrema()
with np.load(b.OUT / "panel.npz") as data:
    rows = pd.DataFrame(
        b.run(
            data["y"],
            pd.read_csv(b.OUT / "roster.csv").sort_values("j"),
            "test",
            1,
            [(a, c) for _, a, c in cases],
        )
    )
for row in rows.itertuples():
    np.testing.assert_allclose(
        row.observed_change, matches.loc[row.model, row.reference].change, atol=1.0e-7, rtol=0.0
    )
rows.to_csv(root / "refit_bounds.csv", index=False)
print(
    rows[["model", "reference", "observed_change", "improvement_lower", "improvement_upper"]]
    .round(5)
    .to_string(index=False)
)
