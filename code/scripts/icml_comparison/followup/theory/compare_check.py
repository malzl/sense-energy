"""Numerical checks of the transparent and decoder-only corrections."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
OUT = ROOT / "results/experiments/icml_comparison/followup"
if __name__ == "__main__":
    score = pd.read_csv(OUT / "theory/comparators.csv")
    keys = ["data", "mix", "seed", "reg", "model", "alignment", "evaluated"]
    for col in ["baseline", "adjusted"]:
        all_hours = score.pivot(index=keys, columns="window", values=col)
        np.testing.assert_allclose(
            all_hours.full, (18 * all_hours.interior + 30 * all_hours.edges) / 48
        )
    df = score.query('model=="state" and window=="full"')
    other = pd.read_csv(OUT / "alignment/scores.csv").query("seed<4")
    z = df.merge(other, on=[k for k in keys if k != "model"], validate="1:1")
    assert len(z) == 384
    print(len(z), "rows, maximum absolute difference", abs(z.adjusted - z.later).max())
    np.testing.assert_allclose(z.adjusted, z.later, atol=1.0e-6, rtol=0)
    np.testing.assert_allclose(z.baseline, z.original, atol=1.0e-6, rtol=0)
    shift = pd.read_csv(OUT / "theory/shift.csv")
    for col in ["adjusted", "original"]:
        tab = shift.pivot(
            index=["schedule", "model", "alignment", "seed"], columns="stratum", values=col
        )
        np.testing.assert_allclose(tab["all"], (1174 * tab.four + 874 * tab.other) / 2048)
