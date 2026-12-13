"""Verify the paired estimates and the numerical values reported in the research note.

Requires only the aggregate outputs, pandas and numpy. Run from any directory.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/experiments/hospital_weather_mc"


def verify_pairs(folder, prefix):
    if prefix:
        scores = pd.read_csv(folder / "chronos_spread.csv")
        pairs = pd.read_csv(folder / "chronos_spread_pairs.csv")
        pairs["version"] = pairs["reference_version"] = scores["version"] = "adjusted"
        scores["cases"] = scores["n"]
    else:
        scores = pd.read_csv(folder / "scores.csv")
        pairs = pd.read_csv(folder / "paired.csv")
    data = scores.set_index(["target", "method", "version"], verify_integrity=True)
    for row in pairs.itertuples():
        a = data.loc[row.target, row.method, row.version]
        b = data.loc[row.target, row.reference, row.reference_version]
        assert a.cases == b.cases == row.n
        assert abs(a.crps - b.crps - row.delta) < 2e-9
        assert row.lo <= row.hi and 0 < row.n_draws <= 3999
    return data


def main():
    s = verify_pairs(OUT, False)
    verify_pairs(OUT, True)
    verify_pairs(OUT / "tigge", False)
    peaks = verify_pairs(OUT / "tigge", True).loc["peak"]
    assert peaks.n.eq(21_240).all()
    np.testing.assert_allclose(
        peaks.loc[[("original", "adjusted"), ("constant", "adjusted")], ["crps", "cover"]],
        [[13.33378044, 69.93264760], [13.26205290, 78.23088734]],
        atol=1e-7,
        rtol=0,
    )
    direct = s.loc["peak"].xs("calibrated", level="version")
    assert direct.cases.eq(21_322).all()
    assert s.loc["half_hour"].cases.eq(1_092_118).all()
    q, mid, draws = direct.loc[["ecc_q", "ecc_mid", "ecc_r9996"], "crps"]
    assert round((q - mid) / (q - draws) * 100) == 91
    assert round(100 * (q - draws) / q, 3) == 0.004
    ref = pd.read_csv(OUT / "peak_reference/scores.csv").query("cohort=='matched'")
    assert ref.site_days.eq(19_095).all()
    np.testing.assert_allclose(
        ref.set_index("model").loc[["temperature", "ecc_r9996"], "crps"],
        [13.19219422, 15.29591437],
        atol=1e-7,
        rtol=0,
    )
    chronos = pd.read_csv(OUT / "chronos/scores.csv").set_index("arm")
    assert chronos.half_hours.eq(130_840).all()
    pilot = chronos.loc["mean", "crps_pct"] - chronos.loc["control", "crps_pct"]
    assert abs(pilot + 0.01104589) < 1e-7
    print("Paired comparisons, sample sizes and headline results verified.")


if __name__ == "__main__":
    main()
