"""Cross-check published CRPS across tables, graphics, site scores and paired differences."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

A = Path(__file__).resolve().parent
N = A.parent
sys.path.insert(0, str(N / "hierarchy"))
from verify import verify_scores  # noqa: E402


def check():
    scores = pd.read_csv(A / "benchmark.csv").set_index(["model", "lead"])
    assert len(scores) == 57 and scores.index.is_unique
    archived = pd.read_csv(
        N.parent / "advance_information_ncomms/figures/fig2_scores/summary.csv"
    ).set_index(["model", "lead"])
    np.testing.assert_allclose(scores.crps, archived.loc[scores.index, "crps"], rtol=0, atol=1.0e-6)
    d1 = scores.xs(1, level="lead")
    sites = pd.read_csv(A / "sites.csv").pivot(index="site", columns="model", values="crps")
    assert sites.shape == (77, 18) and sites.notna().all().all()
    np.testing.assert_allclose(sites.mean(), d1.loc[sites.columns, "crps"], atol=1.0e-8)
    key = "large_c32768_none"
    assert sites.idxmin(axis=1).eq(key).sum() == 55
    assert (sites[["lgb_long", "lgb_long_refit"]].min(axis=1) > sites[key]).all()
    for fig in ("fig2b_lead", "fig2c_history"):
        z = (
            pd.read_csv(N / "figures" / f"{fig}_data.csv")
            .query("drawn")
            .set_index(["model", "lead"])
        )
        np.testing.assert_allclose(z.crps, scores.loc[z.index, "crps"], atol=0.000051)
    for row in pd.read_csv(A / "pairs.csv").itertuples():
        assert (
            abs(
                row.change
                - scores.loc[(row.model, row.lead), "crps"]
                + scores.loc[(row.rival, row.lead), "crps"]
            )
            < 2e-8
        )
    temp = pd.read_csv(A / "temperatures.csv").set_index(["period", "model"])
    for row in pd.read_csv(A / "temperature_pairs.csv").itertuples():
        assert (
            abs(
                row.change
                - temp.loc[(row.period, row.model), "crps"]
                + temp.loc[(row.period, row.reference), "crps"]
            )
            < 2e-8
        )
    peak = pd.read_csv(A / "site_peaks.csv").set_index(["model", "method"])
    assert peak.site_days.eq(21240).all() and peak.sites.eq(77).all()
    for row in pd.read_csv(A / "peak_pairs.csv").itertuples():
        assert (
            abs(
                row.change
                - peak.loc[(row.forecast, row.method), row.metric]
                + peak.loc[(row.reference, row.reference_method), row.metric]
            )
            < 2e-8
        )
    hours = pd.read_csv(A / "matched_profiles.csv").set_index("model")
    assert hours.days.eq(21240).all()
    assert round(hours.loc["large_c32768_temp", "cover"], 1) == 81.4
    assert round(peak.loc[("temperature", "historical"), "coverage"], 1) == 69.9
    for row in pd.read_csv(N / "calendar/calendar_contrasts.csv").itertuples():
        assert abs(row.calendar - row.baseline - row.change) < 2.0e-8
    assert pd.read_csv(A / "visits_crps.csv").half_hours.item() == 87204
    print("All checks passed for the comparisons of electricity imports and site peaks.")


if __name__ == "__main__":
    verify_scores()
    check()
