"""Regression checks for the matched temporal controls in the hospital copula study."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/hospital_forecast"))
from copula import Copulas, grids
from copula_dates import historical_issues
from spatial import LEVELS


def test_coupling_preserves_each_marginal_and_matched_site_paths():
    rng = np.random.default_rng(413)
    z = rng.standard_normal((30, 48, 3))
    z[0, 1, 1] = np.nan
    ranks = dict(Copulas(z).ranks(rng, 32))
    curves = np.broadcast_to(LEVELS, (48, 3, len(LEVELS)))
    quantiles = grids(curves, 32)
    assert quantiles[0, 0, 0] == LEVELS[0]
    assert quantiles[-1, 0, 0] == LEVELS[-1]
    for r in ranks.values():
        np.testing.assert_array_equal(
            np.sort(r, axis=0), np.broadcast_to(np.arange(32)[:, None, None], r.shape)
        )
    for model in ["gaussian", "student", "empirical"]:
        for site in range(3):
            coupled = sorted(map(tuple, ranks[model][:, :, site]))
            independent = sorted(map(tuple, ranks[model + "_time"][:, :, site]))
            assert coupled == independent


def test_historical_dates_always_precede_first_test_issue():
    dates = pd.date_range("2025-01-01", periods=121)
    x = pd.DataFrame(
        {
            "day": dates,
            "issue": dates.tz_localize("Europe/London") - pd.Timedelta(hours=7, minutes=30),
            "split": ["train"] * 90 + ["validation"] * 29 + ["gap", "test"],
        }
    )
    before = historical_issues(x)
    assert before.day.nunique() == 100
    assert before.day.max() + pd.Timedelta(days=1) < x.loc[x.split.eq("test"), "issue"].iloc[
        0
    ].tz_localize(None)
