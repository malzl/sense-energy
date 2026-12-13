"""An onboarding forecast can depend only on the local history disclosed at issue."""

import numpy as np
import pandas as pd

from sense_energy.experiments.trust_transfer_data import transfer_origins
from sense_energy.experiments.trust_transfer_pooled import (
    conditional_interval_diagnostics,
    cqr_interval_score,
    interval_score,
    site_blocks,
)


def test_features_ignore_undisclosed_past_and_not_yet_completed_readings():
    index = pd.date_range("2024-07-01", "2025-02-01", freq="30min", tz="UTC")
    kw = pd.DataFrame({"A": 50 + np.arange(len(index)) % 336}, index=index)
    origin = transfer_origins(index, "2025-01-01", "2025-01-01")[0]
    eligible = pd.DataFrame({"A": [True]}, index=[origin.target_day])
    for weeks in (2, 6, 12):
        expected = site_blocks(kw, [origin], eligible, weeks)
        changed = kw.copy()
        changed.iloc[: origin.history_start[weeks]] += 3000
        changed.iloc[origin.history_stop :] += 1500
        actual = site_blocks(changed, [origin], eligible, weeks)
        np.testing.assert_array_equal(expected.x, actual.x)
        np.testing.assert_array_equal(expected.profile, actual.profile)
        assert (expected.x[:, :, -1] == 1).all()
        assert np.all(expected.y != actual.y)


def test_calibration_radius_depends_only_on_source_residuals():
    source = np.array([[10.0, 9.0], [14.0, 13.0]])
    observed = np.array([[12.0], [14.0]])
    correct = interval_score(
        source, source - 2, np.ones_like(source), observed, observed, np.ones_like(observed)
    )
    changed = interval_score(
        source, source - 2, np.ones_like(source), observed + 100, observed, np.ones_like(observed)
    )
    assert correct[0] == changed[0] == 2
    assert correct[3][0] == 2 and changed[3][0] == 0


def test_cqr_adapts_to_heteroscedastic_diurnal_spread_and_ignores_target_residuals():
    rng = np.random.default_rng(19)
    idx = pd.date_range("2025-01-01", periods=96, freq="30min", tz="UTC")
    # Night slots have sigma=1, daytime slots have sigma=8
    hour = idx.tz_convert("Europe/London").hour.to_numpy()
    sigma = np.where((hour >= 9) & (hour < 17), 8.0, 1.0)[:, None]
    src_y = 50.0 + rng.normal(0, sigma, size=(96, 4))
    src_lo = 50.0 - 1.0 * sigma
    src_hi = 50.0 + 1.0 * sigma
    te_y = 50.0 + rng.normal(0, sigma, size=(96, 2))
    te_lo = 50.0 - 1.0 * sigma
    te_hi = 50.0 + 1.0 * sigma
    scale = np.full_like(src_y, 50.0)
    te_scale = np.full_like(te_y, 50.0)

    cqr = cqr_interval_score(src_y, src_lo, src_hi, scale, te_y, te_lo, te_hi, te_scale)
    cqr_perturbed = cqr_interval_score(
        src_y, src_lo, src_hi, scale, te_y + 500.0, te_lo, te_hi, te_scale
    )
    assert cqr[0] == cqr_perturbed[0]  # donor-only conformal adjustment
    diag = conditional_interval_diagnostics(cqr[6], cqr[7], te_y, idx)
    assert 60.0 <= diag["workday_09_17_coverage_pct"] <= 98.0
    assert diag["two_bound_pinball_pct_of_demand"] > 0.0
