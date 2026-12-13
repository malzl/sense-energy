"""Numerical checks for scoring joint hospital electricity scenarios."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

source = Path(__file__).parents[1] / "scripts/hospital_forecast/copula_scores.py"
spec = importlib.util.spec_from_file_location("copula_scores", source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_joint_scores_agree_with_explicit_empirical_distribution():
    rng = np.random.default_rng(413)
    draws = rng.uniform(0, 20, size=(5, 6, 3))
    y = rng.uniform(0, 20, size=(6, 3))
    scales = np.array([3, 5, 12])
    out = module.score_day(draws, y, scales)

    totals = draws.sum(axis=-1)
    crps = np.abs(totals - y.sum(axis=-1)).mean() - 0.5 * np.abs(totals[:, None] - totals).mean()
    peaks = totals.max(axis=1)
    peak_crps = (
        np.abs(peaks - y.sum(axis=-1).max()).mean() - 0.5 * np.abs(peaks[:, None] - peaks).mean()
    )

    def distance(x):
        return np.sqrt(np.square(x).mean(axis=-1))

    energy = (
        distance((draws - y) / scales).mean()
        - 0.5 * distance((draws[:, None] - draws) / scales).mean()
    )
    vector_terms = []
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        realized = np.abs(y[:, i] / scales[i] - y[:, j] / scales[j]) ** 0.5
        expected = (np.abs(draws[:, :, i] / scales[i] - draws[:, :, j] / scales[j]) ** 0.5).mean(
            axis=0
        )
        vector_terms.append(np.square(expected - realized))
    assert out["aggregate_crps_kwh"] == pytest.approx(crps)
    assert out["peak_crps_kwh"] == pytest.approx(peak_crps)
    assert out["aggregate_ncrps"] == pytest.approx(100 * crps / scales.sum())
    assert out["energy_score"] == pytest.approx(energy)
    assert out["variogram_score"] == pytest.approx(np.mean(vector_terms))


@pytest.mark.parametrize("steps", [46, 48, 50])
def test_peak_timing_uses_first_tie_and_elapsed_half_hours(steps):
    draws = np.zeros((2, steps, 1))
    draws[0, [0, 2], 0] = 4
    draws[1, -1, 0] = 4
    actual = np.zeros((steps, 1))
    actual[[steps - 2, steps - 1], 0] = 4
    out = module.score_day(draws, actual, [1])
    assert out["peak_timing_mae_h"] == (steps - 2) / 2
    assert out["peak_timing_crps_h"] == pytest.approx((steps - 1) / 8)
    assert out["peak_crps_kwh"] == 0
    assert out["peak_coverage80"] == 1
    assert out["peak_width80_kwh"] == 0
    assert out["energy_score"] == pytest.approx(out["aggregate_crps_kwh"])
    assert np.isnan(out["variogram_score"])


def test_site_dependence_alone_can_change_trust_peak_distribution():
    paired = np.array([[[0.0, 0.0]], [[2.0, 2.0]]])
    reversed_sites = paired.copy()
    reversed_sites[:, :, 1] = reversed_sites[::-1, :, 1]
    actual = np.array([[2.0, 2.0]])
    together = module.score_day(paired, actual, [1, 1])
    apart = module.score_day(reversed_sites, actual, [1, 1])
    assert together["peak_crps_kwh"] == 1
    assert apart["peak_crps_kwh"] == 2
    assert together["peak_coverage80"] == 1
    assert apart["peak_coverage80"] == 0
    assert together["variogram_score"] == 0
    assert apart["variogram_score"] == pytest.approx(2)
    with pytest.raises(ValueError, match="finite"):
        module.score_day(paired, [[np.nan, 2]], [1, 1])
