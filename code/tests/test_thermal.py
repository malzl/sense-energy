"""Integrating a weather path preserves threshold crossings, elapsed time and gaps."""

import numpy as np
import pandas as pd

from sense_energy.features.thermal import LOCAL, degree_days, free_running


def test_crossing_and_both_exposures_on_one_day():
    # A symmetric 12→24→12 Celsius day has zero cooling on the daily mean
    # and two six-hour triangles above 18 Celsius.
    out = degree_days([0, 12, 24], np.array([[12.0, 24.0, 12.0], [12.0, np.nan, 12.0]]))
    np.testing.assert_allclose(out["cdd18"], [1.5, np.nan])
    assert out["hdd15_5"][0] > 0


def test_degree_days_follow_elapsed_time_across_clock_changes():
    for day, expected in [("2024-03-31", 23), ("2024-10-27", 25)]:
        start = pd.Timestamp(day, tz=LOCAL)
        hours = ((start + pd.DateOffset(days=1)) - start).total_seconds() / 3600
        assert hours == expected
        dose = degree_days([0, hours], np.array([10.0, 10.0]))["hdd15_5"]
        np.testing.assert_allclose(dose, 5.5 * expected / 24)


def test_free_running_equilibrium_and_gap_reset():
    temp = np.full((800, 2), 10.0)
    temp[400, 0] = np.nan
    pred = free_running(temp, [3.0, np.nan])
    assert np.isnan(pred[:100, 0]).all() and np.isnan(pred[:, 1]).all()
    np.testing.assert_allclose(pred[399, 0], 10.0 + 4 / 1.5)
    assert np.isnan(pred[400:500, 0]).all()
    np.testing.assert_allclose(pred[-1, 0], pred[399, 0])
