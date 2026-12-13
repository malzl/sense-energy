"""Issue-time lagging and ensemble member identities in engineered forecast inputs."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/hospital_forecast"))
from engineered_stack import combine_weights
from engineered_visits import estimate
from engineered_weather import interpolation


def test_released_footfall_features_ignore_the_target_and_recent_unreleased_values():
    days = pd.date_range("2024-01-01", periods=115)
    series = pd.DataFrame({"S": (days.dayofweek + 1) * 25 + np.arange(len(days))}, index=days)
    frame = pd.DataFrame({"day": [days[-1]], "site": ["S"]})
    for h in (1, 7, 14):
        for delay in (1, 7):
            a, actual = estimate(series, frame, h, delay)
            changed = series.copy()
            changed.iloc[-(h + delay) :] += 5000
            b, new_actual = estimate(changed, frame, h, delay)
            assert actual.item() != new_actual.item()
            for field in a:
                np.testing.assert_array_equal(a[field], b[field])


def test_weather_interpolation_preserves_member_identity_within_an_issued_path():
    curves = np.array(
        [
            [
                [
                    [[100 * d + 30 * j + 5 * t + m for m in range(10)] for t in range(9)]
                    for _ in range(3)
                ]
                for j in range(2)
            ]
            for d in range(2)
        ]
    )
    hrs = np.array([[3.0, 12.0, 16.5], [24.0, 30.0, 48.0]])
    out = interpolation(curves, np.array([0, 1]), np.array([1, 0]), np.array([2, 0]), hrs)
    expected = np.array([30, 100])[:, None, None] + (5 * hrs / 6)[:, :, None] + np.arange(10)
    np.testing.assert_allclose(out, expected)


def test_combination_can_learn_which_forecast_contains_the_signal():
    obs = np.tile(np.arange(1.0, 11.0), 40)
    good = np.tile(obs[:, None], (1, 13))
    w = combine_weights([good, good + 3], obs, np.ones(len(obs)), np.arange(len(obs)) % 4)
    np.testing.assert_allclose(w.sum(), 1)
    assert w[0] > 0.999
