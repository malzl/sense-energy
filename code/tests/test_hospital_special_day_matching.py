"""Weekday matching and equal-site weights on paired local clock readings."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/hospital_forecast"))
from special_day_matched import match_days, pair_slots, summarize_dates


def test_matching_preserves_scarce_controls_and_rejects_different_weekdays():
    # The first exposure can use either normal date. The second can only use May 19.
    exposed = pd.to_datetime(["2025-05-12", "2025-05-26"])
    controls = pd.to_datetime(["2025-05-05", "2025-05-19", "2025-05-27"])
    result = match_days(exposed, controls, limit=7)
    assert result == {exposed[0]: controls[0], exposed[1]: controls[1]}
    assert not match_days(exposed, controls[-1:], limit=42)


def test_dst_matches_equal_civil_occurrences_and_uses_shared_observations_per_site():
    normal = np.arange(48)
    fall = np.r_[0, 1, 2, 3, 2, 3, np.arange(4, 48)]
    slots = np.r_[normal, fall]
    keys = pd.DataFrame({"first": [0, 0, 48, 48], "n": [48, 48, 50, 50], "j": [1, 2, 2, 1]})
    y = np.ones((4, 50))
    y[0, 6:] = np.nan
    y[2, 3] = np.nan
    left, right, weights, sites = pair_slots(keys.iloc[:2], keys.iloc[2:], y, slots)
    assert sites == 2
    assert len(left) == 6 + 47
    np.testing.assert_array_equal(slots[left % 50], slots[48 + right % 50])
    assert not {4, 5}.intersection(right % 50)
    assert np.isclose(weights[left // 50 == 0].sum(), 0.5)
    assert np.isclose(weights[left // 50 == 1].sum(), 0.5)


def test_date_contrast_weights_days_equally_and_deletes_whole_episodes():
    days = pd.to_datetime(["2025-01-01", "2025-01-02", "2025-05-01"])
    pairs = pd.DataFrame(
        {
            "day": days,
            "control": days - pd.Timedelta(days=14),
            "episode": [days[0], days[0], days[2]],
            "other_family_nearby": False,
            "peak_event": [10, 10, 100],
            "peak_normal": [5, 5, 5],
        }
    )
    result = summarize_dates({}, pairs, ["peak"])[0]
    assert result["dates"] == 3 and result["episodes"] == 2
    assert result["difference"] == 35
    assert np.isnan(result["p025"])
    assert (result["leave_one_episode_out_min"], result["leave_one_episode_out_max"]) == (5, 95)
