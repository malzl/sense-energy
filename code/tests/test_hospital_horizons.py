"""Calendar and meter availability regressions for the fixed-target lead comparison."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/hospital_forecast"))
from horizon_baselines import seasonal_indices
from horizon_design import LEADS, TZ, at_lead


@pytest.mark.parametrize(
    ("date", "hours_to_midnight"),
    [("2025-03-31", 150.5), ("2025-10-27", 152.5)],
)
def test_same_local_target_across_clock_changes(date, hours_to_midnight):
    day = pd.Timestamp(date)
    midnight = day.tz_localize(TZ)
    utc = pd.date_range(midnight - pd.Timedelta(days=60), periods=62 * 48, freq="30min", tz=TZ)
    first = utc.get_loc(midnight)
    keys = pd.DataFrame({"first": [first], "j": [0], "day": [day]})
    a = {"utc": utc.as_unit("ns").asi8, "y": np.ones((len(utc), 1))}
    for lead in LEADS:
        item = at_lead(keys, a, lead).iloc[0]
        assert item["first"] == first and item.eligible
        assert item.issue.hour == 16 and item.issue.minute == 30
        assert item.issue.date() == (day - pd.Timedelta(days=lead)).date()
        assert utc[item["last"]] + pd.Timedelta(minutes=30) == item.issue
        if lead == 7:
            assert (midnight - item.issue) / pd.Timedelta(hours=1) == hours_to_midnight
    last = at_lead(keys, a, 14)["last"].item()
    a["y"][last - 47 : last + 1] = np.nan
    assert not at_lead(keys, a, 14).eligible.item()
    a["y"][last + 1 :] = 9999
    assert not at_lead(keys, a, 14).eligible.item()


def test_weekly_reference_is_the_latest_available_even_at_fortnight_lead():
    last = 2000
    t = np.array([last + 16, last + 336, last + 337, last + 688])
    ref = seasonal_indices(t, last, 336)
    assert np.all(ref <= last)
    assert np.all(ref + 336 > last)
    assert np.all((t - ref) % 336 == 0)
