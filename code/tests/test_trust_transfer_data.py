"""The frozen roster and local-time forecast windows cannot depend on later readings."""

from pathlib import Path

import numpy as np
import pandas as pd

from sense_energy.experiments import trust_transfer_data as td


def test_meter_quality_comes_from_original_records(tmp_path: Path):
    raw = tmp_path / "raw"
    raw.mkdir()
    grid = pd.date_range("2024-01-01", periods=5, freq="30min", tz="UTC")
    readings = pd.DataFrame(
        {
            "datetime": [grid[0], grid[0], grid[1], grid[2], grid[3], grid[4]],
            "mpxn": ["M"] * 6,
            "site_code": ["A"] * 6,
            "energy_type": ["elec"] * 6,
            "reading_type": ["1", "1", "2", "3", "1", "6"],
            "consumption": [1.0, 2.0, 3.0, 4.0, 0.0, 5.0],
        }
    )
    readings.to_parquet(raw / "nhs_trust_consumption_data.parquet", index=False)
    actual = td._actual_meters(tmp_path, grid, pd.Series({"M": "A"}))
    np.testing.assert_equal(actual.M.to_numpy(), [2.0, np.nan, np.nan, np.nan, np.nan])


def test_enrollment_uses_shortest_history_and_requires_all_active_members():
    index = pd.date_range("2024-08-01", "2025-02-01", freq="30min", tz="UTC")
    origin = td.transfer_origins(index, "2025-01-01", "2025-01-01")[0]
    m = pd.DataFrame(np.nan, index=index, columns=["M1", "M2", "M3"])
    m.iloc[origin.history_start[2] :, 0:2] = [1.0, 2.0]
    # A new meter first appearing at the cutoff can never enter the fixed roster.
    m.iloc[origin.history_stop :, 2] = 5000.0
    m.iloc[origin.target_pos[1], 1] = np.nan
    mapping = pd.Series({"M1": "A", "M2": "A", "M3": "B"})
    meta = pd.DataFrame(index=pd.Index(["A", "B"], name="site_code"))
    p = td._enroll(m, mapping, meta, origin, 0.85, 0.10)
    assert p.cohort.enrolled.to_dict() == {"A": True, "B": False}
    assert p.meters.active.to_dict() == {"M1": True, "M2": True, "M3": False}
    assert p.actual.iloc[origin.target_pos[0]].A == 3.0
    assert np.isnan(p.actual.iloc[origin.target_pos[1]].A)
    assert td.case_eligibility(p, [origin], weeks=(2,)).iloc[0, 0]
    assert not td.case_eligibility(p, [origin]).iloc[0, 0]
    m.iloc[origin.history_stop :] = np.nan
    truncated = td._enroll(m, mapping, meta, origin, 0.85, 0.10)
    pd.testing.assert_frame_equal(p.cohort, truncated.cohort)
    pd.testing.assert_frame_equal(
        td.case_eligibility(p, [origin]), td.case_eligibility(truncated, [origin])
    )


def test_local_week_lengths_and_clock_change_targets():
    index = pd.date_range("2024-11-01", "2025-11-05", freq="30min", tz="UTC")
    spring, after_spring = td.transfer_origins(index, "2025-03-30", "2025-03-31", 1)
    autumn, after_autumn = td.transfer_origins(index, "2025-10-26", "2025-10-27", 1)
    assert len(spring.target_pos) == 46 and len(autumn.target_pos) == 50
    assert after_spring.history_stop - after_spring.history_start[2] == 670
    assert after_autumn.history_stop - after_autumn.history_start[2] == 674
    for o in (spring, after_spring, autumn, after_autumn):
        assert index[o.history_stop - 1] + td.HALF_HOUR == o.issue_time
        assert o.issue_time.tz_convert("Europe/London").strftime("%H:%M") == "16:30"
        assert index[o.target_pos[0]] > o.issue_time


def test_selection_counts_trust_peaks_only_with_all_enrolled_supplies():
    from sense_energy.experiments.trust_transfer_cohort import selection_tables

    index = pd.date_range("2024-08-01", "2025-01-05", freq="30min", tz="UTC")
    origins = td.transfer_origins(index, "2025-01-01", "2025-01-02", stride_days=1)
    ids = pd.Index(["A", "B", "C"], name="site_code")
    values = pd.DataFrame(1.0, index=index, columns=ids)
    # One gap removes the two-site trust's whole peak on the first date.
    values.loc[index[origins[0].target_pos[17]], "B"] = np.nan
    meta = pd.DataFrame(
        {
            "enrolled": True,
            "in_poc": [True, False, True],
            "chp": False,
            "organisation_type": "COMMUNITY",
            "commissioning_region": "LONDON COMMISSIONING REGION",
            "trust_id": ["X", "X", "Y"],
        },
        index=ids,
    )
    registry = pd.DataFrame(
        {
            "site_code": ["A", "C", "D"],
            "trust_code": ["X", "Y", "Z"],
            "trust_type": "COMMUNITY",
            "commissioning_region": "LONDON COMMISSIONING REGION",
            "site_type": "Non inpatient",
            "gia_m2": 2000.0,
            "chp_units": 0.0,
        }
    )
    outputs = selection_tables(td.TransferPanel(values, meta, pd.DataFrame()), origins, registry)
    flow = outputs["cohort_flow"].set_index("group")
    assert flow.loc["enrolled", "matched_eric_sites"] == 2
    count = outputs["cohort_availability"].set_index("group")
    assert count.loc["all enrolled", "three_histories_and_complete_target"] == 5
    peaks = outputs["trust_availability"].set_index("group")
    assert peaks.loc["multiple enrolled sites", "complete_peak_days"] == 1
    assert peaks.loc["one enrolled site", "complete_peak_days"] == 2
