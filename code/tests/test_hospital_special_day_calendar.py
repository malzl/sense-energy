"""Calendar boundary, overlap and working-day conventions of the hospital evaluation."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/hospital_forecast"))
from special_day_calendar import calendar_for, relative_days


def test_local_event_distances_use_whole_episodes_and_keep_equidistant_dates():
    days = pd.date_range("2025-01-03", "2025-01-14")
    events = pd.to_datetime(["2025-01-01", "2025-01-05", "2025-01-06", "2025-01-08", "2025-01-13"])
    r = relative_days(days, events, "event")
    assert tuple(r.loc["2025-01-03"]) == (2, 2, "equidistant")
    assert tuple(r.loc["2025-01-05"]) == (0, 0, "event")
    assert tuple(r.loc["2025-01-06"]) == (0, 0, "event")
    assert tuple(r.loc["2025-01-07"]) == (1, 1, "equidistant")
    assert tuple(r.loc["2025-01-10"]) == (2, 3, "2–3 days after")
    assert tuple(r.loc["2025-01-11"]) == (3, 2, "2–3 days before")
    assert r.loc["2025-01-14", "band"] == "1 day after"


def test_public_dates_festive_break_and_conflicting_event_labels():
    main = calendar_for("main").set_index("day")
    assert set(main.index[main.bank_holiday]) == set(
        pd.to_datetime(
            [
                "2025-08-25",
                "2025-12-25",
                "2025-12-26",
                "2026-01-01",
                "2026-04-03",
                "2026-04-06",
                "2026-05-04",
            ]
        )
    )
    assert main.loc["2025-08-22", "calendar_kind"] == "day before a bank holiday"
    assert main.loc["2025-08-22", "proximity_band"] == "2–3 days before"
    assert main.loc["2025-08-24", "calendar_class"] == "normal"  # ordinary Sunday
    assert main.loc["2025-08-24", "proximity_band"] == "1 day before"
    assert not main.loc["2025-08-24", "clean_normal"]
    assert main.loc["2026-01-02", "calendar_kind"] == "Christmas period"
    assert main.loc["2026-01-02", "cold_spell"]
    assert main.loc["2026-01-02", "direct_event_types"] == 2
    assert main.loc["2026-04-07", "calendar_kind"] == "day after a bank holiday"
    assert main.loc["2026-04-07", "strike"]
    # Spring bank holiday is beyond the end of the test but remains a valid next anchor.
    assert main.loc["2026-05-08", "days_to_special"] == 17


def test_compact_cohort_reaches_across_calendar_year_boundary():
    linked = calendar_for("mobility").set_index("day")
    assert len(linked) == 61
    assert set(linked.index[linked.bank_holiday]) == set(
        pd.to_datetime(["2024-12-25", "2024-12-26"])
    )
    assert linked.loc["2024-12-31", "calendar_name"] == "between Christmas and New Year"
    assert linked.loc["2024-12-31", "days_to_cold_spell"] == 2
    assert not linked.strike.any()
    assert linked.calendar_class.eq("proximity").sum() == 0
    assert (linked.loc[linked.clean_normal, "event_types_within_3_days"] == 0).all()


def test_forecast_closeness_switches_at_local_midnight_and_resets_each_festive_day():
    from special_day_daily import closeness

    stamps = pd.to_datetime(
        [
            "2025-08-24 22:30",
            "2025-08-24 23:00",
            "2025-08-25 23:00",
            "2025-12-24 12:00",
            "2025-12-28 12:00",
        ],
        utc=True,
    ).as_unit("ns")
    features = closeness(stamps.asi8)
    assert features["near_next_special"][0] == 0.5
    assert features["near_previous_special"][0] < 0.02
    assert features["near_previous_special"][2] == 0.5
    for channel in features.values():
        assert channel[[1, 3, 4]].tolist() == [1, 1, 1]
