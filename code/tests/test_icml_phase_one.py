"""Synthetic tests only. No private inputs or pre-existing score files are opened."""

import hashlib
import runpy
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "icml_2027" / "phase_one.py"
MODULE = runpy.run_path(str(SCRIPT))


def test_calendar_reservation():
    schedule = MODULE["schedule"]()
    start = date(2026, 6, 1)
    end = date(2026, 12, 1)
    lines = [
        f"{start + timedelta(days=d)},{site},1\n"
        for d in range((end - start).days)
        for site in range(77)
    ]
    assert len(set(lines)) == len(lines) == schedule["planned_cases"] == 14091
    assert lines[0] == "2026-06-01,0,1\n"
    assert lines[-1] == "2026-11-30,76,1\n"
    assert schedule["schedule_sha256"] == hashlib.sha256("".join(lines).encode("ascii")).hexdigest()
    assert schedule["schedule_sha256"] in (SCRIPT.parents[3] / "TEST_LOCK.md").read_text()


def test_count_by_type_and_date_without_reading_outcomes(tmp_path):
    source = tmp_path / "synthetic.parquet"
    table = pa.table(
        {
            "mpxn": ["A", "B", "B", "C", "D", "E"],
            "site_code": ["a", "a", "a", "b", "c", "d"],
            "organisation_name": ["z", "z", "z", "z", "y", "x"],
            "reading_type": ["1", "3", "3", "2", "6", "1"],
            "energy_type": ["elec"] * 5 + ["gas"],
            "datetime": [datetime(2026, 5, d, 23, 30, tzinfo=UTC) for d in (8, 8, 8, 9, 10, 9)],
        }
    )
    pq.write_table(table, source, row_group_size=1)
    counts = MODULE["inventory"](source)
    active = counts["electricity_123"]
    assert active["rows"] == 4
    assert active["meters"] == 3
    assert active["site_codes"] == 2
    assert active["trusts"] == 1
    assert active["rows_after_previous_end"] == 1
    assert counts["delivery"]["rows_after_previous_end"] == 3
    assert counts["electricity_1"]["rows"] == 1
    assert counts["electricity_1"]["rows_after_previous_end"] == 0
    assert counts["electricity_1"]["last_stamp"].startswith("2026-05-08T23:30")
