"""Coverage inventory and schedule digest. Never opens consumption or forecast values.

With no arguments this script uses the proposed dates and the size of the
historical roster only. Run --inventory on an authorised UK machine only.
It prints aggregate metadata and cannot activate a test set or run a model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

START = date(2026, 6, 1)
END = date(2026, 11, 30)
PREVIOUS_END = date(2026, 5, 8)
SITES = 77


def schedule() -> dict[str, str | int]:
    """Hash the complete planned schedule, in date order and then by roster index."""
    digest = hashlib.sha256()
    days = (END - START).days + 1
    for offset in range(days):
        day = START + timedelta(days=offset)
        for j in range(SITES):
            digest.update(f"{day.isoformat()},{j},1\n".encode("ascii"))
    return {
        "status": "reserved schedule only",
        "start": START.isoformat(),
        "end": END.isoformat(),
        "dates": days,
        "planned_cases": days * SITES,
        "schedule_sha256": digest.hexdigest(),
    }


def inventory(path: Path) -> dict[str, dict]:
    """Count distinct non-null identifiers and date bounds in the raw delivery."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    ids = ("mpxn", "site_code", "organisation_name")
    columns = ["datetime", "energy_type", "reading_type", *ids]
    keys = ("delivery", "electricity_123", "electricity_1")
    counts = {key: 0 for key in keys}
    distinct = {key: {col: set() for col in ids} for key in keys}
    bounds = {key: [] for key in keys}
    later = {key: 0 for key in keys}
    for batch in pq.ParquetFile(path).iter_batches(columns=columns, use_threads=False):
        electricity = pc.equal(batch.column("energy_type"), "elec")
        types = batch.column("reading_type")
        active = pc.and_(
            electricity,
            pc.or_(pc.equal(types, "1"), pc.or_(pc.equal(types, "2"), pc.equal(types, "3"))),
        )
        actual = pc.and_(electricity, pc.equal(types, "1"))
        for key, block in zip(
            keys, (batch, batch.filter(active), batch.filter(actual)), strict=True
        ):
            if block.num_rows == 0:
                continue
            counts[key] += block.num_rows
            stamps = block.column("datetime")
            span = pc.min_max(stamps).as_py()
            if span["min"] is not None:
                bounds[key].extend((span["min"], span["max"]))
            later[key] += pc.sum(pc.greater(stamps.cast("date32"), PREVIOUS_END)).as_py() or 0
            for col in ids:
                distinct[key][col].update(pc.unique(pc.drop_null(block.column(col))).to_pylist())
    return {
        key: {
            "rows": counts[key],
            "meters": len(distinct[key]["mpxn"]),
            "site_codes": len(distinct[key]["site_code"]),
            "trusts": len(distinct[key]["organisation_name"]),
            "first_stamp": min(bounds[key]).isoformat() if bounds[key] else None,
            "last_stamp": max(bounds[key]).isoformat() if bounds[key] else None,
            "rows_after_previous_end": later[key],
        }
        for key in keys
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inventory", type=Path, help="Local raw delivery in the approved environment"
    )
    args = parser.parse_args()
    result = {"schedule": schedule()}
    if args.inventory is not None:
        result["inventory"] = inventory(args.inventory)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
