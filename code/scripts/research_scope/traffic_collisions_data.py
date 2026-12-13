"""Download DfT's GB STATS19 collision records and normalize event time and geography.

Run from the project environment. The raw CSVs, collisions.parquet and its source
manifest stay under the ignored data directory. The default reuses downloaded
CSVs and retries any unpublished/unavailable provisional extract on each run.
"""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import requests

from sense_energy.config import EXTERNAL_DIR, LOCAL_TZ

CATALOGUE = "https://www.gov.uk/government/statistical-data-sets/road-safety-open-data"
SOURCE = "https://data.dft.gov.uk/road-accidents-safety-data/"
RELEASE_PAGES = {
    2023: "reported-road-casualties-great-britain-annual-report-2023",
    2024: "reported-road-casualties-great-britain-annual-report-2024",
    2025: "reported-road-casualties-great-britain-final-results-2025",
    2026: "reported-road-casualties-in-great-britain-provisional-estimates-year-ending-june-2026",
}
# First publication of the final annual (or provisional half-year) statistics.
# The currently downloaded retrospective files can incorporate later revisions.
RELEASES = {
    2023: ("final", "2024-09-26", "2023-12-31"),
    2024: ("final", "2025-09-25", "2024-12-31"),
    2025: ("final", "2026-07-30", "2025-12-31"),
    2026: ("provisional", "2026-11-26", "2026-06-30"),
}
LATEST_YEAR = max(RELEASES)
FIELDS = {
    "collision_index": "collision_id",
    "collision_year": "source_year",
    "date": "date",
    "time": "time",
    "longitude": "longitude",
    "latitude": "latitude",
    "location_easting_osgr": "easting",
    "location_northing_osgr": "northing",
    "police_force": "police_force",
    "collision_severity": "severity_code",
    "number_of_vehicles": "vehicles",
    "number_of_casualties": "casualties",
}


def normalize(path, year, status, release_date, end):
    events = pd.read_csv(
        path, usecols=FIELDS, dtype={"collision_index": "string", "time": "string"}
    ).rename(columns=FIELDS)
    if events.empty or events.collision_id.isna().any() or events.collision_id.duplicated().any():
        raise ValueError(f"Missing or duplicate collision records in {year}")
    events["date"] = pd.to_datetime(events.date, format="%d/%m/%Y")
    if not (events.source_year.eq(year) & events.date.between(f"{year}-01-01", end)).all():
        raise ValueError(f"Unexpected collision date/year in {path.name}")
    # STATS20 specifies the local wall-clock minute. A repeated autumn hour has
    # no disambiguating UTC offset, and an impossible spring hour has no UTC time.
    local = pd.to_datetime(
        events.date.dt.strftime("%Y-%m-%d") + " " + events.time.replace("-1", pd.NA),
        format="%Y-%m-%d %H:%M",
    )
    events["event_local"] = local
    utc = local.dt.tz_localize(LOCAL_TZ, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    events["event_utc"] = utc
    events["clock_status"] = "normal"
    daylight = local.dt.tz_localize(LOCAL_TZ, ambiguous=True, nonexistent="NaT")
    events.loc[utc.isna() & daylight.notna(), "clock_status"] = "ambiguous"
    events.loc[local.notna() & daylight.isna(), "clock_status"] = "nonexistent"
    events.loc[local.isna(), "clock_status"] = "missing"
    events["severity"] = events.severity_code.map({1: "fatal", 2: "serious", 3: "slight"})
    if events.severity.isna().any():
        raise ValueError(f"Unrecognised collision severity in {year}")
    for col in ("easting", "northing"):
        events[col] = events[col].where(events[col].ge(0)).astype("Int64")
    coordinates = events.longitude.notna() & events.latitude.notna()
    if not (
        events.loc[coordinates, "longitude"].between(-9, 2.5)
        & events.loc[coordinates, "latitude"].between(49, 61.5)
    ).all():
        raise ValueError(f"Coordinates outside Great Britain in {path.name}")
    events["release_status"] = status
    events["release_date"] = pd.Timestamp(release_date)
    return events


def build(directory, refresh=False, through_year=LATEST_YEAR):
    directory.mkdir(parents=True, exist_ok=True)
    frames, sources = [], []
    with TemporaryDirectory(dir=directory) as temp:
        stage = Path(temp)
        for year, (status, release_date, end) in RELEASES.items():
            if year > through_year:
                continue
            name = f"dft-road-casualty-statistics-collision-{'provisional-' if status == 'provisional' else ''}{year}.csv"
            source = SOURCE + name
            raw = directory / name
            entry = {
                "year": year,
                "status": status,
                "release_date": release_date,
                "release_page": "https://www.gov.uk/government/statistics/" + RELEASE_PAGES[year],
                "period_start": f"{year}-01-01",
                "period_end": end,
                "url": source,
            }
            sources.append(entry)
            if refresh or not raw.exists():
                with requests.get(source, stream=True, timeout=90) as response:
                    if response.status_code == 404 and status == "provisional" and not raw.exists():
                        entry["availability"] = "linked_by_dft_but_http_404"
                        print(
                            f"{year}: official provisional collision URL returned HTTP 404; excluded from coverage"
                        )
                        continue
                    response.raise_for_status()
                    pending = stage / name
                    with pending.open("wb") as out:
                        for chunk in response.iter_content(1 << 20):
                            out.write(chunk)
                rows = normalize(pending, year, status, release_date, end)
                pending.replace(raw)
            else:
                rows = normalize(raw, year, status, release_date, end)
            with raw.open("rb") as f:
                checksum = hashlib.file_digest(f, "sha256").hexdigest()
            entry.update(
                availability="downloaded",
                raw_file=name,
                sha256=checksum,
                rows=len(rows),
                days_with_records=rows.date.nunique(),
                police_forces=rows.police_force.nunique(),
                force_months_with_records=rows.groupby(
                    ["police_force", rows.date.dt.month]
                ).ngroups,
                missing_coordinates=int(rows[["latitude", "longitude"]].isna().any(axis=1).sum()),
                clock_flags=rows.clock_status.value_counts().to_dict(),
            )
            frames.append(rows)
            print(f"{year}: {len(rows):,} collision records ({status})")
        events = pd.concat(frames, ignore_index=True).sort_values(["date", "time", "collision_id"])
        if events.collision_id.duplicated().any():
            raise ValueError("Repeated collision ID across annual source files")
        events.to_parquet(stage / "collisions.parquet", index=False)
        manifest = {
            "catalogue": CATALOGUE,
            "retrieved_or_checked_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "attribution": "Source: Department for Transport, STATS19 police-reported personal-injury collisions in Great Britain. Contains public sector information licensed under the Open Government Licence v3.0.",
            "coverage": "Downloaded periods only. Missing records outside a downloaded period give unknown exposure.",
            "coverage_notes": "Personal injury collisions on public roads reported to the police within 30 days. Staffordshire under-reported collisions through 2023. The presence of a record in a force-month does not establish complete ascertainment.",
            "coverage_guidance": "https://www.gov.uk/government/publications/road-accidents-and-safety-statistics-notes-and-definitions/road-casualty-statistics-overview-and-coverage",
            "known_quality_issues": "https://www.gov.uk/government/publications/reported-road-casualty-statistics-background-quality-report/road-casualty-statistics-known-data-issues",
            "coding_guidance": "https://assets.publishing.service.gov.uk/media/68373908e11dd1e85b0cbb24/STATS20_2024_specification.pdf",
            "definitions": {
                "event_local": "Recorded collision occurrence date and minute, interpreted as Europe/London wall time. Not a police notification or delivery time.",
                "event_utc": "Null where the civil time is missing, ambiguous on the autumn clock change or nonexistent at the spring change.",
                "severity": "Reported severity of the most severely injured casualty; fatal, serious or slight. Unadjusted for changing injury-based reporting.",
                "coordinates": "DfT latitude/longitude in degrees (WGS84) and OSGB British National Grid eastings/northings in metres. Missing coordinates retained.",
                "release_date": "First release of annual final or half-year provisional statistics. Not a row-level receipt, update date or proof these exact records were then available.",
            },
            "sources": sources,
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        (stage / "collisions.parquet").replace(directory / "collisions.parquet")
        (stage / "manifest.json").replace(directory / "manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=EXTERNAL_DIR / "dft/stats19")
    parser.add_argument(
        "--refresh", action="store_true", help="Fetch current DfT files even if cached"
    )
    parser.add_argument(
        "--through-year",
        type=int,
        choices=RELEASES,
        default=LATEST_YEAR,
        help="Include published periods only up to this year; 2025 reproduces the final-only study window",
    )
    args = parser.parse_args()
    build(args.output_dir, args.refresh, args.through_year)
