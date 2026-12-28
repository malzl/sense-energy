"""Extract UKCP18 country and regional changes for the manuscript's climate context."""

import csv
import hashlib
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parents[3]
BOOK = ROOT / "code/data/external/weather/climate_context/UKCP18-Key-results-2022.xlsx"
OUT = ROOT / "results/experiments/clinical_review/profiles/climate/ukcp18.csv"
SHA256 = "a155659d7d3f72c22333014f20ce5b8493c9512edb4a2d27af9a2b72310f9c87"
SHEET = "Probabilistic Projections v2022"


def extract():
    if hashlib.sha256(BOOK.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Check the workbook version and baseline before replacing the extract.")
    book = openpyxl.load_workbook(BOOK, read_only=True, data_only=True)
    rows = book[SHEET].iter_rows(min_row=11, min_col=2, max_col=11, values_only=True)
    header = next(rows)
    if header[3] != "Time Horizon (relative to 1981-2000)" or header[7] != "50th percentile change":
        raise ValueError(header)

    records = {}
    for number, row in enumerate(rows, start=12):
        if row[0] not in ("Country", "Administrative region"):
            continue
        key, changes = row[:5], row[5:]
        if key in records or not all(isinstance(v, (int, float)) for v in changes):
            raise ValueError(f"Duplicate or incomplete UKCP18 row {number}")
        if sorted(changes) != list(changes):
            raise ValueError(f"Check percentile ordering at row {number}")
        records[key] = (number, *row)
    book.close()

    for scenario, expected in [("RCP2.6", 1.7), ("RCP8.5", 2.3)]:
        key = ("Country", "England", "mean summer temperature (°C)", "2040-2059", scenario)
        if records[key][8] != expected:
            raise ValueError(f"Recheck the summer warming quoted in Main for {scenario}")
    OUT.parent.mkdir(exist_ok=True, parents=True)
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["source_row", "domain", "region", "measure", "period", "scenario",
                         "p05", "p10", "p50", "p90", "p95"])
        writer.writerows(records.values())
    print(f"Verified the two England medians and wrote {len(records)} UKCP18 rows.")


if __name__ == "__main__":
    extract()
