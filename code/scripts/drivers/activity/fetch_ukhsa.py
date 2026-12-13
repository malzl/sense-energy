"""COVID-19 by NHS trust (daily) and influenza by UKHSA region (weekly) from the UKHSA data
dashboard API (no key), for the panel's trusts only.

The API's public list of trust geographies (``covid_trust_geographies.json``) is downloaded
whole and matched to the panel's trust names locally; only matched panel trusts are queried.
No site codes, postcodes or site names leave the machine.

Raw JSON pages go to ``external/ukhsa_api/`` (one file per geography, metric and year);
``parse`` writes ``interim/ukhsa_covid_trust_daily.parquet`` and
``interim/ukhsa_flu_region_weekly.parquet``.

Run:  python code/scripts/drivers/activity/fetch_ukhsa.py [fetch|parse]
"""

import json
import re
import sys
import time
from urllib.parse import quote

import pandas as pd
import requests

from sense_energy.config import EXTERNAL_DIR, INTERIM_DIR

API = "https://api.ukhsa-dashboard.data.gov.uk/themes/infectious_disease/sub_themes/respiratory"
RAW = EXTERNAL_DIR / "ukhsa_api"
YEARS = range(2022, 2027)
COVID = ["COVID-19_healthcare_admissionByDay", "COVID-19_healthcare_occupiedBedsByDay"]
FLU = ["influenza_healthcare_hospitalAdmissionRateByWeek", "influenza_testing_positivityByWeek"]
REGIONS = [
    "East Midlands",
    "East of England",
    "London",
    "North East",
    "North West",
    "South East",
    "South West",
    "West Midlands",
    "Yorkshire and Humber",
]
HEADERS = {"User-Agent": "research-client"}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower().replace("&", "and"))


def panel_geographies() -> dict[str, str]:
    """ODS code -> API geography name, for the panel's trusts found in the API's list."""
    listed = json.loads((RAW / "covid_trust_geographies.json").read_text())
    by_norm = {_norm(g["name"]): g["name"] for g in listed}
    trusts = pd.read_parquet(INTERIM_DIR / "nhs_activity_trusts.parquet")
    out = {}
    for row in trusts.itertuples():
        name = by_norm.get(_norm(row.organisation_name))
        if name:
            out[row.ods_code] = name
    return out


def _get_all(url: str) -> list[dict]:
    rows = []
    while url:
        r = requests.get(url, headers=HEADERS, timeout=60)
        if r.status_code == 404:
            return rows
        r.raise_for_status()
        page = r.json()
        rows += page.get("results", [])
        url = page.get("next")
        time.sleep(0.5)
    return rows


def fetch():
    RAW.mkdir(parents=True, exist_ok=True)
    jobs = []
    for ods, name in sorted(panel_geographies().items()):
        for metric in COVID:
            base = f"{API}/topics/COVID-19/geography_types/NHS%20Trust/geographies/{quote(name)}"
            jobs.append((f"covid_{ods}_{metric}", f"{base}/metrics/{metric}"))
    for region in REGIONS:
        for metric in FLU:
            base = (
                f"{API}/topics/Influenza/geography_types/UKHSA%20Region/geographies/{quote(region)}"
            )
            tag = _norm(region)
            jobs.append((f"flu_{tag}_{metric}", f"{base}/metrics/{metric}"))
    for tag, url in jobs:
        for year in YEARS:
            path = RAW / f"{tag}_{year}.json"
            if path.exists():
                continue
            rows = _get_all(f"{url}?year={year}&page_size=365")
            path.write_text(json.dumps(rows))
        print("fetched", tag)


def parse():
    covid, flu = [], []
    for path in sorted(RAW.glob("*_20??.json")):
        rows = json.loads(path.read_text())
        if not rows:
            continue
        frame = pd.DataFrame(rows)
        (covid if path.name.startswith("covid_") else flu).append(frame)
    c = pd.concat(covid, ignore_index=True)
    c = c.pivot_table(
        index=["geography_code", "date"], columns="metric", values="metric_value", aggfunc="last"
    ).reset_index()
    c = c.rename(
        columns={
            "geography_code": "ods_code",
            "COVID-19_healthcare_admissionByDay": "covid_admissions",
            "COVID-19_healthcare_occupiedBedsByDay": "covid_beds",
        }
    )
    c["date"] = pd.to_datetime(c.date)
    c.columns.name = None
    c.to_parquet(INTERIM_DIR / "ukhsa_covid_trust_daily.parquet", index=False)
    f = pd.concat(flu, ignore_index=True)
    f = f.pivot_table(
        index=["geography", "date"], columns="metric", values="metric_value", aggfunc="last"
    ).reset_index()
    f = f.rename(
        columns={
            "geography": "ukhsa_region",
            "influenza_healthcare_hospitalAdmissionRateByWeek": "flu_admission_rate",
            "influenza_testing_positivityByWeek": "flu_positivity",
        }
    )
    f["date"] = pd.to_datetime(f.date)
    f.columns.name = None
    f.to_parquet(INTERIM_DIR / "ukhsa_flu_region_weekly.parquet", index=False)
    print(
        f"COVID: {c.ods_code.nunique()} trusts, {c.date.min():%Y-%m-%d} to {c.date.max():%Y-%m-%d}"
    )
    print(
        f"Flu: {f.ukhsa_region.nunique()} regions, {f.date.min():%Y-%m-%d} to {f.date.max():%Y-%m-%d}"
    )


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "fetch"
    {"fetch": fetch, "parse": parse}[stage]()
