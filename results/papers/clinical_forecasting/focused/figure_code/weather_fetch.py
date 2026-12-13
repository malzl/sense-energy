"""Gridded TIGGE fields for the ensemble maps of the weather figure (one-off download).

    cd results/papers/clinical_forecasting/focused/figure_code
    nice -n 19 /home/malzn/sense-energy/.venv/bin/python weather_fetch.py

ECMWF IFS ensemble from the TIGGE archive (ECDS, credentials in the repository's .env via
``sense_energy.data.tigge.make_client``): 2-m temperature of the 00 UTC run of the issue day, steps
24, 30, 36 and 42 h (00, 06, 12 and 18 UTC of the target day: the day-ahead daily mean used in the
paper), control and perturbed members 1-50, 0.5 degree grid over Europe (72N 25W to 34N 45E).

Two issue days: 30 June 2025 (target 1 July 2025, the warmest day-ahead site-median daily mean of
the test period, 23.4 C) and 4 January 2026 (target 5 January 2026, the coldest, -1.6 C); found
from the site extracts of the control forecasts (tigge_ens/control_forecast_sites).

Writes code/data/external/weather/tigge_maps/<issue>_<cf|pf>.grib (not committed). Requests only
weather fields; no site information leaves the machine.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "code/src"))
from sense_energy.data.tigge import make_client  # noqa: E402

DEST = ROOT / "code/data/external/weather/tigge_maps"
ISSUES = ["2025-06-30", "2026-01-04"]
TYPES = {"control_forecast": "cf", "perturbed_forecast": "pf"}


def request(issue: str, kind: str) -> dict:
    y, m, d = issue.split("-")
    body = {
        "origin": "ecmwf",
        "level_type": "single_level",
        "forecast_type": kind,
        "variable": ["2_m_temperature"],
        "year": [y],
        "month": [m],
        "day": [d],
        "time": ["00:00"],
        "leadtime_hour": ["24", "30", "36", "42"],
        "area": [72, -25, 34, 45],
        "data_format": "grib",
    }
    if kind == "perturbed_forecast":
        body["number"] = "1/to/50"
    return body


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    client = make_client()
    for issue in ISSUES:
        for kind, label in TYPES.items():
            path = DEST / f"{issue}_{label}.grib"
            if path.exists() and path.stat().st_size > 0:
                print("have", path.name)
                continue
            tmp = path.with_suffix(".part")
            client.retrieve("tigge-forecasts", request(issue, kind), str(tmp))
            tmp.replace(path)
            print("wrote", path.name, f"{path.stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
