"""Small CAMS forecast extraction on a bounding box covering England. No site data transmitted."""

import argparse
import logging
import os
from pathlib import Path

import cdsapi
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "code/data/external/weather/cams_pollen"
URL = "https://ads.atmosphere.copernicus.eu/api"
DATASET = "cams-europe-air-quality-forecasts"
POLLEN = ["grass_pollen", "birch_pollen"]
POLLUTANTS = [
    "particulate_matter_2.5um",
    "particulate_matter_10um",
    "nitrogen_dioxide",
    "ozone",
    "sulphur_dioxide",
    "carbon_monoxide",
]


def key():
    return os.getenv("ADS_API_KEY") or dotenv_values(ROOT / ".env")["CDSAPI_KEY"]


def retrieve(start, end, filename, air=False):
    request = dict(
        variable=POLLUTANTS if air else POLLEN,
        model=["ensemble"],
        level=["0"],
        date=[f"{start}/{end}"],
        type=["forecast"],
        time=["00:00"],
        leadtime_hour=[str(i) for i in range(23, 48)],
        area=[56, -6, 50, 2],
        data_format="netcdf_zip",
    )
    logging.disable(logging.INFO)
    directory = OUT.with_name("cams_air") if air else OUT
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / filename
    try:
        client = cdsapi.Client(
            url=URL, key=key(), quiet=True, progress=False, retry_max=1, timeout=180
        )
        tmp = path.with_suffix(".partial")
        client.retrieve(DATASET, request, str(tmp))
        tmp.replace(path)
        print("Downloaded", path.name, path.stat().st_size)
    except Exception as exc:
        response = getattr(exc, "response", None)
        print(type(exc).__name__, getattr(response, "status_code", None))
        if response is not None:
            data = response.json()
            print(
                str(data.get("title", ""))[:90],
                str(data.get("detail", "")).replace(key(), "[redacted]")[:550],
            )
        raise SystemExit(1) from None


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("start")
    cli.add_argument("end")
    cli.add_argument("--air", action="store_true")
    args = cli.parse_args()
    import pandas as pd

    days = pd.date_range(args.start, args.end)
    for period in days.to_period("M").unique():
        subset = days[days.to_period("M") == period]
        a, b = subset[0].date(), subset[-1].date()
        file = f"{a}_{b}.zip"
        directory = OUT.with_name("cams_air") if args.air else OUT
        if not (directory / file).exists():
            retrieve(a, b, file, args.air)
