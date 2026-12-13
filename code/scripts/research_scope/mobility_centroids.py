"""Download the full public ONS population-weighted LSOA point layers for England and Wales.

The ONS Geography items are 5cd7966b8633448b881df745ce2cf311 (2011) and
ce789f97d0194b39a284d48ef1293b11 (2021). Each output has one WGS84 coordinate
pair per census area. All requests are national and independent of visitor records.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import requests

from sense_energy.config import EXTERNAL_DIR

ONS_SERVICES = "https://services-eu1.arcgis.com/6BsumkdKnml1ntNV/arcgis/rest/services"
REFERENCE_SIZES = {2011: 34753, 2021: 35672}
PAGE_SIZE = 1000


def download_centroids(year, directory):
    endpoint = f"{ONS_SERVICES}/{year}_LSOA_Population_Weighted_Centroid/FeatureServer/0/query"

    def query(**params):
        response = requests.get(
            endpoint, params={"where": "1=1", "f": "json", **params}, timeout=60
        )
        response.raise_for_status()
        result = response.json()
        if "error" in result:
            raise RuntimeError(f"ONS query for {year} failed: {result['error']}")
        return result

    count = query(returnCountOnly="true")["count"]
    if count != REFERENCE_SIZES[year]:
        raise ValueError(
            f"Review updated {year} geography: expected {REFERENCE_SIZES[year]}, received {count}"
        )

    def page(offset):
        data = query(
            outFields="CODE",
            outSR=4326,
            returnGeometry="true",
            orderByFields="OBJECTID",
            resultOffset=offset,
            resultRecordCount=PAGE_SIZE,
        )
        if data["spatialReference"]["wkid"] != 4326:
            raise ValueError("Expected WGS84 coordinates")
        return [
            (f["attributes"]["CODE"], f["geometry"]["y"], f["geometry"]["x"])
            for f in data["features"]
        ]

    with ThreadPoolExecutor(max_workers=4) as workers:
        rows = [row for batch in workers.map(page, range(0, count, PAGE_SIZE)) for row in batch]
    table = pd.DataFrame(rows, columns=["lsoa_code", "latitude", "longitude"]).sort_values(
        "lsoa_code"
    )
    if len(table) != count or table.lsoa_code.duplicated().any():
        raise ValueError(f"Missing or duplicate {year} centroids")
    if not (
        table.lsoa_code.str.fullmatch(r"[EW]01\d{6}").all()
        and table.latitude.between(49, 57).all()
        and table.longitude.between(-7, 2.5).all()
    ):
        raise ValueError(f"Unexpected {year} area code or coordinate outside England and Wales")

    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"lsoa{year % 100}_ew_population_weighted_centroids.csv"
    with TemporaryDirectory(dir=directory) as stage:
        temporary = Path(stage) / output.name
        table.to_csv(temporary, index=False, float_format="%.8f")
        temporary.replace(output)
    print(f"{year}: {len(table):,} areas -> {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=EXTERNAL_DIR / "ons")
    args = parser.parse_args()
    for vintage in REFERENCE_SIZES:
        download_centroids(vintage, args.output_dir)
