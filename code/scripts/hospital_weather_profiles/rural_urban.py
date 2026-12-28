"""Rural-Urban Classification 2021 (Office for National Statistics) for NHS sites in England.

Downloads the boundaries of the 2021 lower layer super output areas (LSOAs, generalised to 200 m)
with their class once, for all of England and Wales, and matches site positions to them locally.
No position leaves this machine. Sites outside every generalised area take the nearest one.
"""

import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
FILE = ROOT / "code/data/external/ons/lsoa21_ruc21_bsc.parquet"
URL = "https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/LSOA_2021_EW_BSC_V4_RUC/FeatureServer/0"


def get(path, **query):
    url = f"{URL}{path}?{urllib.parse.urlencode(query)}"
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def download():
    if FILE.exists():
        return gpd.read_parquet(FILE)
    total = get("/query", where="1=1", returnCountOnly="true", f="json")["count"]
    step = min(get("", f="json")["maxRecordCount"], 2000)

    def page(k):
        q = dict(where="1=1", outFields="*", outSR=27700, resultOffset=k, resultRecordCount=step)
        return gpd.GeoDataFrame.from_features(
            get("/query", **q, orderByFields="FID", f="geojson")["features"], crs=27700
        )

    with ThreadPoolExecutor(4) as pool:
        d = pd.concat(list(pool.map(page, range(0, total, step))), ignore_index=True)
    assert len(d) == total and d.LSOA21CD.is_unique, (len(d), total)
    d.to_parquet(FILE)
    return d


def classify(latitude, longitude):
    """Rural or urban (and the full class) at each position, in the given order."""
    area = download()
    name = next(c for c in area if c.upper() in {"RUC21NM", "RUC21_NAME"})
    points = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(np.asarray(longitude), np.asarray(latitude)), crs=4326
    ).to_crs(27700)
    hit = gpd.sjoin_nearest(points, area[["LSOA21CD", name, "geometry"]], distance_col="metres")
    hit = hit[~hit.index.duplicated()].sort_index()
    assert len(hit) == len(points)
    full = hit[name]
    kind = np.where(full.str.contains("rural", case=False), "rural", "urban")
    return pd.DataFrame(dict(kind=kind, full=full.to_numpy(), metres=hit.metres.to_numpy()))


if __name__ == "__main__":
    d = download()
    print(len(d), d.columns.tolist())
    print(d.filter(regex="(?i)ruc.*(nm|name)").value_counts())
