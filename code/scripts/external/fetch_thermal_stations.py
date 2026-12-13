"""Download public GHCNh station-years near metered sites, retaining native temperature reports."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from sense_energy.config import EXTERNAL_DIR, GEO_DIR
from sense_energy.data.isd import haversine_km

BASE = "https://noaa-ghcnh-pds.s3.amazonaws.com"
DEST = EXTERNAL_DIR / "ghcnh"
YEARS = range(2022, 2027)


def get(url, **kwargs):
    with requests.Session() as session:
        session.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=4, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504]
                )
            ),
        )
        res = session.get(url, timeout=90, **kwargs)
        res.raise_for_status()
        return res.content


def fetch(item):
    key, etag, size = item
    path = DEST / "native" / Path(key).name
    if path.exists():
        return
    body = get(f"{BASE}/{key}", headers={"If-Match": f'"{etag}"'})
    if len(body) != size:
        raise ValueError(key)
    frame = pd.read_parquet(
        BytesIO(body),
        columns=[
            "STATION",
            "DATE",
            "temperature",
            "temperature_Quality_Code",
            "temperature_Report_Type",
            "temperature_Source_Code",
        ],
    )
    frame.to_parquet(path.with_suffix(".partial"), index=False, compression="zstd")
    path.with_suffix(".partial").replace(path)


def inventory():
    inv = get(f"{BASE}/hourly/doc/ghcnh-station-list.txt").decode()
    rec = [
        (s[:11], float(s[12:20]), float(s[21:30]), s[41:72].strip())
        for s in inv.splitlines()
        if s.startswith("UK")
    ]
    stations = pd.DataFrame(rec, columns=["station", "lat", "lon", "name"])
    sites = pd.read_parquet(GEO_DIR / "sites_geo.parquet").dropna(subset=["latitude", "longitude"])
    km = haversine_km(sites.latitude, sites.longitude, stations.lat, stations.lon)
    stations = stations.loc[km.min(axis=0) <= 60].copy()
    stations.to_csv(DEST / "stations.csv", index=False)
    wanted = set(stations.station)
    items = []
    for year in YEARS:
        prefix = f"hourly/access/by-year/{year}/parquet/GHCNh_UK"
        xml = ElementTree.fromstring(get(BASE, params={"list-type": 2, "prefix": prefix}))
        assert xml.findtext("{*}IsTruncated") == "false"
        for o in xml.findall("{*}Contents"):
            key = o.findtext("{*}Key")
            if Path(key).stem.split("_")[1] in wanted:
                items.append((key, o.findtext("{*}ETag").strip('"'), int(o.findtext("{*}Size"))))
    return pd.DataFrame(items, columns=["key", "etag", "source_bytes"])


def main():
    (DEST / "native").mkdir(parents=True, exist_ok=True)
    manifest = DEST / "manifest.csv"
    if not manifest.exists():
        inventory().to_csv(manifest.with_suffix(".partial"), index=False)
        manifest.with_suffix(".partial").replace(manifest)
    # Retain the original data vintage on reruns. A missing object is fetched
    # conditionally against the manifest so a newer revision cannot be mixed in.
    items = list(pd.read_csv(manifest).itertuples(index=False, name=None))
    print(len(items), "station-years", sum(s for _, _, s in items) // 1000000, "MB", flush=True)
    with ThreadPoolExecutor(8) as pool:
        for i, _ in enumerate(pool.map(fetch, items), 1):
            if i % 100 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    main()
