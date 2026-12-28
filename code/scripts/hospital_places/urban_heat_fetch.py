"""Heat of cities for the risk map: air temperature of the 2 km Met Office model and surface temperature from satellites.

    python urban_heat_fetch.py air        hourly 2 m temperature, June to August 2022 to 2026 (Open-Meteo archive of UKV, needs OPENMETEO_API_KEY)
    python urban_heat_fetch.py year       the same for all months, for the metered sites hidden among 400 other cells
    python urban_heat_fetch.py surface    8-day land surface temperature at 1 km, June to August 2018 to 2026 (MODIS Terra and Aqua, open data)

The requests contain only cells of a grid of about 2 km, for all NHS sites in England and for weather stations; no name, code or exact
position of a site leaves this machine. "surface" needs rasterio (uv pip install rasterio). Finished parts are skipped.
"""

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "code/data/external/urban_heat"
STEP = (0.02, 0.03)  # degrees north and east, about 2 km
YEARS = range(2022, 2027)
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/modiseuwest/modis-061-cogs"


def cell(lat, lon):
    return np.round(np.asarray(lat) / STEP[0]).astype(int), np.round(
        np.asarray(lon) / STEP[1]
    ).astype(int)


def cells():
    s = pd.concat(
        [
            pd.read_parquet(
                ROOT / f"code/data/interim/eric_{y}_site.parquet", columns=["latitude", "longitude"]
            )
            for y in ("2024_25", "2025_26")
        ]
    ).dropna()
    g = pd.concat([s, stations()[["latitude", "longitude"]]])
    i, j = cell(g.latitude, g.longitude)
    return (
        pd.DataFrame(dict(i=i, j=j))
        .drop_duplicates()
        .sort_values(["i", "j"])
        .reset_index(drop=True)
    )


def stations():
    """Weather stations in England and Wales with hourly records on disk."""
    f = OUT / "stations.parquet"
    return pd.read_parquet(f) if f.exists() else pd.DataFrame(dict(latitude=[], longitude=[]))


def around():
    """A quarter of all cells, with those of the metered sites among them: year-round values for the forecasts."""
    c = cells()
    r = pd.read_csv(ROOT / "results/experiments/hospital_forecast_v2/roster.csv").site.astype(str)
    s = (
        pd.read_parquet(ROOT / "code/data/geo/sites_geo.parquet")
        .drop_duplicates("site_code")
        .set_index("site_code")
        .loc[r]
    )
    i, j = cell(s.latitude, s.longitude)
    need = set(zip(i, j, strict=True))
    pick = [(a, b) in need for a, b in zip(c.i, c.j, strict=True)] | (
        np.random.default_rng(1).random(len(c)) < 0.2
    )
    more = pd.DataFrame(sorted(need - set(zip(c.i, c.j, strict=True))), columns=["i", "j"])
    return pd.concat([c[pick], more]).sort_values(["i", "j"]).reset_index(drop=True)


def air(part="summer"):
    from dotenv import dotenv_values

    key = os.environ.get("OPENMETEO_API_KEY") or dotenv_values(
        Path.home() / "site-agent/.env", interpolate=False
    ).get("OPENMETEO_API_KEY")
    if not key:
        raise SystemExit("Credential unavailable.")
    c, size = (cells(), 40) if part == "summer" else (around(), 20)
    print(len(c), "cells", flush=True)
    session = requests.Session()
    spans = (
        {y: (f"{y}-06-01", f"{y}-08-31") for y in YEARS}
        if part == "summer"
        else {
            f"year{y}": (
                f"{y}-04-01" if y == 2022 else f"{y}-01-01",
                f"{y}-06-30" if y == 2026 else f"{y}-12-31",
            )
            for y in YEARS
        }
    )
    for y, (first, last) in spans.items():
        hours = 24 * ((pd.Timestamp(last) - pd.Timestamp(first)).days + 1)
        for k in range(0, len(c), size):
            f = OUT / "air" / f"{y}_{k:05d}.npz"
            if f.exists():
                continue
            p = c.iloc[k : k + size]
            q = dict(latitude=",".join(f"{v * STEP[0]:.2f}" for v in p.i), longitude=",".join(f"{v * STEP[1]:.2f}" for v in p.j), start_date=first, end_date=last,
                     hourly="temperature_2m", models="ukmo_uk_deterministic_2km", timezone="UTC", apikey=key)  # fmt: skip
            for attempt in range(8):
                try:
                    r = session.get(
                        "https://customer-historical-forecast-api.open-meteo.com/v1/forecast",
                        params=q,
                        timeout=180,
                    )
                    if r.ok:
                        break
                    print(y, k, "status", r.status_code, flush=True)
                except requests.RequestException as e:
                    print(y, k, type(e).__name__, flush=True)
                time.sleep(15 * (attempt + 1))
            else:
                raise SystemExit("Unable to reach the archive.")
            j = r.json()
            j = j if isinstance(j, list) else [j]
            t = np.array(
                [
                    [np.nan if v is None else v for v in one["hourly"]["temperature_2m"]]
                    for one in j
                ],
                "f4",
            )
            assert t.shape == (len(p), hours), t.shape
            np.savez(f.with_suffix(".part.npz"), t=t, i=p.i, j=p.j)
            f.with_suffix(".part.npz").replace(f)
            time.sleep(0.4)
        print(y, "finished", flush=True)


def tile(year, h):
    """Mean summer surface temperature of one tile: [day, night] mean, square sum and number of clear composites, by platform."""
    import rasterio

    f = OUT / "surface" / f"{year}_h{h}v03.npz"
    if f.exists():
        return
    body = {
        "collections": ["modis-11A2-061"],
        "bbox": [-6, 50.5, 2, 55.5],
        "datetime": f"{year}-06-01/{year}-08-31",
        "limit": 200,
    }
    items = [
        i
        for i in requests.post(STAC, json=body, timeout=120).json()["features"]
        if f".h{h}v03." in i["id"]
    ]
    token = requests.get(TOKEN, timeout=60).json()["token"]
    out = {}
    for name in ("Day", "Night"):
        for sat in ("MOD", "MYD"):
            total, n = np.zeros((1200, 1200)), np.zeros((1200, 1200), "i2")
            for i in (i for i in items if i["id"].startswith(sat)):
                for attempt in range(5):
                    try:
                        with rasterio.open(
                            i["assets"][f"LST_{name}_1km"]["href"] + "?" + token
                        ) as r:
                            v, where, crs = (
                                r.read(1).astype(float) * 0.02 - 273.15,
                                r.transform,
                                r.crs.to_wkt(),
                            )
                        with rasterio.open(i["assets"][f"QC_{name}"]["href"] + "?" + token) as r:
                            q = r.read(1)
                        break
                    except rasterio.errors.RasterioIOError:
                        time.sleep(5 * (attempt + 1))
                else:
                    raise SystemExit("tile not readable")
                good = (
                    (v > -30) & (v < 70) & ((q & 3) < 2) & ((q >> 6) < 2)
                )  # produced, error up to 2 K
                total, n = total + np.where(good, v, 0), n + good
            out[f"{name}_{sat}"], out[f"n_{name}_{sat}"] = (
                np.where(n > 0, total / np.maximum(n, 1), np.nan).astype("f4"),
                n,
            )
    np.savez(f, transform=np.array(where)[:6], crs=crs, items=len(items), **out)
    print(
        year,
        h,
        len(items),
        "composites; night (Aqua) median",
        np.nanmedian(out["Night_MYD"]).round(1),
        flush=True,
    )


def surface():
    with ThreadPoolExecutor(6) as pool:
        list(
            pool.map(lambda a: tile(*a), [(y, h) for y in range(2018, 2027) for h in ("17", "18")])
        )


if __name__ == "__main__":
    for k in ("air", "surface"):
        (OUT / k).mkdir(parents=True, exist_ok=True)
    {"air": air, "year": lambda: air("year"), "surface": surface}[sys.argv[1]]()
