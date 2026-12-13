"""CERRA at the panel's sites from the time-series service: the primary CERRA pull.

Dataset ``reanalysis-cerra-single-levels-timeseries`` (Copernicus Climate Change Service): the
5.5 km CERRA reanalysis regridded to a regular 0.05 degree latitude-longitude grid and stored
for fast extraction of long series. Analyses every 3 hours (00, 03 ... 21 UTC). An area request
may cover at most 0.5 x 0.5 degrees, so England is read in fixed tiles of 0.5 degrees aligned
to the half-degree grid; a tile is requested only if it holds the nearest grid point of one of
the 134 sites of the forecasting panel (35 tiles). The requests carry only the tile corners: no
site name, code, postcode or exact position leaves the machine; sites are matched to grid
points locally.

Each request asks for ``2m_temperature`` and ``2m_relative_humidity`` from 30 November 2022 to
31 May 2026 (the full demand record in Europe/London days). A tile arrives as a zip holding one
NetCDF (about 8 MB; 10 x 10 points; 10,232 times) in about half a minute.

The gridded dataset (``reanalysis-cerra-single-levels``, native Lambert grid; cerra_fetch.py)
queued for 5 to 15 hours for each month on 9 December 2026 and serves here only the native
check of two months and the orography (grid_heights.py).

Safety: each download lands in a new, empty directory under ``.../cerra/raw``; the zip is read
member by member (no paths from the archive are used) by this script, which must run as
``python -I``; requests go one at a time; free space is checked before each request; the raw
directory is deleted after the site points are written. Resumable: a tile with a site file is
skipped.

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 nice -n 19 \
        .venv/bin/python -I code/scripts/drivers/weather/cerra_tiles.py fetch
    .venv/bin/python -I code/scripts/drivers/weather/cerra_tiles.py build

Writes ``code/data/external/weather/cerra/tiles/<N>_<W>.parquet``, ``.../cerra/tile_points.parquet``
(site, tile, grid point, distance), ``.../cerra/tiles_log.jsonl`` and, on ``build``,
``code/data/interim/cerra_sites.parquet`` (site_code, datetime UTC, t2m degC, rh2m %,
distance_km).

Contains modified Copernicus Climate Change Service information (CERRA, CC BY 4.0).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import uuid
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this script's own folder
import cerra_fetch as cf  # noqa: E402

from sense_energy.config import INTERIM_DIR, PROJECT_ROOT  # noqa: E402

DATASET = "reanalysis-cerra-single-levels-timeseries"
DATE = "2022-11-30/2026-05-31"
STEP = 0.05
TILE = 0.5
TILES = cf.BASE / "tiles"
POINTS = cf.BASE / "tile_points.parquet"
LOG = cf.BASE / "tiles_log.jsonl"
OUT = INTERIM_DIR / "cerra_sites.parquet"
PANEL = PROJECT_ROOT / "results/experiments/hospital_forecast/main/site_factors/sites.csv"


def panel_sites() -> pd.DataFrame:
    """The 134 sites of the forecasting panel with their postcode-centroid positions."""
    s = pd.read_csv(PANEL, usecols=["site_code"])
    return cf.site_positions().merge(s, on="site_code")


def assign(sites: pd.DataFrame) -> pd.DataFrame:
    """Nearest 0.05 degree grid point of each site and the tile holding it. A tile with north
    edge N and west edge W returns latitudes in (N - 0.5, N] and longitudes in (W, W + 0.5]."""
    ki = np.round(sites.latitude.to_numpy() / STEP).astype(int)  # grid index, 0.05 units
    kj = np.round(sites.longitude.to_numpy() / STEP).astype(int)
    per = int(round(TILE / STEP))  # 10 grid steps per tile
    north = -((-ki) // per) * per  # ceil to a multiple of 10
    west = (-((-kj) // per) - 1) * per
    out = sites.assign(
        grid_lat=np.round(ki * STEP, 2),
        grid_lon=np.round(kj * STEP, 2),
        north=np.round(north * STEP, 2),
        west=np.round(west * STEP, 2),
    )
    la1, lo1 = np.radians(out.latitude), np.radians(out.longitude)
    la2, lo2 = np.radians(out.grid_lat), np.radians(out.grid_lon)
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    out["distance_km"] = 2 * 6371.0 * np.arcsin(np.sqrt(a))
    out["tile"] = [f"{n:+06.2f}_{w:+07.2f}" for n, w in zip(out.north, out.west, strict=True)]
    return out


def log_event(**kw) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps({"at": pd.Timestamp.now(tz="UTC").isoformat(), **kw}) + "\n")


def read_tile(path: Path, workdir: Path):
    """The NetCDF inside the delivered zip (or the file itself), opened with xarray."""
    import xarray as xr

    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            members = [i for i in z.infolist() if i.filename.endswith(".nc")]
            if len(members) != 1:
                raise ValueError(f"{path.name}: expected one NetCDF, found {len(members)}")
            target = workdir / "tile_member.nc"  # fixed name: nothing from the archive path
            target.write_bytes(z.read(members[0]))
        path = target
    if cf.sniff(path) != "netcdf":
        raise ValueError(f"{path.name}: not NetCDF")
    return xr.open_dataset(path, engine="netcdf4")


def fetch_tile(client, tile: str, north: float, west: float, group: pd.DataFrame) -> str:
    target = TILES / f"{tile}.parquet"
    if target.exists():
        return "present"
    free = cf.free_gb()
    if free < cf.MIN_FREE_GB:
        log_event(tile=tile, status="stopped", free_gb=round(free, 1))
        raise SystemExit(f"free space {free:.1f} GB below {cf.MIN_FREE_GB} GB; stopping")
    raw = cf.RAW / f"tile-{tile}-{uuid.uuid4().hex[:8]}"
    raw.mkdir(parents=True, exist_ok=False)  # a new, empty directory for each download
    file = raw / "download.bin"
    t0 = time.time()
    try:
        req = {
            "variable": ["2m_temperature", "2m_relative_humidity"],
            "data_format": "netcdf",
            "area": [north, west, round(north - TILE, 2), round(west + TILE, 2)],
            "date": [DATE],
        }
        how = cf.obtain(client, req, file, dataset=DATASET)
        size = file.stat().st_size
        with read_tile(file, raw) as ds:
            tname = "valid_time" if "valid_time" in ds.dims else "time"
            pts = ds.sel(
                latitude=_coord(group.grid_lat),
                longitude=_coord(group.grid_lon),
                method="nearest",
                tolerance=STEP / 4,
            )
            frame = pts[["t2m", "r2"]].to_dataframe().reset_index()
        frame = frame.rename(columns={tname: "datetime", "site": "site_code", "r2": "rh2m"})
        frame["site_code"] = group.site_code.to_numpy()[frame.pop("site_index")]
        frame["datetime"] = pd.to_datetime(frame.datetime).dt.tz_localize("UTC")
        frame["t2m"] = (frame.t2m - 273.15).astype("float32")
        frame["rh2m"] = frame.rh2m.astype("float32")
        frame = frame[["site_code", "datetime", "t2m", "rh2m"]]
        TILES.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".part")
        frame.to_parquet(tmp, index=False)
        tmp.rename(target)
        log_event(
            tile=tile,
            status="ok",
            job=how,
            bytes=size,
            seconds=round(time.time() - t0, 1),
            sites=int(group.site_code.nunique()),
            times=int(frame.datetime.nunique()),
            free_gb=round(cf.free_gb(), 1),
        )
        return "ok"
    finally:
        shutil.rmtree(raw, ignore_errors=True)


def _coord(values: pd.Series):
    import xarray as xr

    return xr.DataArray(values.to_numpy(), dims="site_index")


def fetch() -> None:
    pts = assign(panel_sites())
    pts.to_parquet(POINTS, index=False)
    client = cf.datastore()
    tiles = pts.groupby(["tile", "north", "west"])
    print(f"{len(pts)} sites in {tiles.ngroups} tiles; free {cf.free_gb():.0f} GB", flush=True)
    for (tile, north, west), group in tiles:
        try:
            status = fetch_tile(client, tile, north, west, group.reset_index(drop=True))
        except SystemExit:
            raise
        except Exception as exc:  # one tile must not stop the rest
            log_event(tile=tile, status="failed", error=str(exc)[:300])
            status = "failed"
        print(tile, status, flush=True)


def build() -> None:
    files = sorted(TILES.glob("*.parquet"))
    if not files:
        raise FileNotFoundError("no CERRA tile files; run fetch first")
    d = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    d = d.drop_duplicates(["site_code", "datetime"]).sort_values(["site_code", "datetime"])
    pts = pd.read_parquet(POINTS)[["site_code", "distance_km"]]
    d = d.merge(pts, on="site_code", how="left")
    d["distance_km"] = d.distance_km.astype("float32")
    d.to_parquet(OUT, index=False, compression="zstd")
    print(
        f"wrote {OUT} rows={len(d)} sites={d.site_code.nunique()} tiles={len(files)} "
        f"first={d.datetime.min()} last={d.datetime.max()} missing_t2m={int(d.t2m.isna().sum())}"
    )


if __name__ == "__main__":
    if sys.flags.isolated != 1:
        raise SystemExit("run with python -I: downloads are untrusted")
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("fetch", "build"))
    args = ap.parse_args()
    fetch() if args.stage == "fetch" else build()
