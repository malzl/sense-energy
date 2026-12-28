"""CERRA wind, precipitation and sunlight at the panel's sites, next to temperature.

Same service, tiles, grid points and safety rules as cerra_tiles.py (read that first): only tile
corners leave the machine, one request at a time, resumable, raw files deleted. The request is
identical for every caller, so a matching job of this account is re-used instead of repeated.
A delivery holds two files. Temperature and wind are analyses at ``valid_time``. Precipitation and
irradiance are three-hour forecast accumulations ENDING at ``valid_time`` (checked against hourly
ERA5: correlation 0.96 for irradiance at zero shift, 0.69 and 0.66 one step either side).

    nice -n 19 .venv/bin/python -I code/scripts/drivers/weather/cerra_tiles_weather.py

Writes ``/dev/shm/sense-cerra-weather-1018/tiles/<tile>.parquet`` (site_code, datetime UTC, and the
variables under their NetCDF names and units). The disk had 30 GB left on 22 December 2026, below
the 45 GB floor of cerra_fetch.py, so nothing is written there. Memory is cleared on reboot: copy
the files to ``code/data/external/weather/cerra/tiles_weather`` once there is space (about 50 MB).

Contains modified Copernicus Climate Change Service information (CERRA, CC BY 4.0).
"""

import os
import shutil
import sys
import time
import uuid
import zipfile
from pathlib import Path

import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cerra_tiles as t  # noqa: E402

VARIABLES = [
    "2m_temperature",
    "10m_wind_speed",
    "total_precipitation",
    "surface_solar_radiation_downwards",
]
UNITS = {"si10": "m s**-1", "t2m": "K", "ssrd": "J m**-2", "tp": "kg m**-2"}
SHM = Path("/dev/shm/sense-cerra-weather-1018")
OUT, RAW = SHM / "tiles", SHM / "raw"


def one(client, tile, north, west, group):
    target = OUT / f"{tile}.parquet"
    if target.exists():
        return "present"
    if shutil.disk_usage("/dev/shm").free < 20e9:
        raise SystemExit("too little free memory")
    raw = RAW / f"{tile}-{uuid.uuid4().hex[:8]}"
    raw.mkdir(parents=True)
    start = time.time()
    try:
        area = [
            float(north),
            float(west),
            round(float(north) - t.TILE, 2),
            round(float(west) + t.TILE, 2),
        ]
        req = dict(variable=VARIABLES, area=area, date=[t.DATE], data_format="netcdf")
        how = t.cf.obtain(client, req, raw / "download.bin", dataset=t.DATASET)
        frames, units = [], {}
        with zipfile.ZipFile(raw / "download.bin") as z:
            members = [m for m in z.infolist() if m.filename.endswith(".nc")]
            assert len(members) == 2, f"expected two files, found {len(members)}"
            for i, m in enumerate(members):
                file = raw / f"part{i}.nc"  # fixed name: nothing from the archive path
                file.write_bytes(z.read(m))
                with xr.open_dataset(file, engine="netcdf4") as ds:
                    here = {k: v.attrs.get("units") for k, v in ds.data_vars.items()}
                    at = dict(latitude=t._coord(group.grid_lat), longitude=t._coord(group.grid_lon))
                    points = ds.sel(**at, method="nearest", tolerance=t.STEP / 4)
                    frames.append(points[list(here)].to_dataframe()[list(here)])
                    units |= here
        assert units == UNITS, units
        frame = pd.concat(frames, axis=1)
        frame = frame.reset_index().rename(columns={"valid_time": "datetime"})
        frame["site_code"] = group.site_code.to_numpy()[frame.pop("site_index")]
        frame["datetime"] = pd.to_datetime(frame.datetime).dt.tz_localize("UTC")
        OUT.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(".part")
        frame[["site_code", "datetime", *units]].astype(dict.fromkeys(units, "float32")).to_parquet(
            part, index=False
        )
        part.rename(target)
        t.log_event(
            tile=tile, status="ok", job=how, weather=units, seconds=round(time.time() - start, 1)
        )
        return f"ok {how} {time.time() - start:.0f} s {units}"
    finally:
        shutil.rmtree(raw, ignore_errors=True)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.flags.isolated != 1:
        raise SystemExit("run with python -I: downloads are untrusted")
    client = t.cf.datastore()
    tiles = pd.read_parquet(t.POINTS).groupby(["tile", "north", "west"])
    failed = 0
    for (tile, north, west), group in tiles:
        try:
            status = one(client, tile, north, west, group.reset_index(drop=True))
        except Exception as error:  # one tile must not stop the rest
            status, failed = f"failed {str(error)[:200]}", failed + 1
        print(tile, status, flush=True)
    print(
        "done, failed tiles:",
        failed,
        "present:",
        len(list(OUT.glob("*.parquet"))),
        "of",
        tiles.ngroups,
    )
