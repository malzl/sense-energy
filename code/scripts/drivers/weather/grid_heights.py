"""Height of the grid point each reanalysis uses for a site: ERA5 surface geopotential / g at the
nearest 0.25 degree point (the extraction of weather_reanalysis), CERRA orography at the nearest
5.5 km point (the extraction of cerra_fetch). Used by H2 to take the height difference out of
the CERRA-minus-ERA5 offset (standard lapse rate 6.5 C per km).

One field per source; each download lands in a new empty directory and is read here under
``python -I``; the raw file is deleted after the site heights are written.

    .venv/bin/python -I code/scripts/drivers/weather/grid_heights.py

Writes code/data/external/weather/cerra/site_heights.parquet (site_code, era5_height_m,
cerra_height_m). Contains modified Copernicus Climate Change Service information (ERA5, CERRA).
"""

from __future__ import annotations

import shutil
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this script's own folder
import cerra_fetch as cf  # noqa: E402

G = 9.80665
OUT = cf.BASE / "site_heights.parquet"


def new_dir(tag: str) -> Path:
    d = cf.RAW / f"{tag}-{uuid.uuid4().hex[:8]}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def era5_heights(sites: pd.DataFrame, client) -> pd.Series:
    import xarray as xr

    raw = new_dir("era5-orography")
    try:
        f = raw / "z.nc"
        cf.obtain(
            client,
            {
                "product_type": ["reanalysis"],
                "variable": ["geopotential"],
                "year": ["2025"],
                "month": ["07"],
                "day": ["01"],
                "time": ["00:00"],
                "area": [55.0, -5.0, 50.0, 2.0],
                "data_format": "netcdf",
                "download_format": "unarchived",
            },
            f,
            dataset="reanalysis-era5-single-levels",
        )
        if cf.sniff(f) != "netcdf":
            raise ValueError("ERA5 geopotential: not NetCDF")
        with xr.open_dataset(f) as ds:
            z = ds["z"].isel({d: 0 for d in ds["z"].dims if d not in ("latitude", "longitude")})
            picked = z.sel(
                latitude=xr.DataArray(sites.latitude.to_numpy(), dims="site"),
                longitude=xr.DataArray(sites.longitude.to_numpy(), dims="site"),
                method="nearest",
            ).to_numpy()
        return pd.Series(picked / G, index=sites.site_code, name="era5_height_m")
    finally:
        shutil.rmtree(raw, ignore_errors=True)


def cerra_heights(sites: pd.DataFrame, client) -> pd.Series:
    raw = new_dir("cerra-orography")
    try:
        f = raw / "orog.grib"
        req = cf.request("2025-07", days=["01"], times=["00:00"])
        req["variable"] = ["orography"]
        cf.obtain(client, req, f)
        if cf.sniff(f) != "grib":
            raise ValueError("CERRA orography: not GRIB")
        wide, _ = cf.extract_grib(f, sites)
        col = next(c for c in wide.columns if c not in ("site_code", "datetime"))
        s = wide.groupby("site_code")[col].first()
        if col in ("z",):
            s = s / G
        return s.rename("cerra_height_m")
    finally:
        shutil.rmtree(raw, ignore_errors=True)


def run(client=None) -> None:
    sites = cf.site_positions()
    client = client or cf.datastore()
    e = era5_heights(sites, client)
    c = cerra_heights(sites, client)
    out = pd.concat([e, c], axis=1).rename_axis("site_code").reset_index()
    out.to_parquet(OUT, index=False)
    d = out.cerra_height_m - out.era5_height_m
    print(f"wrote {OUT}: {len(out)} sites; CERRA minus ERA5 height median {np.nanmedian(d):.0f} m")


if __name__ == "__main__":
    if sys.flags.isolated != 1:
        raise SystemExit("run with python -I: downloads are untrusted")
    run()
