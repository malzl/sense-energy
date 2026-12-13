"""Shared data and drawing for the weather figure (ECMWF ensemble maps and day-ahead forecasts).

Day-ahead daily mean (the paper's convention): for target day d, the 00 UTC run of day d-1 at steps
24, 30, 36 and 42 h (00, 06, 12 and 18 UTC of day d), averaged. Members: control (0) and the
perturbed members. Site series come from the site extracts of the TIGGE archive
(``code/data/external/weather/tigge_ens/{control,perturbed}_forecast_sites``; control and members
1-10); maps from the gridded download of ``weather_fetch.py`` (control and members 1-50).

No site identifier leaves this module: site series are aggregated over sites before they are
returned.
"""

from __future__ import annotations

from pathlib import Path

import _nature as N
import numpy as np
import pandas as pd

WEATHER = N.ROOT / "code/data/external/weather"
SITES_CF = WEATHER / "tigge_ens/control_forecast_sites"
SITES_PF = WEATHER / "tigge_ens/perturbed_forecast_sites"
MAPS = WEATHER / "tigge_maps"
NATURAL_EARTH = Path.home() / ".local/share/cartopy/shapefiles/natural_earth/cultural"
TEST = ("2025-06-01", "2026-05-08")  # target days of the test period
STEPS = (24, 30, 36, 42)
EXAMPLES = {
    "hot": ("2025-06-30", "2025-07-01"),
    "cold": ("2026-01-04", "2026-01-05"),
}  # issue, target
CRS = 3035  # ETRS89 Lambert azimuthal equal-area (Europe)
EXTENT = (-16.0, 36.0, 37.0, 61.0)  # lon min, lon max, lat min, lat max of the map frame


def _months(first: str, last: str) -> list[str]:
    return [p.strftime("%Y-%m") for p in pd.period_range(first, last, freq="M")]


def site_daily(
    first: str = TEST[0], last: str = TEST[1], roster: set[str] | None = None
) -> pd.DataFrame:
    """Day-ahead daily mean 2-m temperature (C) per site, member and target day.

    Columns: day, site (anonymous integer), member (0 = control, 1-10), t. ``roster``: site codes
    to keep (the 77 study sites); None keeps every extracted site.
    """
    start = (pd.Timestamp(first) - pd.Timedelta(days=1)).strftime("%Y-%m")
    frames = []
    for folder in (SITES_CF, SITES_PF):
        for month in _months(start, last):
            f = folder / f"{month}.parquet"
            if not f.exists():
                continue
            cols = ["site_code", "run_time", "step_hours", "t2m"] + (
                ["member"] if folder == SITES_PF else []
            )
            x = pd.read_parquet(f, columns=cols)
            x = x[(x.run_time.dt.hour == 0) & x.step_hours.isin(STEPS)]
            if folder == SITES_CF:
                x = x.assign(member=0)
            frames.append(x)
    d = pd.concat(frames, ignore_index=True)
    if roster is not None:
        d = d[d.site_code.isin(roster)]
    d["day"] = d.run_time.dt.tz_convert(None).dt.normalize() + pd.Timedelta(days=1)
    d = d[d.day.between(first, last)]
    full = d.groupby(["day", "site_code", "member"]).t2m.agg(["mean", "size"])
    full = full[full["size"] == len(STEPS)]["mean"].rename("t").reset_index()
    full["t"] -= 273.15
    codes = {c: i for i, c in enumerate(sorted(full.site_code.unique()))}
    full["site"] = full.site_code.map(codes)
    return full.drop(columns="site_code")


def roster_codes() -> set[str]:
    """Site codes of the 77 study sites (read from the v2 panel roster; never written out)."""
    import sys

    sys.path.insert(0, str(N.ROOT / "code/scripts/hospital_forecast_v2"))
    from common import load_panel

    _, roster = load_panel()
    return set(roster.site)


def grid_daily(issue: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gridded day-ahead daily mean 2-m temperature (C) for one issue day.

    Returns (lon, lat, t): the grid points as flat arrays (the archive delivers the requested
    area as a list of points, ``values``; longitudes wrapped to -180..180) and t shaped
    (member, point), member 0 the control and 1-50 the perturbed members.
    """
    import xarray as xr

    out = []
    for label in ("cf", "pf"):
        ds = xr.open_dataset(
            MAPS / f"{issue}_{label}.grib", engine="cfgrib", backend_kwargs={"indexpath": ""}
        )
        t = ds["t2m"]
        steps = (t.step / np.timedelta64(1, "h")).to_numpy().astype(int)
        t = t.isel(step=[list(steps).index(s) for s in STEPS]).mean("step") - 273.15
        if "number" in t.dims:
            t = t.sortby("number")
            out.append(t.to_numpy())
        else:
            out.append(t.to_numpy()[None])
        lon, lat = ds.longitude.to_numpy(), ds.latitude.to_numpy()
    t = np.concatenate(out, axis=0)
    assert lon.ndim == 1 and lon.shape == lat.shape == t.shape[1:]
    lon = np.where(lon > 180, lon - 360, lon)
    return lon, lat, t


def countries():
    """Natural Earth 1:50m country polygons in the map projection."""
    import geopandas as gpd

    return gpd.read_file(NATURAL_EARTH / "ne_50m_admin_0_countries.shp").to_crs(CRS)


def project(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from pyproj import Transformer

    tr = Transformer.from_crs(4326, CRS, always_xy=True)
    return tr.transform(lon, lat)


def frame_limits() -> tuple[float, float, float, float]:
    """x/y limits of the map frame: the largest rectangle inside the projected EXTENT box (so that
    the field, requested for a larger box, fills the frame to its corners)."""
    lo0, lo1, la0, la1 = EXTENT
    s = np.linspace(0, 1, 200)
    west = project(np.full(200, lo0), la0 + (la1 - la0) * s)
    east = project(np.full(200, lo1), la0 + (la1 - la0) * s)
    south = project(lo0 + (lo1 - lo0) * s, np.full(200, la0))
    north = project(lo0 + (lo1 - lo0) * s, np.full(200, la1))
    return (
        float(np.max(west[0])),
        float(np.min(east[0])),
        float(np.max(south[1])),
        float(np.min(north[1])),
    )
