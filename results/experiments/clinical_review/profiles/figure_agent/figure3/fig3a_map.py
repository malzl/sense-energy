"""Fig. 3a: one regional forecast map, ensemble median 2 m air temperature at 12:00 UTC on 1 July 2025.

Data: TIGGE archive, ECMWF IFS ensemble, 00 UTC run of 30 June 2025, step +36 h, control and 50
perturbed members (``code/data/external/weather/tigge_maps/2025-06-30_{cf,pf}.grib``, reduced
Gaussian grid N640, downloaded by the draft's ``weather_fetch.py``). The median is taken across
the 51 members at each grid point (members first, summary last). This replaces the daily mean of
four steps used by the original Fig. 6 (``_weather.grid_daily``), so the map shows one instant,
the one marked by the dashed line in b.

Frame: England with its surroundings (ETRS89 Lambert azimuthal equal-area, as in Fig. 6).
Points: the 48 masked positions of Fig. 2 (postcode centroids rounded to 10 km on the British
National Grid). Open circle: a broad locator around the 0.25-degree weather grid point of b,
centred on that point rounded to 0.5 degrees, radius 50 km (asserted to contain the point at least
10 km inside the circle); no
grid-point coordinate is exported. Filled contours every 2 C on CMAP_TEMPERATURE; the colour bar
range is checked against the field in the frame (extensions drawn only where needed).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from _fig3 import CREDIT_WEATHER, ISSUE, LABEL, MAP_STEP, WEATHER, N, axes_mm, figure, study_point
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm
from matplotlib.patches import Circle
from matplotlib.tri import Triangulation

NAME = "fig3a_map"
WIDTH, HEIGHT = 86.0, 90.0
EXTENT = (-8.0, 6.0, 48.8, 56.6)  # lon min, lon max, lat min, lat max
LEVELS = np.arange(12, 37, 2.0)  # C
BAR = dict(bottom=7.6, height=1.8)  # colour bar (mm); its label and ticks sit below
LOCATOR_KM = 50.0
MAPS = WEATHER / "tigge_maps"
POSITIONS = N.ROOT / "results/papers/clinical_forecasting/figures/fig1a_map_data.csv"


def field():
    """(lon, lat, median C) at +36 h across the control and 50 perturbed members."""
    members = []
    for label in ("cf", "pf"):
        ds = xr.open_dataset(MAPS / f"{ISSUE}_{label}.grib", engine="cfgrib", backend_kwargs={"indexpath": ""})
        t = ds["t2m"]
        steps = list((t.step / np.timedelta64(1, "h")).to_numpy().astype(int))
        t = t.isel(step=steps.index(MAP_STEP)) - 273.15
        arr = t.sortby("number").to_numpy() if "number" in t.dims else t.to_numpy()[None]
        members.append(arr)
        lon, lat = ds.longitude.to_numpy(), ds.latitude.to_numpy()
        assert str(ds.time.values)[:10] == ISSUE
    t = np.concatenate(members, axis=0)
    assert t.shape[0] == 51, t.shape
    lon = np.where(lon > 180, lon - 360, lon)
    return lon, lat, np.median(t, axis=0)


def project(lon, lat, crs_from=4326):
    from pyproj import Transformer

    return Transformer.from_crs(crs_from, 3035, always_xy=True).transform(lon, lat)


def frame_limits():
    """Largest axis-aligned rectangle inside the projected EXTENT box (as _weather.frame_limits)."""
    lo0, lo1, la0, la1 = EXTENT
    s = np.linspace(0, 1, 200)
    west = project(np.full(200, lo0), la0 + (la1 - la0) * s)
    east = project(np.full(200, lo1), la0 + (la1 - la0) * s)
    south = project(lo0 + (lo1 - lo0) * s, np.full(200, la0))
    north = project(lo0 + (lo1 - lo0) * s, np.full(200, la1))
    return np.max(west[0]), np.min(east[0]), np.max(south[1]), np.min(north[1])


def main():
    import geopandas as gpd

    plt.rcParams["savefig.dpi"] = 600  # resolution of the rasterised field inside the PDF
    lon, lat, med = field()
    gx, gy = project(lon, lat)
    x0, x1, y0, y1 = frame_limits()
    pad = 0.15 * (x1 - x0)
    keep = (gx > x0 - pad) & (gx < x1 + pad) & (gy > y0 - pad) & (gy < y1 + pad)
    inside = (gx > x0) & (gx < x1) & (gy > y0) & (gy < y1)
    lo_in, hi_in = float(med[inside].min()), float(med[inside].max())
    extend = {(False, False): "neither", (True, False): "min", (False, True): "max", (True, True): "both"}[
        (lo_in < LEVELS[0], hi_in > LEVELS[-1])
    ]

    map_w = WIDTH
    map_h = map_w * (y1 - y0) / (x1 - x0)
    top = HEIGHT - map_h
    assert top >= BAR["bottom"] + BAR["height"] + 1.0, f"map too tall: {map_h:.1f} mm"
    fig = figure(WIDTH, HEIGHT)
    ax = axes_mm(fig, 0.0, top, map_w, map_h)
    cmap = plt.get_cmap(N.CMAP_TEMPERATURE)
    norm = BoundaryNorm(LEVELS, cmap.N, extend=extend)
    tri = Triangulation(gx[keep], gy[keep])
    cs = ax.tricontourf(tri, med[keep], levels=LEVELS, cmap=cmap, norm=norm, extend=extend)
    cs.set_rasterized(True)
    from _weather import countries

    countries().boundary.plot(ax=ax, color="#1A1A1A", linewidth=0.45)

    pos = pd.read_csv(POSITIONS)
    assert len(pos) == 48 and pos.sites.sum() == 77
    px, py = project(pos.easting_km.to_numpy() * 1000, pos.northing_km.to_numpy() * 1000, crs_from=27700)
    ax.scatter(px, py, s=2.2, c="#000000", linewidths=0, zorder=5)

    codes, trusts, points, plat, plon = study_point()
    assert (len(codes), trusts, points) == (13, 3, 35)
    clat, clon = np.round(plat * 2) / 2, np.round(plon * 2) / 2
    cx, cy = project(clon, clat)
    gpx, gpy = project(plon, plat)
    offset_km = float(np.hypot(gpx - cx, gpy - cy)) / 1000
    assert offset_km < LOCATOR_KM - 10, f"locator centre {offset_km:.0f} km from the point"
    ax.add_patch(Circle((cx, cy), LOCATOR_KM * 1000, fill=False, ec="#000000", lw=0.9, zorder=6))

    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(N.LW["axis"] * 0.6)

    cax = axes_mm(fig, 0.12 * WIDTH, BAR["bottom"], 0.76 * WIDTH, BAR["height"])
    cb = fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
        ticks=np.arange(12, 37, 4), extendfrac=0.04,
    )
    cb.set_label("Air temperature at 2 m (°C)", fontsize=LABEL, labelpad=1.5)
    cb.outline.set_linewidth(N.LW["axis"] * 0.8)
    cb.ax.tick_params(labelsize=N.FONT["tick"], length=1.5, width=N.LW["tick"], pad=1.0)

    data = pd.DataFrame(
        {
            "statistic": [
                "issue_utc", "valid_utc", "step_h", "members", "median_min_in_frame_c",
                "median_max_in_frame_c", "colour_levels_c", "colour_extension", "site_positions",
                "locator_radius_km",
            ],
            "value": [
                f"{ISSUE} 00:00", "2025-07-01 12:00", MAP_STEP, 51, round(lo_in, 2), round(hi_in, 2),
                f"{LEVELS[0]:.0f} to {LEVELS[-1]:.0f} by 2", extend, 48, LOCATOR_KM,
            ],
        }
    ).assign(source="TIGGE, ECMWF IFS ensemble, reduced Gaussian N640", credit=CREDIT_WEATHER)
    N.save(fig, NAME, data=data, credit=CREDIT_WEATHER)
    print(f"median in frame {lo_in:.2f} to {hi_in:.2f} C; extend={extend}; map {map_w:.0f} x {map_h:.1f} mm")


if __name__ == "__main__":
    main()
