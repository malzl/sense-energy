"""Weather figure, panels a and b: ECMWF ensemble forecasts of the day-ahead daily mean 2-m temperature
over Europe for the warmest and the coldest target day of the test period.

Data: ``weather_fetch.py`` (TIGGE, ECMWF IFS ensemble, 00 UTC run of the issue day, steps 24-42 h,
reduced Gaussian grid). Each map is the mean of the four six-hourly fields of the target day (00, 06, 12,
18 UTC), as for the spread in panel c.

Row a: target 1 July 2025 (issued 30 June); row b: target 5 January 2026 (issued 4 January). Columns:
the control forecast (the input of the paper), perturbed members 1, 2 and 3 (the first three of 50,
not selected), and the spread: standard deviation across the control and all 50 members.
Filled contours every 2 C on one scale for both rows (CMAP_TEMPERATURE); spread on CMAP_SPREAD.
Points: the participating sites at 10-km resolution (as in Fig. 2a). Projection: ETRS89 Lambert
azimuthal equal-area; Natural Earth 1:50m coastlines and borders.
Writes out/weather_maps_hot.* and out/weather_maps_cold.* (the cold row carries both colour bars).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _nature as N  # noqa: E402
import _weather as W  # noqa: E402

LEVELS = np.arange(-20, 34.1, 2.0)  # C
SPREAD_LEVELS = np.arange(0, 2.01, 0.25)  # K
COLUMNS = ["control", "member 1", "member 2", "member 3", "spread of 51"]
MAP_W = 31.6  # mm per map
GAP = 1.4  # mm between maps
LEFT = 1.2
TOP = 0.6
LABEL_H = 3.6  # mm below each map for its column label
BAR = dict(height=1.8, gap=2.2, tick=7.0)  # colour bars of the cold row (mm)


def site_points():
    """Participating sites at 10-km resolution (Fig. 2a data), projected to the map CRS."""
    from pyproj import Transformer

    p = pd.read_csv(N.OUT / "fig1a_map_data.csv")
    tr = Transformer.from_crs(27700, W.CRS, always_xy=True)
    x, y = tr.transform(p.easting_km.to_numpy() * 1000, p.northing_km.to_numpy() * 1000)
    return x, y


def draw(kind: str, with_bars: bool):
    issue, target = W.EXAMPLES[kind]
    lon, lat, t = W.grid_daily(issue)
    assert t.shape[0] == 51, t.shape
    from matplotlib.tri import Triangulation

    gx, gy = W.project(lon, lat)
    x0, x1, y0, y1 = W.frame_limits()
    pad = 0.15 * (x1 - x0)
    keep = (gx > x0 - pad) & (gx < x1 + pad) & (gy > y0 - pad) & (gy < y1 + pad)
    gx, gy, t = gx[keep], gy[keep], t[:, keep]
    tri = Triangulation(gx, gy)
    map_h = MAP_W * (y1 - y0) / (x1 - x0)
    width = N.WIDTHS["full"]
    bars = (BAR["gap"] + BAR["height"] + BAR["tick"]) if with_bars else 0.0
    height = TOP + map_h + LABEL_H + bars
    fig = plt.figure(figsize=(width * N.MM, height * N.MM))
    fig._nature_size = (width, height)
    land = W.countries()
    sx, sy = site_points()
    spread = t.std(axis=0, ddof=1)
    fields = [t[0], t[1], t[2], t[3], spread]
    cmap_t = plt.get_cmap(N.CMAP_TEMPERATURE)
    norm_t = BoundaryNorm(LEVELS, cmap_t.N, extend="both")
    cmap_s = plt.get_cmap(N.CMAP_SPREAD)
    norm_s = BoundaryNorm(SPREAD_LEVELS, cmap_s.N, extend="max")
    axes = []
    for i, (field, label) in enumerate(zip(fields, COLUMNS, strict=False)):
        left = LEFT + i * (MAP_W + GAP)
        ax = fig.add_axes(
            [left / width, (height - TOP - map_h) / height, MAP_W / width, map_h / height]
        )
        if i < 4:
            cs = ax.tricontourf(tri, field, levels=LEVELS, cmap=cmap_t, norm=norm_t, extend="both")
        else:
            cs = ax.tricontourf(
                tri, field, levels=SPREAD_LEVELS, cmap=cmap_s, norm=norm_s, extend="max"
            )
        cs.set_rasterized(
            True
        )  # continuous field as a 600-dpi image; borders, points and text stay vector
        land.boundary.plot(ax=ax, color="#000000" if i == 4 else "#3A3A3A", linewidth=0.25)
        ax.scatter(sx, sy, s=0.45, c="#000000", linewidths=0, zorder=5)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_linewidth(N.LW["axis"] * 0.6)
        ax.text(
            0.5,
            -0.04,
            label,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=N.FONT["tick"],
        )
        axes.append(ax)
    if with_bars:
        y = BAR["tick"] / height
        hh = BAR["height"] / height
        x_t = LEFT / width
        w_t = (4 * MAP_W + 3 * GAP) / width
        cax = fig.add_axes([x_t + 0.1 * w_t, y, 0.8 * w_t, hh])
        cb = fig.colorbar(
            ScalarMappable(norm=norm_t, cmap=cmap_t),
            cax=cax,
            orientation="horizontal",
            ticks=np.arange(-20, 35, 10),
            extendfrac=0.03,
        )
        cb.set_label(
            "Day-ahead forecast of daily mean 2-m temperature (°C)",
            fontsize=N.FONT["label"],
            labelpad=1.5,
        )
        x_s = (LEFT + 4 * (MAP_W + GAP)) / width
        sax = fig.add_axes([x_s + 0.06 * MAP_W / width, y, 0.88 * MAP_W / width, hh])
        cb2 = fig.colorbar(
            ScalarMappable(norm=norm_s, cmap=cmap_s),
            cax=sax,
            orientation="horizontal",
            ticks=[0, 1, 2],
            extendfrac=0.06,
        )
        cb2.set_label("Spread (K)", fontsize=N.FONT["label"], labelpad=1.5)
        for c in (cb, cb2):
            c.outline.set_linewidth(N.LW["axis"] * 0.8)
            c.ax.tick_params(labelsize=N.FONT["tick"], length=1.5, width=N.LW["tick"], pad=1.0)
    # Each of the 48 distinct 10-km locations contributes once, at its nearest grid point.
    from scipy.spatial import cKDTree

    tree = cKDTree(np.column_stack([gx, gy]))
    _, idx = tree.query(np.column_stack([sx, sy]))
    at_sites = t[:, idx]
    data = pd.DataFrame(
        {
            "target": target,
            "issue": issue,
            "statistic": [
                "control_mean_c",
                "member_range_c",
                "spread_k_sites",
                "spread_k_domain_median",
            ],
            "value": [
                at_sites[0].mean(),
                np.ptp(at_sites.mean(1)),
                spread[idx].mean(),
                np.median(spread),
            ],
        }
    )
    N.save(fig, f"weather_maps_{kind}", data)
    print(kind, data.round(2).to_string(index=False))


def main():
    plt.rcParams["savefig.dpi"] = 600  # resolution of the rasterized fields inside the PDF
    draw("hot", with_bars=False)
    if (W.MAPS / f"{W.EXAMPLES['cold'][0]}_pf.grib").exists():
        draw("cold", with_bars=True)


if __name__ == "__main__":
    main()
