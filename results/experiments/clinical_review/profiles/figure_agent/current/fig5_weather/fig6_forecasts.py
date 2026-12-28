"""Forecast figure, panel a: ensemble map with four places, each showing one variable for a week.

Map: ``figure3/fig3a_map.py`` field (TIGGE, median of 51 members, 12:00 UTC on 1 July 2025).
Plots: data/forecast_places.csv (hospital_weather_profiles/forecast_places.py). 168 x 92 mm.
"""

import json
from pathlib import Path

import fig5_weather as F
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Patch
from matplotlib.tri import Triangulation

N, pd = F.N, F.pd
WIDTH, HEIGHT = 168.0, 101.5
FRAME = (-6.3, 2.6, 49.75, 55.9)  # England
MAP_W = 71.0
PLOTS = {  # variable: (side, row, title, limits, ticks)
    "tp": (0, 0, r"Precipitation forecast (mm h$^{-1}$)", (0, 0.8), [0, 0.4, 0.8]),
    "wind": (0, 1, r"Wind speed forecast (m s$^{-1}$)", (0, 10), [0, 5, 10]),
    "ssrd": (1, 0, r"Irradiance forecast (W m$^{-2}$)", (0, 900), [0, 400, 800]),
    "t": (1, 1, "Temperature forecast (°C)", (10, 35), [10, 20, 30]),
}
INK = "#1A1A1A"
ROOT = Path(__file__).resolve().parents[7]


def coastlines(crs):
    """Coast and country borders of the UK (Office for National Statistics) and the coasts of other
    countries (Natural Earth 1:10m), in the map projection. River mouths narrower than 1 km are closed,
    otherwise the tidal rivers print as single lines running inland; detail below 200 m is dropped
    (0.02 mm in print)."""
    import geopandas as gpd

    geo = ROOT / "code/data/geo"
    uk = gpd.read_file(geo / "countries_uk.geojson").to_crs(27700).set_index("CTRY24NM").geometry
    england = uk["England"]
    borders = [england.boundary.intersection(uk[k].boundary) for k in ("Wales", "Scotland")]
    land = gpd.GeoSeries([uk.simplify(100).buffer(500).union_all().buffer(-500)], crs=27700)
    land = land.explode(index_parts=False)
    coast = land[land.area > 2e6].exterior.simplify(200)  # islands above 2 km2, no inland holes
    lines = gpd.GeoSeries(list(coast) + borders, crs=27700).to_crs(crs)
    abroad = gpd.read_file("zip://" + str(geo / "ne_10m/c.zip"))
    return abroad[abroad.ADM0_A3.ne("GBR")].to_crs(crs).boundary, lines


def main():
    import fig3a_map as M
    import fig3b

    F.plt = __import__("matplotlib.pyplot", fromlist=["pyplot"])
    F.plt.rcParams["savefig.dpi"] = 600
    outer, inner = fig3b.on_white(1), fig3b.on_white(2)
    N.OUT = F.OUT
    d = pd.read_csv(F.DATA / "forecast_places.csv")
    places = json.loads((F.HERE / "private/forecast_places.json").read_text())

    lon, lat, med = M.field()
    gx, gy = M.project(lon, lat)
    M.EXTENT = FRAME
    x0, x1, y0, y1 = M.frame_limits()
    fig = F.figure(WIDTH, HEIGHT)
    map_h = MAP_W * (y1 - y0) / (x1 - x0)
    left, bottom = (WIDTH - MAP_W) / 2, HEIGHT - map_h - 0.5
    ax = F.axes_mm(fig, left, bottom, MAP_W, map_h)
    pad = 0.15 * (x1 - x0)
    keep = (gx > x0 - pad) & (gx < x1 + pad) & (gy > y0 - pad) & (gy < y1 + pad)
    cmap = F.plt.get_cmap(N.CMAP_TEMPERATURE)
    norm = BoundaryNorm(M.LEVELS, cmap.N)
    cs = ax.tricontourf(
        Triangulation(gx[keep], gy[keep]), med[keep], levels=M.LEVELS, cmap=cmap, norm=norm
    )
    cs.set_rasterized(True)
    from _weather import CRS

    abroad, home = coastlines(CRS)
    for lines in (abroad, home):
        lines.plot(ax=ax, color=INK, linewidth=0.4)
    pos = pd.read_csv(M.POSITIONS)
    px, py = M.project(
        pos.easting_km.to_numpy() * 1000, pos.northing_km.to_numpy() * 1000, crs_from=27700
    )
    ax.scatter(px, py, s=4, c="#000000", linewidths=0, zorder=5)
    ax.set(xlim=(x0, x1), ylim=(y0, y1), xticks=[], yticks=[])
    for s in ax.spines.values():
        s.set_linewidth(N.LW["axis"] * 0.6)

    bar_w = 0.8 * MAP_W
    cax = F.axes_mm(fig, (WIDTH - bar_w) / 2, bottom - 3.4, bar_w, 1.8)
    cb = fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        cax=cax,
        orientation="horizontal",
        ticks=np.arange(12, 37, 4),
    )
    cb.set_label(
        "Temperature forecast, 1 July, 12:00 UTC (°C)", fontsize=N.FONT["label"], labelpad=1.5
    )
    cb.outline.set_linewidth(N.LW["axis"] * 0.8)
    cb.ax.tick_params(labelsize=F.TICK, length=1.5, width=N.LW["tick"], pad=1.0)

    w, h = 38.0, 27.5
    rows = (HEIGHT - 4.5 - h, bottom + 2.5)
    for v, (side, row, title, ylim, ticks) in PLOTS.items():
        g = d[d.variable.eq(v)]
        p = F.axes_mm(fig, 6.5 if side == 0 else WIDTH - 6.5 - w, rows[row], w, h)
        N.style_axis(p)
        x = g.hour / 24
        p.fill_between(x, g.p10, g.p90, color=outer, lw=0, zorder=1)
        p.fill_between(x, g.p25, g.p75, color=inner, lw=0, zorder=2)
        p.plot(x, g.p50, color="#000000", lw=F.LW, zorder=3)
        p.axvline(1.5, **N.REFERENCE_LINE)
        p.set(xlim=(0, 7), ylim=ylim, yticks=ticks, xticks=range(8))
        p.set_xticks(np.arange(7) + 0.5, minor=True)
        p.set_xticklabels([])
        p.set_xticklabels(["30", "1", "2", "3", "4", "5", "6"], minor=True)
        p.tick_params(axis="x", which="minor", length=0, labelsize=F.TICK, pad=2)
        p.set_xlabel("30 June to 6 July 2025", labelpad=1.5)
        if side:
            p.spines["left"].set_visible(False)
            p.spines["right"].set_visible(True)
            p.yaxis.tick_right()
        p.text(
            0 if side == 0 else 1,
            1 + 0.9 / h,
            title,
            transform=p.transAxes,
            ha="left" if side == 0 else "right",
            va="bottom",
            fontsize=N.FONT["label"],
        )
        cx, cy = M.project(*places[v][::-1])
        ax.plot(cx, cy, marker="o", ms=5.5, mfc="none", mec="#FFFFFF", mew=2.0, zorder=6)
        ax.plot(cx, cy, marker="o", ms=5.5, mfc="none", mec=INK, mew=0.9, zorder=7)
        fig.add_artist(
            ConnectionPatch(
                (1 - side, 0.5), (cx, cy), p.transAxes, ax.transData, shrinkB=2.9, color=INK, lw=0.6
            )
        )
        fig.add_artist(Line2D([1 - side] * 2, [0, 1], transform=p.transAxes, color=INK, lw=0.6))
    fig.legend(
        [
            Line2D([], [], color="#000000", lw=F.LW),
            Patch(facecolor=inner, lw=0),
            Patch(facecolor=outer, lw=0),
        ],
        ["ensemble median", "central 50% of members", "central 80% of members"],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=3,
        frameon=False,
        borderpad=0,
        fontsize=F.TICK,
        columnspacing=1.8,
        handlelength=1.8,
    )
    N.save(fig, "forecast_places", data=d.round(4))
    print(
        "map",
        MAP_W,
        round(map_h, 1),
        "field in frame",
        med[(gx > x0) & (gx < x1) & (gy > y0) & (gy < y1)].min(),
        "to",
        med[(gx > x0) & (gx < x1) & (gy > y0) & (gy < y1)].max(),
    )


if __name__ == "__main__":
    main()
