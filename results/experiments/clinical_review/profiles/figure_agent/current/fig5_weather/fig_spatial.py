"""National proof: annual electricity per floor area across NHS sites (ERIC 2024/25).

a,b  75 km cells before and after controls   54 x 64 mm
c    seven NHS regions, 95% intervals        54 x 64 mm

Tables: code/scripts/hospital_weather_profiles/{national,national_ci}.py.
"""

import fig5_weather as F
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D
from shapely import Polygon

N, pd = F.N, F.pd
CELL = 75.0  # km, as in national.py
LEVELS = [-30, -20, -10, 10, 20, 30]
STATES = {"none": "before controls", "temperature": "after controls"}


def england():
    from _weather import countries

    c = countries()
    return c[c.ADMIN.isin(["United Kingdom", "Ireland", "Isle of Man", "France"])].to_crs(27700)


def maps():
    d = pd.read_csv(F.DATA / "national_cells.csv")
    cmap = plt.get_cmap("PRGn_r")
    norm = BoundaryNorm(LEVELS, cmap.N, extend="both")
    land = england()
    britain = land[land.ADMIN.eq("United Kingdom")].make_valid().union_all()
    for state, name in STATES.items():
        fig = F.figure(54.0, 64.0)
        ax = F.axes_mm(fig, 0.5, 0.5, 53.0, 59.0)
        land.plot(ax=ax, color="#DADADA", edgecolor="none", zorder=0)
        for r in d[d.controls.eq(state)].itertuples():
            corners = [
                (r.x + CELL / np.sqrt(3) * np.sin(t), r.y + CELL / np.sqrt(3) * np.cos(t))
                for t in np.pi / 3 * np.arange(6)
            ]
            shape = Polygon(1000 * np.array(corners)).intersection(britain)
            gpd.GeoSeries([shape], crs=27700).plot(
                ax=ax, color=cmap(norm(r.pct)), edgecolor="#FFFFFF", linewidth=0.5, zorder=2
            )
        land.boundary.plot(ax=ax, color="#1A1A1A", linewidth=0.45, zorder=3)
        w = 53 / 59 * 640_000
        ax.set(xlim=(400_000 - w / 2, 400_000 + w / 2), ylim=(20_000, 660_000))
        ax.axis("off")
        fig.text(
            0.5, 1 - 1.0 / 64, name.capitalize(), ha="center", va="top", fontsize=N.FONT["label"]
        )
        N.save(
            fig,
            f"spatial_map_{'before' if state == 'none' else 'after'}",
            data=d[d.controls.eq(state)].round(3),
        )
    fig = F.figure(168.0, 8.5)
    cax = F.axes_mm(fig, 14.0, 6.3, 84.0, 1.9)
    cb = fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        cax=cax,
        orientation="horizontal",
        ticks=LEVELS,
        extendfrac=0.08,
    )
    cb.set_label(
        "Electricity per floor area, difference from the mean of all sites (%)",
        fontsize=N.FONT["label"],
        labelpad=1.5,
    )
    cb.outline.set_linewidth(N.LW["axis"] * 0.8)
    cb.ax.tick_params(labelsize=F.TICK, length=1.5, width=N.LW["tick"], pad=1.0)
    N.save(fig, "spatial_key")


def marks(state):
    return dict(
        marker="o",
        ms=4.0,
        mfc="#FFFFFF" if state == "none" else "#000000",
        mec="#000000",
        mew=N.OPEN_EDGE,
    )


def regions():
    d = pd.read_csv(F.DATA / "national_ci.csv").query("year == '2024_25'")
    order = [
        "North East and Yorkshire",
        "North West",
        "Midlands",
        "East of England",
        "London",
        "South East",
        "South West",
    ]
    fig = F.figure(54.0, 64.0)
    ax = F.axes_mm(fig, 21.5, 14.5, 31.0, 45.5)
    N.style_axis(ax)
    ax.axvline(0, **N.REFERENCE_LINE)
    for i, name in enumerate(order):
        for state, dy in (("none", -0.17), ("temperature", 0.17)):
            r = d[d.controls.eq(state) & d.region.eq(name.upper())].iloc[0]
            ax.hlines(i + dy, r.lo95, r.hi95, color="#000000", lw=F.LW, zorder=2)
            ax.plot(r.pct, i + dy, ls="none", zorder=3, **marks(state))
    ax.set(ylim=(6.6, -0.6), yticks=range(7), xlim=(-25, 42), xticks=[-20, 0, 20, 40])
    ax.set_yticklabels(
        ["North East\nand Yorkshire", *order[1:3], "East of\nEngland", *order[4:]], linespacing=0.95
    )
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Difference from mean (%)", labelpad=1.5)
    fig.legend(
        [Line2D([], [], ls="-", color="#000000", lw=F.LW, **marks(s)) for s in STATES],
        list(STATES.values()),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=2,
        frameon=False,
        borderpad=0,
        fontsize=F.TICK,
        columnspacing=1.2,
        handlelength=1.6,
        handletextpad=0.4,
    )
    N.save(fig, "spatial_regions", data=d.round(3))


if __name__ == "__main__":
    plt.rcParams["savefig.dpi"] = 600
    N.OUT = F.OUT
    maps()
    regions()
