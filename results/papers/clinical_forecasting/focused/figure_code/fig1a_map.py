"""Fig. 1a: where the 77 sites are, on a 10 km grid, with the NHS England regions.

Data: the frozen ``figures/fig1a_map_data.csv`` of the draft (48 grid locations: easting and
northing rounded to 10 km on the British National Grid, number of sites). No site attribute or
exact coordinate. Boundaries: ``code/data/geo/nhs_regions_en.geojson`` (ONS, NHS England regions,
January 2024), read and simplified exactly as the old script ``analysis/fig1a.py`` did.

Encoding: circle area proportional to the number of sites (one dark neutral; the circles count
sites of every group); key below. Larger circles are drawn first so that small ones stay visible.
"""

import _descriptive as D
import geopandas as gpd
import numpy as np
import pandas as pd
from _descriptive import N
from matplotlib.lines import Line2D

AREA_PER_SITE = 13.0  # circle area (pt^2) per site; the key uses the same scale
KEY = [1, 2, 5]
ALPHA = 0.85  # lets overlapping circles in London show their outlines
XLIM = (70_000, 665_000)  # British National Grid metres (as in the old panel)
YLIM = (-12_000, 675_000)


def main():
    counts = pd.read_csv(D.FROZEN / "fig1a_map_data.csv").sort_values("sites", ascending=False)
    assert len(counts) == 48 and counts.sites.sum() == 77
    regions = gpd.read_file(D.GEO / "nhs_regions_en.geojson").to_crs(27700)
    regions.geometry = regions.geometry.simplify(850)

    # No axes: the map fills the panel above the key; the key sits on the legend line of panel b.
    fig, ax = N.panel(
        "half", D.ROW["fig1_top"], left=0.0, right=0.0, top=0.5, bottom=2.0, legend_rows=1
    )
    regions.plot(
        ax=ax, facecolor=N.MAP["land"], edgecolor=N.MAP["boundary"], linewidth=N.LW["axis"]
    )
    regions.dissolve().boundary.plot(ax=ax, color=N.MAP["coast"], linewidth=N.LW["reference"] * 0.5)
    ax.scatter(
        counts.easting_km * 1000,
        counts.northing_km * 1000,
        s=AREA_PER_SITE * counts.sites,
        color=N.MAP["sites"],
        edgecolor="white",
        linewidth=N.MARKER_EDGE * 0.8,
        alpha=ALPHA,
        zorder=3,
    )
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_aspect("equal")
    ax.set_axis_off()

    handles = [
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            ms=np.sqrt(AREA_PER_SITE * n),
            mfc=N.MAP["sites"],
            mec="white",
            mew=N.MARKER_EDGE * 0.8,
            alpha=ALPHA,
        )
        for n in KEY
    ]
    labels = [f"{n} site" if n == 1 else f"{n} sites" for n in KEY]
    N.legend_below(fig, handles, labels, handlelength=1.0, columnspacing=1.6)
    N.save(fig, "fig1a_map", counts)


if __name__ == "__main__":
    main()
