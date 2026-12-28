"""Fig. 2b (old 2a): where the 77 sites are, unchanged apart from its position.

Same code and data as the original ``fig1a_map.py`` (focused/figure_code): the frozen 48 positions
(postcode centroids rounded to the nearest 10 km on the British National Grid, with the number of
sites at each), NHS England regions (ONS, January 2024) simplified as before, circle area
proportional to the number of sites, size key below. No site attribute or exact coordinate.
Credits for the caption: boundaries from the Office for National Statistics; contains OS data
(c) Crown copyright and database right.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
from _fig2 import ROW_TOP, D, N
from matplotlib.lines import Line2D

NAME = "fig2b_map"
AREA_PER_SITE = 13.0  # circle area (pt^2) per site; the key uses the same scale
KEY = [1, 2, 5]
ALPHA = 0.85
XLIM = (70_000, 665_000)
YLIM = (-12_000, 675_000)


def main():
    counts = pd.read_csv(D.FROZEN / "fig1a_map_data.csv").sort_values("sites", ascending=False)
    assert len(counts) == 48 and counts.sites.sum() == 77
    regions = gpd.read_file(D.GEO / "nhs_regions_en.geojson").to_crs(27700)
    assert len(regions) == 7  # seven NHS England regions; the sites lie in six of them
    regions.geometry = regions.geometry.simplify(850)

    fig, ax = N.panel("half", ROW_TOP, left=0.0, right=0.0, top=0.5, bottom=2.0, legend_rows=1)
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
    N.save(fig, NAME, counts)


if __name__ == "__main__":
    main()
