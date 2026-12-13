"""Grouped locations. A 10 km grid and no site attributes or exact coordinates."""

import geopandas as gpd
import numpy as np
import pandas as pd
from common_paper import SRC, D, save, st
from matplotlib.lines import Line2D

s = pd.read_csv(D / "roster.csv")
pos = pd.read_parquet(SRC / "geo/sites_geo.parquet").set_index("site_code").reindex(s.site)
pos = pos[["eastings", "northings"]].div(10000).round(0).mul(10)
assert not pos.isna().any().any()
counts = pos.value_counts().rename("sites").reset_index().sort_values("sites", ascending=False)
assert len(counts) == 48 and counts.sites.sum() == 77
regions = gpd.read_file(SRC / "geo/nhs_regions_en.geojson").to_crs(27700)
regions.geometry = regions.geometry.simplify(850)
fig, ax = st.figure(st.SQUARE)
regions.plot(ax=ax, facecolor="#e5edf1", edgecolor="#ffffff", linewidth=0.75)
regions.dissolve().boundary.plot(ax=ax, color="#899ba4", linewidth=0.38)
ax.scatter(
    counts.eastings * 1000,
    counts.northings * 1000,
    s=16 * counts.sites,
    edgecolor="white",
    linewidth=0.48,
    color=st.COLORS["blue"],
    alpha=0.90,
)
ax.set_xlim(70000, 665000)
ax.set_ylim(-12000, 675000)
ax.set_axis_off()
ax.set_aspect("equal")
fig.subplots_adjust(left=0.01, right=0.99, top=0.995, bottom=0.115)
h = [
    Line2D(
        [],
        [],
        ls="none",
        marker="o",
        ms=4 * np.sqrt(i),
        mfc=st.COLORS["blue"],
        mec="white",
        mew=0.45,
    )
    for i in [1, 2, 3, 4, 5]
]
ax.legend(
    h,
    ["1 site", "2", "3", "4", "5"],
    ncol=5,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.002),
    frameon=False,
    handlelength=1,
    handletextpad=0.4,
    columnspacing=1.2,
)
save(
    fig, "fig1a_map", counts.rename(columns={"eastings": "easting_km", "northings": "northing_km"})
)
