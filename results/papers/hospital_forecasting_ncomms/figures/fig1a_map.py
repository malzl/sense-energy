"""Figure 1a: where the 77 sites are.

Site positions are anonymised before anything is drawn or saved: British National Grid
coordinates rounded to the nearest 10 km, and sites that share a rounded point merged into one
circle whose area gives the number of sites. The data file holds the rounded points and counts
only (no site index, so a position cannot be joined to the other panels).

Outline: England from the ONS countries file (contains OS data, Crown copyright and database
right), simplified to 1 km; tidal rivers narrower than 3 km are closed, holes filled and islands
under 20 km2 left out. No scale bar (no annotations in the artwork): the circles sit on a 10 km grid,
which the caption states.
"""

import _fig1 as F
import _paper as P
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import Polygon

CELL = 10_000  # metres
AREA_ONE = 13.0  # marker area (points squared) of one site
LAND, COAST = "#E9E9E9", "#9A9A9A"


def cells():
    _, sites = F.load()
    to_grid = Transformer.from_crs(4326, 27700, always_xy=True)
    east, north = to_grid.transform(sites.longitude.to_numpy(), sites.latitude.to_numpy())
    grid = pd.DataFrame(
        {
            "easting_km": np.round(east / CELL).astype(int) * CELL // 1000,
            "northing_km": np.round(north / CELL).astype(int) * CELL // 1000,
        }
    )
    out = grid.value_counts().rename("sites").reset_index()
    return out.sort_values(["sites", "easting_km", "northing_km"], ascending=[False, True, True])


def england():
    countries = gpd.read_file(P.ROOT / "code/data/geo/countries_uk.geojson")
    land = countries[countries.CTRY24NM.eq("England")].to_crs(27700).explode(index_parts=False)
    land = land[land.area > 20e6].geometry.buffer(1500).buffer(-1500).explode(index_parts=False)
    return gpd.GeoSeries([Polygon(part.exterior) for part in land], crs=27700).simplify(1000)


def main():
    data = cells().reset_index(drop=True)
    assert data.sites.sum() == 77
    fig, ax = plt.subplots(figsize=P.st.SQUARE)
    P.st.style_axis(ax)
    england().plot(ax=ax, facecolor=LAND, edgecolor=COAST, linewidth=0.4, zorder=1)
    ax.scatter(
        data.easting_km * 1000,
        data.northing_km * 1000,
        s=AREA_ONE * data.sites,
        facecolor=P.ROLE_COLORS["observed"],
        edgecolor="white",
        linewidth=0.4,
        zorder=3,
    )
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.margins(0.01)
    shown = sorted({1, 3, int(data.sites.max())})
    handles = [
        ax.scatter(
            [],
            [],
            s=AREA_ONE * n,
            facecolor=P.ROLE_COLORS["observed"],
            edgecolor="white",
            linewidth=0.4,
        )
        for n in shown
    ]
    labels = ["1 site"] + [f"{n} sites" for n in shown[1:]]
    fig.subplots_adjust(left=0.02, right=0.98, top=0.99)
    P.st.add_bottom_legend(ax, handles=handles, labels=labels, anchor_y=0.03, bottom=0.09)
    P.save(fig, "fig1a_map", data=data)
    print(data.sites.value_counts().sort_index().to_dict(), len(data), "circles")


if __name__ == "__main__":
    main()
