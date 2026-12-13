"""Draw Figure 1c,d from published source data, or --refresh from the forecast archive.

The map uses the 2 m temperature and total-precipitation GRIB messages from the
public ECMWF ensemble. Local member traces come from the same run in the study
archive. The two sources must agree at the marked grid cell. Contains ECMWF
open data, CC BY 4.0, https://doi.org/10.21957/open-data. Outlines: ONS,
Countries (December 2024) Boundaries UK BGC, Open Government Licence v3.
Contains OS data © Crown copyright and database right.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figure_style import INK, configure, panel

HERE = Path(__file__).resolve().parent
DATA = (HERE / "../../../../code/data").resolve()
SOURCE = HERE.parent / "revision/weather_atlas_data.csv"
ISSUE = pd.Timestamp("2024-11-01T00:00:00Z")
LEAD = 36
# Bristol is an independently chosen regional weather reference.
LAT, LON = 51.5, -2.5
PREFIX = "https://storage.googleapis.com/ecmwf-open-data/20241101/00z/ifs/0p25/enfo/20241101000000-36h-enfo-ef"
RAIN = "#137A76"
TEMP = "#AA4E24"


def national_grid():
    """Download only the 102 field messages required for the two map statistics."""
    import json

    import eccodes
    import requests

    index = requests.get(f"{PREFIX}.index", timeout=60)
    index.raise_for_status()
    records = [json.loads(line) for line in index.text.splitlines()]
    records = [r for r in records if r["param"] in {"2t", "tp"}]

    def read(record):
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry

        offset, length = record["_offset"], record["_length"]
        end = offset + length - 1
        with requests.Session() as session:
            session.mount(
                "https://",
                HTTPAdapter(
                    max_retries=Retry(
                        total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504]
                    )
                ),
            )
            response = session.get(
                f"{PREFIX}.grib2",
                headers={"Range": f"bytes={offset}-{end}"},
                params={"offset": offset},
                timeout=120,
            )
            response.raise_for_status()
        if response.status_code != 206 or len(response.content) != length:
            raise ValueError(f"Unexpected GRIB range at {offset}")
        handle = eccodes.codes_new_from_message(response.content)
        try:

            def get(key):
                return eccodes.codes_get(handle, key)

            assert get("gridType") == "regular_ll"
            assert (
                get("iScansNegatively")
                == get("jScansPositively")
                == get("jPointsAreConsecutive")
                == 0
            )
            assert (
                get("iDirectionIncrementInDegrees") == get("jDirectionIncrementInDegrees") == 0.25
            )
            assert get("dataDate") == 20241101 and get("dataTime") == 0 and get("endStep") == LEAD
            ni, nj = get("Ni"), get("Nj")
            lons = (
                get("longitudeOfFirstGridPointInDegrees") + 0.25 * np.arange(ni) + 180
            ) % 360 - 180
            lats = get("latitudeOfFirstGridPointInDegrees") - 0.25 * np.arange(nj)
            lon_idx = np.flatnonzero((lons >= -9) & (lons <= 2.25))
            lon_idx = lon_idx[np.argsort(lons[lon_idx])]
            lat_idx = np.flatnonzero((lats >= 49.5) & (lats <= 61))
            field = eccodes.codes_get_values(handle).reshape(nj, ni)[np.ix_(lat_idx, lon_idx)]
            if record["param"] == "2t":
                assert get("units") == "K"
                field = field - 273.15
            else:
                assert get("units") == "m" and get("stepType") == "accum" and get("startStep") == 0
                field = field * 1000
            member = int(record.get("number") or 0)
            return record["param"], member, lats[lat_idx], lons[lon_idx], field
        finally:
            eccodes.codes_release(handle)

    with ThreadPoolExecutor(max_workers=5) as pool:
        fields = list(pool.map(read, records))
    variables = {}
    check = {}
    latitude, longitude = fields[0][2:4]
    for param, col in [("2t", "temperature_c"), ("tp", "precipitation_mm")]:
        values = sorted((m, f) for v, m, lat, lon, f in fields if v == param)
        assert [m for m, f in values] == list(range(51))
        stack = np.stack([f for m, f in values])
        check[col] = stack[:, latitude.tolist().index(LAT), longitude.tolist().index(LON)]
        variables[col] = np.median(stack, axis=0).ravel()
    lons, lats = np.meshgrid(longitude, latitude)
    grid = pd.DataFrame(
        dict(
            record="national_median",
            lead_h=LEAD,
            latitude=lats.ravel(),
            longitude=lons.ravel(),
            **variables,
        )
    )
    return grid, pd.DataFrame(check)


def source_data():
    import json

    import pyarrow.parquet as pq
    from shapely import to_wkt
    from shapely.geometry import shape

    grid, check = national_grid()
    locations = pd.read_parquet(
        DATA / "geo/sites_geo.parquet", columns=["site_code", "latitude", "longitude"]
    )
    # The archive extraction selected the nearest forecast grid point. A public
    # city grid point can therefore be recovered without releasing a site ID.
    matches = locations.latitude.mul(4).round().div(4).eq(LAT) & locations.longitude.mul(
        4
    ).round().div(4).eq(LON)
    archive = DATA / "interim/forecast_ifs_ens/2024-11.parquet"
    local = (
        pq.read_table(
            archive,
            columns=["member", "step_hours", "tp", "t2m", "grid"],
            filters=[
                ("site_code", "in", locations.loc[matches, "site_code"].tolist()),
                ("run_time", "=", ISSUE),
            ],
        )
        .to_pandas()
        .drop_duplicates()
    )
    assert local.grid.eq("0p25").all()
    assert len(local) == 459 and set(local.step_hours) == set(range(0, 49, 6))
    assert local.groupby("step_hours").member.nunique().eq(51).all()
    local = (
        local.rename(columns={"step_hours": "lead_h"})
        .assign(
            record="local_member",
            latitude=LAT,
            longitude=LON,
            temperature_c=local.t2m.astype(float) - 273.15,
            precipitation_mm=local.tp.astype(float) * 1000,
        )
        .drop(columns=["t2m", "tp", "grid"])
        .sort_values(["lead_h", "member"])
    )
    np.testing.assert_allclose(local.loc[local.lead_h.eq(LEAD), check.columns], check, atol=1e-4)
    outline = json.loads((DATA / "geo/countries_uk.geojson").read_text())
    coast = [
        dict(
            record="country_outline",
            country=f["properties"]["CTRY24NM"],
            outline_wkt=to_wkt(shape(f["geometry"]).simplify(0.018), rounding_precision=4),
        )
        for f in outline["features"]
    ]
    forecast = pd.concat([grid, local], ignore_index=True).assign(
        issue_utc=ISSUE.isoformat(), n_members=51
    )
    return pd.concat([forecast, pd.DataFrame(coast)], ignore_index=True)


def draw(frame):
    from matplotlib.colors import LinearSegmentedColormap, Normalize, PowerNorm
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as PlotPath
    from matplotlib.ticker import FixedLocator
    from shapely import from_wkt, union_all
    from shapely.geometry.polygon import orient

    configure()
    fig = plt.figure(figsize=(180 / 25.4, 70 / 25.4))
    panel(fig, 0.012, 0.94, "c", "UK weather at 36 h")
    panel(fig, 0.495, 0.94, "d", "Bristol ensemble")

    coast = union_all(
        [
            from_wkt(w).buffer(0)
            for w in frame.loc[frame.record.eq("country_outline"), "outline_wkt"]
        ]
    )
    rings = []
    for polygon in coast.geoms:
        polygon = orient(polygon)
        for ring in [polygon.exterior, *polygon.interiors]:
            vertices = np.asarray(ring.coords)
            codes = np.full(len(vertices), PlotPath.LINETO, dtype=np.uint8)
            codes[0], codes[-1] = PlotPath.MOVETO, PlotPath.CLOSEPOLY
            rings.append(PlotPath(vertices, codes))
    outline = PlotPath.make_compound_path(*rings)
    grid = frame[frame.record.eq("national_median")]
    water = LinearSegmentedColormap.from_list(
        "rain", ["#EDF3F1", "#83C5BD", "#20948F", "#075D69", "#163E50"]
    )
    heat = LinearSegmentedColormap.from_list(
        "temperature", ["#4B70A3", "#9FC7DA", "#EFE6BC", "#E0A367", "#A45132"]
    )
    map_specs = [
        (
            0.016,
            "temperature_c",
            "Temperature",
            heat,
            Normalize(6, 15, clip=True),
            [6, 9, 12, 15],
            "°C",
        ),
        (
            0.259,
            "precipitation_mm",
            "Precipitation",
            water,
            PowerNorm(0.5, 0, 12, clip=True),
            [0, 1, 4, 12],
            "mm",
        ),
    ]
    for left, field, title, cmap, norm, ticks, unit in map_specs:
        ax = fig.add_axes([left, 0.284, 0.211, 0.596])
        ax.set(xlim=(-8.75, 2.15), ylim=(49.65, 60.98), aspect=1 / np.cos(np.radians(55)))
        ax.set_axis_off()
        arr = grid.pivot(index="latitude", columns="longitude", values=field).sort_index()
        field_plot = ax.pcolormesh(
            arr.columns,
            arr.index,
            arr,
            cmap=cmap,
            norm=norm,
            shading="nearest",
            edgecolors="face",
            linewidth=0.05,
        )
        # Raster cells are drawn at native resolution. Clip to the country coast for display.
        patch = PathPatch(
            outline, transform=ax.transData, facecolor="none", edgecolor="#748185", lw=0.28
        )
        field_plot.set_clip_path(patch)
        ax.add_patch(patch)
        ax.plot(
            LON,
            LAT,
            marker="o",
            markersize=3.6,
            markerfacecolor="white",
            markeredgecolor=INK,
            markeredgewidth=0.9,
        )
        cax = fig.add_axes([left + 0.024, 0.188, 0.165, 0.023])
        cb = fig.colorbar(field_plot, cax=cax, orientation="horizontal", ticks=ticks)
        cb.solids.set_rasterized(False)
        cb.outline.set_linewidth(0.35)
        cb.ax.tick_params(width=0.45, length=2, pad=2)
        cax.set_xlabel(f"{title} ({unit})", labelpad=2)

    local = frame[frame.record.eq("local_member")]
    for field, bottom, height, ylabel, color in [
        ("temperature_c", 0.570, 0.262, "Temperature (°C)", TEMP),
        ("precipitation_mm", 0.180, 0.262, "Precipitation (mm)", RAIN),
    ]:
        ax = fig.add_axes([0.598, bottom, 0.377, height])
        values = local.pivot(index="lead_h", columns="member", values=field).sort_index()
        step = values.index
        ax.plot(step, values, color=color, alpha=0.19, linewidth=0.43, zorder=2)
        ax.fill_between(
            step,
            values.quantile(0.1, axis=1),
            values.quantile(0.9, axis=1),
            color=color,
            alpha=0.20,
            linewidth=0,
            zorder=1,
        )
        ax.plot(step, values.median(axis=1), color=INK, linewidth=1.12, zorder=3)
        ax.set_xlim(0, 48)
        ax.tick_params(pad=2)
        ax.xaxis.set_major_locator(FixedLocator([0, 12, 24, 36, 48]))
        ax.axvline(36, color="#647478", ls=(0, (2.5, 3)), lw=0.65, zorder=1)
        ax.set_ylabel(ylabel)
        if field == "temperature_c":
            ax.set_yticks([6, 10, 14])
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set(ylim=(-0.025, 0.86), yticks=[0, 0.4, 0.8])
            ax.set_xlabel("Hours after issue", labelpad=2)
    fig.savefig(HERE / "weather_atlas.pdf", transparent=False, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh", action="store_true", help="re-extract the sources, including the public GRIB"
    )
    args = parser.parse_args()
    if args.refresh:
        source_data().to_csv(SOURCE, index=False, float_format="%.6f")
    draw(pd.read_csv(SOURCE))
