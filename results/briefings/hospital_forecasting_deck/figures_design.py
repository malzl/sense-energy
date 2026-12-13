"""Draw the cover and data slides from the forecasting paper's source tables."""

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / "results/papers/hospital_forecasting/revision"
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
import _deck as style  # noqa: E402


def heading(fig, x, label):
    fig.text(x, 0.975, label, fontsize=6.7, weight="bold", va="top", color=style.CHARCOAL)


def new_figure():
    style.setup()
    return plt.figure(figsize=(145.6 / 25.4, 53 / 25.4))


def save(fig, name, *, facecolor="none"):
    output = HERE / "figures"
    output.mkdir(exist_ok=True)
    fig.savefig(
        output / f"{name}.pdf",
        facecolor=facecolor,
        metadata={"CreationDate": None, "Title": name.replace("_", " ").capitalize()},
    )
    plt.close(fig)


def site_groups(estate):
    points = estate.loc[estate.series.str.startswith("Site group")].sort_values(
        "site_count", ascending=False
    )
    assert len(points) == 30 and points.site_count.sum() == 77
    return points


def draw_cover():
    estate = pd.read_csv(SOURCE / "estate_atlas_data.csv")
    outline = estate.loc[estate.series.eq("Country outline"), "wkt_bng"]
    points = site_groups(estate)
    style.setup()
    fig = plt.figure(figsize=(56 * style.MM, 72 * style.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    gpd.GeoSeries.from_wkt(outline, crs=27700).plot(
        ax=ax, color="#0D3566", edgecolor="#547AA8", linewidth=0.36
    )
    ax.scatter(
        points.eastings,
        points.northings,
        s=11 * points.site_count,
        color="white",
        edgecolors=style.OXFORD_BLUE,
        linewidths=0.32,
        zorder=3,
    )
    ax.set(xlim=(74_000, 665_000), ylim=(-6_000, 668_000))
    ax.set_axis_off()
    save(fig, "cover_sites", facecolor=style.OXFORD_BLUE)


def draw_data():
    estate = pd.read_csv(SOURCE / "estate_atlas_data.csv")
    activity = pd.read_csv(SOURCE / "activity_atlas_data.csv")
    fig = new_figure()
    heading(fig, 0.004, "Sites in England")
    heading(fig, 0.296, "A typical week at one day hospital")
    heading(fig, 0.709, "Dates of available data")

    geo = fig.add_axes([0.002, 0.165, 0.218, 0.735])
    outline = estate.loc[estate.series.eq("Country outline"), "wkt_bng"]
    regions = estate.loc[estate.series.eq("NHS England region"), "wkt_bng"]
    points = site_groups(estate)
    gpd.GeoSeries.from_wkt(outline, crs=27700).plot(
        ax=geo, color=style.SHELL, edgecolor="#9C9C97", linewidth=0.4
    )
    gpd.GeoSeries.from_wkt(regions, crs=27700).boundary.plot(
        ax=geo, color="#B5B5AC", linewidth=0.32
    )
    dot_area = 2.0**2
    geo.scatter(
        points.eastings,
        points.northings,
        s=dot_area * points.site_count,
        color=style.OXFORD_BLUE,
        edgecolors="white",
        linewidths=0.22,
        zorder=3,
    )
    geo.set(xlim=(100_000, 665_000), ylim=(0, 672_000))
    geo.set_axis_off()
    key = fig.add_axes([0.005, 0.025, 0.247, 0.105])
    key.set(xlim=(0, 1), ylim=(0, 1))
    key.set_axis_off()
    key.text(0, 0.52, "Sites", va="center", fontsize=6.0)
    for x, count in zip([0.25, 0.48, 0.74], [1, 5, 27], strict=True):
        key.scatter(x, 0.52, s=dot_area * count, color=style.OXFORD_BLUE, lw=0)
        key.annotate(
            str(count),
            (x, 0.52),
            xytext=(np.sqrt(count) + 2.6, 0),
            textcoords="offset points",
            va="center",
            fontsize=6.0,
        )

    profile = estate[estate.series.str.startswith("Example site observed")].sort_values(
        ["weekday", "half_hour"]
    )
    week = profile.weekday + profile.half_hour / 48
    meter = fig.add_axes([0.299, 0.250, 0.356, 0.565])
    band = meter.fill_between(
        week,
        profile.lower_quartile,
        profile.upper_quartile,
        color=style.LIGHT_BLUE,
        alpha=0.52,
        lw=0,
        label="Middle 50%",
    )
    (line,) = meter.plot(week, profile["median"], color=style.BLUE, lw=1.1, label="Median")
    meter.axhline(100, color=style.ASH, lw=0.45, ls=(0, (2, 2)), zorder=0)
    meter.set(xlim=(0, 7), ylim=(32, 172), yticks=[50, 100, 150])
    meter.set_xticks(np.arange(7) + 0.5, ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    meter.tick_params(axis="x", labelsize=5.9, pad=2)
    meter.set_ylabel("Grid import (% of site mean)", fontsize=6.2)
    meter.legend(
        handles=[line, band], loc="upper center", bbox_to_anchor=(0.50, -0.25), ncol=2, fontsize=6.0
    )

    archive = fig.add_axes([0.711, 0.190, 0.272, 0.670])
    periods = activity.loc[activity.series.eq("Source span")].set_index("source")
    left = pd.Timestamp("2022-10-15")
    rows = [
        ("Grid import", "Meter readings"),
        ("TIGGE control", "Weather forecasts"),
        ("Venue visits", "Site visits"),
        ("Road flow", "Traffic counts"),
        ("Estates returns", "Building records"),
    ]
    for row, (source, label) in enumerate(rows):
        year_range = pd.to_datetime(periods.loc[source, ["start", "end"]])
        y = len(rows) - row
        archive.text(left, y + 0.10, label, ha="left", va="bottom", fontsize=6.1)
        archive.plot(
            year_range, [y - 0.14, y - 0.14], color=style.TEXT_TEAL, lw=2.1, solid_capstyle="butt"
        )
    archive.set(xlim=(left, pd.Timestamp("2026-07-01")), ylim=(0.60, 5.70), yticks=[])
    archive.spines["left"].set_visible(False)
    archive.xaxis.set_major_locator(mdates.YearLocator())
    archive.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    archive.tick_params(axis="x", labelsize=6, pad=2)
    save(fig, "data")


if __name__ == "__main__":
    draw_cover()
    draw_data()
