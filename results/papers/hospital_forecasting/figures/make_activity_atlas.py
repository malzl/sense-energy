"""Draw the anonymous site's weekly footfall and the study's data-coverage panel."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from figure_style import configure, panel
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
PROJECT = (PAPER / "../../..").resolve()
DATA = PROJECT / "code/data"
REPORTS = PROJECT / "results/experiments"
SOURCE = PAPER / "revision/activity_atlas_data.csv"
OUTPUT = HERE / "activity_atlas.pdf"
MUTED = "#536168"
GREEN, BLUE, ORANGE = "#00765E", "#0072B2", "#A84505"
ARCHIVE = "#A6B4B8"
DATES_EXAMPLE = ("2024-04-01", "2024-12-31")
ATTRIBUTION = (
    "This product contains data provided by The Oxford Partnership. Other than providing certain "
    "data sets, The Oxford Partnership has not been involved in the development of this product "
    "and accepts no responsibility whatsoever for the accuracy, completeness or reliability of "
    "this product, nor for any advice contained within it or for the use or reliance any reader "
    "may give to it."
)


def recorded_span(dates):
    dates = pd.DatetimeIndex(dates)
    return dates.min().date(), dates.max().date()


def run_span(paths):
    """Use row-group time statistics to inspect every issue month without loading trajectories."""
    bounds = []
    for path in paths:
        file = pq.ParquetFile(path)
        column = file.schema.names.index("run_time")
        for i in range(file.num_row_groups):
            stats = file.metadata.row_group(i).column(column).statistics
            bounds.extend([stats.min, stats.max])
    return recorded_span(bounds)


def source_data():
    from make_estate_atlas import select_example_site

    sys.path.insert(0, str(PROJECT / "code/scripts/hospital_forecast"))
    sys.path.insert(0, str(PROJECT / "code/scripts/research_scope"))
    from design import DATES
    from updated_mobility import source

    visits, _, _, crosswalk = source()
    site = select_example_site()
    example = visits.loc[slice(*DATES_EXAMPLE), crosswalk.loc[site]].dropna()
    index = 100 * example / example.median()
    rows = []
    for day, group in index.groupby(index.index.weekday):
        quartiles = group.quantile([0.25, 0.5, 0.75])
        rows.append(
            dict(
                panel="e",
                source="Venue visits",
                series="Weekday profile",
                weekday=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][day],
                days=group.size,
                q25=round(quartiles[0.25], 1),
                median=round(quartiles[0.5], 1),
                q75=round(quartiles[0.75], 1),
                units="Percent of the site's median daily visits in this window",
                start=DATES_EXAMPLE[0],
                end=DATES_EXAMPLE[1],
                time_basis="Provider observation date, all days",
                geography="One anonymous venue linked to a metered NHS site",
            )
        )

    def period(name, series, bounds, clock, geography):
        rows.append(
            dict(
                panel="f",
                source=name,
                series=series,
                start=bounds[0],
                end=bounds[1],
                time_basis=clock,
                geography=geography,
            )
        )

    def targets(name, bounds, geography):
        period(name, "Forecast targets", bounds, "Local target date, first to last", geography)

    main = REPORTS / "hospital_forecast/main"
    with np.load(main / "panel.npz") as panel:
        observed = np.isfinite(panel["y"]).any(axis=1)
        metered = pd.to_datetime(panel["utc"][observed], unit="ns", utc=True)
    primary = (DATES["main"][0], DATES["main"][-1])
    period(
        "Grid import",
        "Source span",
        recorded_span(metered),
        "UTC half-hour with an original meter observation",
        "77 English clinical sites",
    )
    targets("Grid import", primary, "77 English clinical sites")

    control = pq.read_table(
        DATA / "interim/forecast_tigge_ens.parquet",
        columns=["run_time"],
        filters=[("member", "=", 0)],
    )
    period(
        "TIGGE control",
        "Source span",
        recorded_span(control["run_time"].to_pandas()),
        "Dates of archived 00 and 12 UTC forecast runs. The forecast comparison uses the 00 UTC run",
        "Site-matched forecast grid",
    )
    targets("TIGGE control", primary, "77 English clinical sites, D1 and D2")

    ensembles = sorted((DATA / "interim/forecast_ifs_ens").glob("*.parquet"))
    period(
        "IFS ensemble",
        "Source span",
        run_span(ensembles),
        "Dates of archived 00 and 12 UTC forecast runs. The illustration uses one 00 UTC run",
        "Site-matched forecast grid",
    )
    period(
        "IFS ensemble",
        "Example issue",
        ("2024-11-01", "2024-11-01"),
        "Single 00 UTC issue, panels c and d",
        "English site grid cells and regional example",
    )

    period(
        "Venue visits",
        "Source span",
        recorded_span(visits.dropna(how="all").index),
        "Provider observation dates. Historical release dates for daily counts were unverified",
        f"{visits.shape[1]} NHS venue polygons in the provider archive",
    )
    targets(
        "Venue visits",
        (DATES["mobility"][0], DATES["mobility"][-1]),
        "31 linked English clinical sites",
    )

    roads = pd.read_parquet(
        DATA / "interim/traffic_webtris_forecast_days.parquet", columns=["vehicles", "day"]
    )
    period(
        "Road flow",
        "Source span",
        recorded_span(roads.dropna(subset=["vehicles"]).day),
        "Retrospective daily WebTRIS vehicle count passing quality checks",
        "English strategic-road detectors within 5 km of a metered site",
    )
    with (REPORTS / "updated_mobility/fusion_lagged_visits_coverage.json").open() as f:
        road_cohort = json.load(f)["daily_kwh"]
    targets(
        "Road flow",
        (road_cohort["first"], road_cohort["last"]),
        f"{road_cohort['sites']} sites in the matched daily road comparison",
    )

    period(
        "Estates returns",
        "Source span",
        ("2023-04-01", "2025-03-31"),
        "ERIC financial years 2023/24 and 2024/25. Baseline plant uses 2023/24 and changes "
        "in the share of LED lighting compare the two returns",
        "Annual English NHS estates returns, linked at site level",
    )
    reports = pd.read_parquet(DATA / "external/ukhsa_weekly/vintages.parquet")
    period(
        "UKHSA releases",
        "Source span",
        recorded_span(reports.available),
        "First and last dates that a release became eligible for replay under the one-day "
        "allowance after release, upload and dated publication updates",
        "England and four reporting areas; exploratory surveillance archive",
    )
    return pd.DataFrame(rows)


def footfall(fig, source):
    panel(fig, 0.012, 0.93, "e", "Day hospital visits")
    profile = source[source.panel.eq("e")].reset_index(drop=True)
    x = np.arange(len(profile))
    ax = fig.add_axes([0.085, 0.19, 0.348, 0.595])
    ax.axhline(100, color=MUTED, lw=0.65, linestyle=(0, (3, 3)))
    ax.vlines(x, profile.q25, profile.q75, color=GREEN, linewidth=4.2, alpha=0.34)
    ax.scatter(x, profile["median"], s=18, c=GREEN, zorder=3)
    ax.set(
        xlim=(-0.48, 6.5),
        ylim=(0, 170),
        xticks=x,
        xticklabels=profile.weekday,
        yticks=[0, 50, 100, 150],
        ylabel="Visits (% of median)",
    )
    ax.tick_params(pad=2)


def coverage(fig, source):
    panel(fig, 0.495, 0.93, "f", "Data coverage")
    ax = fig.add_axes([0.659, 0.215, 0.320, 0.61])
    source = source.loc[source.panel.eq("f")].copy()
    source["start"] = pd.to_datetime(source.start)
    source["end"] = pd.to_datetime(source.end)
    names = source.source.drop_duplicates().tolist()
    y = {name: j for j, name in enumerate(names)}
    for r in source.itertuples():
        line = y[r.source]
        if r.series == "Source span":
            ax.hlines(line, r.start, r.end, color=ARCHIVE, lw=3.0, zorder=2)
        elif r.series == "Forecast targets":
            ax.hlines(line - 0.065, r.start, r.end, color=BLUE, lw=2.0, zorder=3)
        else:
            ax.plot(r.start, line, "D", color=ORANGE, ms=4, zorder=4)
    ax.set(
        yticks=list(y.values()),
        yticklabels=names,
        ylim=(len(names) - 0.5, -0.5),
        xlim=(pd.Timestamp("2022-10-15"), pd.Timestamp("2026-07-15")),
    )
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both", left=False, bottom=False, pad=1.5)
    ax.legend(
        [
            Line2D([], [], color=ARCHIVE, lw=2.8),
            Line2D([], [], color=BLUE, lw=2),
            Line2D([], [], marker="D", color=ORANGE, linestyle="none", markersize=3.5),
        ],
        ["Archive", "Targets", "Example issue"],
        ncol=3,
        loc="center right",
        bbox_to_anchor=(1, -0.265),
        handlelength=1,
        columnspacing=0.7,
        handletextpad=0.4,
        borderaxespad=0,
    )


def draw(source):
    configure()
    fig = plt.figure(figsize=(180 / 25.4, 49 / 25.4), facecolor="white")
    footfall(fig, source)
    coverage(fig, source)
    fig.savefig(
        OUTPUT, metadata={"Title": "Hospital footfall and source coverage", "Subject": ATTRIBUTION}
    )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-csv", action="store_true", help="Render the aggregate source table")
    args = parser.parse_args()
    if args.from_csv:
        data = pd.read_csv(SOURCE)
    else:
        data = source_data()
        data.to_csv(SOURCE, index=False)
    draw(data)
