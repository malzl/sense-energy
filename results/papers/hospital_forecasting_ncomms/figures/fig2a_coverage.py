"""Figure 2a: the period that each information source covers, against the study windows.

One row for each source, from its first to its last date in the study archive (bars that reach an
edge of the axis continue beyond it). Every date is read from the data files; the financial years
of the estates returns are those of the three returns on disk. Colour: how the source is known when
a forecast is issued at 16:30. Shading: training, validation and test target dates of the main
study; dashed lines: the test window of the 2024 visit study.

Two ECMWF archives were used and both are shown: the control forecast of the TIGGE archive (the
temperature input of the tree-based model) and the 51-member ensemble of the IFS open data (the
calibration study; complete runs only, the control member is missing after 12 May 2026). The
hospital activity row is the union of the three monthly trust returns used in the analysis of what
shapes demand; the daily winter reports and the quarterly bed return are listed in the data file.
The name of each row carries the time step of the source.
"""

import _fig2 as F
import _paper as P
import matplotlib.dates as mdates
import pandas as pd
import pyarrow.dataset as ds
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

AXIS = (pd.Timestamp("2022-11-01"), pd.Timestamp("2026-07-01"))
KNOWN, FORECAST, ISSUE, LATER = F.KNOWN_ORDER
WINDOWS = [
    ("training", P.TRAIN, P.st.COLORS["light_grey"], 0.30),
    ("validation", P.VALIDATION, P.st.COLORS["grey"], 0.45),
    ("test", P.TEST, P.st.COLORS["sky_blue"], 0.35),
]


def month_span(path, column="month"):
    """First day of the first month and last day of the last month of a monthly return."""
    first, last = F.parquet_range(path, column)
    return first.normalize(), (last + pd.offsets.MonthEnd(0)).normalize()


def midnight_runs(path, site, members):
    """UTC days of the 00 UTC runs that hold at least ``members`` members at one site (step 24 h),
    and the number of days from the first to the last of them."""
    table = (
        ds.dataset(path, format="parquet")
        .to_table(
            columns=["run_time", "member"],
            filter=(ds.field("site_code") == site) & (ds.field("step_hours") == 24),
        )
        .to_pandas()
    )
    table = table.loc[table.run_time.dt.hour.eq(0)]
    count = table.groupby("run_time").member.nunique()
    days = pd.DatetimeIndex(count.index[count >= members]).tz_localize(None).normalize()
    return days.min(), days.max(), len(days), (days.max() - days.min()).days + 1


def sources():
    """Rows of the chart: (source, known at issue, time step, [(part, first day, last day)]).
    Days of ERA5 and of the ECMWF runs are UTC days; all other days are local days."""
    y, _ = P.panel()
    sites = list(y.columns)  # site codes, for joins only
    read = y.index[y.notna().any(axis=1)]
    era5 = [
        t.tz_localize(None).normalize()
        for t in F.parquet_range(P.INTERIM / "weather_reanalysis.parquet", "datetime")
    ]
    *control, control_runs, control_days = midnight_runs(
        P.INTERIM / "forecast_tigge_ens.parquet", sites[0], 1
    )
    *ensemble, ensemble_runs, ensemble_days = midnight_runs(
        P.INTERIM / "forecast_ifs_ens", sites[0], 51
    )
    visits, _ = F.visit_counts()
    counted = visits.index[visits.notna().any(axis=1)]
    link, flows = F.road_counters()
    traffic = pd.concat([f.vehicles for f in flows.values()], axis=1).notna().any(axis=1)
    traffic = traffic.index[traffic]
    returns = {
        "2023/24": "eric_2023_24_site",
        "2024/25": "eric_2024_25_site",
        "2025/26": "eric_2025_26_site",
    }
    for name in returns.values():
        assert (P.INTERIM / f"{name}.parquet").exists()
    estates = [
        (
            f"financial year {year}",
            pd.Timestamp(f"{year[:4]}-04-01"),
            pd.Timestamp(f"{int(year[:4]) + 1}-03-31"),
        )
        for year in returns
    ]
    postcodes = (
        pd.read_parquet(P.INTERIM / "dec_sites.parquet")
        .set_index("site_code")
        .postcode_norm.reindex(sites)
        .dropna()
    )
    certificates = pd.read_parquet(
        P.INTERIM / "dec_certificates.parquet", columns=["postcode_norm", "registration_date"]
    )
    certificates = certificates.loc[certificates.postcode_norm.isin(postcodes)].registration_date
    activity = {
        "daily winter situation reports": F.parquet_range(
            P.INTERIM / "uec_sitrep_daily.parquet", "date"
        ),
        "monthly bed situation reports": month_span(P.INTERIM / "beds_sitrep_monthly.parquet"),
        "monthly imaging tests": month_span(P.INTERIM / "dm01_monthly.parquet"),
        "monthly emergency attendances": month_span(
            P.INTERIM / "nhs_activity_ae_monthly.parquet", "period"
        ),
        "quarterly beds occupied": F.parquet_range(
            P.INTERIM / "kh03_quarterly_2024_26.parquet", "quarter_end"
        ),
    }
    monthly = [span for name, span in activity.items() if name.startswith("monthly")]
    union = (min(a for a, _ in monthly), max(b for _, b in monthly))
    rows = [
        (
            "Meters (half-hourly)",
            ISSUE,
            "30 min",
            [("77 sites", read.min().normalize(), read.max().normalize())],
        ),
        ("Calendar", KNOWN, "30 min", [("any date", pd.NaT, pd.NaT)]),
        ("ERA5 reanalysis (hourly)", LATER, "1 h", [("77 sites", *era5)]),
        (
            "ECMWF control forecast (6-hourly)",
            FORECAST,
            "6 h, steps to 72 h",
            [(f"TIGGE archive, 00 UTC runs on {control_runs} of {control_days} days", *control)],
        ),
        (
            "ECMWF ensemble forecast (6-hourly)",
            FORECAST,
            "6 h, steps to 48 h",
            [
                (
                    f"IFS open data, complete 51-member 00 UTC runs on {ensemble_runs} of "
                    f"{ensemble_days} days",
                    *ensemble,
                )
            ],
        ),
        ("Site visits (daily)", LATER, "1 day", [("31 sites", counted.min(), counted.max())]),
        (
            "Road traffic counts (daily)",
            LATER,
            "1 day",
            [(f"counters of {len(link)} sites, complete days", traffic.min(), traffic.max())],
        ),
        ("Estates returns (annual)", LATER, "1 year", estates),
        (
            "Energy certificates (annual)",
            LATER,
            "1 year",
            [
                (
                    "registration dates at the postcodes of the 77 sites",
                    certificates.min(),
                    certificates.max(),
                )
            ],
        ),
        (
            "Hospital activity returns (monthly)",
            LATER,
            "1 month",
            [("union of the three monthly returns", *union)],
        ),
    ]
    detail = [("Hospital activity returns", LATER, name, a, b) for name, (a, b) in activity.items()]
    assert len(monthly) == 3
    return rows, detail


def main():
    rows, detail = sources()
    fig, ax = P.st.figure(P.st.WIDE_SHORT)
    one_day = pd.Timedelta(1, unit="D")
    for _, (start, end), color, alpha in WINDOWS:
        ax.axvspan(
            pd.Timestamp(start),
            pd.Timestamp(end) + one_day,
            color=color,
            alpha=alpha,
            linewidth=0,
            zorder=0,
        )
    for edge in (pd.Timestamp(F.TEST_2024[0]), pd.Timestamp(F.TEST_2024[1]) + one_day):
        ax.axvline(
            edge,
            color=P.st.COLORS["black"],
            linewidth=P.st.LINEWIDTH["reference"],
            linestyle=(0, (3, 2)),
            zorder=1,
        )
    records = []
    for k, (source, known, step, parts) in enumerate(rows):
        for part, first, last in parts:
            left = AXIS[0] if pd.isna(first) else max(first, AXIS[0])
            right = AXIS[1] if pd.isna(last) else min(last + one_day, AXIS[1])
            ax.barh(
                k,
                mdates.date2num(right) - mdates.date2num(left),
                left=mdates.date2num(left),
                height=0.62,
                color=F.KNOWN_COLORS[known],
                edgecolor="white",
                linewidth=0.8,
                zorder=2,
            )
            records.append(
                {
                    "source": source,
                    "part": part,
                    "first_day": first,
                    "last_day": last,
                    "known_at_issue": known,
                    "time_step": step,
                    "drawn": True,
                }
            )
    for source, known, part, first, last in detail:
        records.append(
            {
                "source": source,
                "part": part,
                "first_day": first,
                "last_day": last,
                "known_at_issue": known,
                "time_step": "",
                "drawn": False,
            }
        )
    for name, (start, end), _, _ in WINDOWS:
        records.append(
            {
                "source": "main study",
                "part": f"{name} target dates",
                "first_day": start,
                "last_day": end,
                "known_at_issue": "",
                "time_step": "",
                "drawn": True,
            }
        )
    records.append(
        {
            "source": "2024 visit study",
            "part": "test target dates",
            "first_day": F.TEST_2024[0],
            "last_day": F.TEST_2024[1],
            "known_at_issue": "",
            "time_step": "",
            "drawn": True,
        }
    )

    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.45, -0.55)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(*AXIS)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=(4, 7, 10)))
    ax.set_xlabel("Date (tick at 1 January)")
    handles = [Patch(facecolor=F.KNOWN_COLORS[k], linewidth=0) for k in F.KNOWN_ORDER]
    labels = list(F.KNOWN_ORDER)
    handles += [Patch(facecolor=c, alpha=a, linewidth=0) for _, _, c, a in WINDOWS]
    labels += [f"{name} dates" for name, _, _, _ in WINDOWS]
    handles.append(
        Line2D(
            [],
            [],
            color=P.st.COLORS["black"],
            linestyle=(0, (3, 2)),
            linewidth=P.st.LINEWIDTH["reference"],
        )
    )
    labels.append("test dates of the 2024 visit study")
    legend = P.st.add_bottom_legend(
        ax,
        handles=handles,
        labels=labels,
        ncol=4,
        bottom=0.32,
        fontsize=P.st.FONT_SIZE_WIDE_SHORT_TICK,
    )
    # The row names take the left third: centre the legend on the figure, not on the axes.
    legend.set_bbox_to_anchor((0.5, 0.19), transform=fig.transFigure)
    fig.subplots_adjust(left=0.315, right=0.985, top=0.985)
    F.pin_canvas(fig)
    data = pd.DataFrame(records)
    for column in ("first_day", "last_day"):
        data[column] = pd.to_datetime(data[column]).dt.strftime("%Y-%m-%d")
    print(data.to_string())
    P.save(fig, "fig2a_coverage", data=data)


if __name__ == "__main__":
    main()
