"""Generate the special-day forecasting supplement and its machine-readable score workbook."""

import numpy as np
import pandas as pd
from design import DATES, OUT
from extended_report import BLUE, GREY, INK, PURPLE, RED, TEAL, end, page, paragraph, table
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from sense_energy.config import study_report_dir

KINDS = [
    "ordinary day",
    "day before a bank holiday",
    "bank holiday",
    "day after a bank holiday",
    "Christmas period",
]
LABELS = [
    "Ordinary",
    "Working day before",
    "Bank holiday",
    "Working day after",
    "Other festive date",
]
COLORS = [GREY, BLUE, RED, TEAL, PURPLE]
COMMON = "chronos2_load_common13"


def read(stem):
    cohorts = []
    for study in DATES:
        f = pd.read_csv(OUT / study / "special_days" / (stem + ".csv"))
        if "study" not in f:
            f.insert(0, "study", study)
        cohorts.append(f)
    return pd.concat(cohorts, ignore_index=True)


def axat(fig, box, ylabel):
    ax = fig.add_axes(box)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(axis="y", ls=":", alpha=0.33)
    ax.set_axisbelow(True)
    return ax


def first(pdf, data):
    f = data["dense_scores"].query("study == 'main' and model == 'chronos2_load'")
    g = f[f.dimension.eq("calendar_kind")].set_index("group")
    c = f[f.dimension.eq("calendar_class")].set_index("group")
    total = f[f.dimension.eq("all")].iloc[0]
    fig = page(
        "Which hospital days are hardest to forecast?",
        "Hospital electricity import  /  Calendar-complete day-ahead evaluation",
    )
    paragraph(
        fig,
        0.852,
        f"We issued forecasts at 16:30 London time for all {int(total.dates)} dates from 1 June 2025 to 8 May 2026. Evaluation covers {int(total.rows):,} original half-hour import readings at {int(total.sites)} English clinical sites. These scores use the frozen load-only Chronos-2 checkpoint and its 21 native quantiles.",
        99,
    )
    ax = axat(fig, [0.14, 0.526, 0.75, 0.202], "Site-normalized CRPS (%)")
    ax.bar(range(len(KINDS)), g.loc[KINDS, "site_ncrps"], color=COLORS, width=0.65)
    ax.set_xticks(
        range(len(KINDS)),
        [
            "Ordinary",
            "Working day\nbefore",
            "Bank holiday",
            "Working day\nafter",
            "Other festive\ndate",
        ],
    )
    ax.set_ylim(0, 27)
    for i, k in enumerate(KINDS):
        ax.text(
            i,
            g.loc[k, "site_ncrps"] + 0.7,
            f"{g.loc[k, 'site_ncrps']:.1f}",
            ha="center",
            color=INK,
            fontsize=10,
        )
    rows = []
    for k, label in [
        ("normal", "Calendar-normal"),
        ("proximity", "Working-day proximity"),
        ("special", "Special"),
    ]:
        r = c.loc[k]
        rows.append(
            [
                label,
                int(r.dates),
                f"{r.site_ncrps:.2f}",
                f"{r.site_bias:+.2f}",
                f"{r.coverage80:.1f}",
                f"{r.abs_loss_share_pct:.1f}",
            ]
        )
    table(
        fig,
        [0.075, 0.302, 0.85, 0.132],
        ["Class", "Dates", "CRPS (%)¹", "Bias (%)¹", "80% cover (%)", "Abs. loss (%)²"],
        rows,
        [0.27, 0.09, 0.15, 0.13, 0.18, 0.18],
    )
    paragraph(
        fig,
        0.272,
        "Special days include bank holidays, Christmas Eve, 27–31 December and 2 January. Festive dates that are bank holidays count once. Working-day proximity means a weekday immediately before or after a bank holiday, skipping weekends and giving named special dates priority. All other dates are calendar-normal. The physical-day analysis on page 3 includes weekends.",
        100,
        10,
    )
    paragraph(
        fig,
        0.137,
        "¹ Site CRPS and signed bias are divided by each site’s observed mean import within the category and then averaged equally over sites. Positive bias means overprediction. Coverage counts half-hours. ² Absolute loss is the class share of total absolute error in kWh. Lower CRPS is better.",
        100,
        9.5,
    )
    end(pdf, fig, 1)


def residuals(pdf, data):
    f = (
        data["dense_scores"]
        .query("study=='main' and model=='chronos2_load' and dimension=='calendar_kind'")
        .set_index("group")
    )
    hourly = data["dense_hourly"].query(
        "study=='main' and model=='chronos2_load' and dimension=='calendar_kind'"
    )
    fig = page(
        "The direction of the miss changes",
        "Signed residuals  /  Clock time and differences between sites",
    )
    paragraph(
        fig,
        0.853,
        "The largest positive holiday bias is during the working day. The first working day after a bank holiday shows a different pattern. Lines follow local clock time and give each site equal weight within each hour.",
        101,
    )
    ax = axat(fig, [0.125, 0.477, 0.77, 0.264], "Forecast minus observed import (% of site demand)")
    for k, label, c in zip(KINDS, LABELS, COLORS, strict=True):
        h = hourly[hourly.group.eq(k)].sort_values("local_hour")
        ax.plot(h.local_hour, h.site_bias, label=label, color=c, lw=2)
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xlim(0, 23)
    ax.set_xticks([0, 4, 8, 12, 16, 20, 23], ["00", "04", "08", "12", "16", "20", "23"])
    ax.set_xlabel("Local hour")
    ax.legend(loc="upper left", fontsize=8, ncol=2, frameon=False)
    rows = []
    for k, label in zip(KINDS, LABELS, strict=True):
        r = f.loc[k]
        rows.append(
            [
                label,
                int(r.dates),
                f"{r.site_bias:+.1f}",
                f"{r.below80:.1f}",
                f"{r.above80:.1f}",
                f"{r.coverage80:.1f}",
            ]
        )
    table(
        fig,
        [0.075, 0.235, 0.85, 0.163],
        ["Calendar day", "Dates", "Bias (%)", "Below Q10 (%)", "Above Q90 (%)", "80% cover (%)"],
        rows,
        [0.27, 0.08, 0.14, 0.17, 0.17, 0.17],
    )
    s = data["dense_sites"].query(
        "study=='main' and model=='chronos2_load' and dimension=='calendar_kind'"
    )
    b = s[s.group.eq("bank holiday")].dropna(subset="site_bias")
    a = s[s.group.eq("day after a bank holiday")].dropna(subset="site_bias")
    paragraph(
        fig,
        0.201,
        f"On bank holidays {int(b.site_bias.gt(0).sum())} of {len(b)} sites overpredicted. The median site bias was {b.site_bias.median():+.1f}% and the 10th to 90th percentiles were {b.site_bias.quantile(0.1):+.1f}% to {b.site_bias.quantile(0.9):+.1f}%. On working days after a bank holiday {int(a.site_bias.lt(0).sum())} of {len(a)} sites underpredicted. This latter group contains only three dates.",
        100,
        10,
    )
    paragraph(
        fig,
        0.098,
        "Below Q10 and above Q90 denote observations outside the predicted central 80% interval. Each tail would contain 10% under exact calibration for the corresponding group.",
        102,
        9,
    )
    end(pdf, fig, 2)


def matched(pdf, data):
    f = (
        data["matched_calendar_complete_d1_summary"]
        .query("study=='main' and model=='chronos2_load' and family=='calendar'")
        .set_index(["group", "metric"])
    )
    sel = ["1–3 days before", "bank holiday", "Christmas period", "1–3 days after"]
    fig = page(
        "What changed against an ordinary weekday?",
        "Matched comparisons  /  Observed demand and the forecast",
    )
    paragraph(
        fig,
        0.851,
        "For each exposed date we selected a different clean ordinary date on the same weekday within six weeks. Controls were outside a three-day radius of catalogued special dates, strikes, heatwaves and cold spells. We paired the same site and clock half-hour and weighted sites within each date and dates within each comparison equally.",
        100,
        10.5,
    )
    ax = axat(fig, [0.13, 0.506, 0.74, 0.223], "Change vs matched date (percentage points¹)")
    for j, (m, label, col) in enumerate(
        [("observed_pct", "Metered demand", TEAL), ("forecast_pct", "Forecast median", BLUE)]
    ):
        ax.bar(
            np.arange(4) + (j - 0.5) * 0.32,
            [f.loc[(k, m), "difference"] for k in sel],
            width=0.31,
            label=label,
            color=col,
        )
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(
        range(4), ["1–3 days\nbefore", "Bank holiday", "Other festive\ndate", "1–3 days\nafter"]
    )
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    rows = []
    for k, label in zip(
        sel,
        ["1–3 days before", "Bank holidays", "Other festive dates", "1–3 days after"],
        strict=True,
    ):
        r = f.loc[(k, "bias_pct")]
        lo, hi = r.leave_one_episode_out_min, r.leave_one_episode_out_max
        interval = f"{lo:+.1f} to {hi:+.1f}" if np.isfinite(lo) else "One episode"
        rows.append([label, int(r.dates), int(r.episodes), f"{r.difference:+.1f}", interval])
    table(
        fig,
        [0.075, 0.316, 0.85, 0.123],
        ["Exposure", "Pairs", "Episodes", "Excess bias¹", "Omit one episode¹"],
        rows,
        [0.25, 0.1, 0.13, 0.18, 0.34],
    )
    paragraph(
        fig,
        0.284,
        "¹ Changes are percentage points of each site’s fixed training-period mean. Excess bias subtracts the ordinary-day forecast error from the event-day forecast error. The range deletes one contiguous event window at a time. These descriptive comparisons leave weather, hospital activity and other time-varying conditions free to differ.",
        100,
        10,
    )
    mob = (
        data["matched_calendar_complete_d1_summary"]
        .query(
            "study=='mobility' and model=='chronos2_load' and family=='calendar' and group=='bank holiday'"
        )
        .set_index("metric")
    )
    paragraph(
        fig,
        0.153,
        f"In the linked mobility cohort, November–December 2024, both bank holidays belonged to a single Christmas episode. Measured import changed by {mob.loc['observed_pct', 'difference']:+.1f} points relative to matched dates and the forecast by {mob.loc['forecast_pct', 'difference']:+.1f} points. There were no working-day proximity dates under the project convention in that period.",
        102,
        10,
    )
    end(pdf, fig, 3)


def models(pdf, data):
    f = data["dense_scores"].query("study=='main'")
    fig = page(
        "Do models benefit from knowing the calendar?",
        "Forecast comparisons  /  Common targets and quantile levels",
    )
    paragraph(
        fig,
        0.853,
        "For the daily replay, the calendar model receives clock time, weekday and a bank-holiday flag. Two new inputs give the reciprocal of one plus the number of days since and until a calendar special date. The distances come entirely from the known calendar. Both LightGBM fits used the same training rows and pre-test validation policy.",
        101,
        10.5,
    )
    rows = []
    models = [
        (COMMON, "Chronos-2 · load"),
        ("chronos2_calendar_common13", "Chronos-2 · calendar"),
        ("chronos2_proximity_common13", "Chronos-2 · calendar + distances"),
        ("lgb_q_calendar", "LightGBM · calendar"),
        ("lgb_q_proximity", "LightGBM · calendar + distances"),
    ]
    for model, label in models:
        m = f[f.model.eq(model) & f.dimension.eq("calendar_kind")].set_index("group")
        rows.append(
            [
                label,
                *[
                    f"{m.loc[k, 'site_ncrps']:.2f}"
                    for k in [
                        "ordinary day",
                        "bank holiday",
                        "day before a bank holiday",
                        "day after a bank holiday",
                    ]
                ],
            ]
        )
    table(
        fig,
        [0.075, 0.606, 0.85, 0.157],
        ["Model", "Ordinary", "Bank holiday", "Before¹", "After¹"],
        rows,
        [0.39, 0.14, 0.19, 0.14, 0.14],
    )
    fig.text(
        0.075,
        0.577,
        "Day-ahead site-normalized CRPS (%), common 13-level grid.  ¹ Working days.",
        color=GREY,
        fontsize=9,
    )
    h = data["scores"].query(
        "study=='main' and scope=='all observed dates' and dimension=='calendar_kind' and group=='bank holiday'"
    )
    ax = axat(fig, [0.116, 0.245, 0.76, 0.237], "Site-normalized CRPS (%)")
    for model, label, col, ls in [
        ("chronos2_load", "Chronos-2", TEAL, "-"),
        ("lgb_q_calendar", "Calendar LightGBM", BLUE, "-"),
        ("t0gamma_load", "T0-gamma", PURPLE, "--"),
        ("timestral_load", "Timestral", RED, "--"),
        ("seasonal_ema", "Seasonal EMA", GREY, "-."),
        ("seasonal_sarima", "Seasonal SARIMA", "#a88724", ":"),
    ]:
        v = h[h.model.eq(model)].sort_values("lead")
        ax.plot(np.arange(len(v)), v.site_ncrps, color=col, ls=ls, marker="o", ms=3, label=label)
    ax.set_xticks(range(5), [1, 2, 3, 7, 14])
    ax.set_xlabel("Forecast lead (days)")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.30), frameon=False, fontsize=8)
    paragraph(
        fig,
        0.165,
        "The lead-time chart uses the archived benchmark with the same seven bank holidays and eligibility at all five leads. All models use their archived common 13 levels. The dense table uses day-ahead eligibility. Scores from the two designs can differ slightly at day one.",
        102,
        10,
    )
    paired = (
        data["dense_paired"]
        .query(
            "study == 'main' and model == 'chronos2_proximity' and reference == 'chronos2_calendar' and dimension == 'all' and group == 'all' and metric == 'site_ncrps'"
        )
        .iloc[0]
    )
    paragraph(
        fig,
        0.088,
        f"On all 342 dates the distance features increased native Chronos-2 site CRPS by {paired.change:.2f} percentage points (paired 95% block interval {paired.lo:.2f} to {paired.hi:.2f}).",
        102,
        9,
    )
    end(pdf, fig, 4)


def trust_page(pdf, data):
    f = (
        data["dense_trust_summary"]
        .query("study=='main' and dimension=='calendar_kind' and arm=='load'")
        .set_index("group")
    )
    fig = page(
        "Do bank-holiday errors cancel across sites?",
        "Simultaneous demand  /  Day-ahead trust peaks",
    )
    paragraph(
        fig,
        0.852,
        "We summed each scenario across the metered sites in a trust and took the largest half-hour on the target day. Each of the 64 scenarios used a joint site-and-time rank pattern from completed pre-test forecasts. Only complete 48-slot trust-days with at least eight historical donor days entered.",
        100,
        10.5,
    )
    ax = axat(fig, [0.135, 0.51, 0.75, 0.215], "Coverage of central 80% peak interval (%)")
    ax.bar(range(len(KINDS)), 100 * f.loc[KINDS, "peak_coverage80"], width=0.64, color=COLORS)
    ax.axhline(80, ls="--", color=INK, lw=1)
    ax.set_ylim(0, 105)
    ax.set_xticks(
        range(5),
        [
            "Ordinary",
            "Working day\nbefore",
            "Bank holiday",
            "Working day\nafter",
            "Other festive\ndate",
        ],
    )
    rows = []
    for k, label in zip(KINDS, LABELS, strict=True):
        r = f.loc[k]
        rows.append(
            [
                label,
                int(r.dates),
                int(r.trusts),
                int(r.trust_days),
                f"{r.peak_bias_kwh:+.1f}",
                f"{r.peak_crps_kwh:.1f}",
                f"{r.peak_timing_mae_h:.1f}",
            ]
        )
    table(
        fig,
        [0.075, 0.289, 0.85, 0.145],
        ["Day", "Dates", "Trusts", "Trust-days", "Bias (kWh)", "CRPS (kWh)", "Timing (h)"],
        rows,
        [0.235, 0.08, 0.08, 0.135, 0.16, 0.17, 0.14],
    )
    paragraph(
        fig,
        0.257,
        "The table first averages dates within trust, then weights trusts equally. Peak bias uses the median predicted daily peak. Timing is absolute error in the median scenario peak time. Counts vary with meter availability. Two main-cohort clock-change dates were excluded from trust peaks and retained in the site analysis.",
        101,
        10,
    )
    r = (
        data["dense_trust_paired_summary"]
        .query(
            "study == 'main' and family == 'calendar' and arm == 'load' and group == 'bank holiday' and metric == 'peak_coverage80_pct'"
        )
        .iloc[0]
    )
    paragraph(
        fig,
        0.141,
        f"Matching the same trusts on bank holidays and clean ordinary weekdays left {r.trust_date_pairs} trust-date pairs across {r.trusts} trusts. Weighting each matched date equally, central 80% peak coverage was {r.event:.1f}% on holidays and {r.ordinary:.1f}% on their controls. Omitting each of four episodes in turn gave a coverage change of {r.leave_one_episode_out_min:.1f} to {r.leave_one_episode_out_max:.1f} percentage points.",
        100,
        10,
    )
    end(pdf, fig, 5)


def example_halfhours():
    root = OUT / "main"
    dest = root / "special_days"
    issues = pd.read_parquet(dest / "daily_issues.parquet")
    sites = issues[issues.site.eq("RXN02") & issues.day.eq(pd.Timestamp("2026-05-04"))]
    if len(sites) != 1:
        raise ValueError("Expected one forecast for the illustrated hospital date")
    r = sites.iloc[0]
    slots = np.arange(int(r.n))
    with np.load(root / "panel.npz") as a:
        actual = a["y"][int(r["first"]) + slots, int(r.j)]
    rows = []
    for arm, file in [
        ("load", "daily_native"),
        ("calendar", "daily_calendar_native"),
        ("proximity", "daily_proximity_native"),
    ]:
        q = np.load(dest / (file + ".npy"), mmap_mode="r")[r.name, : int(r.n)]
        rows.append(
            pd.DataFrame(
                dict(
                    day=r.day.date().isoformat(),
                    site=r.site,
                    arm=arm,
                    local_hour=slots / 2,
                    actual_kwh=actual,
                    q50=q[:, 10],
                    q90=q[:, 18],
                    q99=q[:, 20],
                )
            )
        )
    return pd.concat(rows, ignore_index=True)


def tails(pdf, data):
    f = data["example_halfhours"]
    fig = page(
        "A holiday feature can amplify the upper tail",
        "Forecast diagnostics  /  Lancashire Teaching Hospitals, 4 May 2026",
    )
    paragraph(
        fig,
        0.852,
        "We inspected this case after reviewing the largest trust peak errors. At site RXN02, measured import stayed between 166 and 265 kWh per half-hour. Adding the two reciprocal calendar-distance features had a much larger effect on the upper percentiles than on the median. Both panels use the same logarithmic scale.",
        100,
        10.5,
    )
    for i, (arm, title) in enumerate(
        [
            ("calendar", "Clock, weekday and holiday flag"),
            ("proximity", "Calendar + both distances"),
        ]
    ):
        v = f[f.arm.eq(arm)]
        ax = axat(
            fig,
            [0.116 + 0.455 * i, 0.497, 0.365, 0.238],
            "Half-hour import (kWh)" if i == 0 else "",
        )
        for key, label, col, style in [
            ("actual_kwh", "Metered", INK, "-"),
            ("q50", "Q50", TEAL, "--"),
            ("q90", "Q90", BLUE, "-"),
            ("q99", "Q99", RED, "-"),
        ]:
            ax.plot(v.local_hour, v[key], color=col, ls=style, lw=1.5, label=label)
        ax.set_yscale("log")
        ax.set_ylim(100, 250000)
        ax.set_yticks([100, 1000, 10000, 100000], ["100", "1k", "10k", "100k"])
        ax.set_xticks([0, 6, 12, 18, 23], ["00", "06", "12", "18", "23"])
        ax.set_xlabel("Local hour")
        ax.set_title(title, fontsize=9, color=INK)
        if i == 0:
            ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    one = data["tail_probe_dense_case_site_days"].query("site=='RXN02'").set_index("arm")
    trust = data["tail_probe_dense_case_trust_days"].set_index("arm")
    rows = [
        [
            label,
            *[f"{v:,.0f}" for v in one.loc[arm, ["max_q50_kwh", "max_q90_kwh", "max_q99_kwh"]]],
            f"{trust.loc[arm, 'median_peak_kwh']:,.0f}",
        ]
        for arm, label in [
            ("calendar", "Usual calendar"),
            ("next_only", "+ Next date only"),
            ("previous_only", "+ Previous date only"),
            ("both", "+ Both distances"),
        ]
    ]
    table(
        fig,
        [0.075, 0.291, 0.85, 0.132],
        ["Chronos-2 inputs", "Site max Q50", "Site max Q90", "Site max Q99", "Trust peak median"],
        rows,
        [0.245, 0.17, 0.17, 0.17, 0.245],
    )
    paragraph(
        fig,
        0.253,
        f"All table values are kWh per half-hour. We kept the original batch composition fixed. The calendar and both-distance runs exactly reproduced all 21 quantiles at all three sites. The trust peak is the median of 64 joint trajectory peaks. Its measured value was {trust.iloc[0].actual_peak_kwh:,.1f} kWh. A separate twelve-site batch check gave the same ordering of the four forecasts.",
        100,
        10,
    )
    inputs = (
        data["tail_probe_inputs"].query("study=='main' and day=='2026-05-04'").set_index("channel")
    )
    u = inputs.loc["near_previous_special"]
    paragraph(
        fig,
        0.132,
        f"The previous-date input reached 1 on the holiday. Its two-week context had mean {u.context_mean:.3f} and standard deviation {u.context_scale:.4f}, putting that value {u.target_standardized_max:.1f} standard deviations above its historical mean before asinh. This input reproduced the extreme upper tail on its own. The holiday indicator was identical in all four arms.",
        100,
        10,
    )
    end(pdf, fig, 6)


def workbook(path, data):
    wb = Workbook(write_only=True)
    info = [
        (
            "Population",
            "Main cohort covers 77 English clinical sites from 1 June 2025 to 8 May 2026. The 31-site linked cohort covers 1 November to 31 December 2024. The primary day-ahead sample forecasts every local date.",
        ),
        (
            "Metric",
            "Site-normalized CRPS, MAE and bias are percentages of each site’s observed mean in the group. Positive bias is overprediction. Site summaries weight sites equally. Coverage is a percentage of observed half-hours. Absolute loss share pools kWh.",
        ),
        (
            "Matched dates",
            "Observe the same site and clock slot in both dates. Paired site-level changes in the matched sheets use fixed training-period mean load. The units are percentage points. Date controls are one-to-one within each contrast and can be reused across contrasts.",
        ),
        (
            "Proximity",
            "Primary working-day proximity skips weekends and gives Christmas-period dates precedence. The before/after distance bands use physical calendar dates including weekends. The calendar sheet lists each assigned class and overlap.",
        ),
        (
            "Forecast levels",
            "Native Chronos-2 uses 21 levels. The Chronos-2 names ending in common13 and the LightGBM models use 13 levels from Q05 to Q95. The broad archived comparisons use the same common grid where distributions exist. Blank scores denote unavailable statistics.",
        ),
        (
            "Trust peaks",
            "Trust-day peak kWh is maximum simultaneous half-hour import over metered sites. Trust summary coverage is a fraction. The site sheets give coverage as a percentage. Trust-day forecasts use pre-test donor ranks under all three arms.",
        ),
        (
            "Uncertainty",
            "The paired forecast comparisons jointly resample 14-day date blocks. The matched-date analysis uses event episodes with fixed controls. Leave-one-out ranges are sensitivity summaries. Counts of dates and blocks are included.",
        ),
        (
            "Replays",
            "Main dense vs archival load and calendar quantiles on shared dates had mean absolute differences of 0.000067 and 0.013934 kWh respectively. Linked-cohort replays and both baseline LightGBM calendar replays matched exactly. The daily tests compare arms on their own identical dense manifests.",
        ),
        (
            "Records",
            "Larger per-model/date, site-day and trust-day records and the quantile arrays are under code/reports/hospital_forecast/{main,mobility}/special_days/. The included archive inventory names every forecast.",
        ),
        (
            "Reproduce",
            "From the repository root run .venv/bin/python code/scripts/hospital_forecast/run.py --special-days-only with the archived local data and checkpoint.",
        ),
    ]
    contents = {"Read me": pd.DataFrame(info, columns=["Topic", "Definition"]), **data}
    for name, df in contents.items():
        ws = wb.create_sheet(name)
        ws.freeze_panes = "B2"
        ws.auto_filter.ref = f"A1:{get_column_letter(len(df.columns))}{len(df) + 1}"
        for i, col in enumerate(df, 1):
            values = df[col].iloc[:80].astype(str)
            mx = int(values.str.len().max()) if len(values) else 0
            ws.column_dimensions[get_column_letter(i)].width = min(
                max(13, len(col) + 2, mx + 2), 50
            )
        if name == "Read me":
            ws.column_dimensions["B"].width = 108
            for i in range(2, len(df) + 2):
                ws.row_dimensions[i].height = 47
        headers = []
        for c in df.columns:
            cell = WriteOnlyCell(ws, value=c)
            cell.font = Font(name="Calibri", bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="193749")
            headers.append(cell)
        ws.append(headers)
        for row in df.itertuples(index=False, name=None):
            if name == "Read me":
                body = WriteOnlyCell(ws, value=row[1])
                body.alignment = Alignment(wrap_text=True, vertical="center")
                ws.append((row[0], body))
            else:
                ws.append(tuple(None if pd.isna(value) else value for value in row))
    wb.save(path)


def run():
    export_dir = study_report_dir("hospital_forecast")
    data = {
        name: read(name)
        for name in [
            "dense_scores",
            "dense_paired",
            "dense_hourly",
            "dense_sites",
            "dense_trust_summary",
            "dense_trust_paired_summary",
            "tail_probe_inputs",
            "tail_probe_site_days",
            "tail_probe_trust_days",
            "tail_probe_replay",
            "calendar",
            "scores",
            "paired",
            "inventory",
            "matched_calendar_complete_d1_summary",
            "matched_calendar_complete_d1_dates",
            "matched_calendar_complete_d1_support",
            "matched_archived_common_leads_summary",
            "matched_archived_common_leads_support",
        ]
    }
    for suffix in ("site_days", "trust_days", "replay"):
        name = f"tail_probe_dense_case_{suffix}"
        data[name] = pd.read_csv(OUT / "main/special_days" / (name + ".csv"))
    data["example_halfhours"] = example_halfhours()
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10})
    file = export_dir / "special_day_forecasting.pdf"
    draft = file.with_suffix(".tmp.pdf")
    with PdfPages(
        draft,
        metadata={
            "Title": "Forecasting hospital electricity demand on special days and nearby dates"
        },
    ) as pdf:
        for draw in (first, residuals, matched, models, trust_page, tails):
            draw(pdf, data)
    draft.replace(file)
    names = {
        "dense_scores": "Daily scores",
        "example_halfhours": "Trust tail example",
        "tail_probe_dense_case_site_days": "Exact case site forecasts",
        "tail_probe_dense_case_trust_days": "Exact case trust peaks",
        "tail_probe_dense_case_replay": "Exact case replay",
        "tail_probe_inputs": "Holiday transformed inputs",
        "tail_probe_site_days": "Holiday tail ablations",
        "tail_probe_trust_days": "Trust tail ablations",
        "tail_probe_replay": "Tail replay precision",
        "dense_paired": "Daily model differences",
        "dense_hourly": "Clock profiles",
        "dense_sites": "Site results",
        "dense_trust_summary": "Trust peaks",
        "dense_trust_paired_summary": "Trust paired dates",
        "matched_calendar_complete_d1_summary": "Weekday matched",
        "matched_calendar_complete_d1_dates": "Matched date records",
        "matched_calendar_complete_d1_support": "Matching support",
        "matched_archived_common_leads_summary": "Matched all leads",
        "matched_archived_common_leads_support": "All-lead matching support",
        "calendar": "Calendar",
        "scores": "Archived model scores",
        "paired": "Archived paired differences",
        "inventory": "Archive inventory",
    }
    sheets = {names[k]: v for k, v in data.items()}
    sheets["Calendar sources"] = pd.read_csv(OUT / "special_days_sources.csv")
    file = export_dir / "special_day_forecasting.xlsx"
    draft = file.with_suffix(".tmp.xlsx")
    workbook(draft, sheets)
    draft.replace(file)


if __name__ == "__main__":
    run()
