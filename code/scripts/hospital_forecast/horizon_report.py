"""Publish the fixed-target, trust-peak and full-window hospital horizon experiments."""

import os
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from design import OUT
from extended_report import BLUE, GREY, INK, PURPLE, RED, TEAL, end, page, paragraph, table
from horizon_design import LEADS
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from sense_energy.config import study_report_dir

STUDIES = {"main": "Main", "mobility": "Mobility-linked"}
MODELS = {
    "chronos2_load": "Chronos-2 · load",
    "chronos2_calendar": "Chronos-2 · calendar",
    "t0gamma_load": "T0-gamma",
    "timestral_load": "Timestral",
    "weekly_persistence": "Weekly persistence",
    "seasonal_ema": "Seasonal EMA",
    "seasonal_sarima": "Seasonal ARIMA",
    "weekly_analog": "Weekly analogues",
    "lgb_q_load": "LightGBM · load",
    "lgb_q_calendar": "LightGBM · calendar",
    "lgb_q_weather": "LightGBM · weather",
    "lgb_q_mobility": "LightGBM · mobility",
}
LINES = {
    "chronos2_load": (INK, "o", "-"),
    "chronos2_calendar": ("#86721a", "v", "-."),
    "t0gamma_load": (BLUE, "^", "--"),
    "timestral_load": (PURPLE, "D", ":"),
    "lgb_q_calendar": (TEAL, "s", "-"),
    "seasonal_ema": (RED, "x", "--"),
}
FILES = {
    "Site scores": "site_scores",
    "Site paired contrasts": "site_paired",
    "Site-level scores": "per_site",
    "Site support": "site_support",
    "Weather support": "weather_coverage",
    "Trust scores": "trust_summary",
    "Trust paired contrasts": "trust_paired",
    "Trust change with lead": "trust_lead_changes",
    "Historical trust peak": "trust_peak_reference",
    "Trust support": "trust_support",
    "Pair dependence": "pair_dependence",
    "Planning scores": "planning_summary",
    "Planning paired contrasts": "planning_paired",
    "Planning support": "planning_support",
}
SOURCES = {
    "ECMWF TIGGE archive": "https://ecds.ecmwf.int/datasets/tigge-forecasts?tab=overview",
    "ECMWF issue schedule": "https://confluence.ecmwf.int/pages/viewpage.action?pageId=540563812",
}


def tables():
    result = {}
    for name, stem in FILES.items():
        frames = []
        for study in STUDIES:
            frame = pd.read_csv(OUT / study / "horizons" / (stem + ".csv"))
            if "study" in frame and not frame.study.eq(study).all():
                raise ValueError(f"Incorrect cohort in {name}")
            frames.append(frame.assign(study=study))
        result[name] = pd.concat(frames, ignore_index=True)
    return result


def subhead(fig, y, label):
    fig.text(0.075, y, label, fontsize=12, color=INK, fontweight="bold")


def note(fig, y, label):
    fig.text(
        0.075, y, fill(label, 121), ha="left", va="top", fontsize=9, color=GREY, linespacing=1.38
    )


def axis(fig, box, title):
    ax = fig.add_axes(box)
    ax.set_title(title, fontsize=11, loc="left", fontweight="bold", color=INK, pad=9)
    ax.tick_params(labelsize=9, length=3)
    ax.grid(axis="y", alpha=0.17)
    ax.set_axisbelow(True)
    return ax


def leads_axis(ax):
    ax.set_xticks(LEADS, [str(h) for h in LEADS])
    ax.set_xlabel("Days before target date", fontsize=9)
    ax.set_xlim(0.55, max(LEADS) + 0.45)


def compare_page(pdf, data, study, number):
    score = data["Site scores"].query("study == @study and group == 'scheduled'")
    pair = data["Site paired contrasts"].query("study == @study")
    support = data["Site support"].query("study == @study").set_index("lead")
    chronos = score[score.model.eq("chronos2_load")].set_index("lead")
    cohort = "Main cohort" if study == "main" else "Mobility-linked cohort"
    dates = "June 2025 to May 2026" if study == "main" else "November to December 2024"
    fig = page(f"{cohort} at five forecast leads", "Hospital electricity import")
    paragraph(
        fig,
        0.856,
        f"The forecast is issued at 16:30 UK time. All five leads predict the same half-hours across "
        f"{int(chronos.sites.iloc[0])} English clinical sites, {int(support.scheduled_dates.iloc[0])} scheduled dates "
        f"and {int(support.matched_intervals.iloc[0]):,} original meter readings in {dates}.",
        size=10.5,
    )
    for idx, (metric, title) in enumerate(
        [
            ("site_ncrps", "Distribution error · normalized CRPS (%)"),
            ("coverage80", "Central 80% interval coverage (%)"),
        ]
    ):
        ax = axis(fig, [0.09 + 0.47 * idx, 0.55, 0.365, 0.20], title)
        for model, (color, marker, style) in LINES.items():
            f = score[score.model.eq(model)].set_index("lead").loc[list(LEADS)]
            ax.plot(
                LEADS,
                f[metric],
                color=color,
                marker=marker,
                ls=style,
                linewidth=2.2 if model == "chronos2_load" else 1.4,
                ms=4,
            )
        if metric == "coverage80":
            ax.axhline(80, color=GREY, linewidth=1, ls=(0, (2, 2)))
        leads_axis(ax)
    handles = [
        Line2D([], [], color=c, marker=m, ls=s, ms=4, label=MODELS[key])
        for key, (c, m, s) in LINES.items()
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.50, 0.477),
        ncol=3,
        frameon=False,
        handlelength=1.5,
        columnspacing=1.25,
        fontsize=8,
    )
    subhead(fig, 0.437, "Forecast errors on the first and last issue dates")
    rows = []
    for model, label in MODELS.items():
        f = score.loc[score.model.eq(model)].set_index("lead")
        if not {1, 14} <= set(f.index):
            continue
        rows.append(
            [label, *[f"{f.loc[h, m]:.2f}" for m in ["site_nmae", "site_ncrps"] for h in [1, 14]]]
        )
    table(
        fig,
        [0.075, 0.159, 0.85, 0.25],
        ["Model", "MAE · D1", "MAE · D14", "CRPS · D1", "CRPS · D14"],
        rows,
        [0.31, 0.17, 0.17, 0.17, 0.18],
    )
    delta = pair.query(
        "model == 'chronos2_load' and reference_model == model and reference_lead == 1 and lead == 14 and metric == 'site_ncrps'"
    ).iloc[0]
    d1 = score.loc[score.loc[score.lead.eq(1), "site_ncrps"].idxmin()]
    d14 = score.loc[score.loc[score.lead.eq(14), "site_ncrps"].idxmin()]
    rivals = pair.query(
        "model == 'lgb_q_calendar' and reference_model == 't0gamma_load' and reference_lead == 14 and lead == 14 and metric == 'site_ncrps'"
    ).iloc[0]
    note(
        fig,
        0.137,
        f"The lowest observed normalized CRPS was {d1.site_ncrps:.2f}% for {MODELS[d1.model]} at D1 and "
        f"{d14.site_ncrps:.2f}% for {MODELS[d14.model]} at D14. Load-only Chronos-2 changed by {delta.change_pp:+.2f} points "
        f"(95% paired interval {delta.lo:+.2f} to {delta.hi:+.2f}, {int(delta.blocks)} 14-day calendar blocks). "
        f"At D14, LightGBM with calendar minus T0-gamma was {rivals.change_pp:+.2f} points "
        f"(95% interval {rivals.lo:+.2f} to {rivals.hi:+.2f}). Normalized errors weight sites equally. Coverage pools half-hours.",
    )
    end(pdf, fig, number)


def residuals(pdf, data):
    scores = data["Site scores"]
    fig = page("Where larger misses occur", "Signed errors and between-site variation")
    paragraph(
        fig,
        0.855,
        "A positive residual means that Chronos-2 forecast more import than the meter recorded. "
        "At each half-hour, the median forecast error is expressed as a percentage of the site's training-period mean import.",
        size=10.5,
    )
    for ci, study in enumerate(STUDIES):
        groups = [
            ("scheduled", "Scheduled"),
            ("high site import", "High import"),
            ("bank holiday (event dates)", "Bank holiday"),
            ("heatwave (event dates)", "Heatwave"),
            ("cold spell (event dates)", "Cold spell"),
            ("high footfall", "High footfall"),
        ]
        f = scores.query("study == @study and model == 'chronos2_load'")
        groups = [(key, label) for key, label in groups if key in set(f.group)]
        ax = axis(fig, [0.165 + 0.455 * ci, 0.51, 0.30, 0.235], STUDIES[study])
        for yy, (g, _) in enumerate(groups):
            sub = f.loc[f.group.eq(g)].set_index("lead")
            for h, off, color in [(1, -0.13, BLUE), (14, 0.13, RED)]:
                r = sub.loc[h]
                ax.hlines(yy + off, r.signed_p05_pct, r.signed_p95_pct, color=color, lw=2)
                ax.plot(r.signed_p50_pct, yy + off, "o", color=color, ms=4)
        ax.axvline(0, color=GREY, lw=0.8, ls=":")
        ax.set_yticks(range(len(groups)), [label for _, label in groups])
        ax.invert_yaxis()
        ax.set_xlabel("Signed error (% of training mean)", fontsize=8.5)
    fig.legend(
        handles=[
            Line2D([], [], color=BLUE, marker="o", label="D1"),
            Line2D([], [], color=RED, marker="o", label="D14"),
        ],
        loc="center",
        bbox_to_anchor=(0.5, 0.458),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    subhead(fig, 0.42, "How much did error change at individual sites?")
    ps = (
        data["Site-level scores"]
        .query("model == 'chronos2_load'")
        .pivot(index=["study", "site"], columns="lead", values="site_ncrps")
    )
    rows = []
    for study in STUDIES:
        change = ps.loc[study, 14] - ps.loc[study, 1]
        rows.append(
            [
                STUDIES[study],
                len(change),
                int(change.gt(0).sum()),
                *[f"{v:+.2f}" for v in change.quantile([0.1, 0.5, 0.9])],
            ]
        )
    table(
        fig,
        [0.075, 0.274, 0.85, 0.116],
        ["Cohort", "Sites", "Worse at D14", "10th pct.", "Median", "90th pct."],
        rows,
        [0.23, 0.10, 0.21, 0.15, 0.15, 0.16],
    )
    note(
        fig,
        0.244,
        "Top plots show the 5th, 50th and 95th percentiles of signed residuals across all qualifying half-hours. "
        "High import exceeds the site's training 90th percentile. Named event analyses include additional event dates. "
        "High footfall exceeds the site's training 90th percentile of observed visits. Subgroups can overlap.",
    )
    note(
        fig,
        0.148,
        "Main-cohort event strata contain 7 bank holidays, 19 heatwave dates and 8 cold-spell dates. The mobility period contains 2 bank holidays and 5 cold-spell dates. "
        "The table uses identical half-hours at D1 and D14 within each site. The special-day supplement adds daily forecasts around holidays and comparisons with matched ordinary dates.",
    )
    end(pdf, fig, 3)


def covariates(pdf, data):
    fig = page("What information travels to an earlier issue?", "Covariate comparisons")
    paragraph(
        fig,
        0.852,
        "The direct quantile LightGBM comparison holds calendar and load-history inputs fixed when adding forecast weather or retrospective mobility. "
        "The table reports feature-arm minus calendar-only normalized CRPS in percentage points.",
        size=10.5,
    )
    pairs = data["Site paired contrasts"]
    wanted = pairs[
        pairs.model.isin(["lgb_q_weather", "lgb_q_mobility"])
        & pairs.reference_model.eq("lgb_q_calendar")
        & pairs.metric.eq("site_ncrps")
    ]
    rows = []
    for study in STUDIES:
        for model, label in [
            ("lgb_q_weather", "Issued weather"),
            ("lgb_q_mobility", "Mobility history"),
        ]:
            for r in (
                wanted[(wanted.study == study) & (wanted.model == model)]
                .sort_values("lead")
                .itertuples()
            ):
                rows.append(
                    [
                        STUDIES[study],
                        label,
                        int(r.lead),
                        f"{r.change_pp:+.2f}",
                        f"{r.lo:+.2f} to {r.hi:+.2f}",
                    ]
                )
    table(
        fig,
        [0.075, 0.535, 0.85, 0.218],
        ["Cohort", "Added features", "Lead (days)", "Δ CRPS (pp)", "95% paired interval"],
        rows,
        [0.19, 0.25, 0.16, 0.17, 0.23],
    )
    subhead(fig, 0.485, "How much forecast weather was available?")
    weather = (
        data["Weather support"]
        .query("split == 'scheduled_test'")
        .set_index(["study", "issue_days_before_target"])
    )
    rows = [
        [STUDIES[study], *[f"{100 * weather.loc[(study, h), 'coverage']:.1f}%" for h in LEADS]]
        for study in STUDIES
    ]
    table(
        fig,
        [0.075, 0.365, 0.85, 0.089],
        ["Eligible target half-hours", "D1", "D2", "D3", "D7", "D14"],
        rows,
        [0.30, 0.14, 0.14, 0.14, 0.14, 0.14],
    )
    note(
        fig,
        0.337,
        "Forecast weather is the 00 UTC ECMWF TIGGE control run on the local issue date. Six-hour temperature values are interpolated within "
        "that run to each target half-hour. Heating and cooling features use departures below 15.5°C and above 18°C. The local archive ends at +72 hours. "
        "At D3 it reaches only the start of the target date. No full-day D3 weather comparison is available.",
    )
    if wanted.model.eq("lgb_q_mobility").any():
        note(
            fig,
            0.205,
            "Mobility features use earlier complete site visit days and historical weekday traffic. The archive lacks original delivery "
            "timestamps for venue counts. Forecast use would require the same availability at issue. A negative contrast favours the added features.",
        )
    for i, (label, url) in enumerate(SOURCES.items()):
        fig.text(0.075 + i * 0.36, 0.09, label, fontsize=9, color=BLUE, url=url)
    end(pdf, fig, 4)


def trust_page(pdf, data):
    fig = page("Can the trust forecast its coincident peak?", "Chronos-2 joint forecasts")
    summary = data["Trust scores"].query("pool == 'trust'")
    paragraph(
        fig,
        0.852,
        "For each multi-site trust we sum its participating hospitals at each half-hour, then take the largest sum on the target day. "
        "All 64 scenarios use the same site quantiles. Their ordering determines which times and sites run high together.",
        size=10.5,
    )
    methods = [
        ("iid", "Independent", GREY, "x", "--"),
        ("empirical_time", "Within site", BLUE, "s", "--"),
        ("empirical", "Across sites and time", TEAL, "o", "-"),
    ]
    for col, study in enumerate(STUDIES):
        f = summary[summary.study.eq(study)]
        for rr, (metric, title) in enumerate(
            [("peak_ncrps", "Peak CRPS (%)"), ("peak_coverage80", "80% peak interval coverage (%)")]
        ):
            ax = axis(
                fig,
                [0.095 + 0.47 * col, 0.59 - 0.245 * rr, 0.35, 0.15],
                f"{STUDIES[study]} · {title}" if rr == 0 else title,
            )
            for m, _, color, marker, line in methods:
                f1 = f[f.method.eq(m)].set_index("lead").loc[list(LEADS)]
                ax.plot(
                    LEADS,
                    f1[metric] * (100 if rr else 1),
                    color=color,
                    marker=marker,
                    ls=line,
                    ms=4,
                )
            if rr:
                ax.axhline(80, color=GREY, lw=0.8, ls=":")
                leads_axis(ax)
            else:
                ax.set_xticks(LEADS, [str(h) for h in LEADS])
    fig.legend(
        handles=[
            Line2D([], [], color=c, marker=mk, ls=ls, label=label)
            for _, label, c, mk, ls in methods
        ],
        loc="center",
        bbox_to_anchor=(0.50, 0.268),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    rows = []
    for study in STUDIES:
        emp = summary[(summary.study == study) & (summary.method == "empirical")].set_index("lead")
        rows.append(
            [
                STUDIES[study],
                int(emp.loc[1, "groups"]),
                int(emp.loc[1, "group_days"]),
                *[f"{emp.loc[h, 'peak_timing_mae_h']:.2f}" for h in LEADS],
            ]
        )
    table(
        fig,
        [0.075, 0.160, 0.85, 0.078],
        ["Peak timing MAE (h)", "Trusts", "Trust-days", "D1", "D2", "D3", "D7", "D14"],
        rows,
        [0.21, 0.09, 0.16, 0.10, 0.10, 0.10, 0.10, 0.14],
    )
    cover = (
        summary.query("study == 'main' and lead == 14").set_index("method").peak_coverage80 * 100
    )
    change = (
        data["Trust change with lead"]
        .query(
            "study == 'main' and scheme == 'all_dates_14d' and metric == 'peak_ncrps' and lead == 14 and method == 'empirical'"
        )
        .iloc[0]
    )
    reference = (
        data["Historical trust peak"]
        .query(
            "study == 'main' and reference == 'historical_day_type' and metric == 'peak_timing_mae_h' and lead == 14"
        )
        .iloc[0]
    )
    note(
        fig,
        0.144,
        f"Main D14 peak coverage was {cover.iid:.0f}% under independence, {cover.empirical_time:.0f}% with independent site paths and "
        f"{cover.empirical:.0f}% with joint historical paths. The latter's peak CRPS rose {change.change:.2f} points from D1 (95% interval "
        f"{change.lo:.2f} to {change.hi:.2f}). CRPS is normalized by the sum of sites' training mean imports. Scores weight trusts equally. "
        f"The table scores the median predicted time of the first maximum. A historical day-type reference also reached "
        f"{reference.reference_score:.2f} h timing MAE at D14.",
    )
    end(pdf, fig, 5)


def planning_page(pdf, data):
    fig = page("Forecasting the whole week or fortnight", "Planning from a single 16:30 issue")
    paragraph(
        fig,
        0.853,
        "These targets cover every half-hour from the next local midnight through the seventh or fourteenth day. "
        "These results use the shared 5th–95th percentile grid. The Chronos-2 hospital audit repeats the analysis with the checkpoint’s 1st and 99th percentiles.",
        size=10.5,
    )
    f = data["Planning scores"].query("weighting == 'site_equal'")
    labels = [(s, h) for s in STUDIES for h in [7, 14]]
    colors = [GREY, TEAL]
    for col, (qty, title) in enumerate(
        [("total", "Cumulative import"), ("peak", "Maximum half-hour import")]
    ):
        for row, (metric, unit) in enumerate(
            [("ncrps_pct", "Normalized CRPS (%)"), ("coverage80", "Central 80% coverage (%)")]
        ):
            ax = axis(
                fig,
                [0.095 + 0.465 * col, 0.62 - 0.245 * row, 0.36, 0.15],
                title if row == 0 else unit,
            )
            for mi, (method, label) in enumerate(
                [
                    ("independent_halfhours", "Independent half-hours"),
                    ("empirical_paths", "Historical paths"),
                ]
            ):
                d = f[(f.quantity == qty) & (f.method == method)].set_index(["study", "days_ahead"])
                values = [d.loc[k, metric] * (100 if row else 1) for k in labels]
                ax.bar(
                    np.arange(4) + (mi - 0.5) * 0.34,
                    values,
                    width=0.34,
                    color=colors[mi],
                    label=label,
                )
            ax.set_xticks(
                range(4), ["Main\n7d", "Main\n14d", "Mobility\n7d", "Mobility\n14d"], fontsize=8
            )
            if row:
                ax.axhline(80, color=RED, lw=1, ls="--")
                ax.set_ylim(0, 100)
            else:
                ax.set_ylabel(unit, fontsize=8.5)
    fig.legend(
        handles=[
            Line2D([], [], lw=6, color=c, label=s)
            for c, s in zip(colors, ["Independent half-hours", "Historical paths"], strict=True)
        ],
        loc="center",
        bbox_to_anchor=(0.5, 0.303),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    rows = []
    support = data["Planning support"]
    for s, h in labels:
        line = f[(f.study == s) & (f.days_ahead == h)].iloc[0]
        sp = support.query(
            "study==@s and days_ahead==@h and pool=='test' and sufficient_donors and complete > 0"
        )
        rows.append(
            [
                STUDIES[s],
                h,
                int(line.sites),
                f"{int(line.site_windows):,}",
                int(line.target_dates),
                f"{sp.max_disjoint.median():g}",
            ]
        )
    table(
        fig,
        [0.075, 0.142, 0.85, 0.129],
        ["Cohort", "Days", "Sites", "Site-windows", "End dates", "Median disjoint¹"],
        rows,
        [0.22, 0.09, 0.10, 0.20, 0.16, 0.23],
    )
    note(
        fig,
        0.118,
        "¹ Maximum non-overlapping complete windows per site, median across included sites. Window samples overlap. Scores weight sites equally. "
        "CRPS denominators are expected total import over the window and mean half-hour import, respectively, both calculated using training means. "
        "Only complete regular-length windows enter, so site support differs by duration.",
    )
    end(pdf, fig, 6)


def precision(pdf, data):
    fig = page(
        "How uncertain are the estimated differences?", "Paired comparisons on common observations"
    )
    paragraph(
        fig,
        0.853,
        "Trust comparisons hold the observed coincident peak fixed as the forecast issue moves earlier. "
        "Planning comparisons hold the forecast issue and the observed window fixed while changing the dependence across half-hours.",
        size=10.5,
    )
    trust = data["Trust change with lead"].query(
        "scheme == 'all_dates_14d' and method == 'empirical' and lead == 14"
    )
    subhead(fig, 0.746, "D14 minus D1 for the trust’s daily peak")

    def estimate(row, digits=2):
        bounds = f" ({row.lo:+.{digits}f}, {row.hi:+.{digits}f})" if pd.notna(row.lo) else ""
        return f"{row.change:+.{digits}f}{bounds}"

    rows = []
    for study in STUDIES:
        subset = trust[trust.study.eq(study)].set_index("metric")
        rows.append(
            [
                STUDIES[study],
                estimate(subset.loc["peak_ncrps"]),
                estimate(subset.loc["peak_timing_mae_h"]),
                int(subset.blocks.iloc[0]),
            ]
        )
    table(
        fig,
        [0.075, 0.618, 0.85, 0.101],
        ["Cohort", "Normalized peak CRPS (pp)", "Peak timing MAE (h)", "Blocks"],
        rows,
        [0.22, 0.35, 0.30, 0.13],
    )
    historical = (
        data["Historical trust peak"]
        .query(
            "study == 'main' and reference == 'historical_day_type' and metric == 'peak_ncrps' and lead == 14"
        )
        .iloc[0]
    )
    note(
        fig,
        0.593,
        "Values show changes and 95% block-bootstrap intervals under joint historical paths. A reference based on previously measured "
        f"trust peaks by day type scored {historical.reference_score:.2f}% peak CRPS at D14 in the main cohort. Chronos-2 scored "
        f"{historical.chronos_score:.2f}% (difference {historical.change:+.2f} points, 95% interval {historical.lo:+.2f} to {historical.hi:+.2f}).",
    )
    subhead(fig, 0.485, "Historical paths minus independent half-hours over a whole window")
    plan = data["Planning paired contrasts"].query("scheme == 'all_dates_28d'")
    rows = []
    for study in STUDIES:
        for days in [7, 14]:
            q = plan[(plan.study == study) & (plan.days_ahead == days)].set_index(
                ["quantity", "metric"]
            )
            rows.append(
                [
                    STUDIES[study],
                    days,
                    estimate(q.loc[("total", "crps_kwh")], 0),
                    estimate(q.loc[("peak", "crps_kwh")], 1),
                    estimate(q.loc[("total", "coverage80")], 1),
                ]
            )
    table(
        fig,
        [0.075, 0.288, 0.85, 0.165],
        ["Cohort", "Days", "Total CRPS (kWh)", "Peak CRPS (kWh)", "Total coverage (pp)"],
        rows,
        [0.165, 0.075, 0.27, 0.25, 0.24],
    )
    note(
        fig,
        0.258,
        "For cumulative energy and maximum half-hour import, negative CRPS differences favour historical paths. "
        "Coverage changes apply to the central 80% interval for cumulative energy. These paired estimates give every included site-window equal weight.",
    )
    note(
        fig,
        0.157,
        "The main cohort spans 13 occupied 28-day blocks. The mobility period spans three, below the four-block requirement for an interval. "
        "The workbook also reports a sensitivity analysis using disjoint end dates. A short test with overlapping windows has limited information about coverage across seasons.",
    )
    end(pdf, fig, 7)


def protocol(pdf, data):
    fig = page("Which findings can the cohorts support?", "Evaluation design and scope")
    support = data["Site support"].query("study == 'main'").set_index("lead")
    note(
        fig,
        0.85,
        "Each lead moves the issue, meter cutoff and required forecast length. A target-day score covers that day's local half-hours. "
        "A complete-window score covers all days from the first midnight after issue. The two designs answer different operational questions.",
    )
    subhead(fig, 0.754, "Elapsed time to scored half-hours")
    table(
        fig,
        [0.075, 0.624, 0.85, 0.098],
        ["Main schedule", "D1", "D2", "D3", "D7", "D14"],
        [
            ["Earliest (h)", *[f"{support.loc[h, 'min_hours']:g}" for h in LEADS]],
            ["Latest (h)", *[f"{support.loc[h, 'max_hours']:g}" for h in LEADS]],
        ],
        [0.26, 0.145, 0.145, 0.145, 0.145, 0.16],
    )
    subhead(fig, 0.567, "Training and forecast replay")
    note(
        fig,
        0.541,
        "Fitted models use main-cohort training dates from June 2023 and validation dates in April–May 2025. The mobility cohort trains from April 2024 and "
        "validates in October 2024. The trained models exclude target days that close after the first issue in the next split. Frozen foundation models "
        "use 672 half-hours of site history, ending at the last complete half-hour before issue. Historical meter receipt times are unavailable.",
    )
    subhead(fig, 0.412, "Scoring and model comparisons")
    note(
        fig,
        0.385,
        "The site score uses 13 quantiles from 5% to 95%, linearly interpolated with constant tails. Normalized MAE and CRPS divide by each site's "
        "mean import on scored half-hours, then average the site ratios. Coverage is the share of original readings within the predicted interval. "
        "Paired contrasts resample 14-day calendar blocks jointly across sites. The short mobility period provides few independent blocks.",
    )
    subhead(fig, 0.254, "What the spatial and operational results represent")
    note(
        fig,
        0.228,
        "Trust peaks aggregate participating sites on regular, fully observed days. Historical rank paths come only from pre-test outcomes that "
        "closed before the earliest 14-day test issue. Full-window planning covers individual sites. Overlap reduces the number of independent test windows. "
        "Both cohorts were selected for usable records and cover part of the English NHS estate. Twenty-three sites appear in both cohorts.",
    )
    note(
        fig,
        0.114,
        "The workbook includes the scores and contrasts for all tested models, residual subgroups, and support for each cohort. "
        "Its Contents sheet gives the paths to the complete trust-day and planning-window records.",
    )
    end(pdf, fig, 8)


def workbook(data, path):
    book = Workbook(write_only=True)
    contents = [
        ["Sheet", "What it contains"],
        [
            "Site scores",
            "Site-equal normalized MAE/CRPS (%), pooled coverage (%), residual quantiles (% of training mean) by group, model and lead.",
        ],
        [
            "Site paired contrasts",
            "Difference in percentage points with a 95% interval from joint 14-day calendar-block bootstrap.",
        ],
        [
            "Site-level scores",
            "Per-site normalized errors and interval coverage in percent on the common schedule.",
        ],
        [
            "Site support",
            "Matched original half-hours, site-days, dates and elapsed hours by issue lead.",
        ],
        [
            "Weather support",
            "Valid weather slots for each split, among site-days eligible at that issue; coverage is a fraction.",
        ],
        [
            "Trust scores",
            "Chronos-2 joint scenario estimates by pool and method; coverage is a fraction, normalized CRPS is a percent, timing is in hours.",
        ],
        [
            "Trust paired contrasts",
            "Joint-scenario method minus reference on identical complete group-days; units follow the metric.",
        ],
        ["Trust support", "Fixed groups, complete calibration/test days and calibration cutoff."],
        [
            "Historical trust peak",
            "Chronos-2 versus historical trust peak sizes and times from pre-test complete days on the same roster. Includes pooled and day-type-conditioned references.",
        ],
        [
            "Trust change with lead",
            "Change against D1 at equal trust weights, with 14-day and 28-day block sensitivity and explicit metric units.",
        ],
        [
            "Pair dependence",
            "Chronos-2 conditional co-misses and dependence summaries by site relationship and issue lead.",
        ],
        [
            "Planning scores",
            "Site-equal and site-window-weighted CRPS, 80% coverage (fraction), width and sample size for entire windows.",
        ],
        [
            "Planning support",
            "Complete eligible windows, overlapping pairs and disjoint window counts for each site.",
        ],
        [
            "Planning paired contrasts",
            "Historical paths minus independent half-hours, weighted by site-window. All dates in 28-day blocks plus a disjoint end-date sensitivity.",
        ],
        [
            "Trust-day detail",
            "code/reports/hospital_forecast/{main,mobility}/horizons/trust_days.csv",
        ],
        [
            "Planning-window detail",
            "code/reports/hospital_forecast/{main,mobility}/horizons/planning_days.csv",
        ],
        *[[key, val] for key, val in SOURCES.items()],
    ]
    for title, rows, columns in [
        ("Contents", iter(contents[1:]), contents[0]),
        *[
            (name, frame.itertuples(index=False, name=None), list(frame.columns))
            for name, frame in data.items()
        ],
    ]:
        ws = book.create_sheet(title)
        ws.freeze_panes = "B2"
        if title == "Contents":
            ws.column_dimensions["A"].width = 27
            ws.column_dimensions["B"].width = 135
        else:
            for i, column in enumerate(columns, 1):
                wide = {
                    "group": 47,
                    "trust": 47,
                    "model": 25,
                    "method": 27,
                    "reference_model": 24,
                    "condition": 29,
                    "metric": 26,
                }
                ws.column_dimensions[get_column_letter(i)].width = max(
                    13, len(column) + 2, wide.get(column, 0)
                )
            ws.auto_filter.ref = f"A1:{get_column_letter(len(columns))}{len(data[title]) + 1}"
        heads = []
        for h in columns:
            c = WriteOnlyCell(ws, value=h)
            c.fill = PatternFill("solid", fgColor="193749")
            c.font = Font(name="Calibri", bold=True, color="FFFFFF")
            heads.append(c)
        ws.append(heads)
        for items in rows:
            ws.append([None if pd.isna(item) else item for item in items])
    book.save(path)


def run():
    export_dir = study_report_dir("hospital_forecast")
    data = tables()
    plt.rcParams.update(
        {
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.labelcolor": INK,
            "ytick.color": GREY,
            "xtick.color": GREY,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "pdf.fonttype": 42,
        }
    )
    report = export_dir / "horizon_report.pdf"
    temp = report.with_suffix(".tmp.pdf")
    with PdfPages(
        temp, metadata={"Title": "Hospital electricity import at longer forecast horizons"}
    ) as pdf:
        for i, study in enumerate(STUDIES, 1):
            compare_page(pdf, data, study, i)
        residuals(pdf, data)
        covariates(pdf, data)
        trust_page(pdf, data)
        planning_page(pdf, data)
        precision(pdf, data)
        protocol(pdf, data)
    os.replace(temp, report)
    dest = export_dir / "horizon_results.xlsx"
    temp = dest.with_suffix(".tmp.xlsx")
    workbook(data, temp)
    os.replace(temp, dest)


if __name__ == "__main__":
    run()
