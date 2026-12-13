"""Write the hospital forecast dependence study and the accompanying results workbook."""

from textwrap import fill

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from design import OUT
from extended_report import BLUE, GREY, INK, RED, TEAL, end, page, paragraph, table
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from sense_energy.config import study_report_dir

STUDIES = {"main": "Main", "mobility": "Mobility"}
MODELS = {
    "chronos2_load": "Chronos-2",
    "t0gamma_load": "T0-gamma",
    "timestral_load": "Timestral",
}
REFERENCES = [
    (
        "Ben Taieb, Taylor & Hyndman. Hierarchical probabilistic forecasting of electricity "
        "demand with smart meter data. Journal of the American Statistical Association.",
        "https://doi.org/10.1080/01621459.2020.1736081",
        "Empirical copulas for coherent forecasts at multiple aggregation levels in a UK electricity hierarchy.",
    ),
    (
        "Clark et al. The Schaake shuffle. Journal of Hydrometeorology, 2004.",
        "https://pubs.usgs.gov/publication/70027101",
        "Historical rank templates for coupling marginal ensembles across space and time.",
    ),
    (
        "Demarta & McNeil. The t copula and related copulas. International Statistical Review, 2005.",
        "https://doi.org/10.1111/j.1751-5823.2005.tb00254.x",
        "Properties of the Student-t copula in joint extremes.",
    ),
    (
        "Scheuerer & Hamill. Variogram-based proper scoring rules for probabilistic forecasts of "
        "multivariate quantities. Monthly Weather Review, 2015.",
        "https://doi.org/10.1175/MWR-D-14-00269.1",
        "A proper score sensitive to errors in the forecast dependence structure.",
    ),
]


def heading(fig, y, message):
    fig.text(0.075, y, message, fontsize=14, fontweight="bold", color=INK)


def caption(fig, y, message):
    fig.text(0.075, y, fill(message, 115), va="top", fontsize=9.0, color=GREY, linespacing=1.35)


def dependence_page(pdf, pair_summary):
    fig = page("Which sites miss together?", "Observed dependence in Chronos-2 forecasts")
    keep = pair_summary.query("split == 'heldout' and condition == 'clock'").set_index(
        ["study", "group"]
    )
    keys = [
        "same trust",
        "different trusts",
        "under 25 km",
        "100 km or more",
        "top-four training load neighbour",
        "other training load pairs",
    ]
    labels = [
        "Same trust",
        "Different trusts",
        "Under 25 km",
        "100 km or more",
        "Top-four load neighbour",
        "Other load pairs",
    ]
    neighbour = keep.loc[("main", keys[4])]
    other = keep.loc[("main", keys[5])]
    paragraph(
        fig,
        0.853,
        f"In the main cohort, top-four neighbours selected from training load patterns "
        f"had a median surprise correlation of {neighbour.median_clock_rank_rho:.2f}, compared "
        f"with {other.median_clock_rank_rho:.2f} for the other pairs. When one neighbour exceeded "
        f"its 90th percentile, the other also exceeded its forecast {neighbour.upper_conditional_pct:.1f}% "
        f"of the time. The independence reference was {neighbour.upper_independent_pct:.1f}%.",
        size=10.4,
    )
    h = np.arange(len(keys))[::-1]
    ax = fig.add_axes([0.29, 0.55, 0.61, 0.19])
    for offset, (study, color) in zip(
        [0.12, -0.12], [("main", BLUE), ("mobility", TEAL)], strict=True
    ):
        ax.scatter(
            keep.loc[study].reindex(keys).median_clock_rank_rho,
            h + offset,
            color=color,
            label=STUDIES[study],
            s=40,
        )
    ax.axvline(0, color=GREY, linewidth=0.7)
    ax.set_yticks(h, labels)
    ax.set_xlabel("Median within-clock rank correlation of forecast surprises")
    ax.grid(axis="x", alpha=0.17)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.04), ncol=2, frameon=False)
    caption(
        fig,
        0.495,
        "Correlations compare forecasts and original readings at matching clocks and leads. "
        "A positive value means that an unusually high reading at one hospital tends to coincide "
        "with an unusually high reading, relative to its own forecast, at another. Groups overlap.",
    )
    heading(fig, 0.39, "How often did a second site miss in the same direction?")
    rows = []
    for study in STUDIES:
        for group in keys[:2]:
            r = keep.loc[(study, group)]
            rows.append(
                [
                    STUDIES[study] + " · " + group,
                    f"{r.upper_conditional_pct:.1f}",
                    f"{r.upper_independent_pct:.1f}",
                    f"{r.lower_conditional_pct:.1f}",
                    f"{r.lower_independent_pct:.1f}",
                ]
            )
    table(
        fig,
        [0.075, 0.185, 0.85, 0.155],
        [
            "Site pair",
            "Above q90\nobserved (%)",
            "Above q90\nindep. (%)",
            "Below q10\nobserved (%)",
            "Below q10\nindep. (%)",
        ],
        rows,
        [0.30, 0.18, 0.17, 0.18, 0.17],
    )
    caption(
        fig,
        0.15,
        "Each entry conditions on one site crossing its own threshold. The independence "
        "reference preserves each pair’s observed, clock-specific miss frequencies. These are "
        "finite-threshold probabilities. Each site pair can contribute to multiple categories.",
    )
    end(pdf, fig, 2)


def matrix_page(pdf, pair_rows, lookup):
    fig = page("A map of shared forecast errors", "Hospital pairs in the main cohort")
    roster = (
        lookup.loc[lookup.study.eq("main")].sort_values("matrix_position").reset_index(drop=True)
    )
    by_code = pd.Series(roster.index, index=roster.site)
    heldout = pair_rows.query("study=='main' and condition=='clock' and split=='heldout'").copy()
    a = heldout.site_a.map(by_code).to_numpy(int)
    b = heldout.site_b.map(by_code).to_numpy(int)
    mat = np.full((len(roster), len(roster)), np.nan)
    mat[a, b] = mat[b, a] = heldout.clock_rank_correlation
    p10, median, p90 = heldout.clock_rank_correlation.quantile([0.1, 0.5, 0.9])
    paragraph(
        fig,
        0.852,
        f"The {len(heldout):,} site pairs are ordered by trust, then by site code. "
        f"The median held-out rank correlation was {median:.2f}. The middle 80% of pairs ranged "
        f"from {p10:.2f} to {p90:.2f}. Lines mark trust boundaries. Matrix positions map to "
        "site names and codes in the workbook.",
        size=10.4,
    )
    ax = fig.add_axes([0.14, 0.315, 0.59, 0.448])
    cmap = matplotlib.colormaps["RdBu_r"].copy()
    cmap.set_bad("#d7dde1")
    im = ax.imshow(
        np.ma.masked_invalid(mat), vmin=-0.4, vmax=0.4, cmap=cmap, interpolation="nearest"
    )
    cells = (
        roster.organisation_name.ne(roster.organisation_name.shift()).to_numpy().nonzero()[0][1:]
        - 0.5
    )
    for where in cells:
        ax.axhline(where, color=INK, lw=0.38, alpha=0.72)
        ax.axvline(where, color=INK, lw=0.38, alpha=0.72)
    ticks = [0, 9, 19, 29, 39, 49, 59, 69, 76]
    ax.set_xticks(ticks, [str(i + 1) for i in ticks])
    ax.set_yticks(ticks, [str(i + 1) for i in ticks])
    ax.set_xlabel("Hospital position")
    ax.set_ylabel("Hospital position")
    cb = fig.colorbar(
        im, cax=fig.add_axes([0.765, 0.397, 0.018, 0.30]), ticks=[-0.4, -0.2, 0, 0.2, 0.4]
    )
    cb.set_label("Within-clock rank correlation")
    fig.text(0.717, 0.328, "Grey diagonal\nmarks the same site.", color=GREY, fontsize=8.6)
    cal = pair_rows.query("study=='main' and condition=='clock' and split=='calibration'")
    examples = cal.nlargest(3, "clock_rank_correlation").merge(
        heldout, on=["site_a", "site_b"], suffixes=("_cal", "_test"), validate="one_to_one"
    )
    heading(fig, 0.244, "Did the leading calibration pairs persist?")
    rows = [
        [
            r.site_a + " / " + r.site_b,
            str(int(by_code[r.site_a]) + 1) + " / " + str(int(by_code[r.site_b]) + 1),
            str(round(r.distance_km_test)),
            f"{r.clock_rank_correlation_cal:.2f}",
            f"{r.clock_rank_correlation_test:.2f}",
        ]
        for r in examples.itertuples()
    ]
    table(
        fig,
        [0.075, 0.114, 0.85, 0.105],
        ["Site codes", "Positions", "Distance (km)", "Calibration", "Held out"],
        rows,
        [0.27, 0.16, 0.17, 0.2, 0.2],
    )
    caption(
        fig,
        0.087,
        "These three pairs ranked highest on the first 12 scheduled dates. The heatmap uses 57 subsequent dates.",
    )
    end(pdf, fig, 3)


def tail_page(pdf, tails, reliability, contrasts):
    fig = page(
        "Can the models predict joint extremes?",
        "Joint threshold events in multi-site trusts",
    )
    paragraph(
        fig,
        0.851,
        "For every trust and half-hour we asked whether at least two participating hospitals "
        "would simultaneously exceed their own 90th percentiles, or fall below their own 10th "
        "percentiles. The Brier score averages squared probability error. Smaller values indicate "
        "a better probability forecast.",
        size=10.5,
    )
    main = select_summary(tails, "main")
    ref = main.loc["empirical"]
    rows = [
        [
            "Observed frequency",
            f"{ref.upper_observed * 100:.1f}",
            f"{ref.lower_observed * 100:.1f}",
            "—",
            "—",
        ],
        [
            "Exact independent sites",
            f"{ref.upper_independent * 100:.1f}",
            f"{ref.lower_independent * 100:.1f}",
            f"{ref.upper_exact_brier:.4f}",
            f"{ref.lower_exact_brier:.4f}",
        ],
    ]
    for m in FAMILIES:
        z = main.loc[m]
        rows.append(
            [
                METHODS[m],
                f"{100 * z.upper_probability:.1f}",
                f"{100 * z.lower_probability:.1f}",
                f"{z.upper_brier:.4f}",
                f"{z.lower_brier:.4f}",
            ]
        )
    table(
        fig,
        [0.075, 0.591, 0.85, 0.147],
        ["Main · Chronos-2", "Upper event (%)", "Lower event (%)", "Upper Brier", "Lower Brier"],
        rows,
        [0.33, 0.17, 0.17, 0.165, 0.165],
    )
    results = contrasts.query(
        "pool=='trust' and study=='main' and model=='chronos2_load' and method=='empirical' and reference=='exact_independence'"
    ).set_index("metric")
    upper = results.loc["upper_brier"]
    lower = results.loc["lower_brier"]
    caption(
        fig,
        0.561,
        "Historical ranks changed upper-event Brier by "
        f"{upper.change:+.5f} (95% interval {upper.lo:+.5f} to {upper.hi:+.5f}) versus exact "
        f"independence. Lower-event Brier worsened by {lower.change:+.5f} "
        f"({lower.lo:+.5f} to {lower.hi:+.5f}). The exact reference uses the same discrete site margins.",
    )
    sel = reliability.query(
        "study=='main' and pool=='trust' and model=='chronos2_load' and equal_group_case_fraction>=0.01"
    )
    heading(fig, 0.462, "Reliability conditional on the assigned probability")
    for j, (tail, label) in enumerate(
        [("upper", "Two or more high"), ("lower", "Two or more low")]
    ):
        ax = fig.add_axes([0.16 + j * 0.405, 0.172, 0.31, 0.215])
        ax.plot([0, 1], [0, 1], color=GREY, linewidth=0.8, ls="--")
        for family, col in zip(FAMILIES, [BLUE, RED, TEAL], strict=True):
            z = sel.loc[sel.method.eq(family) & sel["tail"].eq(tail)].sort_values(
                "mean_probability"
            )
            ax.plot(
                z.mean_probability,
                z.observed_frequency,
                marker="o",
                ms=3,
                lw=0.8,
                color=col,
                label=FAMILIES[family],
            )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Forecast probability")
        if j == 0:
            ax.set_ylabel("Observed frequency")
        ax.set_title(label, fontsize=11, loc="left")
        ax.grid(alpha=0.13)
    handles = [
        Line2D([0], [0], color=c, marker="o", lw=1, label=FAMILIES[n])
        for n, c in zip(FAMILIES, [BLUE, RED, TEAL], strict=True)
    ]
    fig.legend(
        handles=handles,
        loc="center right",
        bbox_to_anchor=(0.91, 0.413),
        ncol=3,
        frameon=False,
        fontsize=8.5,
    )
    caption(
        fig,
        0.11,
        "Points are probability bins containing at least 1% of equally weighted trust exposure. "
        "The diagonal marks calibration. Positive upper-tail associations can coexist with small "
        "changes in event scores. The workbook gives paired contrasts for both cohorts.",
    )
    end(pdf, fig, 6)


def workbook(tables, descriptions):
    export_dir = study_report_dir("hospital_forecast")
    sources = pd.DataFrame(REFERENCES, columns=["Publication", "Source", "Application"])
    guide = pd.DataFrame(
        [(label, desc) for label, desc in descriptions.items()], columns=["Worksheet", "Contents"]
    )
    with pd.ExcelWriter(export_dir / "copula_results.xlsx", engine="openpyxl") as writer:
        to_write = {"Read me": guide, **tables, "Literature": sources}
        for name, df in to_write.items():
            df.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes = "B2"
            sheet.auto_filter.ref = sheet.dimensions
            for cell in sheet[1]:
                cell.font = Font(color="FFFFFF", bold=True, size=10)
                cell.fill = PatternFill("solid", fgColor="193749")
                cell.alignment = Alignment(vertical="center", wrap_text=True)
            sheet.row_dimensions[1].height = 29
            for i, col in enumerate(df.columns, 1):
                sample = df[col].dropna().astype(str).head(80).str.len()
                width = max(len(col) + 2, sample.quantile(0.9) + 2 if len(sample) else 12)
                sheet.column_dimensions[get_column_letter(i)].width = min(max(width, 12), 46)
            if name in ["Read me", "Literature"]:
                for row in sheet.iter_rows(min_row=2):
                    for cell in row:
                        cell.alignment = Alignment(vertical="center", wrap_text=True)
                    sheet.row_dimensions[row[0].row].height = 44
                sheet.column_dimensions["B"].width = 95 if name == "Read me" else 60
            if name == "Literature":
                for cell in sheet["B"][1:]:
                    cell.hyperlink = cell.value
                    cell.style = "Hyperlink"


def comparison_context(fig, y):
    heading(fig, y, "What changes when the copula changes?")
    paragraph(
        fig,
        y - 0.035,
        "Every hospital supplies a forecast distribution for each half-hour. "
        "A scenario draws one value from every distribution. The copula determines which draws "
        "occur together across hospitals and time. Summing the sites within each scenario gives a "
        "trust trajectory. Taking its largest half-hour gives a coincident peak and the time it "
        "first occurs.",
        size=10.4,
    )


METHODS = {
    "iid": "Independent half-hours and sites",
    "gaussian_time": "Gaussian · independent sites",
    "gaussian": "Gaussian · joint sites",
    "student_time": "Student-t · independent sites",
    "student": "Student-t · joint sites",
    "empirical_time": "Historical ranks · independent sites",
    "empirical": "Historical ranks · joint sites",
}
FAMILIES = {"gaussian": "Gaussian", "student": "Student-t", "empirical": "Historical ranks"}


def select_summary(summary, study, model="chronos2_load", pool="trust"):
    return summary.loc[
        summary.study.eq(study) & summary.model.eq(model) & summary.pool.eq(pool)
    ].set_index("method")


def study_page(pdf, summary):
    fig = page(
        "Do hospitals draw power together?",
        "Joint day-ahead forecasts of hospital electricity import",
    )
    main = select_summary(summary, "main")
    ref = main.loc["gaussian_time"]
    joint = main.loc["empirical"]
    time = main.loc["empirical_time"]
    paragraph(
        fig,
        0.854,
        f"At 16:30 local time we forecast the next day’s half-hour import at 77 English clinical "
        f"sites, June 2025 to May 2026. Linking fixed Chronos-2 site distributions produced 64 "
        f"possible trajectories. {int(ref.groups)} multi-site trusts had complete records on "
        f"{int(ref.group_days):,} trust-days. Each trust receives equal weight.",
        size=11,
    )
    heading(fig, 0.737, "Accuracy of the trust’s half-hour total")
    rows = []
    for method, name in METHODS.items():
        v = main.loc[method]
        rows.append(
            [
                name,
                f"{v.aggregate_ncrps:.2f}",
                f"{v.aggregate_coverage80 * 100:.1f}",
                f"{v.aggregate_width80_kwh:.1f}",
                f"{v.aggregate_crps_kwh:.1f}",
            ]
        )
    table(
        fig,
        [0.075, 0.461, 0.85, 0.247],
        [
            "Chronos-2 scenarios",
            "Normalized\nCRPS (%)",
            "80% interval\ncoverage (%)",
            "80% width\n(kWh)",
            "CRPS\n(kWh)",
        ],
        rows,
        [0.40, 0.15, 0.17, 0.15, 0.13],
    )
    caption(
        fig,
        0.438,
        "CRPS scores the forecast distribution against the measured total. Smaller scores are "
        "better. Normalized CRPS divides each trust’s score by the sum of its sites’ mean half-hour "
        "training loads. Coverage ideally matches its stated percentage.",
    )
    ax = fig.add_axes([0.16, 0.135, 0.74, 0.205])
    x = np.arange(3)
    for i, (method, name, color, marker) in enumerate(
        [
            ("iid", "Independent", GREY, "x"),
            ("gaussian", "Gaussian", BLUE, "o"),
            ("student", "Student-t", RED, "^"),
            ("empirical", "Historical ranks", TEAL, "s"),
        ]
    ):
        observed = [
            main.loc[method, f"aggregate_coverage{level}"] * 100 - level for level in [50, 80, 90]
        ]
        ax.plot(
            x + (i - 1.5) * 0.045, observed, marker=marker, linewidth=1.1, color=color, label=name
        )
    ax.set_xticks(x, ["50%", "80%", "90%"])
    ax.axhline(0, color=GREY, linewidth=0.8, ls="--")
    ax.set(xlabel="Nominal trust interval", ylabel="Coverage minus nominal\n(percentage points)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 0.975), ncol=4, frameon=False, fontsize=8.5)
    ax.grid(axis="y", alpha=0.17)
    caption(
        fig,
        0.079,
        f"Historical coupling raised 80% coverage from {100 * time.aggregate_coverage80:.1f}% "
        f"to {100 * joint.aggregate_coverage80:.1f}%, with a change of "
        f"{joint.aggregate_ncrps - time.aggregate_ncrps:+.2f} points in normalized CRPS.",
    )
    end(pdf, fig, 1)


def paired_row(paired, study, model, method, metric):
    idx = (study, model, "trust", method, method + "_time", metric)
    return paired.loc[idx]


def peaks_page(pdf, summary, paired):
    fig = page(
        "How predictable is the coincident peak?", "Daily maximum and timing of trust-level import"
    )
    paragraph(
        fig,
        0.85,
        "The daily peak is the largest half-hour total across the trust’s participating "
        "sites. We score each scenario’s maximum against the observed maximum. Timing error uses "
        "the absolute distance from the median scenario peak time to the first observed maximum.",
        size=10.6,
    )
    y = np.arange(3)[::-1]
    fig.text(
        0.075,
        0.74,
        "Effect of linking sites on normalized CRPS",
        fontsize=14,
        fontweight="bold",
        color=INK,
    )
    for j, (metric, title) in enumerate(
        [("aggregate_ncrps", "Half-hour total"), ("peak_ncrps", "Daily peak")]
    ):
        ax = fig.add_axes([0.20 + j * 0.385, 0.48, 0.30, 0.215])
        ax.axvline(0, color=GREY, linewidth=0.8, ls="--")
        for study, color, dy in [("main", BLUE, 0.11), ("mobility", TEAL, -0.11)]:
            for i, method in enumerate(FAMILIES):
                v = paired_row(paired, study, "chronos2_load", method, metric)
                if pd.notna(v.lo) and pd.notna(v.hi):
                    ax.plot([v.lo, v.hi], [y[i] + dy, y[i] + dy], color=color, lw=1)
                ax.scatter(v.change, y[i] + dy, color=color, s=28)
        ax.set_yticks(y, list(FAMILIES.values()) if not j else [""] * 3)
        ax.set_ylim(-0.5, 2.5)
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("Change (percentage points)")
        ax.grid(axis="x", alpha=0.16)
    handles = [
        Line2D([0], [0], color=c, marker="o", lw=1, label=name)
        for name, c in [("Main", BLUE), ("Mobility", TEAL)]
    ]
    fig.legend(
        handles=handles,
        loc="center right",
        bbox_to_anchor=(0.92, 0.745),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    caption(
        fig,
        0.425,
        "Each point compares a joint site model with its own temporal-only control on identical "
        "trust-days. Negative values favour modelling dependence between sites. Lines give 95% paired "
        "14-day block bootstrap intervals over dates where estimable. All points use Chronos-2 marginal forecasts.",
    )
    heading(fig, 0.317, "Peak forecast accuracy in the main cohort")
    main = select_summary(summary, "main")
    table(
        fig,
        [0.075, 0.109, 0.85, 0.18],
        [
            "Scenario model",
            "Peak CRPS\n(kWh)",
            "80% peak\ncoverage (%)",
            "Timing error\n(hours)",
            "Timing CRPS\n(hours)",
        ],
        [
            [
                METHODS[m],
                f"{main.loc[m, 'peak_crps_kwh']:.1f}",
                f"{main.loc[m, 'peak_coverage80'] * 100:.1f}",
                f"{main.loc[m, 'peak_timing_mae_h']:.2f}",
                f"{main.loc[m, 'peak_timing_crps_h']:.2f}",
            ]
            for m in ["iid", "gaussian_time", "gaussian", "student", "empirical_time", "empirical"]
        ],
        [0.40, 0.14, 0.16, 0.15, 0.15],
    )
    end(pdf, fig, 4)


def portability_page(pdf, summary):
    fig = page(
        "How far do the results travel?", "Forecast models, cohorts and complete-day support"
    )
    paragraph(
        fig,
        0.852,
        "The second cohort comprises 31 sites with linked mobility records, November–December 2024. The "
        "table compares a Gaussian copula across sites with independent sites under the same "
        "model’s temporal dependence. Negative score changes favour the joint site model.",
        size=10.8,
    )
    rows = []
    for study in STUDIES:
        for model in MODELS:
            z = select_summary(summary, study, model)
            v = z.loc["gaussian"]
            c = z.loc["gaussian_time"]
            rows.append(
                [
                    STUDIES[study] + " · " + MODELS[model],
                    f"{v.aggregate_ncrps - c.aggregate_ncrps:+.2f}",
                    f"{v.peak_ncrps - c.peak_ncrps:+.2f}",
                    f"{(v.aggregate_coverage80 - c.aggregate_coverage80) * 100:+.1f}",
                    f"{1e4 * (v.variogram_score - c.variogram_score):+.2f}",
                ]
            )
    table(
        fig,
        [0.075, 0.575, 0.85, 0.177],
        [
            "Cohort and marginals",
            "Total CRPS\n(points)",
            "Peak CRPS\n(points)",
            "80% coverage\n(points)",
            "Variogram change\n(× 10⁻⁴)",
        ],
        rows,
        [0.33, 0.16, 0.16, 0.18, 0.17],
    )
    caption(
        fig,
        0.545,
        "The order-0.5 variogram score compares the predicted and observed between-site "
        "differences after normalizing each site by its training mean. Smaller values are better. "
        "The workbook also includes the multivariate energy score.",
    )
    heading(fig, 0.44, "Which parts of the estate could be scored?")
    rows = []
    for study in STUDIES:
        for pool, label in [
            ("trust", "Multi-site trusts"),
            ("cross_trust", "One site per trust"),
            ("full_panel", "Whole study panel"),
        ]:
            z = select_summary(summary, study, pool=pool)
            if not z.empty:
                v = z.loc["gaussian"]
                rows.append(
                    [
                        STUDIES[study] + " · " + label,
                        str(int(v.groups)),
                        str(int(v.dates)),
                        f"{int(v.group_days):,}",
                    ]
                )
            else:
                rows.append([STUDIES[study] + " · " + label, "0", "0", "0"])
    table(
        fig,
        [0.075, 0.214, 0.85, 0.186],
        ["Cohort and portfolio", "Groups", "Distinct dates", "Group-days"],
        rows,
        [0.48, 0.15, 0.18, 0.19],
    )
    caption(
        fig,
        0.178,
        "A complete day has original readings for every participating site at every target "
        "half-hour. The one-site-per-trust portfolio selects sites by pre-test completeness. Whole-panel "
        "figures use the sparse dates with complete test data. These portfolios describe the study "
        "rosters. National hospital consumption requires a representative population.",
    )
    m = select_summary(summary, "main", pool="cross_trust")
    paragraph(
        fig,
        0.102,
        f"In the 18-site cross-trust portfolio, linking historical ranks moved 80% coverage "
        f"from {100 * m.loc['empirical_time', 'aggregate_coverage80']:.1f}% to "
        f"{100 * m.loc['empirical', 'aggregate_coverage80']:.1f}% over {int(m.loc['empirical', 'dates'])} complete dates.",
        size=9.7,
    )
    end(pdf, fig, 5)


def sensitivity_page(pdf, summary, repeat):
    fig = page("Does ensemble size change the finding?", "Sensitivity to Monte Carlo sampling")
    paragraph(
        fig,
        0.852,
        "We repeated the Chronos-2 experiment with 128 scenario paths and a second "
        "random seed. Site distributions, pre-test dependence fits and scored trust-days were "
        "held fixed. Each number below is a paired difference between joint sites and the "
        "corresponding independent-site control.",
        size=10.7,
    )
    rows = []
    for study in STUDIES:
        first = select_summary(summary, study)
        second = select_summary(repeat, study)
        for family, label in FAMILIES.items():
            ref = family + "_time"
            rows.append(
                [
                    STUDIES[study] + " · " + label,
                    f"{first.loc[family, 'aggregate_ncrps'] - first.loc[ref, 'aggregate_ncrps']:+.3f}",
                    f"{second.loc[family, 'aggregate_ncrps'] - second.loc[ref, 'aggregate_ncrps']:+.3f}",
                    f"{first.loc[family, 'peak_ncrps'] - first.loc[ref, 'peak_ncrps']:+.3f}",
                    f"{second.loc[family, 'peak_ncrps'] - second.loc[ref, 'peak_ncrps']:+.3f}",
                ]
            )
    table(
        fig,
        [0.075, 0.545, 0.85, 0.205],
        [
            "Model pairing",
            "Total CRPS\n64 draws",
            "Total CRPS\n128 draws",
            "Peak CRPS\n64 draws",
            "Peak CRPS\n128 draws",
        ],
        rows,
        [0.33, 0.17, 0.17, 0.165, 0.165],
    )
    caption(
        fig,
        0.512,
        "All score changes are percentage points of normalized CRPS. Negative changes "
        "denote improved forecasts when sites are linked. The repeat changes both ensemble size "
        "and random seed. Variation across two runs describes sensitivity to sampling.",
    )
    heading(fig, 0.407, "The larger change comes from preserving the load trajectory")
    m = select_summary(summary, "main")
    c = select_summary(summary, "mobility")
    paragraph(
        fig,
        0.368,
        f"With independently sampled half-hours, normalized peak CRPS was "
        f"{m.loc['iid', 'peak_ncrps']:.1f}% in the main cohort. Preserving within-hospital "
        f"trajectories with historical ranks brought it to {m.loc['empirical_time', 'peak_ncrps']:.1f}%. "
        f"Joining the sites brought it to {m.loc['empirical', 'peak_ncrps']:.1f}%. "
        f"The same three scores in the mobility cohort were {c.loc['iid', 'peak_ncrps']:.1f}%, "
        f"{c.loc['empirical_time', 'peak_ncrps']:.1f}% and {c.loc['empirical', 'peak_ncrps']:.1f}%.",
        size=10.7,
    )
    paragraph(
        fig,
        0.22,
        "A next-day trust peak depends on which half-hours and which hospitals run high "
        "together. Independent sampling across half-hours repeatedly gives each hospital a fresh "
        "chance to take an extreme draw. A coupled trajectory retains the persistence of forecast "
        "surprises seen in past hospital days.",
        size=10.7,
    )
    end(pdf, fig, 7)


def design_page(pdf):
    fig = page("Design and interpretation", "Reproducibility and primary literature")
    comparison_context(fig, 0.842)
    heading(fig, 0.68, "Estimating the joint scenarios")
    paragraph(
        fig,
        0.647,
        "Each model supplied 100 pre-test forecast dates. Of these, 98 main-cohort dates and 99 "
        "mobility dates had 48 slots. We ranked errors relative to predicted spread within site and "
        "half-hour. Gaussian and Student-t copulas used separate time and site correlation matrices "
        "with 10% shrinkage. Student-t used four degrees of freedom. Historical ranks used synchronous, "
        "complete group-days. All methods shared a 64-member grid from the same 13 site quantiles.",
        size=10.1,
    )
    paragraph(
        fig,
        0.503,
        "A temporal-only control independently permutes complete scenario paths across "
        "ensemble members for each site. This preserves the site’s within-day path and its marginal "
        "forecast. Each site’s outer quantiles bound the generated values, so severe import peaks "
        "beyond those endpoints are difficult to represent.",
        size=10.1,
    )
    heading(fig, 0.384, "Evaluation")
    paragraph(
        fig,
        0.35,
        "We score regular, complete 48-half-hour test days with equal trust weight. "
        "The pairwise descriptive check uses 57 subsequent main-cohort and 48 mobility-cohort dates "
        "after a 12-date calibration period. It has a different date and site denominator "
        "from the scenario evaluation. Conditional co-misses describe association among readings "
        "after forecasting. Uneven case mix and shared weather can contribute to that association.",
        size=10.1,
    )
    caption(fig, 0.225, "Primary sources. The workbook contains full titles and source links.")
    for i, (_, url, _) in enumerate(REFERENCES):
        short = [
            "Ben Taieb, Taylor & Hyndman · hierarchical electricity forecasting",
            "Clark et al. · historical rank shuffling",
            "Demarta & McNeil · tail dependence in the Student-t copula",
            "Scheuerer & Hamill · variogram scores",
        ][i]
        fig.text(0.075, 0.193 - i * 0.032, short, fontsize=9.5, color=BLUE, url=url)
    end(pdf, fig, 8)


def read_tables():
    files = {
        "Scenario scores": "summary",
        "Paired contrasts": "paired",
        "Complete-day support": "support",
        "Trust-day scores": "days",
        "Pair dependence": "pairs_summary",
        "Pair stability": "pairs_stability",
        "Site pairs": "pairs",
        "Joint tail scores": "tail_summary",
        "Joint tail contrasts": "tail_paired",
        "Joint tail reliability": "tail_reliability",
        "Joint tails by group": "tail_groups",
    }
    tables = {}
    for sheet, stem in files.items():
        frames = []
        for study in STUDIES:
            frame = pd.read_csv(OUT / study / f"copula_{stem}.csv")
            if "study" not in frame:
                frame.insert(0, "study", study)
            if not frame.study.eq(study).all():
                raise ValueError(f"Incorrect cohort in {stem}")
            frames.append(frame)
        tables[sheet] = pd.concat(frames, ignore_index=True)
    for sheet, stem in [("128-draw scores", "summary"), ("128-draw contrasts", "paired")]:
        frames = []
        for study in STUDIES:
            frame = pd.read_csv(OUT / study / "copula_sensitivity" / f"copula_{stem}.csv")
            frame["study"] = study
            frames.append(frame)
        tables[sheet] = pd.concat(frames, ignore_index=True)
    lookup = []
    for study in STUDIES:
        roster = (
            pd.read_csv(OUT / study / "roster.csv")
            .sort_values(["organisation_name", "site"])
            .reset_index(drop=True)
        )
        roster.insert(0, "matrix_position", np.arange(1, len(roster) + 1))
        roster.insert(0, "study", study)
        lookup.append(roster)
    tables["Hospital lookup"] = pd.concat(lookup, ignore_index=True)
    days = tables["Trust-day scores"]
    group_cols = ["study", "pool", "group", "sites", "model", "method"]
    scores = [key for key in days.select_dtypes(include="number").columns if key not in group_cols]
    by = days.groupby(group_cols, observed=True)
    tables["Scores by trust or portfolio"] = (
        by[scores].mean().join(by.size().rename("complete_days")).reset_index()
    )
    return tables


def run():
    export_dir = study_report_dir("hospital_forecast")
    tables = read_tables()
    summary = tables["Scenario scores"]
    paired = tables["Paired contrasts"].set_index(
        ["study", "model", "pool", "method", "reference", "metric"]
    )
    plt.rcParams.update(
        {
            "axes.spines.right": False,
            "axes.spines.top": False,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelcolor": INK,
            "xtick.color": GREY,
            "ytick.color": GREY,
        }
    )
    with PdfPages(
        export_dir / "copula_report.pdf",
        metadata={"Title": "Joint day-ahead forecasts of hospital electricity import"},
    ) as pdf:
        study_page(pdf, summary)
        dependence_page(pdf, tables["Pair dependence"])
        matrix_page(pdf, tables["Site pairs"], tables["Hospital lookup"])
        peaks_page(pdf, summary, paired)
        portability_page(pdf, summary)
        tail_page(
            pdf,
            tables["Joint tail scores"],
            tables["Joint tail reliability"],
            tables["Joint tail contrasts"],
        )
        sensitivity_page(pdf, summary, tables["128-draw scores"])
        design_page(pdf)
    descriptions = {
        "Scenario scores": "Equal-group comparisons across available complete test days. Native aggregate and peak coverage are fractions. Normalized CRPS is a percentage of the summed training mean.",
        "Paired contrasts": "Matched change (method minus reference) in each metric. Date-block bootstrap lower and upper limits accompany contrasts with sufficient dates.",
        "Complete-day support": "Fixed participating sites and available pre-test calibration days and complete scheduled test days.",
        "Trust-day scores": "One row per fixed group, forecast model, scenario method and complete day. Each row scores the same observed trajectory across methods.",
        "Pair dependence": "Chronos-2 forecast surprises, summarized across pairs. Marginal-adjusted independence and observed upper/lower co-misses are percentages.",
        "Pair stability": "Stability of clock-adjusted forecast-surprise dependence across calibration and held-out periods.",
        "Site pairs": "Site-pair-level diagnostic values and counts for supported pairs. Lower and upper threshold co-misses describe conditional associations.",
        "128-draw scores": "Chronos-2 repeat with 128 ensemble members and an independent seed.",
        "128-draw contrasts": "Paired score changes from the 128-member Chronos-2 repeat.",
        "Joint tail scores": "Frequency, mean forecast probability and Brier score for at least two concurrent decile misses within each trust, with an exact independent-site reference. Probabilities are fractions.",
        "Joint tail contrasts": "Matched Brier score contrasts, including comparisons with analytical independence, on identical events.",
        "Joint tail reliability": "Binned probabilities and observed event frequencies with equal trust weights before conditioning on forecast-probability bins.",
        "Joint tails by group": "Trust- and portfolio-specific joint miss probabilities and Brier scores.",
        "Hospital lookup": "Main-cohort matrix positions, site codes, names and trust names. The same ordering rule is also supplied for the mobility cohort.",
        "Scores by trust or portfolio": "Mean score for each trust or study portfolio on matched complete dates, with scored day count.",
        "Literature": "Primary methods papers and links.",
    }
    workbook(tables, descriptions)


if __name__ == "__main__":
    run()
