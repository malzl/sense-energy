"""Write the hospital replay supplement and workbook for the pinned Chronos-2 implementation."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from design import OUT
from extended_report import BLUE, GREY, INK, RED, TEAL, end, page, paragraph, table
from matplotlib.backends.backend_pdf import PdfPages
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from sense_energy.config import study_report_dir

STUDIES = ("main", "mobility")
TABLES = (
    "site_scores",
    "site_paired",
    "heads",
    "point_centres",
    "planning_summary",
    "planning_paired",
    "planning_head_diagnostics",
    "planning_replay",
    "trust_summary",
    "trust_paired",
    "trust_replay",
    "missing_scores",
    "missing_paired",
    "missing_per_site",
    "missing_support",
    "holiday_scores",
    "holiday_paired",
    "holiday_support",
)


def inputs():
    data = {}
    for stem in TABLES:
        tables = []
        for study in STUDIES:
            df = pd.read_csv(OUT / study / "chronos_internal" / (stem + ".csv"))
            if "study" not in df:
                df.insert(0, "study", study)
            tables.append(df)
        data[stem] = pd.concat(tables, ignore_index=True)
    data["prefix_probe"] = pd.read_csv(OUT / "main/chronos_internal/prefix_probe.csv")
    for name in ("probe_summary", "probe_sample", "probe_windows", "probe_holidays"):
        data[name] = pd.read_csv(OUT / "chronos_internal" / (name + ".csv"))
    return data


def axis(fig, pos, ylabel):
    ax = fig.add_axes(pos)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(labelsize=9)
    return ax


def planning(pdf, d):
    f = d["planning_summary"].query(
        "weighting == 'site_window' and method == 'empirical_paths' and quantity == 'peak'"
    )
    p = f.set_index(["study", "days_ahead", "grid"])
    fig = page("How much of the site peak can we forecast?", "Chronos-2  /  Whole-window peaks")
    paragraph(
        fig,
        0.853,
        "We replayed the same frozen checkpoint and the same 64 historical-rank scenarios for every quantile grid. The target is the largest metered half-hour of a complete seven- or fourteen-day window, forecast at one issue time.",
        102,
    )
    labels = [(s, h) for s in STUDIES for h in (7, 14)]
    ax = axis(fig, [0.13, 0.52, 0.76, 0.23], "Coverage of central 80% interval (%)")
    for j, (g, label, c) in enumerate(
        [
            ("archive13", "13 archived", BLUE),
            ("interior19", "19 interior", GREY),
            ("native21", "21 native", TEAL),
        ]
    ):
        ax.bar(
            np.arange(4) + (j - 1) * 0.23,
            [100 * p.loc[(*k, g), "coverage80"] for k in labels],
            width=0.22,
            label=label,
            color=c,
        )
    ax.axhline(80, color=RED, linestyle="--", linewidth=1)
    ax.set_ylim(0, 100)
    ax.set_xticks(
        range(4), ["Main · 7 days", "Main · 14 days", "Mobility · 7 days", "Mobility · 14 days"]
    )
    ax.legend(loc="upper left", ncol=3, frameon=False, fontsize=9)
    rows = []
    for s, h in labels:
        a, b = [p.loc[(s, h, g)] for g in ("archive13", "native21")]
        rows.append(
            [
                s.capitalize(),
                h,
                f"{int(a.site_windows):,}",
                f"{a.crps_kwh:.2f} → {b.crps_kwh:.2f}",
                f"{a.width80_kwh:.1f} → {b.width80_kwh:.1f}",
            ]
        )
    table(
        fig,
        [0.075, 0.334, 0.85, 0.132],
        ["Cohort", "Days", "Site-windows", "Peak CRPS (kWh)", "80% width (kWh)"],
        rows,
        [0.17, 0.08, 0.19, 0.28, 0.28],
    )
    ci = (
        d["planning_paired"]
        .query(
            "study == 'main' and days_ahead == 14 and scheme == 'all_dates_28d' and method == 'empirical_paths' and quantity == 'peak' and metric == 'coverage80' and grid == 'native21' and reference == 'archive13'"
        )
        .iloc[0]
    )
    paragraph(
        fig,
        0.299,
        f"On {ci.group_days:,} main-cohort fortnights, coverage rose by {ci.change:.1f} percentage points (paired 95% block interval {ci.lo:.1f} to {ci.hi:.1f}). Adding six interior levels with the same outer limits barely moved coverage. The wider full-grid intervals also increased fortnight peak CRPS in both cohorts. Lower CRPS is better.",
        103,
        10.5,
    )
    diag = d["planning_head_diagnostics"].query("study == 'main' and days_ahead == 14").iloc[0]
    paragraph(
        fig,
        0.177,
        f"The half-hour quantile functions are linearly interpolated and flat beyond the stored levels. On {100 * diag.archive_peak_unreachable / diag.scored_site_windows:.1f}% of main fortnights the observed peak exceeded every stored half-hour upper endpoint on the archived grid. That fell to {100 * diag.native_peak_unreachable / diag.scored_site_windows:.1f}% on the full grid. Each window has equal weight here. The mobility cohort spans only three 28-day blocks.",
        102,
        10,
    )
    end(pdf, fig, 1)


def marginal(pdf, d):
    s = d["site_scores"].query("study == 'main' and group == 'scheduled'")
    fig = page("How asinh affects half-hour forecasts", "Chronos-2  /  Hospital demand")
    n = s.iloc[0]
    paragraph(
        fig,
        0.853,
        f"We scored the same {n.rows:,} original readings at {n.sites} sites on {n.dates} scheduled dates at every lead. As a sensitivity check, we kept the weights and standardization, then disabled both the checkpoint’s asinh transformation and its sinh inverse. The weights had been trained with asinh.",
        103,
    )
    for i, (metric, ylabel) in enumerate(
        [("site_ncrps", "Site-normalized CRPS (%)"), ("coverage80", "Central 80% coverage (%)")]
    ):
        ax = axis(fig, [0.11 + 0.48 * i, 0.505, 0.355, 0.23], ylabel)
        for arm, label, c in [
            ("native21", "Trained transform", TEAL),
            ("asinh_off21", "asinh disabled", RED),
        ]:
            v = s[s.model.eq(arm)].sort_values("lead")
            ax.plot(range(len(v)), v[metric], marker="o", color=c, label=label)
        ax.set_xticks(range(5), [1, 2, 3, 7, 14])
        ax.set_xlabel("Lead (days)")
        if i:
            ax.axhline(80, color=GREY, ls="--", lw=1)
        else:
            ax.legend(frameon=False, fontsize=8)
    rows = []
    for h in [1, 2, 3, 7, 14]:
        v = s[s.lead.eq(h)].set_index("model")
        m = v.loc["native21"]
        rows.append(
            [
                h,
                f"{v.loc['archive', 'site_ncrps']:.3f}",
                f"{m.site_ncrps:.3f}",
                f"{m.coverage98:.1f}%",
                f"{m.below80:.1f}%",
                f"{m.above80:.1f}%",
            ]
        )
    table(
        fig,
        [0.075, 0.259, 0.85, 0.167],
        ["Lead", "13-level CRPS¹", "21-level CRPS¹", "98% cover", "Below Q10", "Above Q90"],
        rows,
        [0.08, 0.21, 0.21, 0.17, 0.16, 0.17],
    )
    paragraph(
        fig,
        0.230,
        "¹ Mean of site-specific CRPS divided by each site’s observed mean demand, expressed as a percentage. Coverage counts half-hours. Site CRPS changes little when the full quantile grid is retained. The highest-demand half-hours behave differently from the full schedule.",
        102,
        10,
    )
    v = (
        d["site_scores"]
        .query("study == 'main' and lead == 1 and group == 'high import' and model == 'native21'")
        .iloc[0]
    )
    paragraph(
        fig,
        0.136,
        f"Among the {v.rows:,} day-ahead half-hours above each site’s training 90th percentile, {v.above80:.1f}% of observations exceeded Q90. This is a retrospective high-demand subset. Its conditional miss rate describes where forecast errors concentrate.",
        102,
        10,
    )
    end(pdf, fig, 2)


def trusts(pdf, d):
    s = d["trust_summary"].query("study == 'main'")
    f = s[s.method.eq("empirical")].set_index(["lead", "grid"])
    fig = page("When several hospitals peak together", "Chronos-2  /  Coincident trust demand")
    n = f.iloc[0]
    paragraph(
        fig,
        0.853,
        f"For each scenario we summed sites at matching half-hours and found the maximum on the target day. Each lead has the same {int(n.trust_days)} complete trust-days across {int(n.trusts)} trusts. These results weight trusts equally. Day 14 here means the fourteenth day alone.",
        103,
    )
    ax = axis(fig, [0.13, 0.507, 0.75, 0.22], "Coverage of central 80% peak interval (%)")
    for method, title, c in [
        ("iid", "Independent sites and times", GREY),
        ("empirical_time", "Historical times within each site", BLUE),
        ("empirical", "Joint historical site and time ranks", TEAL),
    ]:
        v = s[s.grid.eq("native21") & s.method.eq(method)].sort_values("lead")
        ax.plot(range(5), 100 * v.peak_coverage80, marker="o", color=c, label=title)
    ax.axhline(80, color=RED, ls="--", lw=1)
    ax.set(ylim=(25, 100), xlabel="Lead (days)")
    ax.set_xticks(range(5), [1, 2, 3, 7, 14])
    ax.legend(ncol=1, frameon=False, fontsize=8, loc="center right")
    rows = []
    for h in (1, 7, 14):
        a, b = [f.loc[(h, g)] for g in ("archive13", "native21")]
        rows.append(
            [
                h,
                f"{100 * a.peak_coverage80:.1f} → {100 * b.peak_coverage80:.1f}",
                f"{a.peak_width80_kwh:.0f} → {b.peak_width80_kwh:.0f}",
                f"{a.peak_crps_kwh:.1f} → {b.peak_crps_kwh:.1f}",
                f"{a.peak_timing_mae_h:.2f} → {b.peak_timing_mae_h:.2f}",
            ]
        )
    table(
        fig,
        [0.075, 0.288, 0.85, 0.134],
        ["Days", "Peak cover (%)", "Width (kWh)", "CRPS (kWh)", "Timing MAE (h)"],
        rows,
        [0.08, 0.23, 0.22, 0.21, 0.26],
    )
    paragraph(
        fig,
        0.254,
        "The table uses joint historical ranks and shows the 13-level and 21-level results in that order. At day 14 the full grid takes coverage above the 80% target. The peak-time error stays close to two hours. Absolute timing error compares the median scenario peak time with the observed peak time.",
        102,
        10,
    )
    v = (
        d["trust_summary"]
        .query("study == 'mobility' and method == 'empirical' and lead == 14")
        .set_index("grid")
    )
    paragraph(
        fig,
        0.141,
        f"In the mobility cohort ({int(v.iloc[0].trusts)} trusts, {int(v.iloc[0].trust_days)} complete trust-days), day-14 coverage with joint ranks rose from {100 * v.loc['archive13', 'peak_coverage80']:.1f}% to {100 * v.loc['native21', 'peak_coverage80']:.1f}%. The workbook gives both cohorts, all five leads and paired date-block intervals.",
        102,
        10,
    )
    end(pdf, fig, 3)


def sensitivity(pdf, d):
    fig = page("Four implementation details we tested", "Chronos-2  /  Reproducibility")

    def section(y, title, body):
        fig.text(0.075, y, title, fontsize=14, color=TEAL, fontweight="bold")
        paragraph(fig, y - 0.024, body, 99, 10.5)

    c = d["point_centres"].query("study == 'main' and lead == 1").set_index("model")
    a, b = c.loc["Archived median"], c.loc["mean of archived grid"]
    section(
        0.838,
        "Which point forecast?",
        f"The API’s second return value is the native median. For the archived, sorted and floored grid we also integrated its quantile curve with constant tails. At day one in the main cohort, moving from its median to that implied mean changed site-normalized bias from {a.site_bias:.2f}% to {b.site_bias:.2f}%, pooled RMSE from {a.rmse_kwh:.2f} to {b.rmse_kwh:.2f} kWh and pooled MAE from {a.mae_kwh:.2f} to {b.mae_kwh:.2f} kWh.",
    )
    m = (
        d["missing_paired"]
        .query("study == 'main' and lead == 1 and group == 'scheduled' and metric == 'site_ncrps'")
        .iloc[0]
    )
    section(
        0.652,
        "Should the model see gaps?",
        f"The benchmark fills meter gaps using past values. Supplying the original gaps lets Chronos-2 use its own missingness channel. The change in main day-one site CRPS was {m.change:+.3f} percentage points (paired 95% interval {m.lo:+.3f} to {m.hi:+.3f}). All five filled-history replays in both cohorts exactly reproduced the archive. Site-specific gap results and original reading counts accompany the workbook.",
    )
    h = (
        d["holiday_paired"]
        .query("study == 'main' and lead == 14 and group == 'scheduled' and metric == 'site_ncrps'")
        .iloc[0]
    )
    section(
        0.474,
        "What happens to a rare calendar flag?",
        f"A two-week holiday indicator consisting entirely of zeros has fallback scale 0.00001. A known future one becomes asinh(100,000), about 12.21. Setting unit scale only on exposed constant binary rows maps that one to 0.88. The main calendar model’s scheduled day-14 site CRPS changed by {h.change:+.3f} points (95% interval {h.lo:+.3f} to {h.hi:+.3f}). This change offered no overall benefit at that lead.",
    )
    p = d["prefix_probe"].query("comparison_steps == 689")
    section(
        0.296,
        "Does asking for a longer forecast change tomorrow?",
        f"On {len(p)} prespecified site histories, requesting 63 or 64 steps gave identical day-one medians. Both calls used four output patches. Requesting 689 steps changed {p.changed_slots.sum()} of {p.slots.sum()} day-one medians, by {np.average(p.mean_abs_difference_kwh, weights=p.slots):.2f} kWh on average. Forecast patches can attend to each other. This CPU float32 probe measures sensitivity to the requested horizon.",
    )
    paragraph(
        fig,
        0.129,
        "The companion source guide gives the equations, architecture, provenance and linked code. The workbook includes raw-head crossings, precision probes, both calendar arms, signed misses, regime scores and date-block uncertainty. Scenario experiments use pre-test donor histories throughout.",
        103,
        9.5,
    )
    end(pdf, fig, 4)


def workbook(d):
    export_dir = study_report_dir("hospital_forecast")
    notes = [
        (
            "Population",
            "Main and mobility are distinct retrospective English clinical-site cohorts. They have separate dates and site rosters.",
        ),
        (
            "Marginals",
            "site_ncrps and site_nmae are percent of observed site mean, averaged equally over sites. Coverage columns in site, missing and holiday sheets are percentages. Bias is forecast minus observed.",
        ),
        (
            "Grids",
            "The archive and old13 use 13 levels (0.05–0.95). The 19-level grids retain these endpoints. Native21 uses all 21 levels (0.01–0.99). Scoring grids are sorted and floored at zero. Site core19 drops endpoints after rearrangement. Planning and trust interior19 rearrange after selecting levels.",
        ),
        (
            "Scenarios",
            "trust and planning summary coverages are fractions. Widths and raw peak CRPS are kWh per half-hour. Paired coverage changes are percentage points. Trust results weight trusts equally. Site-window and site-equal summaries are supplied separately.",
        ),
        (
            "Uncertainty",
            "Paired records are arm minus reference, 95% date-block bootstrap limits. Missing limits denote insufficient block support. Holiday paired changes are unit binary scale minus native. Full-window samples overlap.",
        ),
        (
            "Reconstruction",
            "Site CRPS integrates a piecewise-linear quantile function with constant tails. Scenario CRPS scores the empirical ensemble. API returns the raw median. Archived median denotes the median after rearrangement and flooring.",
        ),
        (
            "Detailed records",
            "Within code/reports/hospital_forecast/{main,mobility}/chronos_internal/ the planning_days.csv and trust_days.csv files give all individual window and trust-day scores.",
        ),
        (
            "Probe scope",
            "prefix_probe and probe_* use diagnostic subsets. Dataset-wide estimates come from the matched evaluation sheets.",
        ),
        (
            "Replay",
            "From the repository root run .venv/bin/python code/scripts/hospital_forecast/run.py --chronos-internals-only using the local checkpoints and completed horizon archives.",
        ),
    ]
    with pd.ExcelWriter(export_dir / "chronos2_hospital_audit.xlsx", engine="openpyxl") as writer:
        pd.DataFrame(notes, columns=["Topic", "Definition"]).to_excel(
            writer, sheet_name="Read me", index=False
        )
        for name, f in d.items():
            f.to_excel(writer, sheet_name=name, index=False)
        for ws in writer.sheets.values():
            ws.freeze_panes = "B2"
            ws.auto_filter.ref = ws.dimensions
            for i, cell in enumerate(ws[1], 1):
                cell.font = Font(name="Calibri", bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="193749")
                width = max(
                    len(str(row[0]))
                    for row in ws.iter_rows(
                        min_col=i, max_col=i, max_row=min(ws.max_row, 100), values_only=True
                    )
                )
                ws.column_dimensions[get_column_letter(i)].width = min(max(13, width + 2), 48)
        ws = writer.sheets["Read me"]
        ws.column_dimensions["B"].width = 108
        for row in range(2, ws.max_row + 1):
            ws.cell(row, 2).alignment = Alignment(wrap_text=True, vertical="center")
            ws.row_dimensions[row].height = 46


def main():
    export_dir = study_report_dir("hospital_forecast")
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10, "axes.labelcolor": INK})
    d = inputs()
    with PdfPages(
        export_dir / "chronos2_hospital_audit.pdf",
        metadata={
            "Title": "Quantiles, scaling and dependence in Chronos-2 hospital electricity forecasts"
        },
    ) as pdf:
        for draw in [planning, marginal, trusts, sensitivity]:
            draw(pdf, d)
    workbook(d)


if __name__ == "__main__":
    main()
