"""Build the aggregate figures and locally identifiable site and trust workbook."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mobility_demand_panel import DEST
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from sense_energy.data.mobility import ATTRIBUTION

TEAL = "#00766f"
BLUE = "#344d72"
ORANGE = "#ae512c"


def strip(ax, data, labels, xlabel, color=TEAL):
    y = np.arange(len(data))
    ax.axvline(0, color="#73858e", lw=0.8, ls="--")
    ax.hlines(y, data.lo, data.hi, color=color, lw=2)
    ax.scatter(data.delta_pp, y, s=24, color=color, zorder=3)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", alpha=0.15)


def save(fig, name):
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(DEST / name, dpi=175, bbox_inches="tight")
    plt.close(fig)


def run():
    scores = pd.read_csv(DEST / "forecast_scores.csv")
    resp = pd.read_csv(DEST / "conditional_responses.csv")
    date_resp = pd.read_csv(DEST / "within_date_responses.csv")
    year = pd.read_csv(DEST / "replication_2025_scores.csv")
    meta = pd.read_csv(DEST / "roster.csv").set_index("site")
    h = meta.dropna(subset=["hospital_type"])
    src = scores[scores.group.eq("Inpatient hospitals")].set_index(["arm", "reference"])
    fig, axes = plt.subplots(1, 2, figsize=(10.1, 3.3), layout="constrained")
    comparisons = [
        ("weather", "history"),
        ("estate", "weather"),
        ("visits", "estate"),
        ("roads", "estate"),
        ("forecast_visits", "full"),
    ]
    strip(
        axes[0],
        src.loc[comparisons],
        ["Issued weather", "Buildings", "Lagged visits", "Usual road flow", "Predicted visits¹"],
        "Change in daily error (percentage points)",
    )
    axes[0].set_title("2024 • adding one source", loc="left", fontweight="bold")
    cross = year[year.group.eq("Inpatient hospitals")].set_index(["arm", "reference"])
    strip(
        axes[1],
        cross.loc[
            [
                ("weather", "history"),
                ("estate", "weather"),
                ("by_cluster", "chronos"),
                ("issued_extreme", "chronos"),
            ]
        ],
        ["Issued weather", "Buildings", "Load-shape rule²", "Hot/cold rule²"],
        "Change in daily error (percentage points)",
        BLUE,
    )
    axes[1].set_title("2025 • later-year test", loc="left", fontweight="bold")
    save(fig, "forecast_inputs.png")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    change = scores.query("arm=='full' and reference=='chronos'").set_index("group")
    palette = ["#af5334", "#38767d", "#364b75"]
    for color, (name, g) in zip(palette, h.groupby("cluster", sort=True), strict=True):
        rows = change.loc[g.index].sort_values("delta_pp")
        vals = rows.delta_pp.to_numpy()
        axs[0].plot(
            np.arange(len(vals)) + 1, vals, "o-", color=color, ms=3, label=f"{name} ({len(vals)})"
        )
    axs[0].axhline(0, color="0.4", lw=0.8)
    axs[0].legend(fontsize=7, frameon=False)
    axs[0].set(
        xlabel="Hospital rank within load-shape cluster",
        ylabel="Error change (percentage points)",
        title="Individual hospitals",
    )
    t = scores.query(
        "arm=='full' and reference=='chronos' and level=='trust_portfolio'"
    ).sort_values("delta_pp")
    i = np.arange(1, len(t) + 1)
    axs[1].vlines(i, t.lo, t.hi, color="#739298")
    axs[1].scatter(i, t.delta_pp, color=TEAL, s=14)
    axs[1].axhline(0, color="0.4", lw=0.8)
    axs[1].set(
        xlabel="Trust rank",
        ylabel="Error change (percentage points)",
        title="Summed import of monitored hospitals",
    )
    save(fig, "hospitals_and_trusts.png")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.1), layout="constrained")
    for ax, terms, title in [
        (axs[0], ["cold", "hot"], "Daily mean temperature"),
        (axs[1], ["log_visits", "log_flow"], "Venue visits and road traffic"),
    ]:
        for n, (fr, legend, color) in enumerate(
            [
                (resp, "Forward-adjusted", TEAL),
                (date_resp, "Also remove common date shocks", ORANGE),
            ]
        ):
            rows = fr[fr.group.eq("Inpatient hospitals")].set_index("exposure").loc[terms]
            pos = np.array([1, 0]) + 0.15 * (0.5 - n)
            ax.hlines(pos, rows.lo, rows.hi, color=color, lw=2)
            ax.scatter(rows.change_pct, pos, s=28, color=color, label=legend, zorder=3)
        ax.set_yticks(
            [1, 0],
            ["1°C colder below 12°C", "1°C hotter above 18°C"]
            if terms[0] == "cold"
            else ["10% more visits", "10% more vehicles"],
        )
        ax.set_ylim(-0.45, 1.44)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.axvline(0, color="0.4", lw=0.8, ls="--")
        ax.set_xlabel("Associated change in daily import (%)")
    axs[0].legend(loc="lower left", fontsize=7, frameon=False)
    save(fig, "adjusted_responses.png")
    raw = pd.read_parquet(DEST / "forecasts.parquet")
    fp = scores.query("level=='site' and arm=='full' and reference=='chronos'").set_index("group")
    summary = meta.join(fp[["days", "nmae", "delta_pp", "lo", "hi"]]).rename(
        columns={"nmae": "combined_error_pct", "delta_pp": "combined_minus_chronos_pp"}
    )
    summary["chronos_error_pct"] = (
        scores.query("level=='site' and arm=='chronos'").set_index("group").nmae
    )
    summary["median_test_kwh"] = raw.groupby("site").actual.median()
    for col in ("temperature", "visit_lag", "usual_flow", "log_visits", "log_flow"):
        summary[col + "_days"] = raw.groupby("site")[col].count()
    readme = pd.DataFrame(
        [
            (
                "Scope",
                "2024 daily imported electricity. Site list includes the wider metered estate. Filter hospital_type to select the inpatient cohort.",
            ),
            (
                "Site overview",
                "One row per site. Delta = combined minus native Chronos-2 in percentage points. Negative values favour the combined forecast.",
            ),
            (
                "Incremental scores",
                "Each row compares an arm to its named reference on matched observations. nMAE is 100 × total absolute error / total measured demand per site.",
            ),
            (
                "Predictors",
                "history = Chronos residual with calendar, scale, shape and recent loads. weather adds IFS. estate adds prior ERIC. visits/roads each add their own feed to estate. full adds both. forecast_visits adds a separate Chronos visit forecast to full.",
            ),
            (
                "Aggregation",
                "trust_id is equal-site scoring within a trust. trust_portfolio scores summed daily kWh on complete-member days. National index divides each site by its Q1 median and weights supported inpatient types by English ERIC site counts.",
            ),
            (
                "Responses",
                "cold/hot = change per additional degree below 12°C/above 18°C. log_visits/log_flow = change for a 10% increase in one plus the count. Values are adjusted associations. Missing estimates reflect inadequate support.",
            ),
            (
                "Intervals",
                "95% circular 14-day block intervals conditional on sampled sites and fitted predictions/nuisances, preserving cross-site dependence. Exploratory, without multiplicity correction. Event rows have descriptive estimates.",
            ),
            (
                "Study period",
                "Model choices and scores dated 2024 and 2025 are retrospective. Site identifiers are provided for local research.",
            ),
            ("Mobility attribution", ATTRIBUTION),
        ],
        columns=["Guide", "Definition"],
    )
    with pd.ExcelWriter(DEST / "hospital_and_trust_results.xlsx", engine="openpyxl") as writer:
        for name, df in [
            ("Read me", readme),
            ("Site overview", summary.reset_index()),
            ("Site contrasts", scores.query("level=='site'")),
            (
                "Cluster and building",
                scores.query("level in ['cluster','hospital_type','building']"),
            ),
            ("Trust scores", scores.query("level in ['trust_id','trust_portfolio']")),
            (
                "Cohort and England",
                scores.query("level in ['sample','case_mix','national_index','portfolio']"),
            ),
            ("Availability and extremes", scores.query("level=='condition'")),
            ("Adjusted responses", resp),
            ("Date sensitivity", date_resp),
            ("2025 validation", year),
            ("England support", pd.read_csv(DEST / "england_support.csv")),
        ]:
            df.to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]
            ws.freeze_panes = "B2"
            ws.auto_filter.ref = ws.dimensions
            for col, c in enumerate(ws[1], 1):
                c.font = Font(color="FFFFFF", bold=True)
                c.fill = PatternFill("solid", fgColor="245964")
                width = max(
                    len(str(c.value)) + 2,
                    int(df.iloc[:, col - 1].astype(str).str.len().quantile(0.9)) + 2,
                )
                ws.column_dimensions[get_column_letter(col)].width = min(
                    120 if name == "Read me" else 46, max(10, width)
                )
            if name == "Read me":
                from openpyxl.styles import Alignment

                for row in ws.iter_rows(min_row=2):
                    row[1].alignment = Alignment(wrap_text=True, vertical="center")
                    ws.row_dimensions[row[0].row].height = 42
            else:
                for col in df.select_dtypes(include="float").columns:
                    j = list(df.columns).index(col) + 1
                    for (c,) in ws.iter_rows(min_row=2, min_col=j, max_col=j):
                        c.number_format = "0.000"


if __name__ == "__main__":
    run()
