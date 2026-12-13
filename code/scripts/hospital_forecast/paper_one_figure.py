"""One-page figure summarizing the held-out English NHS electricity forecasting results."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from sense_energy.config import REPORTS_DIR, study_report_dir

ROOT = REPORTS_DIR / "hospital_forecast"
INK = "#1E2933"
MUTED = "#495969"
BLUE = "#0072B2"
ORANGE = "#B34C00"
GREEN = "#00765E"
PURPLE = "#77538A"


def panel(fig, x, y, letter, question):
    fig.text(x, y, letter, fontsize=11, weight="bold", color=BLUE, va="top")
    fig.text(x + 0.026, y, question, fontsize=13.2, weight="bold", color=INK, va="top")


def grid(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#BDCAD3")
    ax.tick_params(length=3, color="#AAB9C4", labelsize=9.4)
    ax.grid(axis="y", color="#E3E9EE", lw=0.7)
    ax.set_axisbelow(True)


def scheduled(fig):
    main = ROOT / "main"
    scores = pd.read_csv(main / "horizons/site_scores.csv").query("group == 'scheduled'")
    blend = pd.read_csv(main / "engineering/stack_scores.csv").query("model == 'fixed_pair'")
    models = [
        ("seasonal_sarima", "Seasonal ARIMA", "#80898E", "--", "^"),
        ("seasonal_ema", "Seasonal exponential average", "#57646B", ":", "s"),
        ("chronos2_load", "Chronos-2, load only", BLUE, "-", "o"),
        ("t0gamma_load", "T0-gamma, load only", PURPLE, (0, (4, 2)), "D"),
        ("lgb_q_calendar", "Calendar LightGBM", ORANGE, "-", "x"),
        ("fixed_pair", "Equal-weight Chronos-2 + LightGBM", GREEN, "-", "P"),
    ]
    panel(fig, 0.065, 0.872, "A", "Forecast accuracy from one day to two weeks ahead")
    ax = fig.add_axes([0.104, 0.590, 0.535, 0.218])
    grid(ax)
    combined = pd.concat([scores, blend])
    for name, label, color, style, marker in models:
        rows = combined[combined.model.eq(name)].sort_values("lead")
        assert rows.lead.tolist() == [1, 2, 3, 7, 14]
        assert rows.dates.eq(69).all() and rows.rows.eq(239703).all()
        ax.plot(
            rows.lead,
            rows.site_ncrps,
            marker=marker,
            markersize=4.8,
            linestyle=style,
            lw=2.0 if name in ("chronos2_load", "lgb_q_calendar", "fixed_pair") else 1.5,
            label=label,
            color=color,
        )
    ax.set(
        xlim=(0.5, 14.5),
        ylim=(8.7, 17.4),
        xticks=[1, 2, 3, 7, 14],
        yticks=[9, 11, 13, 15, 17],
        xlabel="Forecast lead (days)",
        ylabel="Site-normalized CRPS (%)",
    )
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.03, 0.50),
        frameon=False,
        fontsize=9.4,
        handlelength=2.4,
        labelspacing=0.8,
    )
    fig.text(
        0.09,
        0.842,
        "69 scheduled dates  ·  239,703 observed half-hours shared across leads",
        fontsize=10,
        color=MUTED,
    )


def regime(fig):
    scores = pd.read_csv(ROOT / "main/special_days/dense_scores.csv")
    f = scores[scores.dimension.eq("calendar_kind")].set_index(["group", "model"])
    keys = ["ordinary day", "bank holiday"]
    models = [
        ("chronos2_load_common13", "Chronos-2", BLUE),
        ("lgb_q_calendar", "Calendar LightGBM", ORANGE),
    ]
    panel(fig, 0.065, 0.508, "B", "Model ranking changes on bank holidays")
    fig.text(0.09, 0.477, "Calendar-complete day-ahead forecasts", color=MUTED, fontsize=9.8)
    ax = fig.add_axes([0.105, 0.215, 0.317, 0.205])
    grid(ax)
    x = np.arange(len(keys))
    for j, (model, label, color) in enumerate(models):
        values = [f.loc[(k, model), "site_ncrps"] for k in keys]
        bars = ax.bar(x + (j - 0.5) * 0.34, values, width=0.32, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9, color=INK)
    counts = [int(f.loc[(k, models[0][0]), "dates"]) for k in keys]
    ax.set(
        ylim=(0, 29),
        xlim=(-0.6, 1.6),
        yticks=[0, 5, 10, 15, 20, 25],
        ylabel="Site-normalized CRPS (%)",
    )
    ax.set_xticks(x, [f"Ordinary days\n({counts[0]} dates)", f"Bank holidays\n({counts[1]} dates)"])
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(-0.04, 1.17),
        frameon=False,
        ncol=2,
        fontsize=8.5,
        handlelength=1,
        columnspacing=1.1,
    )


def paired(fig):
    matched = pd.read_csv(ROOT / "main/special_days/matched_calendar_complete_d1_summary.csv")
    f = matched.query("family == 'calendar' and model == 'chronos2_load'").set_index(
        ["group", "metric"]
    )
    groups = ["1–3 days before", "bank holiday", "1–3 days after"]
    panel(fig, 0.527, 0.508, "C", "Load falls and recovers around special days")
    fig.text(
        0.552, 0.477, "Day-ahead changes against matched ordinary dates", color=MUTED, fontsize=9.8
    )
    ax = fig.add_axes([0.604, 0.215, 0.325, 0.205])
    grid(ax)
    x = np.arange(len(groups))
    for j, (metric, label, color) in enumerate(
        [("observed_pct", "Metered demand", INK), ("forecast_pct", "Chronos-2 forecast", BLUE)]
    ):
        values = [f.loc[(k, metric), "difference"] for k in groups]
        bars = ax.bar(x + (j - 0.5) * 0.37, values, width=0.35, color=color, label=label)
        ax.bar_label(bars, fmt="%+.1f", padding=2, fontsize=9, color=INK)
    ax.axhline(0, c=MUTED, lw=0.8)
    ax.set(
        ylim=(-29, 2.0),
        yticks=[-25, -20, -15, -10, -5, 0],
        ylabel="Change (% of site training mean)",
    )
    counts = [int(f.loc[(k, "observed_pct"), "dates"]) for k in groups]
    ax.set_xticks(
        x,
        [
            f"1–3 days before\n({counts[0]} pairs)",
            f"Bank holiday\n({counts[1]} pairs)",
            f"1–3 days after\n({counts[2]} pairs)",
        ],
    )
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(-0.08, 1.17),
        frameon=False,
        ncol=2,
        fontsize=8.5,
        handlelength=1,
        columnspacing=0.9,
    )


def main():
    export_dir = study_report_dir("hospital_forecast")
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.family": "DejaVu Sans",
            "axes.labelsize": 9.2,
            "text.color": INK,
            "axes.labelcolor": INK,
        }
    )
    fig = plt.figure(figsize=(11.2, 8.6), facecolor="white", layout=None)
    fig.text(
        0.065,
        0.958,
        "Forecasting electricity import at English NHS clinical sites",
        va="top",
        fontsize=19,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.066,
        0.915,
        "Half-hourly forecasts   ·   77 clinical sites in 18 trusts   ·   June 2025 to May 2026",
        va="top",
        fontsize=11.2,
        color=MUTED,
    )
    scheduled(fig)
    regime(fig)
    paired(fig)
    fig.add_artist(
        Line2D([0.065, 0.935], [0.146, 0.146], transform=fig.transFigure, lw=0.75, color="#B6C5CE")
    )
    caption = (
        "Panels A and B use 13 common quantiles. CRPS is divided by each site’s observed mean import, then averaged across sites. "
        "Lower scores are better.\n"
        "The blend averages corresponding Chronos-2 and LightGBM quantiles. The complete day-ahead replay covered 342 dates "
        "and 1,206,059 original half-hours.\n"
        "Panel C matches identical weekday, hospital and local half-hour within six weeks. Change is scaled by each site’s training mean. "
        "The surrounding days are\n"
        "measured from bank holidays or designated festive dates. The seven bank holidays represent four episodes."
    )
    fig.text(0.065, 0.126, caption, va="top", fontsize=9, color=MUTED, linespacing=1.45)
    out = export_dir / "paper_one_findings.pdf"
    fig.savefig(
        out,
        metadata={"Title": "Forecasting electricity import at English NHS clinical sites"},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
