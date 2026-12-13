"""Draw slides 3–5 from the aggregate tables accompanying the forecasting paper."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / "results/papers/hospital_forecasting/revision"
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
from _deck import (  # noqa: E402
    ASH,
    BLUE,
    CHARCOAL,
    ORANGE,
    SHELL,
    STONE,
    TEXT_TEAL,
    setup,
)


def chart(bounds):
    setup()
    fig = plt.figure(figsize=(145.6 / 25.4, 53 / 25.4))
    ax = fig.add_axes(bounds)
    ax.tick_params(labelsize=8, length=0, pad=4)
    return fig, ax


def save(fig, name):
    out = HERE / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def recency():
    df = pd.read_csv(SOURCE / "temporal_summary.csv")
    leads = [14, 7, 3, 2, 1]
    fig, ax = chart([0.11, 0.235, 0.62, 0.69])
    groups = [
        ("high", "Largest changes", BLUE, "-", "o"),
        ("middle", "Middle third", ASH, (0, (4, 2)), "s"),
        ("low", "Smallest changes", TEXT_TEAL, "-", "D"),
    ]
    for group, label, colour, style, marker in groups:
        rows = df.loc[
            df.study.eq("main") & df.group.eq(group) & df.model.str.startswith("Chronos D")
        ].set_index("model")
        scores = rows.loc[[f"Chronos D{n}" for n in leads], "ncrps"].to_numpy()
        ax.plot(leads, scores, color=colour, ls=style, marker=marker, lw=1.6, ms=3.8)
        ax.annotate(
            f"{scores[0]:.1f}%",
            (14, scores[0]),
            xytext=(1, 5),
            textcoords="offset points",
            fontsize=8,
            color=colour,
            ha="left",
        )
        ax.annotate(
            f"{scores[-1]:.1f}%   {label}",
            (1, scores[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            fontsize=8.5,
            color=colour,
            va="center",
            annotation_clip=False,
        )
    ax.set(xlim=(14.25, 0.72), ylim=(4, 24), xticks=leads, yticks=[5, 10, 15, 20])
    ax.set_ylabel("Scaled forecast score (%)", fontsize=8.2)
    ax.set_xlabel("Days before the target day", fontsize=8.2, labelpad=5)
    ax.grid(axis="y", color=STONE, linewidth=0.45)
    ax.spines["left"].set_visible(False)
    save(fig, "recency")


def warming():
    data = pd.read_csv(SOURCE / "weather_contrasts.csv")
    rows = data[
        data.lead.eq(2) & data.model.eq("lgb_q_weather") & data.ref.eq("lgb_q_calendar")
    ].set_index("group")
    warm, all_days = rows.loc["Warming by at least 3 C"], rows.loc["All"]
    shares = [
        100 * warm.rows / all_days.rows,
        100 * warm.contribution_all_site_ncrps / all_days.contribution_all_site_ncrps,
    ]
    fig, ax = chart([0.345, 0.24, 0.62, 0.65])
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, 1.5)
    for y, value in zip([1, 0], shares, strict=True):
        ax.barh(y, 100, height=0.54, color=SHELL, edgecolor="none")
        ax.barh(y, value, height=0.54, color=ORANGE, edgecolor="none")
        ax.annotate(
            f"{value:.1f}%",
            (value, y),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=10,
            color=CHARCOAL,
            va="center",
        )
    ax.set_yticks([1, 0], ["Meter readings in the test", "Total score difference\nbetween models"])
    ax.tick_params(axis="y", labelsize=9, pad=8)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Percentage on days with a warmer forecast", fontsize=8.5, labelpad=5)
    ax.spines[:].set_visible(False)
    save(fig, "warming")


def peaks():
    path = ROOT / "results/experiments/hospital_forecast/main/chronos3/large_max_context/trust"
    scores = pd.read_csv(path / "trust_scenario_scores.csv").set_index(["model", "method"])
    rows = [
        ("chronos2", "empirical", "Chronos-2", "Shared past day", "672"),
        ("chronos3", "empirical", "Chronos-3 Base", "Shared past day", "672"),
        ("chronos3", "direct_max", "", "Direct peak", "672"),
        ("chronos3_large_c672", "direct_max", "Chronos-3 Large", "Direct peak", "672"),
        ("chronos3_large", "iid", "", "Independent draws", "32,768"),
        ("chronos3_large", "empirical", "", "Shared past day", "32,768"),
        ("chronos3_large", "direct_max", "", "Direct peak", "32,768"),
    ]
    setup()
    fig = plt.figure(figsize=(145.6 / 25.4, 53 / 25.4))
    table = fig.add_axes([0.0, 0.17, 0.70, 0.65])
    coverage = fig.add_axes([0.743, 0.17, 0.232, 0.65])
    table.set(xlim=(0, 1), ylim=(len(rows) - 0.5, -0.5))
    table.set_axis_off()
    coverage.set(xlim=(0, 100), ylim=table.get_ylim(), xticks=[0, 40, 80, 100], yticks=[])
    coverage.spines["left"].set_visible(False)
    coverage.axvline(80, color=ASH, lw=0.8, ls=(0, (3, 2)))
    for x, label, align in [
        (0.008, "Model", "left"),
        (0.175, "Peak forecast", "left"),
        (0.387, "History\n(half-hours)", "center"),
        (0.526, "Scaled CRPS\n(%)", "center"),
        (0.657, "Width\n(kWh)", "center"),
        (0.856, "Peaks inside the\n80% interval (%)", "center"),
    ]:
        fig.text(x, 0.95, label, ha=align, va="top", fontsize=6.4, weight="bold", linespacing=1.02)
    for i, (model, method, name, label, history) in enumerate(rows):
        v = scores.loc[(model, method)]
        assert v.trusts == 12 and v.trust_days == 433 and v.dates == 69
        if i in (1, 3):
            table.axhline(i - 0.5, color=STONE, lw=0.55)
            coverage.axhline(i - 0.5, color=STONE, lw=0.55)
        colour = TEXT_TEAL if model == "chronos3_large" and method == "direct_max" else CHARCOAL
        for x, text, align in [
            (0.008, name, "left"),
            (0.175, label, "left"),
            (0.387, history, "center"),
            (0.526, f"{v.peak_ncrps:.2f}", "center"),
            (0.657, f"{v.peak_width80_kwh:.0f}", "center"),
        ]:
            table.text(x / 0.70, i, text, ha=align, va="center", color=colour, fontsize=6.6)
        c = v.peak_coverage80
        coverage.errorbar(
            c,
            i,
            xerr=[[c - v.coverage80_lo], [v.coverage80_hi - c]],
            fmt="o",
            color=colour,
            lw=1.0,
            capsize=2,
            ms=3.0,
            zorder=3,
        )
        coverage.annotate(
            f"{c:.1f}",
            (v.coverage80_lo, i),
            xytext=(-3, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            color=colour,
            fontsize=6.0,
        )
    fig.text(
        0.008,
        0.055,
        "Independent draws vary by site and half-hour. Shared past days keep both links. Direct peak uses the trust's summed history.",
        va="bottom",
        color=ASH,
        fontsize=6.2,
    )
    save(fig, "peaks")


if __name__ == "__main__":
    recency()
    warming()
    peaks()
