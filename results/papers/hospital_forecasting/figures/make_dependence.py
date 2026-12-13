"""Draw the main forecast-dependence figure from the matched, aggregated analyses."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from figure_style import INK, configure, panel

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "revision"
BLUE, RUST, GREY = "#39729A", "#A56442", "#686868"
LEADS = [1, 2, 3, 7, 14]
JOINT = [
    ("iid", "Independent draws", GREY, (0, (1.2, 2)), "x"),
    ("empirical_time", "Within-site paths", RUST, (0, (5, 2)), "o"),
    ("empirical", "Joint site paths", BLUE, "-", "D"),
]


def peer(ax):
    data = (
        pd.read_csv(RESULTS / "spatial_summary.csv")
        .query("metric == 'upper_pct' and conditioning == 'clock and elapsed lead'")
        .sort_values("lead")
    )
    assert data.lead.tolist() == LEADS
    assert data.matched_triples.eq(302).all() and data.focal_sites.eq(77).all()
    for col, label, colour, marker, style, text_offset in [
        ("peer", "Load-similar peer", BLUE, "o", "-", 7),
        ("control", "Matched control", GREY, "s", (0, (4, 2)), -11),
    ]:
        ax.plot(data.lead, data[col], color=colour, marker=marker, ls=style, ms=3, lw=1.2)
        point = data.loc[data.lead.eq(7)].iloc[0]
        ax.annotate(
            label,
            (point.lead, point[col]),
            xytext=(3, text_offset),
            textcoords="offset points",
            color=colour,
        )
    ax.set(ylim=(12, 24), yticks=[12, 16, 20, 24], ylabel="Partner exceeds Q90 (%)")


def spatial_gain(ax):
    data = pd.read_csv(RESULTS / "spatial_forecast_changes.csv").sort_values("lead")
    assert data.lead.tolist() == LEADS and data.dates.eq(69).all()
    ax.axhline(0, color=GREY, ls=(0, (3, 2)), lw=0.7)
    ax.errorbar(
        data.lead,
        data.change,
        yerr=[data.change - data.lo, data.hi - data.change],
        fmt="o",
        color=BLUE,
        ms=3.8,
        elinewidth=1.15,
        capsize=2,
    )
    ax.set(
        ylim=(-0.029, 0.054),
        yticks=[-0.025, 0, 0.025, 0.050],
        yticklabels=["−0.025", "0", "0.025", "0.050"],
        ylabel="Change in site nCRPS (pp)",
    )


def trust(coverage, score):
    data = pd.read_csv(RESULTS / "spatial_peak_summary.csv").query("study == 'main'")
    coverage.axhline(80, color=GREY, ls=(0, (3, 2)), lw=0.7, zorder=1)
    coverage.text(1, 83, "Nominal 80%", color=INK)
    for key, label, colour, style, marker in JOINT:
        rows = data[data.method.eq(key)].sort_values("lead")
        assert rows.lead.tolist() == LEADS and rows.trust_days.eq(433).all()
        assert rows.trusts.eq(12).all() and rows.dates.eq(69).all()
        coverage.fill_between(
            rows.lead, rows.coverage_lo, rows.coverage_hi, color=colour, alpha=0.14, lw=0
        )
        for ax, col in [(coverage, "peak_coverage80_pct"), (score, "peak_ncrps")]:
            ax.plot(
                rows.lead,
                rows[col],
                color=colour,
                linestyle=style,
                marker=marker,
                markersize=4.8 if key == "empirical_time" else 3.3,
                markerfacecolor="white" if key == "empirical_time" else colour,
                markeredgewidth=0.8,
                lw=1.15,
                label=label,
                zorder=3,
            )
    coverage.set(ylim=(20, 93), yticks=[20, 40, 60, 80], ylabel="Peak interval coverage (%)")
    score.set(ylim=(10, 39), yticks=[10, 20, 30], ylabel="Peak CRPS (% of trust scale)")


def main():
    configure()
    fig = plt.figure(figsize=(180 / 25.4, 115 / 25.4))
    panel(fig, 0.012, 0.966, "a", "Coincident high-load errors")
    panel(fig, 0.525, 0.966, "b", "Neighbouring load")
    panel(fig, 0.012, 0.532, "c", "Trust peak coverage")
    panel(fig, 0.525, 0.532, "d", "Trust peak magnitude")
    left, right, width = 0.100, 0.625, 0.340
    a = fig.add_axes([left, 0.653, width, 0.251])
    b = fig.add_axes([right, 0.653, width, 0.251], sharex=a)
    c = fig.add_axes([left, 0.203, width, 0.255], sharex=a)
    d = fig.add_axes([right, 0.203, width, 0.255], sharex=a)
    peer(a)
    spatial_gain(b)
    trust(c, d)
    a.set(xlim=(0.35, 14.7), xticks=LEADS)
    fig.text(0.53, 0.105, "Forecast lead (days)", ha="center")
    handles, labels = d.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.014),
        ncol=3,
        handlelength=2.1,
        handletextpad=0.5,
        columnspacing=1.8,
    )
    fig.savefig(
        HERE / "dependence.pdf",
        metadata={
            "Title": "Forecast dependence across hospital sites and time",
            "CreationDate": None,
        },
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
