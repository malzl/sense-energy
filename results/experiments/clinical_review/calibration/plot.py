"""Descriptive figures for internal review. The plotted quantities are from CSV files."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEP = HERE.parent / "dependence"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 0,
        "axes.labelpad": 6,
        "pdf.fonttype": 42,
    }
)
blue, orange, ink = "#0072b2", "#ce5000", "#273445"


def base(ax, title):
    ax.set_title(title, loc="left", pad=12, weight="bold", size=10, color=ink)
    ax.grid(axis="y", color="#dce2e7", linewidth=0.65)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelcolor=ink)
    ax.spines[["bottom", "left"]].set_color("#83909b")


def interval(ax, x, y, lo, hi, colour, marker, label=None):
    ax.errorbar(
        x,
        y,
        yerr=np.stack([y - lo, hi - y]),
        fmt=marker,
        ms=5,
        capsize=2.5,
        lw=1.2,
        color=colour,
        label=label,
    )


def main():
    rec = pd.read_csv(DEP / "recovery.csv").query("period=='test' and block==14").set_index("model")
    df = pd.read_csv(HERE / "comparisons.csv").query("block==14 and reference=='flat_raw'")
    fig, axes = plt.subplots(1, 3, figsize=(11.65, 3.8))
    fig.subplots_adjust(left=0.056, right=0.99, top=0.88, bottom=0.255, wspace=0.31)
    ax = axes[0]
    base(ax, "a   Dependence within time blocks")
    hours = [1, 2, 3, 4, 6, 8, 12]
    view = rec.loc[[f"blocks_{2 * h}_flat" for h in hours]]
    ax.axhline(100, lw=1, ls="--", color=ink)
    interval(ax, np.arange(7), view.percent_gain_recovered, view.lo, view.hi, blue, "D")
    ax.set(
        ylim=(24, 105),
        xticks=np.arange(7),
        xticklabels=hours,
        yticks=[30, 50, 70, 90, 100],
        ylabel="Share of CRPS gain recovered (%)",
        xlabel="Block duration (hours)",
    )
    ax = axes[1]
    base(ax, "b   Peaks outside the 80% interval")
    ax.axhline(10, lw=1, ls="--", color=ink)
    order = ["flat_shared", "normal_raw", "normal_shared"]
    labs = ["Capped", "Capped +\ncalibration", "Normal", "Normal +\ncalibration"]
    for metric, colour, name, offset, mark in [
        ("below_p10", blue, "Below", -0.10, "o"),
        ("above_p90", orange, "Above", 0.10, "s"),
    ]:
        v = df[(df.period == "test") & (df.metric == metric)].set_index("model").loc[order]
        ax.plot(
            np.arange(4) + offset,
            np.r_[v.base.iloc[0], v.estimate],
            mark,
            color=colour,
            label=name,
            ms=5,
        )
    ax.set(
        ylim=(7.4, 19.5),
        yticks=[8, 10, 12, 14, 16, 18],
        xticks=np.arange(4),
        xticklabels=labs,
        ylabel="Share of daily peaks (%)",
        xlim=(-0.48, 3.5),
    )
    ax.tick_params(axis="x", labelsize=8.1)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, -0.39),
        ncol=2,
        frameon=False,
        handlelength=1,
        handletextpad=0.4,
    )
    ax = axes[2]
    base(ax, "c   CRPS relative to capped forecasts")
    ax.axhline(0, lw=1, ls="--", color=ink)
    for period, colour, name, offset, mark in [
        ("early_holdout", orange, "Dec 2024–May 2025", -0.10, "s"),
        ("test", blue, "Jun 2025–May 2026", 0.10, "o"),
    ]:
        v = df[(df.period == period) & (df.metric == "crps")].set_index("model").loc[order]
        interval(ax, np.arange(3) + offset, v.change, v.lo, v.hi, colour, mark, name)
    ax.set(
        ylim=(-0.425, 0.33),
        yticks=[-0.4, -0.2, 0, 0.2],
        xticks=np.arange(3),
        xticklabels=labs[1:],
        ylabel="Change in scaled CRPS (points)",
        xlim=(-0.43, 2.45),
    )
    ax.tick_params(axis="x", labelsize=8.1)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.49, -0.46),
        ncol=1,
        frameon=False,
        handlelength=1,
        handletextpad=0.6,
        fontsize=8.5,
    )
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"peak_diagnostics.{ext}", dpi=230, bbox_inches="tight", pad_inches=0.08)


if __name__ == "__main__":
    main()
