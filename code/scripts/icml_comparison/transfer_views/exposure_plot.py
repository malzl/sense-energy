"""Differences in the estimated value of the update and the two training gains."""

import numpy as np
import pandas as pd
from draw_tests import INK, ORANGE, SOURCES, TEAL, D, P, base, finish, line, plt


def dose_plot():
    a = pd.read_csv(D / "dose.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.52), sharex=True, sharey=True)
    for j, (s, dataset) in enumerate(SOURCES.items()):
        ax = axes[j]
        base(ax)
        ax.set_title(f"{'ab'[j]}   {dataset}", pad=5)
        for k, (arm, c, m) in enumerate([("fixed", ORANGE, "s"), ("redraw", TEAL, "o")]):
            df = a[(a.source == s) & (a.metric == "gap_pp") & (a.arm == arm)].sort_values("dose")
            x = np.arange(4) + 0.065 * (2 * k - 1)
            ax.plot(x, df.value, color=c, lw=1.6)
            ax.errorbar(
                x,
                df.value,
                yerr=[df.value - df.lo, df.hi - df.value],
                color=c,
                fmt=m,
                ms=4,
                capsize=2,
                lw=1.1,
            )
        ax.set(
            xticks=range(4),
            xticklabels=[1, 4, 16, 64],
            xlim=(-0.28, 3.3),
            yticks=[0, 10, 20, 30, 40],
            ylim=(-6, 41),
        )
    axes[0].set_ylabel("Gap in update benefit\n(percentage points)")
    fig.subplots_adjust(wspace=0.12, left=0.12, right=0.99, top=0.70, bottom=0.24)
    fig.text(0.56, 0.018, "Number of times each target reading entered the loss", ha="center")
    fig.legend(
        handles=[
            line("Always at 16:30", ORANGE, "s"),
            line("New random issue time at each use", TEAL),
        ],
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.54, 1.04),
        frameon=False,
        fontsize=9,
    )
    finish(fig, "exposure")


def mechanism():
    a = pd.read_csv(D / "positions.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.4), sharex=True, sharey=True)
    for j, (s, dataset) in enumerate(SOURCES.items()):
        ax = axes[j]
        base(ax)
        ax.set_title(f"{'ab'[j]}   {dataset}", pad=6)
        for arm, c, m in [("actual", TEAL, "o"), ("mask", ORANGE, "s"), ("aligned", INK, "^")]:
            df = a[
                (a.source == s)
                & (a.metric == "retained_pct")
                & (a.scope == "all")
                & (a.model == "bolt")
                & (a["view"] == arm)
            ].sort_values("extra")
            assert len(df) == 16
            ax.plot(
                df.extra,
                df.value,
                marker=m,
                ms=3.0,
                lw=1.6,
                color=c,
                markeredgewidth=0.25,
                markeredgecolor="white",
            )
        ax.set(xticks=np.arange(0, 16, 3), xlim=(-0.2, 15.2))
    axes[0].set_ylabel("Training gain retained (%)")
    fig.subplots_adjust(wspace=0.1, left=0.11, right=0.99, top=0.70, bottom=0.23)
    fig.text(0.54, 0.002, "Half hours since 16:30", ha="center")
    fig.legend(
        handles=[
            line("New readings", TEAL),
            line("Missing readings", ORANGE, "s"),
            line("New readings, fixed positions", INK, "^"),
        ],
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.52, 1.04),
        frameon=False,
        columnspacing=1.6,
        fontsize=8.7,
    )
    finish(fig, "positions")


if __name__ == "__main__":
    P.mkdir(exist_ok=True, parents=True)
    dose_plot()
    mechanism()
