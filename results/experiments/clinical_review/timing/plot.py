"""Empirical peak timing, anonymous paired site profiles and trust intervals."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "pdf.fonttype": 42,
    }
)
blue = "#0072B2"
orange = "#D55E00"
coal = "#30353D"
fig, (a, b, c) = plt.subplots(
    1, 3, figsize=(10.5, 4.7), gridspec_kw={"width_ratios": [0.91, 0.91, 1.26]}
)
fig.subplots_adjust(left=0.045, right=0.975, bottom=0.18, top=0.79, wspace=0.50)
data = pd.read_csv(HERE / "acute_profiles.csv", dtype={"hospital": str})
old = data[data.period == "History"]
new = data[data.period == "Test"]
summary = pd.read_csv(HERE / "uncertainty.csv")
for ax, title in zip(
    (a, b, c),
    ["a   Ordinary weekdays", "b   Cold and hot days", "c   Largest daily peaks"],
    strict=True,
):
    ax.set_xlim(-2, 102)
    ax.set_xticks(np.arange(0, 101, 25))
    ax.set_axisbelow(True)
    ax.grid(axis="x", c="#dedede", lw=0.6)
    ax.tick_params(length=0)
    ax.spines["bottom"].set_visible(False)
    ax.set_title(title, loc="left", weight="bold", pad=32, fontsize=11)
for ax, var1, var2, labels, cols in [
    (a, old.ordinary_morning, new.ordinary_morning, ["History", "Test"], [coal, blue]),
    (b, old.cold_day_morning, old.hot_day_morning, ["Cold", "Hot"], [blue, orange]),
]:
    y = np.arange(11)
    ax.set_yticks(y, old.hospital)
    ax.set_ylim(10.5, -0.5)
    ax.hlines(y, var1, var2, color="#adb3b9", lw=1.5)
    for i, vals in enumerate((var1, var2)):
        ax.scatter(
            vals,
            y,
            s=23,
            facecolors="white" if i == 0 else cols[i],
            edgecolors=cols[i],
            lw=1.15,
            label=labels[i],
            zorder=3,
        )
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.05, 1.01),
        ncol=2,
        frameon=False,
        borderpad=0,
        handletextpad=0.1,
        columnspacing=1.0,
    )
sets = ["All", "Top 10%", "Top 5%", "Top 1%", "Maximum"]
for t, col, sgn in [("History", coal, -1), ("Test", blue, 1)]:
    sel = (
        summary.loc[
            (summary.period == t)
            & (summary["sample"] == "All days")
            & (summary.comparison == "Acute")
            & (summary.band == "Morning")
        ]
        .set_index("peak_set")
        .loc[sets]
    )
    c.errorbar(
        sel["mean"],
        np.arange(len(sel)) + sgn * 0.14,
        xerr=[sel["mean"] - sel.trust_lo, sel.trust_hi - sel["mean"]],
        fmt="o",
        mfc="white" if sgn == -1 else col,
        color=col,
        label=t,
        ms=5,
        lw=1.3,
        capsize=2,
    )
c.set_yticks(range(5), ["All days", "Top 10%", "Top 5%", "Top 1%", "Maximum"])
c.set_ylim(4.5, -0.5)
c.legend(
    loc="lower left",
    bbox_to_anchor=(-0.03, 1.01),
    ncol=2,
    frameon=False,
    borderpad=0,
    handletextpad=0.1,
    columnspacing=1.0,
)
fig.text(
    0.49,
    0.065,
    "Daily peaks from 08:00 to before 12:00 at 11 acute hospitals (%)",
    ha="center",
    fontsize=10,
)
for ext in ("pdf", "png"):
    fig.savefig(HERE / f"timing.{ext}", dpi=200)

# Compare each temperature extreme against moderate temperatures at matched dates.
paired = pd.read_csv(HERE / "weather_matched.csv")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
fig.subplots_adjust(left=0.18, right=0.967, bottom=0.20, top=0.75, wspace=0.31)
cases = [("Cold morning", "Morning"), ("Hot afternoon", "Afternoon")]
for i, (label, band) in enumerate(cases):
    part = paired[(paired.weather == label) & (paired.band == band)]
    for j, item in enumerate(part.itertuples()):
        y = i * 2.7 + j
        col = blue if i == 0 else orange
        axes[0].plot([item.moderate, item.extreme], [y, y], lw=1.6, c="#a1a5aa")
        axes[0].scatter(
            item.moderate,
            y,
            facecolors="white",
            edgecolors=coal,
            lw=1.1,
            s=35,
            zorder=3,
            label="Moderate" if not i + j else None,
        )
        axes[0].scatter(item.extreme, y, color=col, s=35, zorder=3, label=label if j == 0 else None)
        axes[1].errorbar(
            item.difference,
            y,
            xerr=[
                [item.difference - item.calendar_trust_lo],
                [item.calendar_trust_hi - item.difference],
            ],
            color=col,
            fmt="D",
            ms=5,
            mfc="white",
            mew=1.3,
            capsize=3,
        )
for i, ax in enumerate(axes):
    ax.set_ylim(4.4, -0.7)
    ax.set_axisbelow(True)
    ax.grid(axis="x", c="#e4e6e9", lw=0.6)
    ax.tick_params(length=0, pad=6)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel(["Share of daily peaks (%)", "Difference (percentage points)"][i], labelpad=9)
    ax.set_title(
        ["a   Peak in the same period", "b   Difference from moderate days"][i],
        fontsize=10.5,
        loc="left",
        weight="bold",
        pad=8,
    )
    ax.axhline(1.85, c="#e4e6e9", lw=0.6)
axes[0].set_xlim(0, 100)
axes[0].set_yticks(
    [0, 1, 2.7, 3.7], ["Morning, history", "Morning, test", "Afternoon, history", "Afternoon, test"]
)
axes[1].set_yticks([])
axes[1].set_xlim(-12, 45)
axes[1].axvline(0, color=coal, lw=0.8)
fig.legend(
    loc="upper center",
    bbox_to_anchor=(0.52, 0.98),
    ncol=3,
    frameon=False,
    handletextpad=0.1,
    columnspacing=2,
    fontsize=10,
)
for ext in ("pdf", "png"):
    fig.savefig(HERE / f"weather_matched.{ext}", dpi=160)
