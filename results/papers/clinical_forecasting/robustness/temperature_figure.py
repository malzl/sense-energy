"""Aggregate comparison for the research note. No source meter readings or identifiers."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

B = Path(__file__).resolve().parents[1] / "audit_dec"
mpl.rcParams.update(
    {
        "font.size": 10,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
    }
)
tab = pd.read_csv(B / "by_group.csv")
fig, axes = plt.subplots(1, 2, figsize=(10.1, 5.55), sharey=True)
fig.subplots_adjust(left=0.095, right=0.986, wspace=0.12, top=0.74, bottom=0.30)
cols = ["#146791", "#ad4a18"]
handles = [
    Line2D([0], [0], ms=7, ls="none", marker=m, color=c)
    for c, m in zip(cols, ["o", "s"], strict=True)
]
fig.legend(
    handles,
    ["Chronos-3 Large", "LightGBM"],
    frameon=False,
    ncol=2,
    loc="upper right",
    bbox_to_anchor=(0.987, 0.853),
    handlelength=0.9,
    columnspacing=1.6,
)
for ax, key, lab in zip(axes, ["cold", "hot"], ["a    Cold days", "b    Hot days"], strict=True):
    sub = tab[tab.condition == key]
    ax.set_title(f"{lab}  ({sub.n.sum()} sites)", loc="left", size=11, weight="bold", pad=9)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dfe6ea", linewidth=0.8)
    ax.axhline(0, color="#667582", lw=0.8)
    for offset, mean, lb, ub, mark, c in [
        (-0.115, "gain", "lower", "upper", "o", cols[0]),
        (0.115, "trees", "tree_lo", "tree_hi", "s", cols[1]),
    ]:
        v = sub[mean].to_numpy()
        ax.errorbar(
            sub.group + offset,
            v,
            yerr=np.stack([v - sub[lb], sub[ub] - v]),
            fmt=mark,
            ms=6.6,
            color=c,
            ecolor=c,
            elinewidth=1.45,
            capsize=2.7,
            mec="white",
            mew=0.7,
        )
    ax.set_ylim(-0.58, 3.15)
    ax.set_xlim(0.5, 5.5)
    ax.set_yticks(np.arange(-0.5, 3.1, 0.5))
    ax.set_xticks(np.arange(1, 6), ["Lowest", "2", "3", "4", "Highest"])
    ax.tick_params(pad=4)
axes[0].set_ylabel("Reduction in CRPS (percentage points)", labelpad=8)
fig.text(
    0.535,
    0.207,
    "Sites grouped by the difference in imports on cold or hot days, June 2024 to May 2025",
    ha="center",
    fontsize=10.4,
)
fig.savefig(
    B.parent / "focused/figures/temperature_by_history.pdf", bbox_inches="tight", pad_inches=0.045
)
