"""Aggregate comparisons across issue times. No site values are written."""

import matplotlib

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parents[5] / "results/experiments/icml_comparison/followup/waiting"
vol = pd.read_csv(out / "volumes.csv")
dec = pd.read_csv(out / "decisions.csv")
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
fig.subplots_adjust(left=0.07, right=0.99, wspace=0.36, top=0.75, bottom=0.22)
for a, title, ytitle in zip(
    axes,
    ("a   Forecast accuracy", "b   Value of waiting", "c   Timing decisions"),
    ("Reduction in CRPS (%)", "Maximum total fee (units)", "Cost reduction (%)"),
    strict=True,
):
    a.set_title(title, loc="left", size=11, weight="bold", pad=10)
    a.set_ylabel(ytitle, size=9)
    a.axhline(0, color="#89949c", lw=0.8)
    a.spines[["right", "top"]].set_visible(False)
    a.tick_params(labelsize=8)
for src, name, color, mark in [
    ("sense", "SENSE", "#0072B2", "o"),
    ("uci", "Portugal", "#D55E00", "s"),
]:
    v = vol[vol.data == src]
    for ax, y, low, high in (
        (axes[0], "crps_gain", "crps_lo", "crps_hi"),
        (axes[1], "break_even", "break_lo", "break_hi"),
    ):
        x = np.arange(len(v))
        ax.fill_between(x, v[low], v[high], color=color, lw=0, alpha=0.12)
        ax.plot(x, v[y], color=color, marker=mark, lw=1.6, ms=3, label=name)
        ax.set_xticks([0, 5, 11, 15], ["16:30", "19:00", "22:00", "00:00"])
        ax.set_xlabel("Forecast issue time", size=9)
    v = dec[dec.data == src]
    off = 0.1 if src == "uci" else -0.1
    x = np.arange(len(v))
    axes[2].errorbar(
        x + off,
        v.fixed_gain,
        yerr=[v.fixed_gain - v.fixed_lo14, v.fixed_hi14 - v.fixed_gain],
        color=color,
        fmt=mark,
        ms=4,
        capsize=2,
        lw=1,
    )
    axes[2].set_xticks(x, [f"{z:g}" for z in v.per_hour])
    axes[2].set_xlabel("Hourly fee (units)", size=9)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False)
fig.text(
    0.01,
    0.025,
    "A unit costs as much as an imbalance of 1% of historical mean daily volume. Panel c compares the learned decision with a fixed time selected on earlier dates.",
    fontsize=8,
)
fig.savefig(out / "timing.pdf")
fig.savefig(out / "timing.png", dpi=180)
