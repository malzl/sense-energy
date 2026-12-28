"""Visual comparison of forecast updates after statistical calibration."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

P = Path(__file__).resolve().parents[4] / "results/papers/icml_temperature_update"
a = pd.read_csv(P / "empirical.csv")
ink = "#18334B"
orange = "#B74913"
green = "#007869"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
    }
)
fig, axes = plt.subplots(1, 2, figsize=(7, 2.52), sharey=True)
for ax, (arm, title) in zip(
    axes,
    [("early", "a    Calibration on 00 UTC errors"), ("late", "b    Calibration on 12 UTC errors")],
    strict=True,
):
    ax.set_title(title, loc="left", weight="bold", color=ink, fontsize=9.6)
    ax.set(
        xlim=(3, 25),
        ylim=(-0.175, 0.242),
        xticks=[4, 8, 12, 16, 20, 24],
        yticks=[-0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15, 0.2],
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E5EBEF", lw=0.8)
    ax.axhline(0, color="#7A909C", lw=0.95)
    for code, label, c, mark in [
        ("held", "Date withheld", green, "o"),
        ("included", "Date included", orange, "s"),
    ]:
        x = a[(a.minimum == 25) & (a.correction == arm) & (a.metric == code)].sort_values("n")
        ax.fill_between(x.n, x.lo, x.hi, color=c, alpha=0.12, lw=0)
        ax.plot(x.n, x.value, color=c, lw=1.65, marker=mark, ms=3.7, label=label)
axes[0].set_ylabel("Reduction in CRPS (°C)")
fig.subplots_adjust(wspace=0.12, left=0.13, right=0.99, top=0.72, bottom=0.22)
fig.text(0.55, 0.006, "Number of two-day periods used for calibration", ha="center")
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="upper center",
    ncol=2,
    bbox_to_anchor=(0.54, 1.04),
    frameon=False,
)
fig.savefig(
    P / "calibration.pdf", bbox_inches="tight", pad_inches=0.05, metadata={"CreationDate": None}
)
