"""Plots for the separate note on forecasts trained at several issue times."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[4]
D = ROOT / "results/experiments/icml_comparison/recall/transfer_views/paired_times"
P = ROOT / "results/papers/icml_forecast_transfer_tests/figures"
INK = "#18334B"
BLUE = "#24659c"
TEAL = "#00786C"
ORANGE = "#BE4E16"
SHADE = "#F9E6D9"
SOFT = "#E5EBEF"
GREY = "#627485"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.labelcolor": INK,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.labelsize": 8.3,
        "ytick.labelsize": 8.3,
    }
)
SOURCES = {"sense": "SENSE", "uci": "Portugal"}
MODELS = {"bolt": "Chronos-Bolt Tiny", "c2": "Chronos-2"}


def line(label, c, mark="o"):
    return Line2D([], [], marker=mark, color=c, ms=4, lw=1.8, label=label)


def base(ax):
    ax.yaxis.grid(True, color=SOFT, lw=0.7)
    ax.axhline(0, color="#7A909C", lw=0.8, zorder=1)


def finish(fig, name):
    fig.savefig(
        P / (name + ".pdf"), bbox_inches="tight", pad_inches=0.045, metadata={"CreationDate": None}
    )
    plt.close(fig)


def rule():
    data = pd.read_csv(D / "identity.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 3.98), sharex=True, sharey=True)
    for i, (model, title) in enumerate(MODELS.items()):
        for j, (s, dataset) in enumerate(SOURCES.items()):
            ax = axes[i, j]
            x = data[(data.model == model) & (data.source == s)]
            base(ax)
            ax.set_title(f"{'abcd'[i * 2 + j]}   {title}, {dataset}", pad=5)
            for k in x.query("reversal==1").extra:
                ax.axvspan(k - 0.5, k + 0.5, color=SHADE, lw=0, zorder=-2)
            ax.plot(x.extra, x.difference, "s-", color=ORANGE, ms=3.1, lw=1.7)
            ax.plot(x.extra, x.value, "o-", color=TEAL, ms=3.5, lw=1.7)
            ax.set(
                xlim=(-0.45, 15.5),
                ylim=(-0.31, 0.78),
                yticks=[-0.2, 0, 0.2, 0.4, 0.6],
                xticks=np.arange(0, 16, 3),
            )
    fig.subplots_adjust(hspace=0.40, wspace=0.10, left=0.105, right=0.99, top=0.81, bottom=0.15)
    fig.text(0.017, 0.494, "Scaled CRPS units", rotation=90, va="center", ha="center")
    fig.text(0.54, 0.018, "Additional half-hourly readings since 16:30", ha="center")
    fig.legend(
        handles=[
            line("Gain on withheld days", TEAL),
            line("Difference in training gains", ORANGE, "s"),
            Patch(facecolor=SHADE, label="Reversal of the decision"),
        ],
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.512, 1),
        frameon=False,
        columnspacing=1.35,
        handlelength=1.9,
        fontsize=8.7,
    )
    finish(fig, "reversal")


if __name__ == "__main__":
    P.mkdir(exist_ok=True, parents=True)
    rule()
