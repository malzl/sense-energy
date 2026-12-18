"""Plot aggregate development results. No input series are read."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from experiments import OUT

COLORS = {"sense": "#046795", "uci": "#ba491b"}
LABELS = {"sense": "SENSE hospitals", "uci": "Portuguese customers"}


def read(tag, source, seed=103):
    return pd.read_csv(OUT / f"{tag}_{source}_{seed}_0.0001.csv")


def render():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.titleweight": "bold",
            "text.color": "#182937",
            "xtick.color": "#364856",
            "ytick.color": "#364856",
            "axes.labelcolor": "#293e4d",
            "pdf.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(12, 6.65), facecolor="white")
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1, 1.14], left=0.19, right=0.97, bottom=0.245, top=0.72, wspace=0.75
    )
    a, b = [fig.add_subplot(k) for k in gs]
    fig.text(
        0.028,
        0.93,
        "How the timing of training examples affects forecast accuracy",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.029,
        0.877,
        "Chronos-Bolt Tiny   /   595 hospital and 768 public customer forecasts   /   Retrospective development experiment",
        color="#405560",
        size=11,
    )
    for i, (source, color) in enumerate(COLORS.items()):
        y = 0.13 - 0.26 * i
        f = read("exposure", source)
        v = (
            f[(f.dose == 16) & (f.reference == "prior") & (f.metric == "crps")]
            .set_index("arm")
            .loc[["exact", "one", "fifteen", "context"]]
        )
        dots(a, v, y, color, LABELS[source])
        f = read("origins", source)
        v = (
            f[
                (f.dose == 16)
                & (f.ref == f.arm)
                & (f.ref_origin == 0)
                & (f.origin == 15)
                & (f.metric == "crps")
            ]
            .set_index("arm")
            .loc[["frozen", "prior_early", "exact_early", "exact_late"]]
        )
        dots(b, v, y, color, LABELS[source])
    a.set_yticks(
        np.arange(4)[::-1],
        ["Same issue time", "30 minutes later", "7.5 hours later", "As later history"],
    )
    b.set_yticks(
        np.arange(4)[::-1],
        ["Original model", "Earlier data only", "Labels at 16:30", "Labels at midnight"],
    )
    a.set_title("a   How the model saw the data", loc="left", pad=16, size=12)
    b.set_title("b   What new observations add", loc="left", pad=16, size=12)
    for ax in (a, b):
        ax.axvline(0, color="#536978", lw=1, ls="--", zorder=-1)
        ax.set_ylim(-0.45, 3.45)
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="x", color="#dfe6ea", lw=0.8, zorder=-2)
        ax.set_axisbelow(True)
    a.set_xlabel("CRPS reduction vs earlier training data (%)", labelpad=9)
    b.set_xlabel("CRPS reduction from 16:30 to midnight (%)", labelpad=9)
    a.set_xticks(np.arange(-10, 61, 10))
    fig.legend(
        *a.get_legend_handles_labels(),
        loc="center left",
        bbox_to_anchor=(0.018, 0.811),
        ncol=2,
        frameon=False,
    )
    fig.text(
        0.03,
        0.094,
        "Each case appeared 16 times. In a, the model trained on 63 steps. In b, the loss used just the 48 target readings.",
        size=10,
    )
    fig.text(
        0.03,
        0.053,
        "Positive values indicate lower error. Bars show paired 95% intervals over organisations or customers and dates, conditional on the fitted models.",
        size=9.6,
        color="#405560",
    )
    for ext in ["pdf", "png"]:
        fig.savefig(OUT / f"exposure_pilot.{ext}", dpi=160, facecolor="white")
    plt.close(fig)


def dots(ax, v, delta, color, label):
    ax.errorbar(
        v.gain,
        np.arange(len(v))[::-1] + delta,
        xerr=[v.gain - v.low, v.high - v.gain],
        fmt="o" if label.startswith("SENSE") else "s",
        color=color,
        lw=1.6,
        capsize=3,
        markersize=6.5,
        label=label,
        zorder=3,
    )


if __name__ == "__main__":
    render()
