"""Draw the paired electricity panels from aggregate CRPS summaries only."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[3]
INPUT = ROOT / "results/experiments/icml_comparison/overlap"
OUTPUT = ROOT / "results/papers/icml_time_scale/figures/clinical.pdf"

# Keep the three encodings in their order of introduction in the manuscript.
FORECASTS = (
    ("score_coarse", "Direct", "#CF6626", "s"),
    ("score_repeated", "Repeated", "#24669A", "o"),
    ("score_original", "Original", "#138575", "^"),
)
ACCESS = (
    ("frozen", "Frozen checkpoint"),
    ("disjoint", "Other series, earlier"),
    ("prefix", "Same series, earlier"),
    ("contemporary", "Other series, full period"),
    ("full", "Same series, full period"),
)
PANELS = (
    ("sense", "SENSE", "a", 19_964, 77),
    ("uci", "Portugal", "b", 27_760, 80),
)
INK = "#172733"
GREY = "#465866"
WIDTH = 6.7
HEIGHT = 2.15


def load_summary(source, n, series):
    frame = pd.read_csv(INPUT / f"units_{source}.csv")
    frame = frame[
        frame["metric"].eq("crps") & frame["kind"].isin([f[0] for f in FORECASTS])
    ].set_index(["kind", "arm"], verify_integrity=True)
    assert len(frame) == len(FORECASTS) * len(ACCESS)
    assert (frame.n == n).all() and (frame.series == series).all()
    assert frame["n_seeds"].eq(3).all()
    assert (frame.low <= frame.estimate).all() and (frame.estimate <= frame.high).all()
    assert frame.low.min() > 4 and frame.high.max() < 22
    # Match the independent fixed-target decomposition before drawing the figure.
    check = pd.read_csv(INPUT.parent / "decomposition.csv")
    check = check[(check.source == source) & (check.metric == "crps")].set_index("model")
    for arm, _ in ACCESS:
        original = check.loc[f"bolt_tiny_{arm}", ["coarse", "repeat", "original"]].to_numpy(float)
        np.testing.assert_allclose(
            [frame.loc[(kind, arm), "estimate"] for kind, *_ in FORECASTS],
            original,
            rtol=1e-10,
        )
    return frame


def draw():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.3,
            "pdf.fonttype": 42,
            "pdf.compression": 9,
            "axes.linewidth": 0.6,
            "text.color": INK,
            "ytick.color": INK,
            "xtick.color": GREY,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, HEIGHT), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.247, right=0.985, bottom=0.185, top=0.808, wspace=0.105)
    y = np.arange(len(ACCESS))[::-1]
    fig.text(0.012, 0.858, "Continued training", weight="bold", va="center")
    for ax, (source, label, panel, n, series) in zip(axes, PANELS, strict=True):
        frame = load_summary(source, n, series)
        ax.set(xlim=(4, 22), ylim=(-0.51, 4.51))
        ax.set_xticks([5, 10, 15, 20])
        ax.set_yticks(y, labels=[""] * len(y))
        ax.tick_params(axis="x", length=2, pad=2, labelsize=8, width=0.6)
        ax.tick_params(axis="y", length=0)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#637681")
        for j in [1, 3]:
            ax.axhspan(j - 0.5, j + 0.5, fc="#F1F4F6", ec="none", zorder=0)
        ax.axhline(3.5, color="#B5C3CC", lw=0.55)
        ax.text(
            0,
            1.08,
            panel + "   " + label,
            transform=ax.transAxes,
            weight="bold",
            va="center",
            fontsize=9,
        )
        ax.text(
            1,
            1.08,
            f"{n:,} site days" if source == "sense" else f"{n:,} customer days",
            transform=ax.transAxes,
            ha="right",
            va="center",
            color=GREY,
            fontsize=8,
        )
        for offset, (kind, _, colour, marker) in zip([0.258, 0, -0.258], FORECASTS, strict=True):
            group = frame.loc[kind].loc[[arm for arm, _ in ACCESS]]
            v = group.estimate.to_numpy()
            ax.errorbar(
                v,
                y + offset,
                xerr=[v - group.low.to_numpy(), group.high.to_numpy() - v],
                fmt=marker,
                ms=4.2 if marker != "^" else 4.9,
                markeredgecolor="white",
                mew=0.42,
                color=colour,
                ecolor=colour,
                elinewidth=1.05,
                capsize=0,
                zorder=3,
            )
    for k, (_, label) in zip(y, ACCESS, strict=True):
        fy = fig.transFigure.inverted().transform(axes[0].transData.transform((0, k)))[1]
        fig.text(0.012, fy, label, va="center", fontsize=8.15)
    handles = [
        Line2D(
            [],
            [],
            marker=marker,
            markersize=5,
            linewidth=1.15,
            color=colour,
            label=label,
            markeredgecolor="white",
            markeredgewidth=0.4,
        )
        for _, label, colour, marker in FORECASTS
    ]
    fig.legend(
        handles=handles,
        ncols=3,
        loc="center",
        bbox_to_anchor=(0.50, 0.958),
        frameon=False,
        handlelength=1.9,
        handletextpad=0.45,
        columnspacing=2.5,
        borderaxespad=0,
        borderpad=0,
        fontsize=8.4,
    )
    fig.text(
        0.616, 0.034, "CRPS (% of historical mean demand)", ha="center", va="center", fontsize=8.5
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUTPUT,
        metadata={"Title": "Forecast accuracy by time representation and access to training data"},
    )
    plt.close(fig)


if __name__ == "__main__":
    draw()
