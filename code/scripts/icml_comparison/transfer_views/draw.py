"""Aggregate figures for the separate study note."""

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "results/experiments/icml_comparison/recall/transfer_views"
DOC = ROOT / "results/papers/icml_forecast_followup"
FIG = DOC / "figures"
FIG.mkdir(exist_ok=True, parents=True)
mpl.rcParams.update(
    {
        "font.family": "Lato",
        "font.size": 9,
        "text.color": "#203042",
        "ytick.color": "#3d5267",
        "xtick.color": "#3d5267",
        "axes.labelcolor": "#203042",
        "axes.edgecolor": "#a0adb9",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "ytick.major.size": 0,
        "xtick.major.size": 3,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.grid.axis": "y",
        "grid.color": "#dce4e9",
        "grid.linewidth": 0.6,
        "pdf.fonttype": 42,
        "axes.titleweight": "bold",
        "axes.titlesize": 10.2,
        "lines.solid_capstyle": "round",
    }
)
BLUE = "#1568a5"
TEAL = "#008470"
RUST = "#c34a19"
GRAY = "#56687e"
INK = "#192d46"
ORANGE = "#cb8100"
PURPLE = "#794d95"
PAIRS = [("sense", "bolt"), ("sense", "c2"), ("uci", "bolt"), ("uci", "c2")]
SRC = {"sense": "SENSE", "uci": "Portugal"}
MODEL = {"bolt": "Chronos-Bolt Tiny", "c2": "Chronos-2"}


def save(fig, file):
    fig.savefig(FIG / (file + ".pdf"), bbox_inches="tight", pad_inches=0.05)
    fig.savefig(FIG / (file + ".png"), dpi=165, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def key(fig, items, n, y=1.04):
    lines = [Line2D([0], [0], label=label, c=colour, lw=2, ls=ls) for label, colour, ls in items]
    fig.legend(
        handles=lines,
        ncol=n,
        loc="upper center",
        frameon=False,
        bbox_to_anchor=(0.51, y),
        columnspacing=1.6,
        handlelength=2,
    )


def name(ax, i, s, m):
    ax.set_title("abcd"[i] + "    " + SRC[s] + "   ·   " + MODEL[m], loc="left", pad=7)


def waterfall():
    data = pd.read_csv(OUT / "decomposition.csv")
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 4.7), sharey=True, sharex=True)
    for i, ((s, m), ax) in enumerate(zip(PAIRS, axes.flat)):
        name(ax, i, s, m)
        v = data.query('source==@s and model==@m and method=="withheld"').set_index("metric").value
        a, b, c = v.combined, v.existing, v.reported
        values = [a, b - a, c - b, c]
        assert np.isclose(b - a, -v.retrain) and np.isclose(c - b, -v.reuse)
        ax.axhline(0, color=GRAY, lw=0.85)
        ax.set_ylim(-0.56, 1.01)
        ax.set_yticks([-0.4, 0, 0.4, 0.8])
        for k, end in enumerate([a, b, c]):
            ax.plot([k + 0.29, k + 0.71], [end] * 2, c=GRAY, lw=0.8, ls=":")
        for j, (amount, base, col) in enumerate(zip(values, [0, a, b, 0], [TEAL, BLUE, RUST, INK])):
            ax.bar(j, amount, bottom=base, width=0.58, color=col, zorder=3)
            high = max(base, base + amount)
            if j == 3 and amount < 0:
                ax.text(
                    j,
                    amount - 0.04,
                    f"{amount:.2f}".replace("-", "−"),
                    ha="center",
                    va="top",
                    weight="bold",
                )
            else:
                ax.text(
                    j,
                    high + 0.035,
                    f"{amount:.2f}".replace("-", "−"),
                    ha="center",
                    va="bottom",
                    weight="bold",
                )
        ax.set_xticks(
            range(4),
            [
                "Total\ngain",
                "Subtract gain\nfrom retraining",
                "Subtract effect\nof target reuse",
                "Backtest\nestimate",
            ],
        )
    fig.supylabel("Reduction in scaled CRPS", x=0.05, fontsize=10)
    fig.subplots_adjust(hspace=0.37, wspace=0.14, left=0.12, right=0.99, top=0.95, bottom=0.10)
    save(fig, "decomposition")


def profiles(controls=False):
    data = pd.read_csv(OUT / "curves.csv")
    custom = (
        [
            ("real_gain", "New readings", BLUE, "-"),
            ("repeat_gain", "One week earlier", RUST, "--"),
            ("mask_gain", "Missing values", PURPLE, ":"),
        ]
        if controls
        else [
            ("incumbent", "16:30 only", BLUE, "-"),
            ("midnight", "Midnight only", RUST, "--"),
            ("uniform", "Random time", TEAL, "-"),
        ]
    )
    fig, axes = plt.subplots(2, 2, figsize=(8.1, 4.65), sharex=True)
    for i, ((s, m), ax) in enumerate(zip(PAIRS, axes.flat)):
        name(ax, i, s, m)
        for arm, label, colour, ls in custom:
            z = data.query("source==@s and model==@m and arm==@arm and extra>=0")
            if len(z) != 16:
                plt.close(fig)
                return
            ax.plot(z.extra, z.value, color=colour, lw=1.85, ls=ls, marker="o", ms=2.4)
        ax.set_xticks([0, 3, 7, 11, 15], ["16:30", "18:00", "20:00", "22:00", "00:00"])
        ax.set_xlim(-0.15, 15.15)
        if controls:
            ax.set_ylim(bottom=min(ax.get_ylim()[0], 0))
        else:
            lo, hi = ax.get_ylim()
            mid = (lo + hi) / 2
            ax.set_ylim(mid - 0.8, mid + 0.8)
    key(fig, [(b, c, d) for _, b, c, d in custom], 3, 1.04)
    fig.supylabel(
        ("Training gain" if controls else "Mean loss on later dates") + " (scaled CRPS)",
        x=0.01,
        fontsize=10,
    )
    fig.supxlabel("Issue time", fontsize=10, y=-0.015)
    fig.subplots_adjust(hspace=0.38, wspace=0.21, left=0.10, right=0.98, top=0.885, bottom=0.10)
    save(fig, "substitution" if controls else "issue_times")


def scatter():
    data = pd.read_csv(OUT / "all_models.csv").query('arm=="all_leads"').copy()
    styles = {
        "bolt_tiny": ("Bolt Tiny", BLUE),
        "bolt_mini": ("Bolt Mini", PURPLE),
        "c2": ("Chronos-2", TEAL),
        "c2_lora": ("Chronos-2 LoRA", ORANGE),
        "ttm": ("TinyTimeMixer", GRAY),
        "linear": ("Linear", RUST),
        "patch": ("Patch model", INK),
    }
    fig, axs = plt.subplots(1, 2, figsize=(8.1, 3.55), gridspec_kw={"width_ratios": [1.1, 1]})
    for i, (ax, subset, title) in enumerate(
        zip(axs, [list(styles)[:4], list(styles)[4:]], ["Chronos models", "Other models"])
    ):
        ax.set_title("ab"[i] + "    " + title, loc="left")
        ax.set_xlim((0, 6) if i == 0 else (0, 65))
        ax.set_ylim((0, 11) if i == 0 else (0, 26))
        for model in subset:
            d = data[data.model == model]
            label, col = styles[model]
            ax.scatter(
                d.retrain,
                d.gap,
                color=col,
                s=31,
                label=label,
                alpha=0.87,
                edgecolor="white",
                linewidth=0.45,
            )
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.29),
            ncol=2,
            frameon=False,
            handletextpad=0.3,
            columnspacing=0.8,
        )
    axs[0].set_ylabel("Gap on training records (points)")
    for ax in axs:
        ax.set_xlabel("Additional gain from retraining (points)")
    fig.subplots_adjust(wspace=0.19, left=0.08, right=0.985, top=0.93, bottom=0.31)
    save(fig, "configurations")


if __name__ == "__main__":
    waterfall()
    profiles()
    profiles(True)
    scatter()
