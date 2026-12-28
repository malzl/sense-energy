"""Plot half-hourly updates and the two transfer measures from aggregate scores."""

import os
from pathlib import Path
import pandas as pd
import numpy as np
import figure_style as fs

ROOT = Path(__file__).parent
OUT = Path(os.environ.get("AUDIT_FIGURES", ROOT / "figures"))
DATA = ROOT / "tables"
LABELS = {"sense": "SENSE", "uci": "Portugal"}
MODELS = {"bolt": "Chronos-Bolt Tiny", "c2": "Chronos-2"}


def compare(grid, folder):
    """Optimism retained at midnight against the share of the benefit captured. Not in the current paper."""
    # Keep both TinyTimeMixer values on their natural linear scale.
    fig = fs.plt.figure(figsize=(fs.TEXT_WIDTH, 2.52))
    axes = [
        fig.add_axes(d)
        for d in ([0.094, 0.235, 0.555, 0.638], [0.756, 0.235, 0.226, 0.638])
    ]
    for k, ax in enumerate(axes):
        fs.heading(ax, "ab"[k], ["Chronos models", "TinyTimeMixer"][k], pad=6)
        ax.set_xlim([(28, 65), (0, 23)][k])
        ax.set_xticks(([30, 35, 40, 45, 50, 55, 60, 65], [0, 5, 10, 15, 20])[k])
        ax.set_ylim([(13, 107), (-560, 60)][k])
        ax.set_yticks(([20, 40, 60, 80, 100], [-500, -400, -300, -200, -100, 0])[k])
        ax.grid(axis="y", color=fs.FAINT, lw=0.6)
        ax.set_axisbelow(True)
    fig.text(
        0.012,
        0.55,
        "Benefit captured without retraining (%)",
        rotation=90,
        ha="left",
        va="center",
        size=8,
    )
    fig.text(0.54, 0.022, "Optimism retained at midnight (%)", ha="center", size=8)
    for src, name, colour, marker in (
        ("sense", "SENSE", fs.MIDNIGHT, "o"),
        ("uci", "Portugal", fs.EARLY, "^"),
    ):
        for m, key in (
            ("bolt_tiny", "Bolt Tiny"),
            ("bolt_mini", "Bolt Mini"),
            ("c2", "Full"),
            ("c2_lora", "LoRA"),
            ("ttm", ""),
        ):
            row = grid.loc[src, m]
            ax = axes[int(m == "ttm")]
            x, y = row.retained, row.captured
            ax.plot(
                x,
                y,
                marker=marker,
                ms=5,
                color=colour,
                mew=0.5,
                mec="white",
                clip_on=False,
                zorder=4,
            )
            if m == "ttm":
                tag = f"{name} ({y:.0f}%)".replace("-", "−")
                dx, dy, align = (
                    (-1, 10, "right") if src == "sense" else (-10, -12, "left")
                )
            else:
                tag = key
                dx, dy, align = {
                    ("sense", "bolt_tiny"): (6, 0, "left"),
                    ("uci", "bolt_tiny"): (6, 0, "left"),
                    ("sense", "bolt_mini"): (6, 0, "left"),
                    ("uci", "bolt_mini"): (6, 0, "left"),
                    ("sense", "c2"): (-10, 9, "right"),
                    ("uci", "c2"): (-18, -7, "right"),
                    ("sense", "c2_lora"): (9, 9, "left"),
                    ("uci", "c2_lora"): (4, -8, "left"),
                }[src, m]
            line = (
                dict(arrowstyle="-", lw=0.45, color=colour, shrinkB=3, shrinkA=1)
                if m.startswith("c2")
                else None
            )
            ax.annotate(
                tag,
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                va="center",
                ha=align,
                fontsize=7.5,
                color=fs.INK,
                arrowprops=line,
            )
    handles = [
        fs.Line2D([0], [0], ls="none", marker=mk, color=c, ms=5, label=lab)
        for lab, mk, c in [("SENSE", "o", fs.MIDNIGHT), ("Portugal", "^", fs.EARLY)]
    ]
    axes[0].legend(handles=handles, loc="upper left", handlelength=0.8, borderpad=0.22)
    fs.save(fig, folder, "shares")


def _times(ax, labels=True):
    ax.set_xlim(0, 15)
    ax.set_xticks(fs.READING_TICKS)
    ax.set_xticklabels(fs.READING_TIMES if labels else [""] * len(fs.READING_TICKS))


def values(z, folder):
    """Appendix figure: the benefit of each update for both models and both electricity datasets."""
    fig = fs.plt.figure(figsize=(fs.TEXT_WIDTH, 3.7), layout="constrained")
    axes = fig.subplots(2, 2, sharex=True, sharey=True)
    series = [
        ("incumbent", "train", "training dates", fs.TRAIN_RECORDS, "-"),
        ("incumbent", "held", "same dates, held out", fs.WITHHELD, (0, (3, 1.5))),
        ("incumbent", "later", "later dates", fs.LATER, "-"),
        ("uniform", "later", "later dates, trained at random origins", fs.VARIED, (0, (1.5, 1.2))),
    ]
    for i, (m, model) in enumerate(MODELS.items()):
        for j, (s, dataset) in enumerate(LABELS.items()):
            ax = axes[i, j]
            fs.heading(ax, "abcd"[2 * i + j], model + ", " + dataset)
            fs.zero(ax, "y")
            for a, k, label, c, line in series:
                v = z.loc[m, s, a, k].sort_index().loc[0:15]
                np.testing.assert_array_equal(v.index, np.arange(16))
                assert abs(v["mean"].iloc[0]) < 1e-8 and -10.8 < v["mean"].min() and v["mean"].max() < 11
                ax.plot(v.index, v["mean"], label=label, color=c, lw=1.25, linestyle=line, solid_capstyle="butt")
            _times(ax, i == 1)
            ax.set(ylim=(-10.8, 11), yticks=[-10, -5, 0, 5, 10])
            if j == 0:
                ax.set_ylabel("Reduction in CRPS (%)")
            if i == 1:
                ax.set_xlabel("Forecast origin of the update")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=4)
    fs.save(fig, folder, "readings")


def retained(z, folder):
    """Optimism at each forecast origin for models fine-tuned at 16:30. Not in the current paper."""
    fig = fs.plt.figure(figsize=(fs.TEXT_WIDTH, 2.0), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    for j, (s, dataset) in enumerate(LABELS.items()):
        ax = axes[j]
        fs.heading(ax, "ab"[j], dataset)
        for m, line in [("bolt", "-"), ("c2", (0, (3, 1.5)))]:
            c = fs.MODEL_COLOURS[m]
            v = z.loc[m, s, "incumbent", "gain"].sort_index().loc[0:15]
            np.testing.assert_array_equal(v.index, np.arange(16))
            assert v.minimum.min() > 0 and v.maximum.max() < 1.25
            ax.fill_between(v.index, v.minimum, v.maximum, color=c, alpha=0.15, lw=0)
            ax.plot(v.index, v["mean"], color=c, label=MODELS[m], linestyle=line, lw=1.3)
        _times(ax)
        ax.set(ylim=(0, 1.25), yticks=[0, 0.3, 0.6, 0.9, 1.2])
        ax.set_xlabel("Forecast origin")
        if j == 0:
            ax.set_ylabel("Optimism\n(scaled CRPS)")
            ax.legend(loc="upper right", fontsize=fs.SMALL, handlelength=1.8, borderaxespad=0.2)
    fs.save(fig, folder, "gains")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    compare(pd.read_csv(DATA / "issue_shares.csv").set_index(["src", "model"]), OUT)
    df = (
        pd.read_csv(DATA / "issue_values.csv")
        .set_index(["model", "src", "arm", "metric", "extra"])
        .sort_index()
    )
    values(df, OUT)
    retained(df, OUT)
