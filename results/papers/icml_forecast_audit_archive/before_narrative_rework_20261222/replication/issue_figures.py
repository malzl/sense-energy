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
    fig.text(0.54, 0.022, "Training gain retained at midnight (%)", ha="center", size=8)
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


def values(z, folder):
    fig = fs.plt.figure(figsize=(fs.TEXT_WIDTH, 3.98))
    series = [
        ("incumbent", "train", "Training records", fs.EARLY, "o", "-"),
        ("incumbent", "held", "Same records held out", fs.INK, "s", (0, (4, 2))),
        ("incumbent", "later", "Later, trained for 16:30", fs.MIDNIGHT, "^", "-"),
        ("uniform", "later", "Later, random time", fs.BOLT_HISTORY, "D", (0, (2, 1.3))),
    ]
    for i, (m, model) in enumerate(MODELS.items()):
        for j, (s, dataset) in enumerate(LABELS.items()):
            ax = fig.add_axes([0.09 + 0.472 * j, 0.56 - 0.404 * i, 0.41, 0.30])
            fs.heading(ax, "abcd"[2 * i + j], model + " in " + dataset, pad=4)
            ax.set(
                xticks=[0, 3, 6, 9, 12, 15],
                xlim=(-0.2, 15.2),
                yticks=[-10, -5, 0, 5, 10],
                ylim=(-10.8, 11),
            )
            ax.grid(axis="y", color=fs.FAINT, lw=0.55)
            fs.reference(ax, ls="-", lw=0.65)
            for a, k, label, c, mk, line in series:
                v = z.loc[m, s, a, k].sort_index().loc[0:15]
                np.testing.assert_array_equal(v.index, np.arange(16))
                y = v["mean"]
                assert (
                    abs(y.iloc[0]) < 1e-8
                    and y.min() > ax.get_ylim()[0]
                    and y.max() < ax.get_ylim()[1]
                )
                ax.plot(
                    v.index,
                    y,
                    label=label,
                    color=c,
                    lw=1.35,
                    linestyle=line,
                    marker=mk,
                    markevery=[3, 6, 9, 12, 15],
                    ms=3,
                    mec="white",
                    mew=0.35,
                    clip_on=False,
                )
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.51, 1.00),
        ncol=4,
        columnspacing=1.3,
        handlelength=2.3,
    )
    fig.text(
        0.004,
        0.50,
        "Reduction in CRPS from 16:30 (%)",
        rotation=90,
        va="center",
        size=8,
    )
    fig.text(
        0.53, 0.025, "Additional half-hourly readings since 16:30", ha="center", size=8
    )
    fs.save(fig, folder, "readings")


def retained(z, folder):
    fig = fs.plt.figure(figsize=(fs.TEXT_WIDTH, 1.96))
    for j, (s, dataset) in enumerate(LABELS.items()):
        ax = fig.add_axes([0.09 + 0.472 * j, 0.26, 0.41, 0.55])
        fs.heading(ax, "ab"[j], dataset, pad=4)
        ax.set(
            xticks=[0, 3, 6, 9, 12, 15],
            xlim=(-0.2, 15.2),
            yticks=[0, 0.3, 0.6, 0.9, 1.2],
            ylim=(0, 1.25),
        )
        ax.grid(axis="y", color=fs.FAINT, lw=0.55)
        for m, c, marker, line in [
            ("bolt", fs.MIDNIGHT, "o", "-"),
            ("c2", fs.EARLY, "s", (0, (4, 2))),
        ]:
            v = z.loc[m, s, "incumbent", "gain"].sort_index().loc[0:15]
            np.testing.assert_array_equal(v.index, np.arange(16))
            assert v.minimum.min() > 0 and v.maximum.max() < 1.25
            ax.fill_between(v.index, v.minimum, v.maximum, color=c, alpha=0.14, lw=0)
            ax.plot(
                v.index,
                v["mean"],
                color=c,
                label=MODELS[m],
                marker=marker,
                ms=3,
                mec="white",
                mew=0.35,
                linestyle=line,
                lw=1.3,
                clip_on=False,
            )
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.51, 1.03),
        ncol=2,
        columnspacing=1.3,
        handlelength=2.3,
    )
    fig.text(0.004, 0.54, "Gain (scaled CRPS)", rotation=90, va="center", size=8)
    fig.text(
        0.53, 0.012, "Additional half-hourly readings since 16:30", ha="center", size=8
    )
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
