"""Reproduce the two contrasts in the research note from aggregate tables."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from data import OUT

INK = "#192D3E"
WARM = "#AC441E"
COLD = "#12689C"
GREY = "#536B74"


def points(ax, values, labels, colours, offsets, xlim, xticks):
    n = len(labels)
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.58, n - 0.42)
    for i, series in enumerate(values):
        y = n - 1 - i
        if i % 2 == 0:
            ax.axhspan(y - 0.5, y + 0.5, color="#F4F7F9", lw=0, zorder=-2)
        for j, (mean, lower, upper) in enumerate(series):
            c = colours[j]
            loc = y + offsets[j]
            ax.plot([lower, upper], [loc, loc], color=c, lw=1.6, solid_capstyle="round")
            ax.scatter(
                mean,
                loc,
                c=c,
                s=29,
                marker=["o", "s", "^"][j],
                edgecolors="white",
                linewidths=0.6,
                zorder=3,
            )
    ax.axvline(0, color=GREY, lw=0.9, zorder=-1)
    ax.set_yticks(range(n), labels[::-1], fontsize=9.1, color=INK)
    ax.set_xticks(xticks)
    ax.tick_params(length=0, pad=6)
    ax.grid(axis="x", lw=0.6, color="#DCE4E8", zorder=-1)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)


def plot():
    table = pd.read_csv(OUT / "main_results.csv")
    table = table[(table.seed == 21) & (table.comparison == "artificial")]
    axes_rows = [
        ("SENSE   Chronos-2, low rank", "sparse", "c2", "lora"),
        ("SENSE   Chronos-2, daily origins", "dense", "c2", "full"),
        ("SENSE   Chronos-2, fixed sample", "sparse", "c2", "full"),
        ("SENSE   Chronos-3, frozen", "sparse", "c3", "zero"),
        ("SENSE   Chronos-3, adapted", "sparse", "c3", "last six blocks"),
        ("Retail sales   Chronos-2, full", "store", "c2pair", "full"),
        ("Electricity prices   Chronos-2, full", "epf", "c2pair", "full"),
    ]
    rows = []
    repeated = pd.read_csv(OUT / "repeated.csv")
    for _, dataset, model, method in axes_rows:
        sub = table[
            (table.dataset == dataset) & (table.model == model) & (table.recipe == method)
        ].set_index("sample")
        if dataset in ("sparse", "epf") and method == "full":
            sub = repeated[
                (repeated.dataset == dataset) & (repeated.comparison == "synthetic")
            ].set_index("sample")
        if dataset == "dense":
            daily = pd.read_csv(OUT / "daily_sampling.csv")
            sub = (
                daily[daily.exposure == "artificial"]
                .set_index("sample")
                .rename(index={"sampled": "training"})
            )
        rows.append(sub.loc[["training", "later"], ["gain", "lo", "hi"]].to_numpy())
    comp = pd.read_csv(OUT / "phase_comparisons.csv")
    comp = comp[(comp.model == "c3") & (comp.kind == "mask") & (comp.seed == 21)].set_index(
        "sample"
    )
    b = comp.loc[
        ["supplied", "withheld", "excluded", "later"], ["phase_gain", "lo", "hi"]
    ].to_numpy()
    plt.rcParams.update(
        {
            "font.size": 9,
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "text.color": INK,
        }
    )
    fig = plt.figure(figsize=(10.5, 4.35))
    a = fig.add_axes([0.221, 0.218, 0.314, 0.56])
    c = fig.add_axes([0.753, 0.218, 0.222, 0.56])
    points(
        a,
        rows,
        [r[0] for r in axes_rows],
        [WARM, COLD],
        [0.14, -0.14],
        (-6, 59),
        [0, 10, 20, 30, 40, 50],
    )
    points(
        c,
        [[v] for v in b],
        [
            "Supplied in training",
            "Withheld in training",
            "Other dates in\nthe same period",
            "Later dates",
        ],
        ["#5A4388"],
        [0],
        (-6, 41),
        [0, 10, 20, 30, 40],
    )
    a.set_xlabel("CRPS reduction with the synthetic input (%)", labelpad=9)
    c.set_xlabel("CRPS reduction with the original draw (%)", labelpad=9)
    fig.text(0.017, 0.92, "a    Removing the synthetic input", size=12, weight="bold")
    fig.text(0.568, 0.92, "b    Replacing synthetic temperature", size=12, weight="bold")
    for x, label, col, symbol in [
        (0.031, "Fine-tuning sample", WARM, "o"),
        (0.236, "Later dates", COLD, "s"),
    ]:
        fig.add_artist(
            plt.Line2D(
                [x], [0.842], marker=symbol, ls="none", color=col, ms=5, transform=fig.transFigure
            )
        )
        fig.text(x + 0.014, 0.831, label, color=col)
    fig.text(
        0.568,
        0.831,
        "One Chronos-3 fit with random input subsets at SENSE sites",
        size=8.8,
        color=GREY,
    )
    fig.text(
        0.017,
        0.022,
        "Chronos-2 with a fixed SENSE sample and electricity prices each use three runs. Other estimates use one run. Lines show 95% resampling intervals.",
        size=8.8,
        color=GREY,
    )
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"synthetic_inputs.{ext}", dpi=180, facecolor="white")
    plt.close(fig)


def ranking():
    df = pd.read_csv(OUT / "chronos3_choice.csv", dtype={"kind": str})
    fig = plt.figure(figsize=(10.5, 4.4))
    a = fig.add_axes([0.165, 0.235, 0.355, 0.532])
    b = fig.add_axes([0.611, 0.235, 0.355, 0.532])
    labels = ["30% of dates", "50% of dates", "All dates", "Separate refits"]
    for ax, sample, lim, tt in [
        (a, "training", (1.25, 6.45), [2, 3, 4, 5, 6]),
        (b, "later", (10.63, 11.38), [10.7, 10.9, 11.1, 11.3]),
    ]:
        sel = df[df["sample"] == sample].set_index("kind")
        for i, k in enumerate(["r30", "r50", "11", "refit"]):
            row = sel.loc[k]
            y = 3 - i
            x1, x2 = row.real, row.synthetic
            if i % 2 == 0:
                ax.axhspan(y - 0.47, y + 0.47, color="#F4F7F9", lw=0, zorder=-2)
            ax.plot([x1, x2], [y, y], color="#9AABB5", lw=1.5, zorder=1)
            for x, right, color, mark in [(x1, x1 > x2, COLD, "o"), (x2, x2 > x1, WARM, "s")]:
                ax.scatter(
                    x, y, color=color, s=36, edgecolor="white", linewidth=0.7, marker=mark, zorder=2
                )
                ax.annotate(
                    f"{x:.2f}",
                    (x, y),
                    xytext=(7 if right else -7, 0),
                    textcoords="offset points",
                    va="center",
                    ha="left" if right else "right",
                    color=color,
                    size=9,
                )
        ax.set_yticks(range(4), labels[::-1] if ax is a else [""] * 4, fontsize=9.7)
        ax.set(xlim=lim, ylim=(-0.54, 3.54), xticks=tt)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", lw=0.6, color="#DCE4E8", zorder=-1)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.set_xlabel("Scaled CRPS", labelpad=7)
    fig.text(0.017, 0.919, "Chronos-3 forecasts with one temperature input", size=13, weight="bold")
    for x, label, col, symbol in [
        (0.617, "Issued temperature", COLD, "o"),
        (0.802, "Synthetic temperature", WARM, "s"),
    ]:
        fig.add_artist(
            plt.Line2D(
                [x], [0.93], marker=symbol, ls="none", color=col, ms=5, transform=fig.transFigure
            )
        )
        fig.text(x + 0.014, 0.919, label, color=col)
    fig.text(0.019, 0.796, "Issued in training", size=9.3, color=GREY)
    fig.text(0.165, 0.796, "a    Training dates", weight="bold", size=10.6)
    fig.text(0.611, 0.796, "b    Later dates", weight="bold", size=10.6)
    fig.text(
        0.019,
        0.036,
        "Lower scores indicate more accurate forecasts. Scales differ between panels. In the first three rows, training always included synthetic temperature.\nEach row uses the same 77 SENSE sites and 2,464 cases per period. The last row compares two models, each trained with just one input.",
        color=GREY,
        size=8.5,
        linespacing=1.4,
    )
    for ext in ["pdf", "png"]:
        fig.savefig(OUT / f"temperature_choice.{ext}", dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
    ranking()
