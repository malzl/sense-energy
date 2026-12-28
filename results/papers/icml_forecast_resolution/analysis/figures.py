"""Figures for the anonymous manuscript. Only synthetic paths and aggregate scores."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

B = Path(__file__).parent
OUT = B.parent / "figures"
OUT.mkdir(exist_ok=True)
ink = "#1D2E3A"
grey = "#637686"
grid = "#D7DFE5"
orange = "#BC4C16"
green = "#00776D"
blue = "#345D9C"
purple = "#85477C"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.3,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.titlecolor": ink,
        "axes.titleweight": "bold",
        "axes.titlesize": 8.5,
        "axes.titlepad": 6,
        "xtick.color": ink,
        "ytick.color": ink,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.minor.size": 0,
        "ytick.minor.size": 0,
        "legend.frameon": False,
        "lines.linewidth": 1.4,
    }
)


def setup(ax, axis="y"):
    ax.grid(axis=axis, color=grid, lw=0.6)
    ax.set_axisbelow(True)


def save(f, name):
    f.savefig(
        OUT / (name + ".pdf"), transparent=True, metadata={"Creator": "Matplotlib", "Author": ""}
    )
    plt.close(f)


def intuition():
    f, axes = plt.subplots(1, 2, figsize=(3.25, 1.56), sharey=True)
    f.subplots_adjust(left=0.10, bottom=0.22, right=0.977, top=0.786, wspace=0.16)
    m, n = 4, 24
    u = (2 * np.arange(m) + 0.5)[:, None] / m
    j = np.arange(n + 1)
    y = 1 - abs((u + j / n) % 2 - 1)
    rank = (y.argsort(0, kind="stable").argsort(0) + 0.5) / m
    for ax, v, c, title in zip(
        axes, [rank, y], [orange, green], ["a   Fixed values", "b   Intervals"]
    ):
        setup(ax)
        ax.set_title(title, loc="left", fontsize=8)
        for k in [3, 0, 2, 1]:
            ax.plot(
                j,
                v[k],
                color=(c if k == 1 else "#A8B6C2"),
                marker=("o" if k == 1 else ""),
                ms=1.8,
                lw=(1.35 if k == 1 else 0.82),
            )
        ax.set(
            xlim=(-0.5, 24.5),
            ylim=(-0.02, 1.02),
            xticks=[0, 12, 24],
            yticks=np.arange(5) / 4,
            yticklabels=["0", "", "½", "", "1"],
        )
    f.text(0.53, 0.012, "Time step", ha="center", fontsize=8)
    save(f, "example")


def gaussian():
    df = pd.read_csv(B / "controlled.csv").query("m==16")
    f, ax = plt.subplots(figsize=(3.25, 1.96))
    f.subplots_adjust(left=0.167, right=0.98, top=0.77, bottom=0.222)
    setup(ax)
    for k, c, marker, name, ls in [
        ("rank", orange, "s", "Fixed midpoints", "-"),
        ("proposed", green, "o", "Interval assignment", "-"),
        ("constant", blue, "", "Fixed grid bound", "--"),
        ("native", grey, "", "Original paths", ":"),
    ]:
        d = df[df.method == k].sort_values("N")
        ax.plot(
            d.N,
            1 + (d.bound if k == "constant" else d.rate) / 100,
            color=c,
            marker=marker,
            ms=3.1,
            label=name,
            ls=ls,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(
        xticks=[4, 8, 16, 48, 96, 288],
        xticklabels=[4, 8, 16, 48, 96, 288],
        yticks=[1, 2, 5, 10, 20, 50],
        yticklabels=[1, 2, 5, 10, 20, 50],
        ylabel="CRPS / optimal CRPS",
        xlabel="Intervals per forecast",
        ylim=(0.88, 93),
    )
    handles, labels = ax.get_legend_handles_labels()
    f.legend(
        handles,
        labels,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.50, 1.02),
        fontsize=7.15,
        handlelength=1.8,
        columnspacing=0.92,
        handletextpad=0.4,
    )
    save(f, "gaussian")


def profiles():
    a = pd.read_csv(B / "repeats.csv").query("ref=='random' and metric=='rate'")
    f, axes = plt.subplots(1, 5, figsize=(6.75, 2.24), sharey=True)
    f.subplots_adjust(left=0.076, right=0.994, top=0.73, bottom=0.226, wspace=0.14)
    for i, (ax, key, ttl) in enumerate(
        zip(
            axes,
            ["Jena0", "Jena1", "ETT", "KDD", "solar"],
            ["Pressure", "Temperature", "Transformer oil", "Wind power", "Solar power"],
        )
    ):
        setup(ax)
        ax.set_title("abcde"[i] + "  " + ttl, loc="left", fontsize=7.85)
        ax.set_yscale("log")
        ax.set_xscale("log")
        ax.axhline(1, lw=0.8, ls="--", color=ink)
        for method, c, m, label, shift in [
            ("ecc", orange, "s", "Rank matching", -0.045),
            ("interval_envelope", green, "o", "Interval assignment", 0.045),
            ("whole", blue, "^", "Intact paths", 0),
        ]:
            v = a[(a.method == method) & (a.group == key)].sort_values("N")
            ax.errorbar(
                v.N * np.exp(shift),
                v.ratio,
                yerr=(v.ratio - v.low, v.high - v.ratio),
                marker=m,
                ms=3,
                color=c,
                label=label,
                lw=1.18,
                elinewidth=0.75,
                capsize=1.2,
            )
        mx = int(v.N.max())
        ax.set(
            xlim=(3.2, mx * 1.35),
            ylim=(0.70, 31),
            xticks=[4, 12, 24, mx],
            xticklabels=[4, 12, 24, mx],
            yticks=[1, 2, 5, 10, 20],
            yticklabels=[1, 2, 5, 10, 20],
        )
        ax.tick_params(labelsize=7.3)
    axes[0].set_ylabel("CRPS / random subset")
    f.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=3,
        fontsize=8,
        bbox_to_anchor=(0.53, 1.015),
    )
    f.text(0.53, 0.024, "Intervals in 24 hours", ha="center")
    save(f, "profiles")


def application():
    a = pd.read_csv(B / "clinical_bands_scores.csv")
    f, axes = plt.subplots(1, 2, figsize=(6.75, 2.13), sharey=True)
    f.subplots_adjust(left=0.18, right=0.986, top=0.716, bottom=0.23, wspace=0.1)
    metrics = ["step", "average", "peak", "ramp", "displacement"]
    for i, (key, title) in enumerate(
        [("base", "a   Meter history"), ("weather", "b   Calendar and temperature")]
    ):
        ax = axes[i]
        setup(ax, "x")
        ax.axvline(0, color=ink, lw=0.7)
        ax.set_title(title, loc="left")
        for method, c, marker, label, d in [
            ("ecc", orange, "s", "Rank matching", -0.15),
            ("alt_interval_envelope", green, "o", "Interval assignment", 0.15),
        ]:
            b = (
                a[(a.method == key + "_" + method) & (a.ref == "native")]
                .set_index("metric")
                .loc[metrics]
            )
            ax.errorbar(
                b.gain,
                np.arange(5) + d,
                xerr=(b.gain - b.low, b.high - b.gain),
                color=c,
                marker=marker,
                ms=3.6,
                ls="none",
                capsize=1.5,
                elinewidth=1,
                label=label,
            )
        ax.set(
            yticks=np.arange(5),
            yticklabels=[
                "Half-hourly import",
                "Daily total",
                "Daily peak",
                "Largest change",
                "Displacement",
            ],
            ylim=(4.5, -0.5),
        )
        ax.set_xticks([-10, -5, 0, 5] if i == 0 else [0, 5, 10, 15, 20, 25, 30])
    f.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=2,
        fontsize=8,
        bbox_to_anchor=(0.56, 1.025),
    )
    f.text(0.567, 0.024, "Reduction in CRPS relative to PathFM (%)", ha="center")
    save(f, "clinical")


def tasks():
    a = pd.read_csv(B / "expanded_envelopes_raw.csv")
    b = a.pivot(index="task", columns="method", values="ramp")
    b = 100 * (1 - b.div(b.native, axis=0))
    b = b.sort_values("ecc", ascending=True)
    f, ax = plt.subplots(figsize=(6.72, 6.48))
    f.subplots_adjust(left=0.38, bottom=0.09, right=0.795, top=0.93)
    ax.set_xscale("symlog", linthresh=5, linscale=0.75)
    ax.set_xlim(-275, 20)
    ticks = [-200, -50, -15, -5, 0, 5, 20]
    ax.set_xticks(ticks, labels=[str(k).replace("-", "−") for k in ticks])
    ax.tick_params(axis="both", labelsize=8.1)
    ax.tick_params(axis="y", pad=47)
    cases = a[a.method == "native"].set_index("task").cases
    for pos, key, col in [
        (-0.058, "Cases", ink),
        (1.205, "ECC-Q", orange),
        (1.441, "Intervals", green),
    ]:
        ax.text(
            pos,
            1.027,
            key,
            transform=ax.transAxes,
            color=col,
            ha="right",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )
    for j, key in enumerate(b.index):
        for pos, val, col in [
            (-0.058, f"{cases[key]:,}", ink),
            (1.205, f"{b.ecc[key]:.2f}", orange),
            (1.441, f"{b.interval_envelope[key]:.2f}", green),
        ]:
            ax.text(
                pos,
                j,
                val.replace("-", "−"),
                color=col,
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=8.1,
            )
        if j % 2 == 0:
            ax.axhspan(
                j - 0.5,
                j + 0.5,
                xmin=-0.91,
                xmax=1.47,
                clip_on=False,
                fc="#f2f6f7",
                ec="none",
                zorder=-5,
            )
    ax.text(
        -0.342,
        1.027,
        "Public task",
        transform=ax.transAxes,
        color=ink,
        ha="right",
        va="bottom",
        fontsize=8,
        fontweight="bold",
    )
    setup(ax, "x")
    y = np.arange(len(b))
    ax.hlines(
        y,
        np.minimum(b.ecc, b.interval_envelope),
        np.maximum(b.ecc, b.interval_envelope),
        lw=1,
        color="#AEBBC4",
    )
    for v, c, m, label in [
        ("ecc", orange, "s", "Rank matching"),
        ("interval_envelope", green, "o", "Interval assignment"),
    ]:
        ax.plot(b[v], y, ls="none", marker=m, ms=4.2, color=c, label=label)
    ax.axvline(0, color=ink, lw=0.7)
    ax.set(
        yticks=y,
        yticklabels=b.index.str.replace("__", "/"),
        ylim=(-0.7, len(b) - 0.4),
        xlabel="Reduction in CRPS relative to PathFM (%)",
    )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        fontsize=7.6,
        handlelength=1,
        handletextpad=0.3,
        columnspacing=0.8,
    )
    save(f, "tasks")


if __name__ == "__main__":
    intuition()
    gaussian()
    profiles()
    application()
    tasks()
