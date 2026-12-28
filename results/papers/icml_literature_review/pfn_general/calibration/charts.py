"""Print-ready charts from aggregate results only."""

import matplotlib

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
ink = "#172F42"
gray = "#53677C"
rule = "#D6E1E3"
red = "#B8471C"
teal = "#00766A"
blue = "#2767A1"
plt.rcParams.update(
    {
        "font.size": 9,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.titlecolor": ink,
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
        "xtick.color": gray,
        "ytick.color": ink,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def base(ax):
    ax.grid(axis="y", color=rule, lw=0.6)
    ax.set_axisbelow(True)


def save(f, name):
    f.savefig(ROOT / f"{name}.pdf", transparent=True)
    plt.close(f)


def mechanism():
    f, axes = plt.subplots(1, 2, figsize=(7, 2.52))
    f.subplots_adjust(left=0.077, right=0.982, bottom=0.22, top=0.81, wspace=0.31)
    ax, b = axes
    base(ax)
    base(b)
    ax.set_title("a   One simulated path", loc="left", pad=12)
    b.set_title("b   Error of the largest change", loc="left", pad=12)
    rng = np.random.default_rng(814)
    original = rng.normal(size=16) + np.sqrt(3) * rng.normal()
    y = original - original.mean() + original.mean() / np.sqrt(1 + 16 * 3)
    t = np.arange(1, 17)
    ax.plot(t, y, color=teal, linewidth=1.6, label="Exact update")
    ax.plot(t, 0.5 * original, color=red, linewidth=1.6, ls="--", label="Rank matching")
    ax.axhline(0, color=gray, lw=0.6)
    ax.set(
        ylabel="Deviation from level",
        xlabel="Time step",
        xticks=[1, 4, 8, 12, 16],
        ylim=(-2.0, 3.5),
    )
    ax.legend(
        loc="upper left",
        frameon=False,
        fontsize=8,
        ncol=2,
        handlelength=1.7,
        columnspacing=0.8,
        borderaxespad=0.12,
    )
    data = pd.read_csv(ROOT / "growth.csv")
    for mode, c, marker, k in [("fixed_10", red, "s", "10%"), ("fixed_05", blue, "o", "5%")]:
        v = data[(data["mode"] == mode) & (data["T"] <= 1024)]
        b.plot(
            np.log2(v["T"]),
            v.loss_pct,
            marker=marker,
            ms=3.5,
            color=c,
            lw=1.6,
            label=k + " gain per time",
        )
    b.set(
        xticks=[1, 3, 5.585, 8.17, 10],
        xticklabels=["2", "8", "48", "288", "1,024"],
        xlabel="Number of periods",
        ylim=(-1.8, 60),
        ylabel="Increase in CRPS (%)",
    )
    b.legend(loc="upper left", frameon=False, fontsize=8, borderaxespad=0.2)
    save(f, "mechanism")


def public():
    f, axes = plt.subplots(1, 2, figsize=(7, 2.56), sharey=True)
    f.subplots_adjust(left=0.09, right=0.986, bottom=0.21, top=0.73, wspace=0.11)
    a = pd.read_csv(ROOT / "horizons.csv")
    for j, key in enumerate(["full", "cap"]):
        ax = axes[j]
        ax.set_title(["a   Full forecast range", "b   Capped at 5% and 95%"][j], loc="left", pad=9)
        base(ax)
        ax.axhline(0, color=ink, lw=0.8)
        for k, c, marker, name, sign in [
            ("rank", red, "s", "Rank matching", -1),
            ("pairs", teal, "o", "Penalised assignment", 1),
        ]:
            v = a[(a.method == key + "_" + k) & (a.ref == "native")]
            x = np.log2(v["T"]) + 0.055 * sign
            ax.errorbar(
                x,
                -v.gain,
                yerr=[v.hi - v.gain, v.gain - v.lo],
                color=c,
                lw=1.3,
                elinewidth=0.9,
                marker=marker,
                markersize=3.5,
                label=name,
                capsize=1.6,
            )
        ax.set(
            xlabel="Periods included",
            xticks=np.log2([2, 4, 8, 16, 24, 48, 96]),
            xticklabels=[2, 4, 8, 16, 24, 48, 96],
            ylim=(-15, 82),
        )
    axes[0].set_ylabel("Change in CRPS (%)")
    f.legend(
        *axes[0].get_legend_handles_labels(),
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.50, 1.036),
    )
    save(f, "horizon")


def hospitals():
    f, ax = plt.subplots(figsize=(7, 2.30))
    f.subplots_adjust(left=0.259, right=0.972, bottom=0.246, top=0.796)
    names = [
        "Daily total",
        "Daily peak",
        "Half-hourly import",
        "Largest change",
        "Individual changes",
    ]
    metrics = ["average", "peak", "step", "ramp", "increment"]
    for src, c, marker, offset, label in [
        ("early", blue, "s", -0.12, "June 2024 to May 2025"),
        ("nhs", teal, "o", 0.12, "June 2025 to May 2026"),
    ]:
        frame = pd.read_csv(ROOT / (src + "_tempclim_temp_scores.csv"))
        v = (
            frame[(frame.method == "rank") & (frame.ref == "prior")]
            .set_index("metric")
            .loc[metrics]
        )
        pos = np.arange(len(v)) + offset
        ax.errorbar(
            v.gain,
            pos,
            xerr=[v.gain - v.low, v.high - v.gain],
            marker=marker,
            ls="none",
            color=c,
            elinewidth=1.2,
            ms=4.5,
            capsize=2,
            label=label,
        )
    ax.grid(axis="x", color=rule, lw=0.6)
    ax.set_axisbelow(True)
    ax.set(
        yticks=np.arange(5),
        yticklabels=names,
        xlabel="Reduction in CRPS with issued temperature (%)",
        xlim=(-0.2, 16),
        ylim=(4.5, -0.5),
    )
    ax.axvline(0, color=gray, lw=0.7)
    f.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.50, 1.02))
    save(f, "hospital")


def resolution():
    f, axes = plt.subplots(1, 2, figsize=(7, 2.4), sharey=True)
    f.subplots_adjust(left=0.085, right=0.983, bottom=0.235, top=0.81, wspace=0.12)
    m, N = 4, 26
    phase = (2 * np.arange(m) + 0.5)[:, None] / m
    z = np.arange(N + 1)
    paths = 1 - np.abs((phase + z / N) % 2 - 1)
    ranks = paths.argsort(axis=0, kind="stable").argsort(axis=0)
    for j, (ax, y) in enumerate(zip(axes, [(ranks + 0.5) / m, paths])):
        base(ax)
        ax.set_title(
            ["a   Fixed quantile values", "b   One value per interval"][j], loc="left", pad=10
        )
        for i in [3, 0, 2, 1]:
            color = gray if i != 1 else [red, teal][j]
            ax.plot(
                z,
                y[i],
                lw=0.85 if i != 1 else 1.65,
                color=color,
                marker="o",
                ms=2 if i != 1 else 3,
                alpha=0.55 if i != 1 else 1,
            )
        ax.set(
            ylim=(-0.02, 1.02),
            xlim=(-0.5, N + 0.5),
            yticks=np.arange(5) / 4,
            xticks=[0, 6, 13, 20, 26],
            xlabel="Time step",
        )
    axes[0].set_ylabel("Forecast value")
    save(f, "grid")


if __name__ == "__main__":
    mechanism()
    public()
    hospitals()
    resolution()
