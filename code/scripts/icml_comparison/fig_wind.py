"""Reproduce the vector figure of wind turbine forecasts from retained scores."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "results/experiments/icml_comparison/observed"
FIGURE = ROOT / "results/papers/icml_time_scale/figures/wind.pdf"
MODELS = ["timesfm-2.5", "timesfm-3"]
COLOURS = {"Direct": "#CF6626", "Repeated": "#24669A", "Original": "#138575"}
FORECAST = {("30T", "native"): "Direct", ("10T", "coarse_history"): "Repeated",
            ("10T", "native"): "Original"}
INK = "#172733"
GREY = "#465866"
GRID = "#DFE4E7"
STYLES = [
    dict(color=INK, marker="o", ms=3.7, mec="white", mew=0.35, mfc=INK, zorder=5),
    dict(color=GREY, marker="s", ms=5.1, mec=GREY, mew=0.9, mfc="white", zorder=4),
]


def scores():
    raw = pd.concat([pd.read_csv(SOURCE / f"kdd_{m}_134.csv") for m in MODELS])
    raw["forecast"] = [FORECAST[k] for k in zip(raw.freq, raw.arm, strict=True)]
    counts = raw.pivot(index=["site", "window"], columns=["model", "forecast"],
                       values="count_coarse")
    assert counts.shape == (1340, 6) and (counts.nunique(axis=1) == 1).all()
    assert (counts.sum() == 127933).all()

    def mean_by(index):
        pooled = raw.groupby([index, "model", "forecast"])[["crps_sum", "count_coarse"]].sum()
        return (pooled.crps_sum / pooled.count_coarse).unstack(["model", "forecast"])

    sites, windows = mean_by("site"), mean_by("window")
    diff = (sites[MODELS[0]] - sites[MODELS[1]])[list(COLOURS)]
    assert diff.shape == (134, 3) and windows.shape == (10, 6)
    assert (diff < 0).sum().tolist() == [3, 134, 134]
    assert (windows[MODELS[0]].Repeated < windows[MODELS[0]].Direct).all()
    factors = pd.read_csv(SOURCE.parent / "coupling" / "kdd_factors.csv")
    assert (factors.count_coarse == 127933).all()
    np.testing.assert_allclose(factors.crps, factors.crps_sum / factors.count_coarse)
    f = factors.pivot(index="factor", columns="model", values="crps")
    assert f.index.tolist() == [1, 2, 3, 4]
    return diff, windows, f


def spread(y, ax, distance=1.65):
    """Pack nearby scores horizontally without changing their vertical position."""
    dx, dy = ax.transData.transform((1, 1)) - ax.transData.transform((0, 0))
    x = np.zeros(len(y))
    yy = np.asarray(y) * dy * 72 / ax.figure.dpi
    order = np.argsort(yy)
    for j, i in enumerate(order):
        close = order[:j][yy[i] - yy[order[:j]] < distance]
        if not len(close):
            continue
        edge = np.sqrt(distance**2 - (yy[close] - yy[i])**2)
        choices = np.r_[0, x[close] - edge, x[close] + edge]
        valid = np.all(abs(choices[:, None] - x[close]) >= edge - 1e-8, axis=1)
        x[i] = choices[valid][np.argmin(abs(choices[valid]))]
    x /= dx * 72 / ax.figure.dpi
    return x * min(1, 0.43 / max(abs(x)))


def draw():
    diff, windows, factors = scores()
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#637681",
        "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": GREY, "ytick.color": GREY, "xtick.major.size": 2.5,
        "xtick.major.width": 0.6, "ytick.major.size": 0, "ytick.major.pad": 3,
        "xtick.major.pad": 3, "axes.labelpad": 3, "pdf.fonttype": 42,
        "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.55,
    })
    width, height = 6.7 * 72, 2.3 * 72
    fig = plt.figure(figsize=(width / 72, height / 72), dpi=144)
    a, b, c = [fig.add_axes([left / width, 30 / height, w / width, 104 / height])
               for left, w in [(42, 124), (205, 108), (355, 117)]]
    for ax, label, name in [(a, "a", "134 turbines"), (b, "b", "10 windows"),
                            (c, "c", "134 turbines")]:
        ax.text(0, 1.08, label + "   " + name, transform=ax.transAxes, ha="left",
                va="center", weight="bold", fontsize=9)
        ax.grid(axis="y")
    a.set(xlim=(-0.5, 2.5), ylim=(-240, 110), xticks=[0, 1, 2],
          xticklabels=list(COLOURS), yticks=[-200, -100, 0, 100],
          ylabel="CRPS difference (kW)")
    a.axhline(0, color=GREY, lw=0.85)
    a.tick_params(axis="x", length=0, pad=5)
    diamond = dict(marker="D", color=INK, ms=4.4, mfc="white", mew=0.9, ls="none")
    for i, (name, colour) in enumerate(COLOURS.items()):
        y = diff[name]
        a.scatter(i + spread(y, a), y, s=2.1, c=colour, alpha=0.85, linewidths=0)
        a.plot(i, y.mean(), **diamond)
    a.set_xlabel("TimesFM 2.5 − TimesFM 3")
    b.set(xlim=(0, 480), ylim=(0, 480), xticks=[0, 200, 400], yticks=[0, 200, 400],
          xlabel="Direct CRPS (kW)", ylabel="Repeated CRPS (kW)")
    b.plot([0, 480], [0, 480], lw=0.9, color="#9FA9AF")
    c.set(xlim=(0.8, 4.2), ylim=(0, 230), xticks=[1, 2, 3, 4],
          yticks=[0, 50, 100, 150, 200], xlabel="Repetition factor", ylabel="CRPS (kW)")
    for model, style, ls in zip(MODELS, STYLES, ["-", (0, (3, 2))], strict=True):
        b.plot(windows[model].Direct, windows[model].Repeated, ls="none", **style)
        c.plot(factors.index, factors[model], ls=ls, lw=1.1, **style)
    fig.legend([Line2D([], [], **diamond)], ["Mean across turbines"], loc="center",
               frameon=False, bbox_to_anchor=(0.203, 0.958), borderpad=0,
               handlelength=1, handletextpad=0.55, fontsize=8.3)
    fig.legend(c.lines, ["TimesFM 2.5", "TimesFM 3"], ncol=2, loc="center",
               frameon=False, bbox_to_anchor=(0.69, 0.958), fontsize=8.3,
               borderpad=0, handlelength=2.2, handletextpad=0.55)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, metadata={"CreationDate": None, "Creator": None})
    plt.close(fig)


if __name__ == "__main__":
    draw()
