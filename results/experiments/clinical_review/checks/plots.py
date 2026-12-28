"""Standalone comparison figures for the additional analyses."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

A = Path(__file__).resolve().parents[1]
OUT = A / "checks"
E = A / "electrification"
plt.rcParams.update(
    {
        "font.family": "Lato",
        "font.size": 9.2,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.labelcolor": "#23354A",
        "text.color": "#203248",
        "xtick.color": "#405466",
        "ytick.color": "#203248",
        "axes.edgecolor": "#A1AFBC",
        "pdf.fonttype": 42,
        "axes.labelpad": 6,
    }
)
ink = "#142E48"
grey = "#7B8995"
red = "#C84B14"
blue = "#0077B3"
teal = "#087666"


def frame():
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.12))
    fig.subplots_adjust(left=0.16, right=0.98, top=0.76, bottom=0.18, wspace=0.55)
    for a in ax:
        a.tick_params(axis="y", length=0, pad=6)
        a.tick_params(axis="x", length=3, pad=4)
        a.grid(axis="x", lw=0.6, color="#E4E9ED")
        a.set_axisbelow(True)
    return fig, ax


def title(fig, titles):
    for x, label, desc in zip([0.008, 0.492], "ab", titles, strict=True):
        fig.text(x, 0.98, label, fontsize=12, fontweight="heavy", va="top")
        fig.text(x + 0.031, 0.974, desc, fontsize=11.2, fontweight="bold", va="top")


def key(fig, x, y, entries):
    fig.legend(
        handles=[
            Line2D([0], [0], lw=0, marker=m, markeredgecolor=c, markerfacecolor=c, ms=5, label=t)
            for m, c, t in entries
        ],
        loc="upper left",
        bbox_to_anchor=(x, y),
        frameon=False,
        borderaxespad=0,
        handlelength=0.9,
        columnspacing=1.1,
        ncol=len(entries),
        fontsize=8.9,
    )


def store(fig, d, name):
    fig.savefig(d / (name + ".pdf"))
    fig.savefig(d / (name + ".png"), dpi=165)
    plt.close(fig)


def energy():
    d = pd.read_csv(E / "acute.csv")
    s = pd.read_csv(E / "storage.csv")
    z = pd.read_csv(E / "matched.csv")
    fig, (a, b) = frame()
    title(fig, ["Change in peak imports at six hospitals", "Peaks relative to reported capacity"])
    key(fig, 0.038, 0.895, [("o", blue, "2024/25"), ("s", red, "2025/26")])
    key(
        fig,
        0.528,
        0.895,
        [("o", grey, "Observed"), ("s", teal, "With storage"), ("D", red, "Without storage")],
    )
    for i, k in enumerate(
        ["lower case retain CHP", "retire only", "heat only", "joint", "all modelled heat"]
    ):
        for y, c, off, mark in [(2024, blue, 0.16, "o"), (2025, red, -0.16, "s")]:
            v = d[(d.year == y) & (d.scenario == k)].extra
            a.scatter(v, [4 - i + off] * len(v), s=16, color=c, marker=mark, alpha=0.55, lw=0)
            a.scatter(
                v.median(), 4 - i + off, marker="D", s=32, lw=1.35, ec=c, fc="white", zorder=4
            )
    a.set(
        yticks=range(5),
        yticklabels=[
            "All heat",
            "Joint change",
            "Heating alone",
            "Retirement alone",
            "Lower heat,\nCHP retained",
        ],
        xlim=(-0.14, 5.6),
        ylim=(-0.5, 4.55),
        xlabel="Increase in peak imports (MW)",
    )
    a.set_xticks(np.arange(6))
    b.axvline(100, lw=1.2, ls="--", color=ink, zorder=1)
    for y, off in [(2024, 0.15), (2025, -0.15)]:
        cap = z[(z.year == y) & z.chp].set_index("label").cap_kva / 1000
        vals = d[(d.year == y) & d.chp].pivot(index="label", columns="scenario", values="peak")
        opt = s[(s.year == y) & s.chp & (s.hours == 6)].set_index("label").peak
        for j, h in enumerate(cap.index):
            v = 100 * np.array([vals.loc[h, "observed"], opt.loc[h], vals.loc[h, "joint"]]) / cap[h]
            yy = 3 - j + off
            b.plot([v[0], v[2]], [yy, yy], color="#AFBBC3", lw=1.2, zorder=1)
            for x, m, c in zip(v, ["o", "s", "D"], [grey, teal, red], strict=True):
                b.scatter(x, yy, color=c, s=22, marker=m, zorder=3, lw=0.35, ec="white")
    b.set(
        xlim=(50, 250),
        xticks=[50, 100, 150, 200, 250],
        ylim=(-0.48, 3.57),
        yticks=range(4),
        yticklabels=["Hospital " + x for x in "DCBA"],
        xlabel="Peak as a share of capacity (%)",
    )
    store(fig, E, "capacity")


def timing():
    w = pd.read_csv(A / "timing/weather_matched.csv")
    fig, (a, b) = frame()
    title(fig, ["When do observed peaks occur?", "How well can we predict peak time?"])
    key(fig, 0.04, 0.893, [("o", grey, "Moderate"), ("o", red, "Hot"), ("o", blue, "Cold")])
    key(fig, 0.52, 0.893, [("o", grey, "Calendar"), ("s", blue, "Issued temperature")])
    for i, (tag, period) in enumerate(
        [
            ("Hot afternoon", "History"),
            ("Hot afternoon", "Test"),
            ("Cold morning", "History"),
            ("Cold morning", "Test"),
        ]
    ):
        band = "Afternoon" if i < 2 else "Morning"
        item = w[(w.period == period) & (w.weather == tag) & (w.band == band)].iloc[0]
        y = 3 - i + (0.19 if i < 2 else 0)
        a.plot([item.moderate, item.extreme], [y, y], lw=1.6, color="#BAC6D0")
        c = red if i < 2 else blue
        for val, col, sign in [(item.moderate, grey, -1), (item.extreme, c, 1)]:
            a.scatter(val, y, c=col, s=33, zorder=3, lw=0.5, ec="white")
            a.text(
                val + 3 * sign,
                y,
                f"{val:.1f}",
                va="center",
                ha="left" if sign == 1 else "right",
                color=col,
                fontsize=8.4,
            )
    a.set(
        yticks=[0, 1, 2.19, 3.19],
        yticklabels=["Cold, test", "Cold, history", "Hot, test", "Hot, history"],
        ylim=(-0.6, 3.8),
        xlim=(0, 100),
        xlabel="Peaks in the specified hours (%)",
    )
    a.axhline(1.6, lw=0.65, color="#D8DFE6")
    for i, (tag, early) in enumerate(
        [(k, v) for k in ["hot afternoon", "cold morning", "all"] for v in [True, False]]
    ):
        z = pd.read_csv(OUT / ("time_forecasts_earlier.csv" if early else "time_forecasts.csv"))
        v = z[(z.group == "acute") & (z.weather == tag)].set_index("model").time_crps_h
        y = 5 - i + 0.35 * (2 - i // 2)
        b.plot([v["calendar"], v["issued temperature"]], [y, y], color="#BAC6D0", lw=1.6)
        for key2, col, m, sign in [
            ("calendar", grey, "o", 1),
            ("issued temperature", blue, "s", -1),
        ]:
            b.scatter(v[key2], y, c=col, s=30, marker=m, zorder=3, lw=0.55, ec="white")
            b.text(
                v[key2] + 0.031 * sign,
                y,
                f"{v[key2]:.2f}",
                va="center",
                ha="left" if sign == 1 else "right",
                fontsize=8.6,
                color=col,
            )
    b.set(
        yticks=[0, 1, 2.35, 3.35, 4.7, 5.7],
        yticklabels=[
            "All, test",
            "All, earlier",
            "Cold, test",
            "Cold, earlier",
            "Hot, test",
            "Hot, earlier",
        ],
        ylim=(-0.64, 6.38),
        xlim=(0.71, 2.16),
        xticks=np.arange(0.75, 2.11, 0.25),
        xlabel="CRPS for peak time (hours)",
    )
    for h in (1.67, 4.025):
        b.axhline(h, lw=0.65, color="#D8DFE6")
    store(fig, OUT, "peak_time")


if __name__ == "__main__":
    energy()
    timing()
