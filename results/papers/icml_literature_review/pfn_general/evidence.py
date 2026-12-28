"""Two-page research brief from the matched, aggregated CRPS tables."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

ROOT = Path(__file__).parent
ink = "#172F42"
gray = "#526577"
line = "#CFD9DE"
teal = "#006B67"
orange = "#BA4B22"
light = "#EBF5F3"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": gray,
        "ytick.color": ink,
        "pdf.fonttype": 42,
    }
)


def get(src, method, ref="PathFM", metric="ramp"):
    df = pd.read_csv(ROOT / f"{src}_transfer.csv")
    row = df[(df.reference == ref) & (df.method == method) & (df.metric == metric)]
    assert len(row) == 1
    return row.iloc[0]


def write(f, x, y, s, size=10, color=ink, weight="normal", ha="left"):
    f.text(x, y, s, fontsize=size, va="top", ha=ha, color=color, weight=weight, linespacing=1.48)


def rule(f, y):
    f.add_artist(Line2D([0.07, 0.93], [y, y], color=line, lw=0.8, transform=f.transFigure))


def page(num, title, summary):
    f = plt.figure(figsize=(8.5, 10.6))
    write(f, 0.07, 0.959, "FORECASTING RESEARCH     /     17 DECEMBER 2026", 9, teal, "bold")
    write(f, 0.93, 0.959, str(num) + "   /   2", 9, gray, "bold", "right")
    rule(f, 0.931)
    write(f, 0.07, 0.907, title, 18, ink, "bold")
    write(f, 0.07, 0.856, summary, 10.4)
    rule(f, 0.091)
    return f


def forest(f, box, labels, sets, lim, ticks):
    ax = f.add_axes(box)
    ax.set_xlim(lim)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xticks(ticks)
    ax.set_axisbelow(True)
    ax.grid(axis="x", lw=0.6, color=line)
    ax.axvline(0, color=gray, lw=1)
    ax.tick_params(length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for j, (a, color, marker) in enumerate(sets):
        a = np.array(a)
        y = np.arange(len(labels)) + (j - 0.5 * (len(sets) - 1)) * 0.28
        ax.hlines(y, a[:, 1], a[:, 2], color=color, lw=1.35)
        ax.scatter(
            a[:, 0], y, s=29, c=color, marker=marker, zorder=3, linewidths=0.6, edgecolors="white"
        )
    return ax


def curve(a, sign=1):
    return [a.gain * sign, a.lo * sign, a.hi * sign]


def legend(f, x, y, color, marker, label):
    f.add_artist(Line2D([x], [y], color=color, marker=marker, ms=5, transform=f.transFigure))
    write(f, x + 0.018, y + 0.008, label, 9, gray)


def table(f, y, rows, widths):
    for i, row in enumerate(rows):
        if i == 0:
            rule(f, y + 0.011)
        for j, (label, x) in enumerate(zip(row, widths)):
            write(
                f,
                x,
                y - i * 0.031,
                label,
                9 if i else 8.6,
                ink if i else teal,
                "normal" if i else "bold",
                "left" if not j else "right",
            )
        rule(f, y - i * 0.031 - 0.021)


def page1():
    f = page(
        1,
        "Forecast accuracy at two time scales",
        "A hospital can have the same daily peak whether demand rises gradually or in one half-hour.\nWe tested whether a correction to individual values preserves the largest change between\nconsecutive readings. A lower continuous ranked probability score (CRPS) indicates a better forecast.",
    )
    write(f, 0.07, 0.763, "How the correction changes CRPS for the largest change", 12, ink, "bold")
    write(
        f,
        0.07,
        0.733,
        "Percentage change from native PathFM. Values above zero indicate higher error.",
        9,
        gray,
    )
    legend(f, 0.38, 0.686, orange, "s", "24 public tasks")
    legend(f, 0.64, 0.686, teal, "o", "77 SENSE sites")
    keys = ["PathFM ranks", "Dual ranks", "Exact", "Smooth", "Swapped"]
    sets = [
        ([curve(get(src, k), -1) for k in keys], color, mark)
        for src, color, mark in [("Public", orange, "s"), ("SENSE", teal, "o")]
    ]
    forest(
        f,
        [0.352, 0.442, 0.565, 0.217],
        [
            "Ordinary rank matching",
            "Dual rank adjustment",
            "Penalised assignment",
            "Smooth correction",
            "Within-model exchange",
        ],
        sets,
        (-10, 62),
        [-10, 0, 10, 20, 30, 40, 50, 60],
    )
    write(f, 0.07, 0.385, "Which values stay fixed?", 12, ink, "bold")
    write(
        f,
        0.07,
        0.354,
        "The first three rules use the same Chronos-3 Base values at every time. Only the assignment to paths\nvaries. The smooth correction can change those values. The last row exchanges values at equal ranks\nbetween two random halves of the PathFM ensemble. This control preserves all PathFM marginals.",
        9.35,
    )
    write(f, 0.07, 0.275, "Reduction in CRPS relative to ordinary rank matching", 11.4, ink, "bold")
    rows = [["Penalised assignment", "Individual times", "Peak", "Time of peak", "Largest change"]]
    for src, label in [("Public", "Public tasks"), ("SENSE", "Hospital sites")]:
        rows.append(
            [label]
            + [
                f"{get(src, 'Exact', 'PathFM ranks', metric).gain:.1f}%"
                for metric in ["step", "peak", "peak_time", "ramp"]
            ]
        )
    table(f, 0.228, rows, [0.07, 0.47, 0.585, 0.744, 0.93])
    write(
        f,
        0.07,
        0.124,
        "The peak time is the first occurrence of the maximum. All comparisons use the same cases within each source.",
        8.1,
        gray,
    )
    write(
        f,
        0.07,
        0.071,
        "The public sample contains 2,222 targets with 16 draws each. SENSE contributes 1,540 site-days with 28 draws.\nIntervals use paired weights by source family or NHS trust and shared 14-day periods. All comparisons are exploratory.",
        8,
        gray,
    )
    return f


def page2():
    f = page(
        2,
        "The forecast tails change the comparison",
        "At each hospital site we used the same PathFM draws with different forecasts of individual\nhalf-hours. Each comparison holds those individual forecasts fixed. The proposed assignment\npenalises corrections that introduce large changes from one half-hour to the next.",
    )
    write(f, 0.07, 0.759, "Reduction in CRPS for the largest half-hourly change", 12, ink, "bold")
    write(
        f,
        0.07,
        0.725,
        "Percentage reduction from ordinary rank matching. Points show the estimate and lines the 95% interval.",
        9,
        gray,
    )
    pairs = [
        ("Base full", "Chronos-3 Base, full range"),
        ("Base trimmed", "Same model, capped tails"),
        ("Base 13", "Same model, 13 quantiles"),
        ("Chronos 2", "Chronos-2"),
        ("Large", "Chronos-3 Large"),
        ("Large calendar", "Large with calendar"),
        ("Large temp", "Large with temperature"),
        ("LightGBM", "LightGBM with temperature"),
    ]
    vals = [curve(get("SENSE_suppliers", k + " exact", k + " ranks")) for k, label in pairs]
    forest(
        f,
        [0.387, 0.424, 0.523, 0.27],
        [label for k, label in pairs],
        [(vals, teal, "o")],
        (-3, 35),
        [0, 5, 10, 15, 20, 25, 30, 35],
    )
    write(f, 0.07, 0.365, "Why the comparison changes", 12, ink, "bold")
    write(
        f,
        0.07,
        0.334,
        "Capping the same Base forecasts at the 5th and 95th percentiles reduces the apparent gain from\n28.3% to 4.1%. The other archived models also end at these percentiles. The effect of weather cannot\nbe inferred from a comparison with the full Base forecasts.",
        9.45,
    )
    write(f, 0.07, 0.25, "A second test with 64 draws", 12, ink, "bold")
    write(
        f,
        0.07,
        0.22,
        "The table compares the largest-change CRPS with native PathFM set to 100. Lower scores are better.",
        9,
        gray,
    )
    rows = [["Source", "Rank matching", "Penalised assignment", "Smooth correction"]]
    for src, label in [("Public", "1,224 public targets"), ("SENSE", "770 hospital site-days")]:
        rows.append(
            [label]
            + [
                f"{100 - get(src + '_extended', k).gain:.1f}"
                for k in ["Ranks", "Exact 4", "Smooth"]
            ]
        )
    table(f, 0.178, rows, [0.07, 0.442, 0.709, 0.93])
    write(
        f,
        0.07,
        0.07,
        "The 64-draw test uses subsets of the original cases and full-range Base quantiles. The smooth correction uses additional\nforecasts of sums and peaks. Its advantage over native PathFM is uncertain at this sample size.",
        8,
        gray,
    )
    return f


if __name__ == "__main__":
    with PdfPages(ROOT / "evidence.pdf") as pdf:
        for draw in (page1, page2):
            f = draw()
            pdf.savefig(f)
            plt.close(f)
