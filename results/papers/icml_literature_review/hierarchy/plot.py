"""Two-page figure note assembled only from aggregate tables."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import textwrap

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

D = Path(__file__).resolve().parent
trust = pd.read_csv(D / "trust_comparisons.csv")
meter = (
    pd.read_csv(D / "meter.csv").query("method == 'recent' and subset == 'all'").set_index("metric")
)
desc = pd.read_csv(D / "description.csv").set_index("size")
decomp = pd.read_csv(D / "decomposition.csv").query("sample == 'three_levels'").set_index("measure")
cols = ["change", "lo", "hi"]


def compare(src, base, alt, key):
    row = src.loc[
        (src["size"] == "all")
        & (src.baseline == base)
        & (src.alternative == alt)
        & (src.metric == key)
    ]
    assert len(row) == 1
    return -row.iloc[0][cols].to_numpy(dtype=float)[[0, 2, 1]]


ink, teal, slate, light, ochre = "#132e41", "#00766d", "#465e70", "#e9f4f2", "#a34523"
grid = "#d9e3e7"
plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": ink,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.bottom": False,
        "axes.spines.left": False,
    }
)


def txt(x, y, s, size=10, color=ink, b=False, ha="left", **kwargs):
    f.text(
        x,
        y,
        s,
        ha=ha,
        va="top",
        color=color,
        fontsize=size,
        weight="bold" if b else "normal",
        **kwargs,
    )


def body(y, s, x=0.074, width=93, size=10.05, color=ink):
    txt(x, y, textwrap.fill(s, width), size, color, linespacing=1.44)


def line(y, col=grid):
    f.add_artist(Line2D([0.074, 0.926], [y, y], lw=0.8, color=col, transform=f.transFigure))


def page(n, k, title):
    global f
    f = plt.figure(figsize=(8.27, 11.69))
    txt(0.074, 0.958, "SENSE    /    ELECTRICITY IMPORTS", 9, teal, True)
    txt(0.926, 0.958, "17 December 2026     /     Research note", 9, slate, ha="right")
    line(0.934, teal)
    txt(0.074, 0.913, k.upper(), 9.2, ochre, True)
    txt(0.074, 0.884, title, 19.5, ink, True)
    line(0.065)
    txt(
        0.074,
        0.049,
        "Exploratory analysis    /    SENSE clinical sites in England    /    1 June 2025 to 8 May 2026",
        8.4,
        slate,
    )
    txt(0.926, 0.049, str(n) + "  /  2", 8.4, teal, True, ha="right")


def label(y, letter, title):
    txt(0.074, y, letter, 12.5, teal, True)
    txt(0.112, y, title, 12.5, ink, True)


def rect(x, y, w, h, col):
    f.add_artist(
        Rectangle((x, y), w, h, transform=f.transFigure, facecolor=col, edgecolor="none", zorder=-1)
    )


def plot1():
    page(1, "01    /    Observed demand", "Peak demand at hospital sites and NHS trusts")
    body(
        0.828,
        "The combined peak is the highest half-hourly import after we add simultaneous readings. The sum of separate peaks counts every meter or site at its own busiest time. The difference measures how much the timing of demand matters.",
    )
    label(0.75, "a", "How the gap accumulates across meters and sites")
    body(
        0.72,
        "Five trusts had at least one site with several meters. We used the same 913 trust-days from these five trusts for all three calculations, with 37 meters across 30 sites.",
        size=9.7,
        width=99,
        color=slate,
    )
    vals = [100, 100 - decomp.loc["within", "mean"], 100 - decomp.loc["overall", "mean"]]
    names = ["Separate meter peaks", "Separate site peaks", "Combined trust peak"]
    for k, (v, name) in enumerate(zip(vals, names)):
        y = 0.652 - k * 0.047
        txt(0.076, y, name, 10, ink, k == 2)
        rect(0.391, y - 0.017, 0.43, 0.018, grid)
        rect(0.391, y - 0.017, 0.43 * v / 100, 0.018, [slate, "#48928b", teal][k])
        txt(0.92, y + 0.001, f"{v:.2f}", 11, ink, True, ha="right")
    body(
        0.505,
        "Per 100 units of separate meter peaks, the gap averaged 0.80 units within sites and 5.32 units across sites. The bars use a common denominator and start at zero. Each trust has equal weight.",
        width=100,
        size=9.5,
        color=slate,
    )
    label(0.43, "b", "Peak coincidence by number of sites in the trust")
    xs = [0.076, 0.36, 0.53, 0.715, 0.922]
    for i, s in enumerate(["Sites per trust", "Trusts", "Trust-days", "Gap", "Sites at peak"]):
        txt(xs[i], 0.389, s, 9.3, slate, True, ha="left" if i == 0 else "right")
    line(0.366)
    for k, key in enumerate(["2", "3-6", "7+", "all"]):
        r = desc.loc[key]
        y = 0.353 - k * 0.035
        if key == "all":
            rect(0.069, y - 0.018, 0.862, 0.031, light)
        for i, s in enumerate(
            [
                ["2", "3–6", "7–16", "All trusts"][k],
                str(int(r.trusts)),
                f"{r.cases:,.0f}",
                f"{r.relative_gap:.1f}%",
                f"{r.at_peak:.1f}%",
            ]
        ):
            txt(xs[i], y, s, 10, ink, key == "all", ha="left" if i == 0 else "right")
    body(
        0.207,
        "For the 71 sites in these trusts, we report the gap relative to the sum of site peaks. The last column gives the share of sites at their own maximum when the trust first peaks. Trust totals cover the measured sites only. The gap does not establish spare capacity at any connection.",
        width=101,
        size=9.5,
        color=slate,
    )
    body(
        0.137,
        f"At five sites with several meters, we forecast demand from 64 past days. Pairing meters by date instead of at random reduced forecast error (CRPS) by {-meter.loc['relative_gap', 'relative_pct']:.1f}% for the relative gap and by {-meter.loc['peak', 'relative_pct']:.1f}% for the peak. The interval for the peak includes zero.",
        width=100,
        size=9.5,
    )


def forest(top, rows, xlim, ticks):
    pos = 0.40
    dy = 0.030
    height = len(rows) * dy
    ax = f.add_axes([pos, top - height, 0.407, height])
    ax.set_xlim(xlim)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xticks(ticks)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, labelsize=8.6, pad=3, labelcolor=slate)
    for t in ticks:
        ax.axvline(t, color=slate if t == 0 else grid, lw=0.9 if t == 0 else 0.6, zorder=1)
    for i, (name, base, metric) in enumerate(rows):
        value, lo, hi = compare(trust, base, "sum_random", metric)
        y = top - (i + 0.5) * dy + 0.007
        c = teal if lo > 0 else ochre if hi < 0 else slate
        ax.plot([lo, hi], [i, i], lw=1.6, color=c, solid_capstyle="round")
        ax.scatter(
            value, i, marker="D", s=24, facecolor=c, edgecolor="white", linewidth=0.7, zorder=3
        )
        txt(0.076, y, name, 9.3, ink)
        txt(0.922, y, f"{value:.1f}%".replace("-", "−"), 9.6, c, True, ha="right")


def plot2():
    page(2, "02    /    Forecast performance", "What the extra time windows predict")
    body(
        0.828,
        "We used Chronos-3 Base forecasts of sums, maxima and minima to construct 64 daily paths per site. We added site paths at random within each trust. Positive reductions in the continuous ranked probability score (CRPS) favour the forecast with 221 sets of half-hours.",
        width=96,
    )
    label(0.75, "a", "Change in forecast accuracy for the same 2,269 trust-days")
    body(
        0.722,
        "Both forecasts use 47 adjacent pairs of half-hours and the full day. The larger set also includes 80 windows of 2 to 12 hours and 93 pairs of non-adjacent half-hours.",
        size=9.4,
        width=104,
        color=slate,
    )
    rows = [
        (label, "sum_short", key)
        for label, key in [
            ("Combined peak", "peak"),
            ("Time of peak", "peak_time"),
            ("Time near peak", "near_peak_count"),
            ("Largest half-hour change", "ramp"),
            ("Relative peak gap", "relative_gap"),
            ("Site share at trust peak", "contribution_share"),
        ]
    ]
    forest(0.669, rows, (-3, 13), [0, 4, 8, 12])
    body(
        0.453,
        "All 12 trusts improved on the relative gap. When we gave both sets of aggregate forecasts the same total weight, the gain fell to 4.7% (95% interval 3.3–6.1%). Time near peak counts half-hours at or above 90% of the daily maximum.",
        size=9.6,
        width=99,
    )
    label(0.382, "b", "Relative peak gap compared with five simpler forecasts")
    rows = [
        (label, key, "relative_gap")
        for label, key in [
            ("Past forecast errors", "errors_shared"),
            ("Daily minima and maxima", "sum_extrema"),
            ("Past errors and daily extrema", "errors_extrema"),
            ("Recent observed days", "days_shared"),
            ("Same weekday in the past", "days_weekday"),
        ]
    ]
    forest(0.346, rows, (-24, 42), [-20, -10, 0, 10, 20, 30, 40])
    body(
        0.161,
        "The two forecasts from observed days use 64 past profiles. Neither comparison shows a clear advantage for the model. We compare 1,491 trust-days for methods with past errors, 2,050 for the same weekday and 2,269 otherwise.",
        width=107,
        size=9.1,
    )
    body(
        0.099,
        "Lines show paired 95% intervals from 3,999 sets of weights for trusts and calendar fortnights.",
        size=8.7,
        color=slate,
        width=111,
    )


with PdfPages(
    D / "peaks.pdf", metadata={"Title": "Peak forecasts for meters, hospital sites and NHS trusts"}
) as pdf:
    for draw in (plot1, plot2):
        draw()
        pdf.savefig(f)
        plt.close(f)
