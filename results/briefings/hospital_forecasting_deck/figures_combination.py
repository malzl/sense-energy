"""Figures for combining forecasts: means of quantiles, pools of probabilities, angular combining.

combination_explain  the forecasts of Chronos-3 Large and the tree-based model with calendar for
                     the example half-hour (12:00 on the example day, one day ahead) as CDFs, the
                     three directions of averaging, and the combined CDFs
combination_results  change of site-scaled CRPS against Chronos-3 Large for each method and set,
                     at one and 14 days, with paired 95% intervals (14-day date blocks)

Values in combination_values.tex (macros \\Kx...). Numbers come from
code/scripts/hospital_forecast/forecast_combination.py (results in main/combination/).
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "2")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figures_explain_benchmark as fx  # noqa: E402
from forecast_combination import angular, components, power_mean  # noqa: E402
from spatial import LEVELS  # noqa: E402

style = fx.style
RESULTS = fx.STUDY / "combination"
VALUES = {}
MINUS = "−"
LARGE, TREE = style.TEXT_ORANGE, style.TEXT_TEAL
COMBINED = {
    0: ("Horizontal: mean of quantiles", style.BLUE, "-"),
    90: ("Vertical: mean of probabilities", style.PURPLE, "-"),
    45: ("Angular, 45°", style.CHARCOAL, (0, (3, 1.5))),
}


def value(name, text):
    assert name.isalpha(), name
    VALUES["Kx" + name] = text


def tex_signed(x, digits=2):
    x = round(float(x), digits) + 0.0
    return f"{x:+.{digits}f}".replace("-", "$-$")


def cdf_xy(q):
    """Step-free drawing of the scored distribution: atoms of 5% at the 5% and 95% quantiles."""
    x = np.r_[q[0], q, q[-1]]
    p = np.r_[0.0, LEVELS, 1.0]
    return x, p


def explain():
    s = fx.Study()
    slot = 24  # 12:00
    comp = components(s.out, s.panel, 1, ["large_c32768", "lgb_q_calendar"])
    rid, slots = np.where(s.panel.mask)
    (k,) = np.where((rid == s.row.name) & (slots == slot))[0]
    q = np.stack([comp["large_c32768"][k], comp["lgb_q_calendar"][k]])[None] * s.h
    w = np.array([0.5, 0.5])
    reading = s.target.meter.iloc[slot]

    fig = fx.new_figure()
    ax = fig.add_axes([0.06, 0.3, 0.35, 0.56])
    for row, colour, label in ((0, LARGE, "Chronos-3 Large"), (1, TREE, "Tree-based model")):
        ax.plot(*cdf_xy(q[0, row]), color=colour, lw=1.3, label=label)
    for theta, (label, colour, ls) in COMBINED.items():
        ax.plot(*cdf_xy(angular(q, w, theta)[0]), color=colour, lw=1.0, ls=ls, label=label)
    ax.axvline(reading, color=style.ASH, lw=0.6, ls=(0, (1, 1.5)))
    ax.text(reading, 1.02, "Reading", ha="center", va="bottom", fontsize=5.8, color=style.ASH)
    lo = min(q[0, :, 0].min(), reading) - 3
    hi = max(q[0, :, -1].max(), reading) + 3
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Grid import (% of the site's training mean)")
    ax.set_ylabel("Probability below")
    ax.grid(axis="y")
    fx.heading(fig, 0.01, "a  Two forecasts and three combinations, 12:00")

    # b: schematic of the three directions between two shifted CDFs
    from scipy.stats import norm

    bx = fig.add_axes([0.505, 0.3, 0.215, 0.56])
    grid = np.linspace(40, 140, 400)
    f1, f2 = norm.cdf(grid, 75, 9), norm.cdf(grid, 100, 12)
    bx.plot(grid, f1, color=style.MID_GREY, lw=1.2)
    bx.plot(grid, f2, color=style.MID_GREY, lw=1.2)
    x1, x2 = norm.ppf(0.5, 75, 9), norm.ppf(0.5, 100, 12)
    arrow = dict(arrowstyle="<->", lw=1.0, shrinkA=0, shrinkB=0)
    bx.annotate("", xy=(x2, 0.5), xytext=(x1, 0.5), arrowprops=dict(color=COMBINED[0][1], **arrow))
    xv = x1
    bx.annotate(
        "",
        xy=(xv, norm.cdf(xv, 100, 12)),
        xytext=(xv, norm.cdf(xv, 75, 9)),
        arrowprops=dict(color=COMBINED[90][1], **arrow),
    )
    # 45 degrees on axes scaled to unit length (x: 40 to 140, probability: 0 to 1)
    # the line through (x1, 0.5) with slope -1 in units scaled to the axes
    xs = (grid - 40) / 100
    line = lambda x: 0.5 + (x1 - 40) / 100 - x  # noqa: E731
    a1 = np.argmin(abs(f1 - line(xs)))
    a2 = np.argmin(abs(f2 - line(xs)))
    bx.annotate(
        "",
        xy=(grid[a2], f2[a2]),
        xytext=(grid[a1], f1[a1]),
        arrowprops=dict(color=COMBINED[45][1], **arrow),
    )
    bx.text(x2 + 2, 0.5, "Horizontal", ha="left", va="center", fontsize=5.8, color=COMBINED[0][1])
    bx.text(xv + 2, 0.1, "Vertical", ha="left", va="center", fontsize=5.8, color=COMBINED[90][1])
    bx.text(
        grid[a2] + 2,
        f2[a2] - 0.02,
        "Angular",
        ha="left",
        va="top",
        fontsize=5.8,
        color=COMBINED[45][1],
    )
    bx.set_xlim(40, 140)
    bx.set_ylim(0, 1)
    bx.set_xticks([])
    bx.set_xlabel("Value")
    bx.set_ylabel("Probability below")
    fx.heading(fig, 0.47, "b  Directions (schematic)")

    # c: the family of methods
    fx.heading(fig, 0.76, "c  Ways to combine")
    rows = [
        ("Mean of quantiles", "arithmetic, geometric or harmonic"),
        ("Mean of probabilities", "linear pool (vertical)"),
        ("Mean of densities", "logarithmic pool (geometric)"),
        ("Angular", "a line between the two directions,"),
        ("", "angle chosen on earlier test days"),
    ]
    for i, (head, text) in enumerate(rows):
        y = 0.84 - 0.12 * i + (0.05 if not head else 0)
        if head:
            fig.text(0.76, y, head, fontsize=6.2, weight="bold", va="top")
        fig.text(0.76, y - 0.05, text, fontsize=6.0, color=style.ASH, va="top")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(0.0, 0.0),
        ncol=5,
        fontsize=5.8,
        handlelength=1.6,
        columnspacing=1.0,
    )
    fx.save(fig, "combination_explain", "Ways to combine two probability forecasts")
    value("ExReading", f"{reading:.1f}")
    for theta, name in ((0, "Horizontal"), (90, "Vertical"), (45, "Angular")):
        comb = angular(q, w, theta)[0]
        value(f"Ex{name}Width", f"{comb[11] - comb[1]:.1f}")
    value("ExLargeWidth", f"{q[0, 0, 11] - q[0, 0, 1]:.1f}")
    value("ExTreeWidth", f"{q[0, 1, 11] - q[0, 1, 1]:.1f}")
    value("ExGeoMedian", f"{power_mean(q, w, 0)[0, 6]:.1f}")
    value("ExArithMedian", f"{power_mean(q, w, 1)[0, 6]:.1f}")


SETS = [
    ("large_tree", "Chronos-3 Large and tree-based model", style.TEXT_TEAL, "LargeTree"),
    ("large_timestral", "Chronos-3 Large and Timestral", style.BLUE, "LargeTimestral"),
    ("five", "Five models", style.PURPLE, "Five"),
]
METHODS = [
    ("angle_0", "Mean of quantiles", "Mean"),
    ("geometric", "Geometric mean of quantiles", "Geo"),
    ("harmonic", "Harmonic mean of quantiles", "Harm"),
    ("angle_90", "Linear pool", "Linear"),
    ("log_pool", "Logarithmic pool", "Log"),
    ("angle_45", "Angular, 45°", "AngleFix"),
    ("rolling_angle", "Angular, angle chosen", "AngleRoll"),
    ("rolling_weight", "Mean of quantiles, weight chosen", "WeightRoll"),
    ("rolling_both", "Angular, weight and angle chosen", "BothRoll"),
]
WORDS = {1: "One", 2: "Two", 3: "Three", 7: "Seven", 14: "Fourteen"}


def results():
    scores = pd.read_csv(RESULTS / "scores.csv")
    paired = pd.read_csv(RESULTS / "paired.csv").query("metric == 'site_ncrps'")
    vs_large = paired.query("reference == 'large'").set_index(["lead", "set", "method"])
    vs_mean = paired.query("reference == 'angle_0'").set_index(["lead", "set", "method"])
    single = scores.query("set == 'single'").set_index(["lead", "method"])
    leads = sorted(scores.lead.unique())

    fig = fx.new_figure()
    panels = [fig.add_axes([0.31 + 0.345 * i, 0.29, 0.30, 0.55]) for i in range(2)]
    n = len(METHODS)
    for ax in panels:
        ax.set_ylim(n - 0.5, -0.5)
    for ax, lead in zip(panels, (1, 14), strict=True):
        if lead not in leads:
            ax.set_visible(False)
            continue
        for y, (method, label, _) in enumerate(METHODS):
            for k, (setname, _, colour, _) in enumerate(SETS):
                key = (lead, setname, method)
                if key not in vs_large.index:
                    continue
                r = vs_large.loc[key]
                dy = (k - 1) * 0.22
                ax.plot([r.lo, r.hi], [y + dy] * 2, color=colour, lw=0.9)
                ax.scatter(r.change, y + dy, s=8, color=colour, zorder=3)
            if ax is panels[0]:
                fig.text(
                    0.30,
                    ax.transData.transform((0, y))[1] / fig.bbox.height,
                    label,
                    ha="right",
                    va="center",
                    fontsize=6.0,
                )
        ax.axvline(0, color=style.ASH, lw=0.6)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
        ax.set_xlabel("Change in site-scaled CRPS (points)")
        word = "1 day ahead" if lead == 1 else "14 days ahead"
        ax.set_title(word, fontsize=6.6, weight="bold", loc="left")
    fx.heading(
        fig,
        0.005,
        "Each combination minus Chronos-3 Large alone, with paired 95% intervals; below zero: better",
    )
    handles = [
        Line2D([], [], color=c, marker="o", ms=3, lw=0.9, label=lab) for _, lab, c, _ in SETS
    ]
    fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.30, 0.0),
        ncol=3,
        fontsize=5.8,
        handlelength=1.4,
        columnspacing=1.2,
    )
    fx.save(fig, "combination_results", "Combinations of forecasts against Chronos-3 Large")

    for lead in leads:
        w = WORDS[lead]
        value(f"Large{w}", f"{single.loc[(lead, 'large_c32768'), 'site_ncrps']:.2f}")
        for setname, _, _, tag in SETS:
            for method, _, mtag in METHODS:
                key = (lead, setname, method)
                if key in vs_large.index:
                    r = vs_large.loc[key]
                    value(f"{tag}{mtag}{w}", tex_signed(r.change))
                    value(f"{tag}{mtag}{w}Lo", tex_signed(r.lo))
                    value(f"{tag}{mtag}{w}Hi", tex_signed(r.hi))
                    sc = scores[
                        scores.lead.eq(lead) & scores.set.eq(setname) & scores.method.eq(method)
                    ]
                    value(f"{tag}{mtag}{w}Cover", f"{sc.coverage80.iloc[0]:.1f}")
                if key in vs_mean.index:
                    r = vs_mean.loc[key]
                    value(f"{tag}{mtag}{w}VsMean", tex_signed(r.change))
                    value(f"{tag}{mtag}{w}VsMeanLo", tex_signed(r.lo))
                    value(f"{tag}{mtag}{w}VsMeanHi", tex_signed(r.hi))
    # Choices on the dates with at least four earlier dates (the rule of the study), so that a
    # chosen value equal to the default still counts.
    choices = pd.read_csv(RESULTS / "choices.csv", parse_dates=["date"])
    dates = np.sort(choices.date.unique())
    for lead in leads:
        known = np.array([(dates <= d - np.timedelta64(lead + 1, "D")).sum() for d in dates])
        eligible = set(dates[known >= 4])
        c = choices[choices.lead.eq(lead) & choices.date.isin(eligible)]
        w = WORDS[lead]
        value(f"Fitted{w}", f"{len(eligible)}")
        for setname, _, _, tag in SETS:
            for variant, vtag in (
                ("rolling_angle", "Angle"),
                ("rolling_both", "Both"),
                ("rolling_weight", "Weight"),
            ):
                part = c[c.set.eq(setname) & c.variant.eq(variant)]
                if not len(part):
                    continue
                value(f"{tag}{vtag}{w}MedianAngle", f"{part.angle.median():.0f}")
                value(f"{tag}{vtag}{w}NinetyPct", f"{100 * part.angle.eq(90).mean():.0f}")
                if part.weight_first.notna().any():
                    value(f"{tag}{vtag}{w}MedianWeight", f"{part.weight_first.median():.1f}")
                    value(
                        f"{tag}{vtag}{w}AllLargePct",
                        f"{100 * part.weight_first.eq(1.0).mean():.0f}",
                    )


def write_values():
    lines = ["% Written by figures_combination.py; do not edit."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(VALUES.items())]
    (HERE / "combination_values.tex").write_text("\n".join(lines) + "\n")
    print("wrote combination_values.tex with", len(VALUES), "values")


if __name__ == "__main__":
    explain()
    if (RESULTS / "scores.csv").exists():
        results()
    write_values()
