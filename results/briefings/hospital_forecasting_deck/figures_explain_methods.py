"""Explainer and result charts for EpICL and for the causal sensitivity analysis.

Writes figures/epicl_explain.pdf, figures/epicl_results.pdf, figures/gamma_explain.pdf and
methods_values.tex (prefix \\Mx) from the saved study outputs.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
import _deck as style  # noqa: E402

EPICL = ROOT / "results/experiments/hospital_forecast/main/epicl/site_history"
CAUSAL = ROOT / "results/experiments/causal_policy/continuous_jesson_sensitivity.csv"
ARMS = ["two_weeks", "six_weeks", "twelve_weeks", "spread_same_count", "all_available"]
ARM_LABELS = {
    "two_weeks": "2 recent weeks",
    "six_weeks": "6 recent weeks",
    "twelve_weeks": "12 recent weeks",
    "spread_same_count": "14 days over 12 weeks",
    "all_available": "All available days",
}
COLD = "#1F4E9C"


def save(fig, name, title):
    fig.savefig(HERE / f"figures/{name}.pdf", metadata={"Title": title, "CreationDate": None})
    plt.close(fig)


def heading(fig, x, y, text):
    fig.text(x, y, text, va="top", weight="bold", fontsize=6.8)


def epicl_case():
    """One winter site-day where twelve recent weeks covered the reading and all history did
    not: the case with the median CRPS gap between the two arms among such cases."""
    diag = pd.read_parquet(EPICL / "diagnostics.parquet").query("method == 'epicl'")
    wide = diag.pivot_table(index=["day", "j"], columns="arm", values=["crps", "cover"])
    winter = wide.index.get_level_values("day").month.isin([12, 1, 2])
    keep = wide[
        winter & (wide[("cover", "twelve_weeks")] == 1) & (wide[("cover", "all_available")] == 0)
    ]
    gap = (keep[("crps", "all_available")] - keep[("crps", "twelve_weeks")]).sort_values()
    return gap.index[len(gap) // 2], len(gap)


def case_arrays(day, j):
    cases = pd.read_parquet(EPICL / "cases.parquet")
    row = int(np.flatnonzero((cases.day == day) & (cases.j == j))[0])
    month = np.load(EPICL / f"month_{day.month:02d}.npz", allow_pickle=True)
    at = int(np.flatnonzero(month["row"] == row)[0])
    return {
        "quantiles": month["quantiles"][at],
        "sigma": month["sigma"][at],
        "levels": month["levels"],
        "contexts": month["contexts"][at],
        "actual": float(cases.daily_kwh.iloc[row]),
    }


def interval(q, levels, lo=0.1, hi=0.9):
    return np.interp(lo, levels, q), np.interp(0.5, levels, q), np.interp(hi, levels, q)


def epicl_explain(values):
    (day, j), count = epicl_case()
    day = pd.Timestamp(day)
    arrays = case_arrays(day, j)
    daily = pd.read_parquet(EPICL / "daily.parquet").query("j == @j").set_index("day").sort_index()
    past = daily.loc[: day - pd.Timedelta(days=1)].dropna(subset=["daily_kwh", "hdd"])
    recent = past.loc[day - pd.Timedelta(days=84) :]
    scale = recent.daily_kwh.mean() / 100
    target = daily.loc[day]

    fig = plt.figure(figsize=(88 * style.MM, 52.6 * style.MM))
    heading(fig, 0.012, 0.985, "The table that EpICL reads")
    heading(fig, 0.665, 0.985, "Two kinds of uncertainty")
    ax = fig.add_axes([0.13, 0.36, 0.45, 0.53])
    weekend = recent.weekend.astype(bool)
    ax.scatter(
        recent.hdd[~weekend],
        recent.daily_kwh[~weekend] / scale,
        s=7,
        color=style.BLUE,
        lw=0,
        label="Weekday, last 12 weeks",
    )
    ax.scatter(
        recent.hdd[weekend],
        recent.daily_kwh[weekend] / scale,
        s=7,
        facecolor="white",
        edgecolor=style.BLUE,
        lw=0.6,
        label="Weekend day, last 12 weeks",
    )
    arm = ARMS.index("twelve_weeks")
    lo, mid, hi = interval(arrays["quantiles"][arm], arrays["levels"])
    x = float(target.hdd)
    ax.plot(
        [x, x],
        [lo / scale, hi / scale],
        color=style.TEXT_ORANGE,
        lw=2.2,
        solid_capstyle="butt",
        label="Forecast 80% interval",
    )
    ax.plot(x, arrays["actual"] / scale, "D", color="black", ms=3.2, label="Reading on the day")
    ax.set(xlabel="Heating degrees of the day (°C)", ylabel="Daily import (% of mean)")
    ax.grid(axis="y")
    ax.margins(x=0.08, y=0.12)
    handles, names = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        names,
        loc="lower left",
        bbox_to_anchor=(0.0, 0.0),
        ncol=2,
        fontsize=5.6,
        handlelength=1.0,
        columnspacing=0.8,
    )

    bx = fig.add_axes([0.715, 0.36, 0.255, 0.53])
    shown = ["two_weeks", "twelve_weeks", "all_available"]
    names = ["2 weeks", "12 weeks", "All days"]
    for i, name in enumerate(shown):
        epistemic, aleatoric, _ = arrays["sigma"][ARMS.index(name)]
        e2, a2 = epistemic**2, aleatoric**2
        share = 100 * e2 / (e2 + a2)
        bx.barh(i, share, color=style.BLUE, height=0.55)
        bx.barh(i, 100 - share, left=share, color=style.STONE, height=0.55)
        inside = share >= 18
        bx.text(
            share / 2 if inside else share + 3,
            i,
            f"{share:.0f}%",
            ha="center" if inside else "left",
            va="center",
            color="white" if inside else style.CHARCOAL,
            fontsize=5.8,
        )
        values[f"MxCase{['Two', 'Twelve', 'All'][i]}Share"] = f"{share:.0f}"
    bx.set_yticks(range(len(shown)), names)
    bx.invert_yaxis()
    bx.set(xlim=(0, 100), xticks=[0, 50, 100], xlabel="Share of variance (%)")
    bx.tick_params(axis="y", length=0)
    bx.spines["left"].set_visible(False)
    fig.legend(
        handles=[
            Patch(color=style.BLUE, label="Epistemic: more data removes it"),
            Patch(color=style.STONE, label="Aleatoric: day-to-day noise"),
        ],
        loc="lower left",
        bbox_to_anchor=(0.60, 0.0),
        ncol=1,
        fontsize=5.6,
        handlelength=0.9,
    )
    values["MxCaseCount"] = f"{count}"
    values["MxCaseContext"] = f"{int(arrays['contexts'][arm])}"
    save(fig, "epicl_explain", "How EpICL forecasts daily import")


def epicl_results(values):
    scores = pd.read_csv(EPICL / "scores.csv")
    paired = pd.read_csv(EPICL / "paired.csv")
    epicl = scores.query("method == 'epicl'").set_index("arm").loc[ARMS]
    analogue = scores.query("method == 'weekday_analogue'").set_index("arm").loc[ARMS]
    chronos = scores.query("method == 'chronos3_large_sum_of_medians'").nmae.iloc[0]
    fig = plt.figure(figsize=(145.6 * style.MM, 52.6 * style.MM))
    labels = [ARM_LABELS[a] for a in ARMS]
    heads = [
        (0.005, "Daily forecast score (scaled CRPS, %)"),
        (0.47, "Coverage of the 80% interval (%)"),
        (0.755, "Epistemic share (%)"),
    ]
    for x, text in heads:
        heading(fig, x, 0.985, text)
    a1 = fig.add_axes([0.20, 0.25, 0.23, 0.62])
    a2 = fig.add_axes([0.47, 0.25, 0.23, 0.62])
    a3 = fig.add_axes([0.76, 0.25, 0.215, 0.62])
    y = np.arange(len(ARMS))
    a1.scatter(
        analogue.ncrps,
        y,
        marker="s",
        s=12,
        color=style.MID_GREY,
        label="Spread of past days with the same weekday",
        zorder=3,
    )
    a1.scatter(epicl.ncrps, y, s=14, color=style.BLUE, label="EpICL", zorder=3)
    for yi, value in zip(y, epicl.ncrps, strict=True):
        a1.text(
            value - 0.6, yi, f"{value:.1f}", ha="right", va="center", fontsize=5.8, color=style.BLUE
        )
    a1.set_yticks(y, labels)
    a1.set(xlim=(0, 17), xticks=[0, 5, 10, 15])
    a2.axvline(80, color=style.ASH, lw=0.6, ls=(0, (3, 2)))
    a2.scatter(epicl.coverage80, y, s=14, color=style.BLUE, zorder=3)
    a2.scatter(analogue.coverage80, y, marker="s", s=12, color=style.MID_GREY, zorder=3)
    for yi, value in zip(y, epicl.coverage80, strict=True):
        a2.text(
            value + 2.0, yi, f"{value:.1f}", ha="left", va="center", fontsize=5.8, color=style.BLUE
        )
    a2.set(xlim=(25, 100), xticks=[40, 60, 80, 100])
    a3.barh(y, epicl.epistemic_share_pct, color=style.BLUE, height=0.55)
    for yi, value in zip(y, epicl.epistemic_share_pct, strict=True):
        a3.text(value + 2, yi, f"{value:.0f}", ha="left", va="center", fontsize=5.8)
    a3.set(xlim=(0, 100), xticks=[0, 25, 50, 75, 100])
    for ax in (a1, a2, a3):
        ax.set_ylim(len(ARMS) - 0.5, -0.5)
        ax.grid(axis="x")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    for ax in (a2, a3):
        ax.set_yticks(y, [""] * len(y))
    handles, names = a1.get_legend_handles_labels()
    fig.legend(
        handles[::-1],
        names[::-1],
        loc="lower left",
        bbox_to_anchor=(0.20, 0.0),
        ncol=2,
        fontsize=5.9,
        handlelength=0.8,
    )
    save(fig, "epicl_results", "EpICL daily forecasts by length of local history")
    gap = paired.query(
        "arm == 'all_available' and reference_arm == 'twelve_weeks' and reference_model == 'epicl' "
        "and metric == 'crps'"
    ).iloc[0]
    values.update(
        {
            "MxTwelveCrps": f"{epicl.loc['twelve_weeks', 'ncrps']:.2f}",
            "MxTwelveCover": f"{epicl.loc['twelve_weeks', 'coverage80']:.1f}",
            "MxAllCrps": f"{epicl.loc['all_available', 'ncrps']:.2f}",
            "MxAllCover": f"{epicl.loc['all_available', 'coverage80']:.1f}",
            "MxAllDays": f"{epicl.loc['all_available', 'median_context']:,.0f}",
            "MxTwoShare": f"{epicl.loc['two_weeks', 'epistemic_share_pct']:.0f}",
            "MxTwelveShare": f"{epicl.loc['twelve_weeks', 'epistemic_share_pct']:.0f}",
            "MxAllShare": f"{epicl.loc['all_available', 'epistemic_share_pct']:.0f}",
            "MxTwelveMae": f"{epicl.loc['twelve_weeks', 'nmae']:.2f}",
            "MxChronosMae": f"{chronos:.2f}",
            "MxCases": f"{int(epicl.loc['twelve_weeks', 'cases'])}",
            "MxSites": f"{int(epicl.loc['twelve_weeks', 'sites'])}",
            "MxAllGap": f"{gap.change_pp:.2f}",
            "MxAllGapLo": f"{gap.lo:.2f}",
            "MxAllGapHi": f"{gap.hi:.2f}",
        }
    )


def box(ax, x, y, w, h, text, face, edge, dashed=False, color=None):
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        facecolor=face,
        edgecolor=edge,
        lw=0.7,
        ls=(0, (3, 2)) if dashed else "-",
    )
    ax.add_patch(patch)
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=6.0,
        color=color or style.CHARCOAL,
        linespacing=1.25,
    )


def arrow(ax, start, end, color, dashed=False):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=6,
            lw=0.8,
            color=color,
            ls=(0, (3, 2)) if dashed else "-",
            shrinkA=0,
            shrinkB=0,
        )
    )


def gamma_explain(values):
    bounds = (
        pd.read_csv(CAUSAL).query("group == 'inpatient' and gamma == 1.0").sort_values("bin_mid_c")
    )
    fig = plt.figure(figsize=(145.6 * style.MM, 52.6 * style.MM))
    heading(fig, 0.005, 0.985, "What we estimate (inpatient sites)")
    heading(fig, 0.385, 0.985, "What could bias the estimate")
    heading(fig, 0.715, 0.985, "What Γ allows")

    ax = fig.add_axes([0.065, 0.25, 0.28, 0.62])
    ax.axhline(0, color=style.ASH, lw=0.6)
    ax.fill_between(
        bounds.bin_mid_c,
        bounds.sampling_ci95_lo_pct,
        bounds.sampling_ci95_hi_pct,
        color=style.LIGHT_BLUE,
        alpha=0.55,
        lw=0,
        label="95% sampling interval",
    )
    ax.plot(
        bounds.bin_mid_c, bounds.point_pct, "-o", color=style.BLUE, ms=2.4, lw=1.0, label="Estimate"
    )
    cold = bounds.query("bin_mid_c == -3").iloc[0]
    hot = bounds.query("bin_mid_c == 25").iloc[0]
    ax.annotate(
        f"{cold.point_pct:+.0f}%",
        (cold.bin_mid_c, cold.point_pct),
        xytext=(4, 0),
        textcoords="offset points",
        va="center",
        fontsize=5.8,
        color=COLD,
    )
    ax.annotate(
        f"{hot.point_pct:+.0f}%",
        (hot.bin_mid_c, hot.point_pct),
        xytext=(-4, 6),
        textcoords="offset points",
        ha="right",
        fontsize=5.8,
        color=style.TEXT_ORANGE,
    )
    ax.axvspan(14, 16, color=style.STONE, alpha=0.6, lw=0)
    ax.text(15, 31, "Reference\n14–16 °C", ha="center", va="top", fontsize=5.4, color=style.ASH)
    ax.set(
        xlim=(-5, 27),
        ylim=(-6, 32),
        xticks=[-3, 5, 15, 25],
        xlabel="Daily mean temperature (°C)",
        ylabel="Change in daily import (%)",
    )
    ax.grid(axis="y")
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.45, -0.27), ncol=2, fontsize=5.6, handlelength=1.0
    )

    dx = fig.add_axes([0.385, 0.06, 0.30, 0.83])
    dx.set(xlim=(0, 1), ylim=(0, 1))
    dx.axis("off")
    box(dx, 0.22, 0.48, 0.36, 0.17, "Temperature\nof the day", style.SHELL, style.ASH)
    box(dx, 0.80, 0.48, 0.36, 0.17, "Daily grid\nimport", style.SHELL, style.ASH)
    box(
        dx,
        0.50,
        0.86,
        0.86,
        0.17,
        "Measured: site, month, weekday,\nholidays",
        "white",
        style.BLUE,
        color=style.BLUE,
    )
    box(
        dx,
        0.50,
        0.12,
        0.86,
        0.17,
        "Hidden: for example occupancy,\nplant schedules",
        "white",
        style.TEXT_ORANGE,
        dashed=True,
        color=style.TEXT_ORANGE,
    )
    arrow(dx, (0.41, 0.48), (0.61, 0.48), style.CHARCOAL)
    arrow(dx, (0.30, 0.77), (0.24, 0.575), style.BLUE)
    arrow(dx, (0.70, 0.77), (0.77, 0.575), style.BLUE)
    arrow(dx, (0.30, 0.21), (0.24, 0.385), style.TEXT_ORANGE, dashed=True)
    arrow(dx, (0.70, 0.21), (0.77, 0.385), style.TEXT_ORANGE, dashed=True)
    dx.text(0.51, 0.53, "effect", ha="center", va="bottom", fontsize=5.6, color=style.ASH)

    gx = fig.add_axes([0.735, 0.25, 0.255, 0.62])
    t = np.linspace(-4, 4, 400)
    p = norm.pdf(t)
    gamma = 1.5
    gx.fill_between(
        t,
        p / gamma,
        p * gamma,
        color=style.ORANGE,
        alpha=0.22,
        lw=0,
        label=f"Range for Γ = {gamma:g}",
    )
    gx.plot(t, p, color=style.CHARCOAL, lw=1.0, label="Model of measured factors")
    gx.set(
        xlim=(-3.6, 3.6),
        ylim=(0, 0.66),
        xticks=[],
        yticks=[],
        xlabel="Temperature of the day",
        ylabel="Likelihood",
    )
    gx.legend(
        loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=1, fontsize=5.6, handlelength=1.0
    )
    values["MxColdPoint"] = f"{cold.point_pct:.1f}"
    values["MxHotPoint"] = f"{hot.point_pct:.1f}"
    save(fig, "gamma_explain", "Temperature effect and the sensitivity parameter")


def main():
    style.setup()
    values = {}
    epicl_explain(values)
    epicl_results(values)
    gamma_explain(values)
    text = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in values.items())
    (HERE / "methods_values.tex").write_text(
        "% Written by figures_explain_methods.py from the EpICL and sensitivity outputs.\n" + text
    )
    print(text)


if __name__ == "__main__":
    main()
