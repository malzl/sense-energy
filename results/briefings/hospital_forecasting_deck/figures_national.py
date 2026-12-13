"""National level of the day-ahead hierarchy: direct forecast against summed trust scenarios.

Reads the national scores of `code/scripts/hospital_forecast/probabilistic_hierarchy.py`
(stage ``national``) and writes `figures/national.pdf` and `national_values.tex`.
A national-day is a test date; its total is the sum of the trusts complete on that date.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
import _deck as style  # noqa: E402

DATA = (
    ROOT
    / "results/experiments/hospital_forecast/main/chronos3/large/hierarchy/probabilistic/national"
)
#: method -> (row label, colour, marker); the direct peak comes from the maximum head.
ROWS = {
    "direct_exact": ("Direct national\nforecast", style.BLUE, "o"),
    "bu_site_days|independent": ("Sum of trusts,\nindependent", style.TEXT_ORANGE, "s"),
    "bu_site_days|copula": ("Sum of trusts, linked\nby past errors", style.TEXT_TEAL, "^"),
    "bu_site_days|comonotone": ("Sum of trusts,\nfully linked", style.ASH, "v"),
}
PEAK_SOURCE = {"direct_exact": "direct_peak"}
SIDES = [
    ("below", "Below the 80% interval", style.YELLOW),
    ("inside", "Inside", style.STONE),
    ("above", "Above the 80% interval", style.LIGHT_BLUE),
]


def dots(ax, scores, metric, rows, ypos, digits, source=None):
    values = []
    for m in rows:
        key = (source or {}).get(m, m)
        if (key, metric) not in scores.index:
            continue
        row = scores.loc[(key, metric)]
        _, colour, marker = ROWS[m]
        ax.errorbar(
            row.change,
            ypos[m],
            xerr=[[row.change - row.lo], [row.hi - row.change]],
            fmt=marker,
            ms=3.0,
            color=colour,
            ecolor=colour,
            elinewidth=0.9,
            capsize=1.3,
            capthick=0.6,
        )
        ax.annotate(
            f"{row.change:.{digits}f}",
            (row.hi, ypos[m]),
            xytext=(2.5, 0),
            textcoords="offset points",
            va="center",
            fontsize=5.8,
            color=colour,
        )
        values += [row.lo, row.hi]
    return values


def sides(ax, scores, prefix, rows, ypos, source=None):
    for m in rows:
        key = (source or {}).get(m, m)
        below = scores.loc[(key, f"{prefix}below_coverage80"), "change"]
        above = scores.loc[(key, f"{prefix}above_coverage80"), "change"]
        parts = {"below": below, "inside": 100 - below - above, "above": above}
        left = 0.0
        for side, _, colour in SIDES:
            ax.barh(ypos[m], parts[side], left=left, height=0.56, color=colour, lw=0)
            left += parts[side]
        middle = below + parts["inside"] / 2
        ax.text(middle, ypos[m], f"{parts['inside']:.0f}", va="center", ha="center", fontsize=5.8)
        # Side shares sit at the bar ends, clear of the dashed 10% and 90% lines.
        if below >= 12:
            ax.text(1.2, ypos[m], f"{below:.0f}", va="center", ha="left", fontsize=5.6)
        if above >= 10:
            ax.text(98.8, ypos[m], f"{above:.0f}", va="center", ha="right", fontsize=5.6)
    for x in (10, 90):
        ax.axvline(x, color=style.CHARCOAL, lw=0.6, ls=(0, (2, 1.6)), zorder=3)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])


def main():
    style.setup()
    scores = pd.read_csv(DATA / "scores.csv").set_index(["method", "metric"])
    paired = pd.read_csv(DATA / "paired.csv").set_index(["method", "reference", "metric"])
    point = pd.read_csv(DATA / "point_scores.csv").set_index(["lead", "method", "metric"])
    point_pairs = pd.read_csv(DATA / "point_paired.csv").set_index(["lead", "method", "metric"])
    cancelled = pd.read_csv(DATA / "cancellation.csv").set_index(["lead", "level"])
    copula = json.loads((DATA / "copula.json").read_text())
    protocol = json.loads((DATA / "protocol.json").read_text())
    days = protocol["national_days"]
    assert days == 69

    fig = plt.figure(figsize=(145.6 * style.MM, 52.6 * style.MM))
    rows = list(ROWS)
    ypos = {m: len(rows) - 1 - i for i, m in enumerate(rows)}
    bottom, height = 0.25, 0.62
    layout = [  # x0, width
        (0.185, 0.125),
        (0.345, 0.2),
        (0.6, 0.125),
        (0.76, 0.2),
    ]
    axes = [fig.add_axes([x, bottom, w, height]) for x, w in layout]
    fig.text(layout[0][0], 0.965, "Half-hours of the national total", va="top", weight="bold")
    fig.text(layout[2][0], 0.965, "Daily peak of the national total", va="top", weight="bold")
    v = dots(axes[0], scores, "ncrps", rows, ypos, 2)
    axes[0].set_xlim(min(v) - 0.6, max(v) + 1.2)
    axes[0].set_xticks([6, 8, 10])
    axes[0].set_xlabel("CRPS (% of demand)")
    sides(axes[1], scores, "", rows, ypos)
    axes[1].set_xlabel("Half-hours (%)")
    v = dots(axes[2], scores, "peak_crps_kwh", rows, ypos, 0, PEAK_SOURCE)
    axes[2].set_xlim(0, max(v) * 1.45)
    axes[2].set_xlabel("CRPS (kWh)")
    sides(axes[3], scores, "peak_", rows, ypos, PEAK_SOURCE)
    axes[3].set_xlabel("Days (%)")
    for ax in axes:
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="x", labelsize=5.9)
    for ax in (axes[0], axes[2]):
        ax.grid(axis="x")
    for m in rows:
        y = bottom + height * (ypos[m] + 0.6) / (len(rows) + 0.2)
        fig.text(0.008, y, ROWS[m][0], va="center", ha="left", fontsize=6.3, linespacing=1.1)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, lw=0) for _, _, c in SIDES]
    fig.legend(
        handles,
        [label for _, label, _ in SIDES],
        loc="lower right",
        bbox_to_anchor=(0.99, 0.0),
        ncol=3,
        fontsize=5.9,
        handlelength=1.0,
        columnspacing=0.9,
    )
    fig.text(
        0.008,
        0.035,
        "Dots: mean over 69 days, lines: 95% intervals. Dashed lines: 10% and 90%.",
        color=style.ASH,
        fontsize=5.9,
        va="bottom",
    )
    fig.savefig(
        HERE / "figures/national.pdf",
        metadata={"Title": "National total: direct and summed forecasts", "CreationDate": None},
    )
    plt.close(fig)

    def val(m, metric, col="change"):
        return scores.loc[(m, metric), col]

    def pair(m, ref, metric, col="change"):
        return paired.loc[(m, ref, metric), col]

    def signed(x, digits=2):
        return f"${x:+.{digits}f}$"

    link, indep, full = (f"bu_site_days|{k}" for k in ("copula", "independent", "comonotone"))
    sides_trust = pd.read_csv(DATA / "trust_peak_sides.csv").set_index(["method", "trusts"])
    counts = {int(k): v for k, v in protocol["trusts_per_day"].items()}
    values = {
        # definition
        "NatDays": f"{days}",
        "NatTrustsMin": f"{min(counts)}",
        "NatTrustsMax": f"{max(counts)}",
        "NatLargestShare": f"{protocol['largest_four_trusts_share_pct']:.0f}",
        # point forecasts, one day ahead (mean over national-days of the day's scaled MAE)
        "NatPointDirect": f"{point.loc[(1, 'direct', 'nmae'), 'change']:.1f}",
        "NatPointTrusts": f"{point.loc[(1, 'sum_trusts', 'nmae'), 'change']:.1f}",
        "NatPointSites": f"{point.loc[(1, 'sum_sites', 'nmae'), 'change']:.1f}",
        "NatPointMeters": f"{point.loc[(1, 'sum_meters', 'nmae'), 'change']:.1f}",
        "NatPointSitesDiff": signed(point_pairs.loc[(1, "sum_sites", "nmae"), "change"]),
        "NatPointSitesDiffLo": signed(point_pairs.loc[(1, "sum_sites", "nmae"), "lo"]),
        "NatPointSitesDiffHi": signed(point_pairs.loc[(1, "sum_sites", "nmae"), "hi"]),
        "NatPointFortnight": f"{point.loc[(14, 'direct', 'nmae'), 'change']:.1f}",
        "NatCrpsFortnight": f"{point.loc[(14, 'direct', 'ncrps'), 'change']:.2f}",
        "NatCancelMeters": f"{cancelled.loc[(1, 'meters'), 'cancelled_pct']:.0f}",
        "NatCancelMetersLo": f"{cancelled.loc[(1, 'meters'), 'lo']:.0f}",
        "NatCancelMetersHi": f"{cancelled.loc[(1, 'meters'), 'hi']:.0f}",
        "NatCancelTrusts": f"{cancelled.loc[(1, 'trusts'), 'cancelled_pct']:.0f}",
        "NatCancelTrustsLo": f"{cancelled.loc[(1, 'trusts'), 'lo']:.0f}",
        "NatCancelTrustsHi": f"{cancelled.loc[(1, 'trusts'), 'hi']:.0f}",
        # probability forecasts, one day ahead
        "NatDirectCrps": f"{val('direct_exact', 'ncrps'):.2f}",
        "NatIndepCrps": f"{val(indep, 'ncrps'):.2f}",
        "NatLinkCrps": f"{val(link, 'ncrps'):.2f}",
        "NatFullCrps": f"{val(full, 'ncrps'):.2f}",
        "NatLinkDiff": signed(pair(link, "direct", "ncrps")),
        "NatLinkDiffLo": signed(pair(link, "direct", "ncrps", "lo")),
        "NatLinkDiffHi": signed(pair(link, "direct", "ncrps", "hi")),
        "NatDirectCov": f"{val('direct_exact', 'coverage80'):.0f}",
        "NatIndepCov": f"{val(indep, 'coverage80'):.0f}",
        "NatLinkCov": f"{val(link, 'coverage80'):.0f}",
        "NatFullCov": f"{val(full, 'coverage80'):.0f}",
        "NatLinkVsIndepCov": signed(pair(link, indep, "coverage80"), 1),
        "NatLinkVsIndepCovLo": signed(pair(link, indep, "coverage80", "lo"), 1),
        "NatLinkVsIndepCovHi": signed(pair(link, indep, "coverage80", "hi"), 1),
        "NatDirectPeak": f"{val('direct_peak', 'peak_crps_kwh'):.0f}",
        "NatIndepPeak": f"{val(indep, 'peak_crps_kwh'):.0f}",
        "NatLinkPeak": f"{val(link, 'peak_crps_kwh'):.0f}",
        "NatFullPeak": f"{val(full, 'peak_crps_kwh'):.0f}",
        "NatPeakGain": f"{-pair('direct_peak', link, 'peak_crps_kwh'):.0f}",
        "NatPeakGainLo": f"{-pair('direct_peak', link, 'peak_crps_kwh', 'hi'):.0f}",
        "NatPeakGainHi": f"{-pair('direct_peak', link, 'peak_crps_kwh', 'lo'):.0f}",
        "NatDirectPeakCov": f"{val('direct_peak', 'peak_coverage80'):.0f}",
        "NatIndepPeakCov": f"{val(indep, 'peak_coverage80'):.0f}",
        "NatLinkPeakCov": f"{val(link, 'peak_coverage80'):.0f}",
        "NatFullPeakCov": f"{val(full, 'peak_coverage80'):.0f}",
        "NatIndepPeakBelow": f"{val(indep, 'peak_below_coverage80'):.0f}",
        "NatLinkPeakBelow": f"{val(link, 'peak_below_coverage80'):.0f}",
        "NatFullPeakBelow": f"{val(full, 'peak_below_coverage80'):.0f}",
        "NatLinkPeakBias": f"{-val(link, 'peak_bias_kwh'):.0f}",
        # reading minus the median direct peak: positive means the forecast was too low
        "NatDirectPeakBias": f"{val('direct_peak', 'peak_bias_kwh'):.0f}",
        "NatTrustPeakBelow": f"{sides_trust.loc[('bu_site_days', 'all'), 'peak_below_pct']:.0f}",
        "NatTrustPeakAbove": f"{sides_trust.loc[('bu_site_days', 'all'), 'peak_above_pct']:.0f}",
        "NatLargePeakBelow": (
            f"{sides_trust.loc[('bu_site_days', 'largest four'), 'peak_below_pct']:.0f}"
        ),
        # the cross-trust copula
        "NatCorrMedian": f"{copula['median_correlation']:.2f}",
        "NatCorrMin": signed(copula["min_correlation"]),
        "NatCorrMax": signed(copula["max_correlation"]),
        "NatPairDaysMin": f"{copula['min_pair_days']}",
        "NatHistoryDays": f"{copula['trust_days']:,}",
        "NatSharedLinkCrps": f"{val('bu_shared_day|copula', 'ncrps'):.2f}",
    }
    text = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in values.items())
    (HERE / "national_values.tex").write_text(
        "% Written by figures_national.py from the national hierarchy scores.\n" + text
    )
    print(text)


if __name__ == "__main__":
    main()
