"""Fig. 3a: monthly weekday imports of every site, one aligned strip for each site group.

Data: per site and calendar month, the mean daily import on ordinary weekdays (no bank holidays or
clock changes) in % of the site's mean over all such weekdays from June 2023 to May 2025, from
37,097 complete site-days. The frozen ``figures/fig2a_month_data.csv`` of the draft holds only the
group medians and quartiles, so ``_descriptive.site_month_ratios`` recomputes the 924 site-months
with the code path of ``analysis/season.py`` and asserts every frozen aggregate and the text's
numbers (70 sites higher in winter than in summer: 8 acute, 24 other inpatient, 38 other clinical;
median winter excess 9, 19 and 26 %).

Form (replaces three overlaid lines of group medians): three strips on one month axis, top to
bottom acute, other inpatient and other clinical sites, stacked like panel b. In each strip and
month, a narrow violin and the sites as points in the group colour and shape; a short bar marks
the median and a thin line joins the monthly medians. All strips share one y scale (100 % dashed).
Site-months beyond the y range (8 of 924) are drawn at its edge. This panel carries the group
legend of panels a and b.
"""

import _descriptive as D
import numpy as np
from _descriptive import N
from matplotlib.lines import Line2D

YLIM = (50.0, 170.0)
VIOLIN = 0.66  # violin width (months)
POINT = 1.8  # point diameter (pt) before the equal-area shape scale
LEGEND_MARKER = N.MARKER


def main():
    ratios, sites = D.site_month_ratios()
    fig, frame = N.panel("half", D.ROW["fig2"], legend_rows=1)
    axes = D.strips(fig, frame)
    for ax, group in zip(axes, N.GROUP3_ORDER, strict=True):
        N.style_axis(ax)
        N.reference(ax, y=100)
        colour, marker = N.GROUP3[group], N.GROUP3_MARKER[group]
        part = ratios[ratios.group.eq(group)]
        medians = part.groupby("month").pct.median()
        for month, values in part.groupby("month").pct:
            v = values.to_numpy()
            N.distribution(ax, month, v, colour, width=VIOLIN, points=False, median=True)
            jit = np.random.default_rng(month).uniform(-VIOLIN * 0.26, VIOLIN * 0.26, v.size)
            shown = np.clip(v, *YLIM)
            ax.scatter(
                month + jit,
                shown,
                s=(POINT * N.MARKER_SCALE[marker]) ** 2,
                c=colour,
                marker=marker,
                linewidths=0,
                alpha=0.65,
                zorder=3,
                clip_on=False,
            )
        ax.plot(medians.index, medians.to_numpy(), color=colour, lw=N.LW["secondary"], zorder=5)
        ax.set_xlim(0.4, 12.6)
        ax.set_ylim(*YLIM)
        ax.set_yticks([50, 100, 150])
        ax.set_xticks(np.arange(1, 13))
        ax.tick_params(axis="x", labelbottom=False)
    axes[-1].tick_params(axis="x", labelbottom=True)
    axes[-1].set_xticklabels(D.MONTH_LETTERS)
    axes[-1].set_xlabel(N.LABELS["month"])
    axes[1].set_ylabel(N.LABELS["import_pct_weekday"])

    handles = [
        Line2D(
            [],
            [],
            ls="none",
            marker=N.GROUP3_MARKER[g],
            color=N.GROUP3[g],
            mew=0,
            ms=LEGEND_MARKER * N.MARKER_SCALE[N.GROUP3_MARKER[g]],
        )
        for g in N.GROUP3_ORDER
    ]
    N.legend_below(fig, handles, N.GROUP3_ORDER, handlelength=1.0)

    out = ratios.merge(sites[["site", "winter_excess_pct"]], on="site", validate="m:1")
    out["drawn_at_edge"] = ~out.pct.between(*YLIM)
    print(
        f"site-months drawn at the edge: {out.drawn_at_edge.sum()} of {len(out)}",
        out[out.drawn_at_edge].groupby("group").size().to_dict(),
        out.pct.agg(["min", "max"]).round(1).to_dict(),
    )
    print(
        "sites higher in winter:",
        (sites.winter_excess_pct > 0).sum(),
        sites[sites.winter_excess_pct > 0].group.value_counts().to_dict(),
    )
    N.save(fig, "fig2a_month", out.round(4))


if __name__ == "__main__":
    main()
