"""Figure 2d: is the pretrained model better at every site? (lead 1)

For each of the 77 sites: Chronos-3 Large (all history up to 32,768 half-hours, no covariates)
minus the LightGBM with long-history features, in site-scaled WIS (the site's mean WIS over its
scored test half-hours / its training-period mean import, percentage points), one-day lead, on
identical half-hours. Negative = Chronos-3 Large better. Sites are sorted by the difference (sites,
not methods, are ordered here); vermillion = sites with inpatient beds, black = other sites
(``P.GROUP_COLORS``). Error bars: 95% percentile intervals from the scorer's 14-day block bootstrap
(3,999 draws of calendar blocks, seed 413), applied to each site's own blocks. Dashed line: no
difference. The equal-site mean of these points is the Table 1 contrast.

Source: ``fig2_scores/site_pairs.csv``.
"""

import _fig2 as F
import _paper as P
import numpy as np
from matplotlib.lines import Line2D

LEAD = 1


def main():
    F.check_fresh()
    d = F.site_pairs()
    d = d[d.lead.eq(LEAD)].sort_values(["change", "site"]).reset_index(drop=True)
    d["rank"] = np.arange(1, len(d) + 1)

    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    size = P.st.MARKER_SIZE
    for group in P.GROUP_ORDER:
        part = d[d.group.eq(group)]
        ax.errorbar(
            part["rank"],
            part.change,
            yerr=[part.change - part.lo, part.hi - part.change],
            fmt="o",
            ms=size,
            mfc=P.GROUP_COLORS[group],
            mec="white",
            mew=P.st.MARKER_EDGE,
            ecolor=P.GROUP_COLORS[group],
            elinewidth=P.st.LINEWIDTH["reference"],
            capsize=0,
            zorder=3,
        )
    P.st.reference_line(ax, 0.0)
    ax.set_xlim(0, len(d) + 1)
    ax.set_xticks([1, 20, 40, 60, len(d)])
    ax.set_xlabel("Site, in order of the difference")
    ax.set_ylabel("Chronos-3 Large minus LightGBM,\nWIS (percentage points)")
    handles = [
        Line2D([], [], ls="none", marker="o", ms=size, mfc=P.GROUP_COLORS[g], mec="white")
        for g in P.GROUP_ORDER
    ]
    P.st.add_bottom_legend(ax, handles=handles, labels=list(P.GROUP_ORDER))
    fig.subplots_adjust(left=0.17, right=0.97, top=0.97)
    F.pin_width(fig)
    P.save(fig, "fig2d_sites", data=d.round(4))
    print(
        f"sites better: {(d.change < 0).sum()} of {len(d)}; interval below zero: "
        f"{(d.hi < 0).sum()}; interval above zero: {(d.lo > 0).sum()}"
    )
    print(d.groupby("group").change.describe().round(2).to_string())


if __name__ == "__main__":
    main()
