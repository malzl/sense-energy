"""Figure 6f: a site's forecast error against how much its import moves from week to week.

One marker for each of the 77 sites. Vertical: site-scaled CRPS of Chronos-3 Large one day ahead
on the test readings (as panel e). Horizontal: the site's week-to-week change in the training
period (1 June 2023 to 30 March 2025): median absolute change between the mean import of
consecutive Monday-to-Sunday weeks, in % of the site's median weekly mean (log scale). Colour:
site use; diamonds with a dark edge: on-site CHP (as panel e).

This descriptor was chosen over the weekend drop (1 - weekend over weekday import) because its
rank correlation with the score is the stronger of the two; both correlations, with 95% intervals
from 3,999 draws of whole trusts, are printed here and written by ``fig6_numbers.py``.
"""

import _fig6 as F
import _paper as P
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

EDGE = {False: dict(mec="white", mew=0.3), True: dict(mec="black", mew=0.6)}


def main():
    sites = F.sites(lead=1)
    for column in ("week_change_pct", "weekend_drop_pct"):
        rho, lo, hi, _ = F.trust_interval(sites, F.rank_correlation(column))
        print(f"rank correlation of the score with {column}: {rho:.2f} ({lo:.2f} to {hi:.2f})")

    fig, ax = P.st.figure()
    fig.subplots_adjust(top=0.97)
    P.st.style_axis(ax, grid="both")
    for chp in (False, True):
        part = sites[sites.chp.eq(chp)]
        ax.scatter(
            part.week_change_pct,
            part.ncrps,
            s=P.st.MARKER_SIZE**2 * (0.8 if chp else 1.0),
            marker=F.PLANT_MARKERS[chp],
            c=part.use.map(P.USE_COLORS),
            edgecolors=EDGE[chp]["mec"],
            linewidths=EDGE[chp]["mew"],
            zorder=3,
        )
    ax.set_xscale("log")
    ax.set_xlim(1.2, 32)
    ax.xaxis.set_major_locator(FixedLocator([2, 5, 10, 20]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(0, 21)
    ax.set_xlabel("Week-to-week change in import (% of median week)")
    ax.set_ylabel("Site-scaled CRPS, 1 day ahead\n(% of site import)")
    handles = [
        Line2D([], [], ls="", marker="o", ms=P.st.MARKER_SIZE, mfc=P.USE_COLORS[use], **EDGE[False])
        for use in P.USE_ORDER
    ]
    legend = P.st.add_bottom_legend(ax, handles=handles, labels=P.USE_ORDER, ncol=3, bottom=0.36)
    # centred below the panel, not the axes: the two rows are as wide as the panel
    legend.set_bbox_to_anchor((0.5, 0.19), transform=fig.transFigure)
    data = sites[["site", "use", "chp", "week_change_pct", "weekend_drop_pct", "ncrps"]]
    P.save(
        fig, "fig6f_score_by_variability", data=data.rename(columns={"ncrps": "crps_pct"}).round(3)
    )


if __name__ == "__main__":
    main()
