"""Figure 6e: forecast accuracy of Chronos-3 Large one day ahead at each of the 77 sites.

One marker for each site: the site-scaled CRPS (sum of the CRPS over the site's scored test
readings divided by the sum of those readings, %), grouped by site use; diamonds with a dark
edge are the 11 sites with on-site combined heat and power (CHP). Black bars: mean of the group.
The scores are computed here from the archived native-quantile forecasts with the benchmark's
``SitePanel`` (``_fig6.site_scores``); their mean over the 77 sites is the scorecard value.
Markers are spread sideways only so that they do not overlap.
"""

import _fig6 as F
import _paper as P
import numpy as np
from matplotlib.lines import Line2D

LABELS = dict(
    zip(
        P.USE_ORDER,
        [
            "acute\ninpatient",
            "community\ninpatient",
            "mental\nhealth",
            "non-\ninpatient",
            "other or\nunknown",
        ],
        strict=True,
    )
)
STEP, GAP = 0.125, 0.8  # sideways step (axis units) and closest vertical distance (% points)
EDGE = {False: dict(mec="white", mew=0.3), True: dict(mec="black", mew=0.6)}


def spread(values: np.ndarray) -> np.ndarray:
    """Sideways positions (in steps) so that markers closer than GAP do not share a column."""
    columns = sorted(range(-8, 9), key=lambda k: (abs(k), k))
    placed, out = [], np.zeros(len(values))
    for i in np.argsort(values):
        for k in columns:
            if all(c != k or abs(values[i] - v) >= GAP for v, c in placed):
                break
        placed.append((values[i], k))
        out[i] = k
    return out


def main():
    sites = F.sites(lead=1)
    sites["x"] = 0.0
    fig, ax = P.st.figure()
    fig.subplots_adjust(top=0.97)
    P.st.style_axis(ax, grid="y")
    for position, use in enumerate(P.USE_ORDER):
        group = sites[sites.use.eq(use)]
        sites.loc[group.index, "x"] = position + STEP * spread(group.ncrps.to_numpy())
        mean = group.ncrps.mean()
        ax.plot([position - 0.4, position + 0.4], [mean, mean], color="black", lw=1.0, zorder=2)
    for chp in (False, True):
        part = sites[sites.chp.eq(chp)]
        ax.scatter(
            part.x,
            part.ncrps,
            s=P.st.MARKER_SIZE**2 * (0.8 if chp else 1.0),
            marker=F.PLANT_MARKERS[chp],
            c=part.use.map(P.USE_COLORS),
            edgecolors=EDGE[chp]["mec"],
            linewidths=EDGE[chp]["mew"],
            zorder=3,
        )
    ax.set_xticks(range(len(P.USE_ORDER)), [LABELS[u] for u in P.USE_ORDER])
    ax.set_xlim(-0.6, len(P.USE_ORDER) - 0.4)
    ax.set_ylim(0, 21)
    ax.set_ylabel("Site-scaled CRPS, 1 day ahead\n(% of site import)")
    grey = P.st.COLORS["grey"]
    handles = [
        Line2D(
            [], [], ls="", marker=F.PLANT_MARKERS[chp], ms=P.st.MARKER_SIZE, mfc=grey, **EDGE[chp]
        )
        for chp in (False, True)
    ] + [Line2D([], [], color="black", lw=1.0)]
    labels = [F.PLANT_NAMES[False], F.PLANT_NAMES[True], "mean of the group"]
    P.st.add_bottom_legend(ax, handles=handles, labels=labels, anchor_y=-0.24, bottom=0.36)
    data = sites[["site", "use", "chp", "ncrps"]].rename(columns={"ncrps": "crps_pct"})
    P.save(fig, "fig6e_score_by_site_use", data=data.round(3))


if __name__ == "__main__":
    main()
