"""Fig. 4d (float fig2_float): per-site difference in CRPS one day ahead, LightGBM with 52 weeks and
calendar (fitted once) minus Chronos-3 Large (meter readings alone, 32,768 half-hours), with
pointwise 95% intervals.

Same sign and y-axis as b and c: positive values favour Chronos-3 Large, whose line is the zero line
(foundation blue); the y-axis is linear within about one point of zero and logarithmic beyond
(``_benchmark.transform``), so the many sites within a point of zero keep visible intervals. These
77 values are the green distribution of b at one day. Sites in order of the difference (rank 1 =
smallest); colour and shape by the three site groups (``N.GROUP3``, ``N.GROUP3_MARKER``); isolated
estimates, so error bars and no band.

Recomputed with the manuscript's recipe (``_benchmark``; intervals: 3,999 paired resamples of
14-day blocks, ``site_paired``) and asserted, site by site, against ``analysis/site_pairs.csv``
(which stores Chronos-3 Large minus LightGBM, the opposite sign), and the mean against
``analysis/pairs.csv``. Only the rank and site group leave the script.
"""

import _benchmark as B
import numpy as np
import pandas as pd
from _benchmark import N
from matplotlib.lines import Line2D

NAME = "fig2d_sites"
LEAD = 1
COMPARATOR = "lgb_long"
TICKS = (0, 1, 2, 5, 10)
LIMITS = (-0.45, 12.0)
# 77 sites on a 64 mm axis are 0.83 mm apart: markers of the isolated-estimate size (3.5 pt) overlap
# their neighbours, so this panel draws them smaller (local constant, reported).
SITE_MARKER = 2.7
SITE_MARKER_EDGE = 0.3


def marker_size(marker: str) -> float:
    """Equal-area marker size (points) at this panel's site-marker size."""
    return SITE_MARKER * N.MARKER_SCALE[marker]


def main():
    B.check_published(LEAD)
    summary, d = B.paired(LEAD, COMPARATOR, B.REFERENCE)
    B.check_pair(summary)
    assert summary["sites_b_better"] == 77  # "lower CRPS at all 77 sites than LightGBM fitted once"

    # Site by site against the published per-site table (opposite sign; matched by value).
    published = pd.read_csv(B.ANALYSIS / "site_pairs.csv")
    assert len(published) == 77 and published.lead.eq(LEAD).all()
    for r in published.itertuples():
        k = np.flatnonzero(np.abs(d.change.to_numpy() + r.change) < 1e-9)
        assert len(k) == 1, r
        assert abs(d.lo.iloc[k[0]] + r.hi) < 1e-9 and abs(d.hi.iloc[k[0]] + r.lo) < 1e-9, r
    d["group"] = d.j.map(B.site_groups())
    assert d.group.isin(N.GROUP3_ORDER).all()
    d = d.sort_values("change").reset_index(drop=True)
    d["rank"] = np.arange(1, len(d) + 1)
    assert B.transform(d.lo.min()) > B.transform(LIMITS[0]) and d.hi.max() < LIMITS[1]

    fig, ax = N.panel("half", B.ROW["de"], legend_rows=B.LEGEND_ROWS["de"])
    N.style_axis(ax)
    ax.axhline(0.0, **B.REFERENCE_MODEL_LINE)
    y, lo, hi = (B.transform(d[c]) for c in ("change", "lo", "hi"))
    for group in N.GROUP3_ORDER:
        m = d.group.eq(group).to_numpy()
        colour, marker = N.GROUP3[group], N.GROUP3_MARKER[group]
        ax.errorbar(
            d["rank"][m],
            y[m],
            yerr=[y[m] - lo[m], hi[m] - y[m]],
            fmt=marker,
            ms=marker_size(marker),
            mfc=colour,
            mec="white",
            mew=SITE_MARKER_EDGE,
            ecolor=colour,
            elinewidth=N.LW["reference"],
            capsize=0,
            zorder=3,
        )
    ax.set_xlim(-1, len(d) + 2)
    ax.set_xticks([1, 20, 40, 60, len(d)])
    ax.set_yticks(B.transform(TICKS), [f"{t:g}" for t in TICKS])
    ax.set_ylim(*B.transform(LIMITS))
    ax.set_xlabel(N.LABELS["site_by_difference"])
    ax.set_ylabel(B.two_lines(N.LABELS["crps_difference"]))
    handles = [
        Line2D(
            [],
            [],
            ls="none",
            marker=N.GROUP3_MARKER[g],
            ms=marker_size(N.GROUP3_MARKER[g]),
            mfc=N.GROUP3[g],
            mec="white",
            mew=SITE_MARKER_EDGE,
        )
        for g in N.GROUP3_ORDER
    ]
    N.legend_below(fig, handles, N.GROUP3_ORDER, markerscale=N.MARKER / SITE_MARKER)
    data = d[["rank", "group", "change", "lo", "hi"]].assign(
        lead=LEAD,
        model=B.NAME[COMPARATOR],
        reference=B.NAME[B.REFERENCE],
        y_drawn=B.transform(d.change),
    )
    N.save(fig, NAME, data=data)
    print(d.groupby("group").change.agg(["size", "mean", "min", "max"]).round(2))


if __name__ == "__main__":
    main()
