"""Fig. 2e (new, optional): agreed electrical capacity by service group.

ERIC 2023/24 field "agreed electrical capacity" (kVA) via ``estate.load_eric`` reindexed to the 77
sites, positive entries only: 51 sites, 11 of 11 acute hospitals, 19 of 26 other inpatient sites
and 21 of 40 other clinical sites; 40-8,000 kVA, median 210 kVA; all 51 have floor area (checks in
``_fig2.capacity``). Excluded: ten recorded zero, one "Not Applicable", 15 without a return.

One point per site on a log scale, rows by group with the available sample in the row name; a
short vertical line marks each group's median. The value is a contracted capacity that may cover
several connections at a site, not a physical rating, and is never compared with kW. Same bottom
margin as d so that the two axes align in a row.

The data file carries capacity rounded to two significant figures (exact values are plotted).
"""

import numpy as np
import pandas as pd
from _fig2 import LABEL, LABELS, LEFT_ROWS, ROW_BOTTOM, TEXT, D, N, capacity, lanes, sites

NAME = "fig2e_capacity"
TOTAL = {"acute": 11, "other inpatient": 26, "other clinical": 40}
ROW_NAME = {
    "acute": "Acute hospitals\n({n} of {t})",
    "other inpatient": "Other inpatient\nsites ({n} of {t})",
    "other clinical": "Other clinical\nsites ({n} of {t})",
}
XLIM = (20.0, 20_000.0)
YLIM = (2.6, -0.6)


def main():
    c = capacity(sites())
    fig, ax = N.panel("half", ROW_BOTTOM, left=LEFT_ROWS, legend_rows=2)
    N.style_axis(ax, grid="x")
    ax.set_xscale("log")
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    w, h = fig._nature_size
    m = fig._nature_margins
    ax_w, ax_h = w - m["left"] - m["right"], h - m["top"] - m["bottom"]
    mm_per_decade = ax_w / np.log10(XLIM[1] / XLIM[0])
    mm_per_unit = ax_h / (YLIM[0] - YLIM[1])
    diameter = N.MARKER * 25.4 / 72
    rows = []
    for r, group in enumerate(N.GROUP3_ORDER):
        g = c[c.group.eq(group)].copy()
        marker = N.GROUP3_MARKER[group]
        g["lane"] = lanes(np.log10(g.capacity_kva.to_numpy()) * mm_per_decade, diameter)
        g["y"] = r + g.lane * (diameter + 0.25) / mm_per_unit
        ax.plot(
            g.capacity_kva,
            g.y,
            ls="none",
            marker=marker,
            ms=N.MARKER * N.MARKER_SCALE[marker],
            color=N.GROUP3[group],
            mec="none",
            zorder=3,
        )
        med = float(g.capacity_kva.median())
        ax.plot([med, med], [r - 0.32, r + 0.32], color="#000000", lw=N.LW["secondary"], zorder=4)
        ax.text(
            -1.2 / ax_w,
            r,
            ROW_NAME[group].format(n=len(g), t=TOTAL[group]),
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=TEXT,
            linespacing=1.1,
        )
        rows.append(
            pd.DataFrame(
                {
                    "group": group,
                    "capacity_kva": g.capacity_kva.map(lambda v: float(f"{v:.2g}")).to_numpy(),
                    "group_median_kva": med,
                }
            )
        )
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    D.log_axis(ax.xaxis, 2, 4)
    ax.set_xlabel(LABELS["kva"], fontsize=LABEL)
    data = pd.concat(rows, ignore_index=True).sort_values(["group", "capacity_kva"])
    N.save(fig, NAME, data)


if __name__ == "__main__":
    main()
