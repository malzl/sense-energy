"""Fig. 2a (old 2b): which services are represented, and how much power each site draws.

One point per site: mean grid demand from 1 June 2023 to 31 May 2025 in kW (2 x mean kWh per
half-hour over available half-hours; the original calculation, checked against the frozen data in
``_fig2.sites``), log scale. Five rows as the original: acute hospitals (11), community hospitals
with inpatient beds (4), mental health (19), mixed or other inpatient care (3), other clinical
sites (40). The middle three form the 26 other inpatient sites: they share the group colour and
shape, sit closer together and carry a group heading in the margin. Group names in words, in ink.

CHP is not encoded here (brief, simpler option): the corrected three-state CHP field is shown in d.
Overlapping points take vertical lanes (rule of the original panel, at print size).
"""

import numpy as np
import pandas as pd
from _fig2 import LABEL, LABELS, LEFT_ROWS, ROW_TOP, TEXT, D, N, lanes, sites

NAME = "fig2a_services"
# (use, row position, name in the margin); the heading of the other inpatient group sits above.
ROWS = [
    ("acute", 0.0, "Acute hospitals\n(11)"),
    ("community inpatient", 1.75, "Community\nhospitals (4)"),
    ("mental health", 2.65, "Mental health\n(19)"),
    ("other inpatient", 3.55, "Mixed or other\ninpatient (3)"),
    ("non-inpatient", 4.8, "Other clinical\nsites (40)"),
]
HEADING = (0.98, "Other inpatient sites (26)")
GROUP = {
    "acute": "acute",
    "community inpatient": "other inpatient",
    "mental health": "other inpatient",
    "other inpatient": "other inpatient",
    "non-inpatient": "other clinical",
}
XLIM = (0.2, 3000.0)
YLIM = (5.35, -0.55)


def main():
    s = sites()
    fig, ax = N.panel("half", ROW_TOP, left=LEFT_ROWS, bottom=10.0, top=1.5)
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
    for use, y0, name in ROWS:
        g = s[s.use.eq(use)].copy()
        group = GROUP[use]
        colour, marker = N.GROUP3[group], N.GROUP3_MARKER[group]
        x_mm = np.log10(g.mean_kw.to_numpy()) * mm_per_decade
        g["lane"] = lanes(x_mm, diameter)
        g["y"] = y0 + g.lane * (diameter + 0.25) / mm_per_unit
        ax.plot(
            g.mean_kw,
            g.y,
            ls="none",
            marker=marker,
            ms=N.MARKER * N.MARKER_SCALE[marker],
            color=colour,
            mec="none",
            zorder=3,
        )
        ax.text(
            -1.2 / ax_w,
            y0,
            name,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=TEXT,
            linespacing=1.1,
        )
        rows.append(g.assign(group=group, row=y0)[["use", "group", "row", "lane", "mean_kw"]])
    ax.text(
        -LEFT_ROWS / ax_w,
        HEADING[0],
        HEADING[1],
        transform=ax.get_yaxis_transform(),
        ha="left",
        va="center",
        fontsize=TEXT,
    )
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    D.log_axis(ax.xaxis, 0, 3)
    ax.set_xlabel(LABELS["kw"], fontsize=LABEL)
    data = pd.concat(rows, ignore_index=True).sort_values(["row", "mean_kw"]).round(4)
    N.save(fig, NAME, data)


if __name__ == "__main__":
    main()
