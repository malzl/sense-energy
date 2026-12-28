"""Fig. 2d (old 2c): how floor area and reported local generation relate to grid demand.

Mean grid demand (kW, June 2023 to May 2025, the calculation of a) against gross internal area
(m², ERIC 2023/24) at the 62 sites with a positive floor area, both logarithmic; colour and shape
by service group as in a and c.

Combined heat and power (CHP), three states from ``estate_patterns.observed`` (ERIC 2023/24 count
of fossil-fuel CHP units): reported units (11 sites, filled symbol with an outer ring), reported
zero (46, filled symbol) and unknown (5, open symbol: the count was "Not Applicable"). The old
binary flag counted unknown as zero. Among all 77 sites 20 are unknown (15 without a return); only
the 62 with floor area appear here. Annual unit counts say nothing about output at a given
half-hour.

The data file carries floor area rounded to three significant figures (the plot uses the exact
value; a difference of at most 0.002 decades, invisible at print size) so that it cannot be
matched exactly to the public returns.
"""

import numpy as np
import pandas as pd
from _fig2 import CHP_STATES, LABEL, LABELS, ROW_BOTTOM, D, N, sites
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D

NAME = "fig2d_area"
RING = dict(marker="o", mfc="none", mec="#3A3A3A", mew=0.5)  # outer ring of reported units
RING_SIZE = 7.2  # points (the group symbols are 3.5 pt)
LEGEND_NAMES = {
    "Reported units": "CHP units reported",
    "Reported zero": "none reported",
    "Unknown": "not known",
}


def mark(ax, x, y, group, state, **kw):
    m = N.GROUP3_MARKER[group]
    colour = N.GROUP3[group]
    ms = N.MARKER * N.MARKER_SCALE[m]
    if state == "Reported units":
        ax.plot(x, y, ls="none", ms=RING_SIZE, **RING, **kw)
    open_ = state == "Unknown"
    ax.plot(
        x,
        y,
        ls="none",
        marker=m,
        ms=ms,
        mfc=N.OPEN_FACE if open_ else colour,
        mec=colour,
        mew=N.OPEN_EDGE if open_ else 0.0,
        **kw,
    )


def handle(group, state):
    m = N.GROUP3_MARKER[group]
    colour = N.GROUP3[group]
    parts = []
    if state == "Reported units":
        parts.append(Line2D([], [], ls="none", ms=RING_SIZE, **RING))
    open_ = state == "Unknown"
    parts.append(
        Line2D(
            [],
            [],
            ls="none",
            marker=m,
            ms=N.MARKER * N.MARKER_SCALE[m],
            mfc=N.OPEN_FACE if open_ else colour,
            mec=colour,
            mew=N.OPEN_EDGE if open_ else 0.0,
        )
    )
    return tuple(parts)


def main():
    s = sites()
    f = s[s.floor_m2.notna()].copy()
    assert len(f) == 62 and f.chp.value_counts().reindex(CHP_STATES).tolist() == [11, 46, 5]
    fig, ax = N.panel("half", ROW_BOTTOM, legend_rows=2)
    N.style_axis(ax)
    ax.set_xscale("log")
    ax.set_yscale("log")
    # Squares first, triangles on top (visibility only, as the original); rings under symbols.
    for z, group in enumerate(["other inpatient", "acute", "other clinical"]):
        for state in CHP_STATES:
            p = f[f.group.eq(group) & f.chp.eq(state)]
            if len(p):
                mark(ax, p.floor_m2, p.mean_kw, group, state, zorder=3 + z)
    ax.set_xlim(250, 260_000)
    ax.set_ylim(0.2, 3000)
    D.log_axis(ax.xaxis, 3, 5)
    D.log_axis(ax.yaxis, 0, 3)
    ax.set_xlabel(LABELS["floor"], fontsize=LABEL)
    ax.set_ylabel(LABELS["kw"], fontsize=LABEL)

    groups = [handle(g, "Reported zero") for g in N.GROUP3_ORDER]
    # One entry per CHP state: the three group symbols in that state (one ring per symbol).
    states = [tuple(p for g in N.GROUP3_ORDER for p in handle(g, st)) for st in CHP_STATES]
    h = fig._nature_size[1]
    kw = dict(frameon=False, handletextpad=0.5, columnspacing=1.0, bbox_transform=fig.transFigure)
    fig.legend(
        [(g[-1],) for g in groups],
        N.GROUP3_ORDER,
        loc="upper center",
        bbox_to_anchor=(0.5, (2 * N.LEGEND_ROW + 0.3) / h),
        ncol=3,
        handlelength=1.0,
        handler_map={tuple: HandlerTuple(ndivide=None)},
        **kw,
    )
    fig.legend(
        states,
        [LEGEND_NAMES[st] for st in CHP_STATES],
        loc="upper center",
        bbox_to_anchor=(0.5, (N.LEGEND_ROW + 0.3) / h),
        ncol=3,
        handlelength=3.2,
        handler_map={tuple: HandlerTuple(ndivide=3, pad=0.0)},
        **kw,
    )
    rounded = f.floor_m2.map(lambda v: float(f"{v:.3g}"))
    error = float(np.max(np.abs(np.log10(rounded) - np.log10(f.floor_m2))))
    assert error < 0.0025, error
    data = f.assign(floor_m2=rounded)[["group", "floor_m2", "mean_kw", "chp"]]
    N.save(fig, NAME, data.sort_values(["group", "floor_m2"]).round(4))
    print("CHP states at the 62 sites:", f.chp.value_counts().to_dict(), "| rounding (decades):", round(error, 5))


if __name__ == "__main__":
    main()
