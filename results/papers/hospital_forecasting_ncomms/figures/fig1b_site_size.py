"""Figure 1b: how large the sites are.

Mean grid import of each site in the training period (1 June 2023 to 30 March 2025) in kW (kWh
per half-hour times 2, over the half-hours with an original reading), on a log axis, one point
for each of the 77 sites, grouped by site use. Open points are sites with on-site combined heat
and power (grid import there is demand minus own generation).

One site of the panel holds the same meter twice (two meter numbers with identical readings on
every half-hour, added in the processed panel); its level is halved here (``_fig1.site_mean_kw``).

Points that would overlap are moved apart within their row (the offset carries no information).
"""

import _fig1 as F
import _paper as P
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

STEP = 0.15  # vertical offset between overlapping points, in rows
NEAR = 0.085  # points closer than this (in decades of kW) are moved apart


def offsets(log_kw):
    """Row offsets that keep points of similar size apart (smallest free slot around the row)."""
    slots = [0.0]
    for k in range(1, 4):
        slots += [k * STEP, -k * STEP]
    placed, out = [], np.zeros(len(log_kw))
    for i in np.argsort(log_kw):
        for s in slots:
            if all(abs(log_kw[i] - x) > NEAR or abs(s - t) > STEP / 2 for x, t in placed):
                break
        placed.append((log_kw[i], s))
        out[i] = s
    return out


def main():
    y, sites = F.load()
    kw, _ = F.site_mean_kw(y, sites)
    data = sites[["use", "chp"]].assign(mean_kw=kw).reset_index()
    data["row"] = data.use.map({u: i for i, u in enumerate(P.USE_ORDER)})
    data["offset"] = 0.0
    for _, part in data.groupby("row"):
        data.loc[part.index, "offset"] = offsets(np.log10(part.mean_kw.to_numpy()))

    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    for use in P.USE_ORDER:
        for chp, part in data[data.use.eq(use)].groupby("chp"):
            ax.scatter(
                part.mean_kw,
                part.row + part.offset,
                s=P.st.MARKER_SIZE**2,
                facecolor="white" if chp else P.USE_COLORS[use],
                edgecolor=P.USE_COLORS[use],
                linewidth=1.0 if chp else P.st.MARKER_EDGE,
                zorder=3,
            )
    ax.set_xscale("log")
    ax.set_xlim(0.2, 2500)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    ax.set_yticks(range(len(P.USE_ORDER)), P.USE_ORDER)
    ax.set_ylim(len(P.USE_ORDER) - 0.4, -0.6)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Mean grid import (kW)")
    ax.grid(True, axis="x", which="major", linewidth=P.st.GRID_LINEWIDTH, alpha=P.st.GRID_ALPHA)
    grey = P.st.COLORS["grey"]
    handles = [
        Line2D([], [], ls="none", marker="o", ms=P.st.MARKER_SIZE, mfc=grey, mec=grey),
        Line2D([], [], ls="none", marker="o", ms=P.st.MARKER_SIZE, mfc="white", mec=grey, mew=1.0),
    ]
    P.st.add_bottom_legend(
        ax, handles=handles, labels=[P.st.CHP_NAMES[False], P.st.CHP_NAMES[True]], bottom=0.30
    )
    fig.subplots_adjust(left=0.30, right=0.97, top=0.97)
    F.pin_width(fig)
    P.save(fig, "fig1b_site_size", data=data[["site", "use", "chp", "mean_kw"]])


if __name__ == "__main__":
    main()
