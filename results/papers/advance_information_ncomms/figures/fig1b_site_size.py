"""Figure 1b: how large the sites are, by site use (v2 panel).

Mean grid import of each of the 77 sites over the two pre-test years (1 June 2023 to 31 May
2025) in kW (2 x the mean kWh per half-hour over the half-hours with an original reading), on a
log axis, one point per site, in rows of the compact site-use class (top to bottom: acute,
community inpatient, mental health, other inpatient, non-inpatient). Sites with inpatient beds
(the first four rows) are vermillion, non-inpatient sites black, as in panels c and d. Open points: on-site combined heat and power (CHP), where
grid import is demand minus own generation. The v2 panel holds each meter once (the duplicated
meter of one site is dropped), so levels need no correction.

Points that would overlap are moved apart within their row (the vertical offset carries no
information). The data file holds the counts of each class (and of CHP sites) in extra rows.
"""

import _fig1 as F
import _paper as P
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

STEP = 0.13  # vertical offset between overlapping points, in rows
NEAR = 0.075  # points closer than this (in decades of kW) are moved apart
LEVELS = 3  # offsets tried on each side of the row


def offsets(log_kw):
    """Row offsets that keep points of similar size apart (nearest free slot around the row)."""
    slots = [0.0]
    for k in range(1, LEVELS + 1):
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
    _, _, sites = F.load()
    data = sites[["use", "group", "chp", "mean_kw"]].reset_index()
    data["row"] = data.use.map({u: i for i, u in enumerate(P.USE_CLASS_ORDER)})
    data["offset"] = 0.0
    for _, part in data.groupby("row"):
        data.loc[part.index, "offset"] = offsets(np.log10(part.mean_kw.to_numpy()))

    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    size = P.st.MARKER_SIZE
    for (group, chp), part in data.groupby(["group", "chp"]):
        colour = P.GROUP_COLORS[group]
        ax.scatter(
            part.mean_kw,
            part.row + part.offset,
            s=size**2,
            facecolor="white" if chp else colour,
            edgecolor=colour if chp else "white",
            linewidth=1.0 if chp else 0.4,
            zorder=4 if chp else 3,
        )
    ax.set_xscale("log")
    ax.set_xlim(0.2, 3000)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    ax.set_yticks(range(len(P.USE_CLASS_ORDER)), P.USE_CLASS_ORDER)
    ax.set_ylim(len(P.USE_CLASS_ORDER) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Pre-test mean grid import (kW)")
    ax.grid(True, axis="x", which="major", linewidth=P.st.GRID_LINEWIDTH, alpha=P.st.GRID_ALPHA)
    grey = P.st.COLORS["grey"]
    handle = Line2D([], [], ls="none", marker="o", ms=size, mfc="white", mec=grey, mew=1.0)
    P.st.add_bottom_legend(ax, handles=[handle], labels=[P.st.CHP_NAMES[True]])
    fig.subplots_adjust(left=0.30, right=0.97, top=0.97)
    F.pin_width(fig)

    counts = data.groupby("use").agg(n_sites=("site", "size"), n_chp=("chp", "sum"))
    counts = counts.loc[P.USE_CLASS_ORDER].reset_index()
    out = pd.concat(
        [
            data[["site", "use", "group", "chp", "mean_kw", "row", "offset"]].round(4),
            counts.assign(site="count"),
        ],
        ignore_index=True,
    )
    P.save(fig, "fig1b_site_size", data=out)
    print(counts.to_string(index=False))
    print(data.groupby("use").mean_kw.describe().loc[P.USE_CLASS_ORDER].round(1).to_string())


if __name__ == "__main__":
    main()
