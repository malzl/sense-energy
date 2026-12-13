"""Figure 3c: the holiday calendar helps only when the history already holds a labelled holiday.

For each forecast arm, the paired change in site-scaled WIS from adding the bank-holiday indicator
(same model, same history length; negative = the calendar lowers the score) on weekday bank
holidays, pooled into holiday cases where no earlier weekday bank holiday lay wholly inside the
model's history window at the issue (orange) and cases where at least one did (black). Points:
mean over dates of the equal-site mean change; bars: 95% intervals from a bootstrap over holiday
periods (3,999 draws). Arms, top to bottom (fixed order): Chronos-3 Large with 672, 8,192 and
32,768 half-hours of history; Chronos-3 Large with 32,768 half-hours but the indicator kept only
for holidays inside the last 672 half-hours (older labels removed); Chronos-2 with 672 and 8,192
half-hours. All 29 holidays (2 January 2023 to 4 May 2026), every eligible site.

A cell is drawn only if it holds at least ``F.MIN_DATES`` (3) holiday dates. Dropped (one date
each, 32 site-days on Good Friday 2023 at sites whose record starts after 2 January 2023): the
'no earlier holiday' cell of Chronos-3 Large at 8,192 and 32,768 half-hours and of Chronos-2 at
8,192 half-hours. The data file keeps every cell with ``drawn`` True or False.

Source: ``P.ADVANCE/labelled_dose.csv`` (rows with ``pooled``). Linear axis (the specification
allows no broken axis; the harms of +23 to +27 and the gains of -1 to -8 points both stay
readable).
"""

import _fig3 as F
import _paper as P
import numpy as np
from matplotlib.lines import Line2D

ARMS = [  # top to bottom
    "large_c672_flag",
    "large_c8192_flag",
    "large_c32768_flag",
    "large_c32768_flag14",
    "chronos2_c672_flag",
    "chronos2_c8192_flag",
]
OFFSET = {"0": -0.17, ">=1": 0.17}


def label(key):
    family, ctx, cal = key.split("_")
    name = f"{P.V2_MODEL_NAMES[family]},\n{P.history_name(int(ctx.lstrip('c')))}"
    return name + (",\nolder labels removed" if cal == "flag14" else "")


def main():
    d = F.labelled_dose()
    d = d[d.arm.isin(ARMS)].copy()
    d["row"] = d.arm.map({a: i for i, a in enumerate(ARMS)})
    d["y"] = d.row + d.seen.map(OFFSET)
    d["arm_name"] = d.arm.map(lambda k: P.arm_name(k))
    d["view"] = d.seen.map(P.VIEW_NAMES)
    d["drawn"] = d.dates >= F.MIN_DATES
    d = d.sort_values(["row", "y"]).reset_index(drop=True)

    fig, ax = P.st.figure(P.st.SQUARE)
    size = P.st.MARKER_SIZE
    for r in d[d.drawn].itertuples():
        colour = P.VIEW_COLORS[r.seen]
        ax.errorbar(
            r.estimate,
            r.y,
            xerr=[[r.estimate - r.lo], [r.hi - r.estimate]],
            fmt="o",
            ms=size,
            mfc=colour,
            mec="white",
            mew=0.4,
            ecolor=colour,
            elinewidth=P.st.LINEWIDTH["secondary"],
            capsize=0,
            zorder=3,
        )
    P.st.reference_line(ax, 0.0, axis="x")
    ax.set_yticks(range(len(ARMS)), [label(a) for a in ARMS])
    ax.set_ylim(len(ARMS) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-12, 34)
    ax.set_xticks(np.arange(-10, 31, 10))
    ax.grid(True, axis="x", which="major", linewidth=P.st.GRID_LINEWIDTH, alpha=P.st.GRID_ALPHA)
    ax.set_xlabel(F.CHANGE_LABEL)
    handles = [
        Line2D([], [], ls="none", marker="o", ms=size, mfc=P.VIEW_COLORS[k], mec="white")
        for k in ("0", ">=1")
    ]
    names = [P.VIEW_NAMES[k] for k in ("0", ">=1")]
    legend = P.st.add_bottom_legend(ax, handles=handles, labels=names, bottom=0.24)
    fig.subplots_adjust(left=0.36, right=0.97, top=0.975)
    F.centre_legend(fig, ax, legend)
    F.pin_width(fig)

    cols = ["arm_name", "seen", "view", "estimate", "lo", "hi", "lopo_min", "lopo_max"]
    cols += ["dates", "periods", "dates_better", "cases", "drawn", "y"]
    P.save(fig, "fig3c_labelled_examples", data=d[cols].round(4))
    print(d[["arm_name", "seen", "estimate", "lo", "hi", "dates", "drawn"]].round(2).to_string())


if __name__ == "__main__":
    main()
