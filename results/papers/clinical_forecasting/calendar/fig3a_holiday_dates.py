"""Paired date means of scaled CRPS, using the original Figure 3a design."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "advance_information_ncomms/figures"))
import _fig1 as F  # noqa: E402
import _paper as P  # noqa: E402


def main():
    data = pd.read_csv(HERE / "fig3a_holiday_dates_data.csv", parse_dates=["day"])
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    size = P.st.MARKER_SIZE
    for r in data.itertuples():
        ax.plot(
            [r.x, r.x],
            [r.baseline, r.calendar],
            color=P.st.COLORS["light_grey"],
            lw=P.st.LINEWIDTH["secondary"],
            zorder=2,
            solid_capstyle="butt",
        )
    for split, part in data.groupby("split"):
        for cal, col in (("none", "baseline"), ("flag", "calendar")):
            colour = P.ARM_COLORS[cal]
            filled = split == "confirm"
            ax.scatter(
                part.x,
                part[col],
                s=size**2,
                facecolor=colour if filled else "white",
                edgecolor="white" if filled else colour,
                linewidth=0.4 if filled else 1.0,
                zorder=3,
            )

    # Dates as ticks; each year written once under its dates (a categorical axis in date order).
    ax.set_xticks(data.x, minor=True)
    years = data.groupby(data.day.dt.year).x.agg(["min", "max"])
    ax.set_xticks((years["min"] + years["max"]) / 2, [str(y) for y in years.index])
    ax.tick_params(axis="x", which="major", length=0)
    ax.tick_params(axis="x", which="minor", length=2, width=P.st.TICK_WIDTH)
    ax.set_xlim(data.x.min() - 0.8, data.x.max() + 0.8)
    ax.set_ylim(0, 36)
    ax.set_yticks(np.arange(0, 36, 5))
    ax.grid(True, axis="y", which="major", linewidth=P.st.GRID_LINEWIDTH, alpha=P.st.GRID_ALPHA)
    ax.set_xlabel("Weekday bank holiday, in date order")
    ax.set_ylabel("CRPS (% of training-period mean import)")

    handles = [
        Line2D([], [], ls="none", marker="o", ms=size, mfc=P.ARM_COLORS[c], mec="white")
        for c in ("none", "flag")
    ]
    grey = P.st.COLORS["grey"]
    handles.append(Line2D([], [], ls="none", marker="o", ms=size, mfc="white", mec=grey, mew=1.0))
    labels = ["history only", "with holiday calendar", "later date"]
    P.st.add_bottom_legend(ax, handles=handles, labels=labels, ncol=3, bottom=0.30)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.97)
    F.pin_width(fig)

    P.st.save_figure(fig, HERE / "fig3a_holiday_dates")


if __name__ == "__main__":
    main()
