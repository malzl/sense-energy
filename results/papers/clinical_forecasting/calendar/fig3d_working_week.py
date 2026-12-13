"""Mean change in scaled CRPS by site and least-squares fit to individual site-days."""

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
    fit = pd.read_csv(HERE / "calendar_regression.csv").iloc[0]
    data = pd.read_csv(HERE / "fig3d_working_week_data.csv")
    fig, ax = P.st.figure(P.st.SQUARE)
    size = P.st.MARKER_SIZE
    for group in P.GROUP_ORDER:
        part = data[data.group.eq(group)]
        ax.scatter(
            part.contrast_pct,
            part.change,
            s=size**2,
            facecolor=P.GROUP_COLORS[group],
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
        )
    x = np.linspace(data.contrast_pct.min(), data.contrast_pct.max(), 50)
    line = -(fit.intercept_gain + fit.slope_gain * x / 100.0)
    ax.plot(x, line, color=P.ARM_COLORS["flag"], lw=P.st.LINEWIDTH["primary"], zorder=2)
    P.st.reference_line(ax, 0.0)
    ax.set_xlim(0, 90)
    ax.set_xticks(range(0, 91, 15))
    ax.set_ylim(-50, 5)
    ax.set_yticks(range(-50, 1, 10))
    ax.set_xlabel("Weekend reduction in daytime imports\n(% of weekday daytime imports)")
    ax.set_ylabel("Change in CRPS with holiday calendar\n(percentage points, site mean)")
    handles = [
        Line2D([], [], ls="none", marker="o", ms=size, mfc=P.GROUP_COLORS[g], mec="white")
        for g in P.GROUP_ORDER
    ]
    handles.append(Line2D([], [], color=P.ARM_COLORS["flag"], lw=P.st.LINEWIDTH["primary"]))
    labels = ["inpatient", "other clinical", "fitted line"]
    P.st.add_bottom_legend(ax, handles=handles, labels=labels, bottom=0.24)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.975)
    F.pin_width(fig)

    P.st.save_figure(fig, HERE / "fig3d_working_week")


if __name__ == "__main__":
    main()
