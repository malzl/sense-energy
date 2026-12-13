"""Fig. 2b: hour of the daily peak on ordinary weekdays, one aligned strip for each site group.

Data: the frozen ``figures/fig2b_timing_data.csv`` of the draft: for each group and local hour,
the percentage of weekday peaks (largest half-hourly import of the day; ties split equally) that
fell in that hour, averaged over the sites of the group (each group sums to 100 %).

Form (replaces three overlapping step histograms): three strips on one time axis, top to bottom
acute, other inpatient and other clinical sites, in the group colours of panel a (whose legend
names them); bars span the hour they count. All strips share one y scale, so bar heights compare
across groups. The bottom margin equals panel a's, which holds the legend, so the axes align.
"""

import _descriptive as D
import numpy as np
import pandas as pd
from _descriptive import N

GAP_MM = 2.5  # vertical space between strips
RIGHT_MM = 5.0  # room for the last time label, 24:00
YMAX = 30.0
BAR = 0.8  # bar width (hours)


def main():
    data = pd.read_csv(D.FROZEN / "fig2b_timing_data.csv")
    assert (data.groupby("group").hour.count() == 24).all()
    assert data.share_pct.max() <= YMAX

    fig, frame = N.panel("half", D.ROW["fig2"], right=RIGHT_MM, legend_rows=1)
    x0, y0, w, h = frame.get_position().bounds
    frame.remove()
    height_mm = fig._nature_size[1]
    gap = GAP_MM / height_mm
    strip = (h - 2 * gap) / 3
    axes = []
    for k, group in enumerate(N.GROUP3_ORDER):
        ax = fig.add_axes([x0, y0 + (2 - k) * (strip + gap), w, strip])
        N.style_axis(ax)
        p = data[data.group.eq(group)].sort_values("hour")
        ax.bar(p.hour + 0.5, p.share_pct, width=BAR, color=N.GROUP3[group], lw=0)
        ax.set_xlim(0, 24)
        ax.set_ylim(0, YMAX)
        ax.set_yticks([0, 20])
        ax.set_xticks(np.arange(0, 25, 6))
        if k < 2:
            ax.tick_params(axis="x", labelbottom=False)
        axes.append(ax)
    axes[-1].set_xticklabels([f"{v:02d}:00" for v in range(0, 25, 6)])
    axes[-1].set_xlabel(N.LABELS["local_time"])
    axes[1].set_ylabel(N.LABELS["peak_share"])
    N.save(fig, "fig2b_timing", data)


if __name__ == "__main__":
    main()
