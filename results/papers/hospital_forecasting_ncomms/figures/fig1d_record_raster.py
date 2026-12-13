"""Figure 1d: how long and how complete the records are.

One row for each of the 77 sites (anonymous index, in order of mean import: 1 is the smallest
site), one column for each local day from 7 December 2022 to 8 May 2026. Shade: share of the
day's 48 half-hours that hold an original reading (a half-hour counts when every meter of the
site reports a value that is neither estimated nor interpolated). Reference lines, left to right:
the last day of training (30 March 2025) and the last day of validation (30 May 2025); the test
period follows. The lines are named in the caption, so the panel needs no legend.

Tick labels use the standard 7 pt, not the 8 pt of the wide format: this panel is set at full
width between rows of panels reduced to a third of the width, and larger type would stand out.

The row order follows the anonymous index of the site table, whose mean import still holds the
double-counted meter of one site (it would move down by one row with the corrected level).
"""

import _fig1 as F
import _paper as P
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

# The image goes into the PDF as it is (interpolation "none"): at the default resolution of the
# vector export every second day would be dropped. Each cell is repeated so that a viewer's
# smoothing stays inside the cell.
REPEAT = (10, 3)  # rows, columns


def main():
    y, sites = F.load()
    arr, dates = F.cube(y)
    share = 100.0 * np.isfinite(arr).mean(axis=1)  # day x site
    fig, ax = P.st.figure(P.st.WIDE_SHORT)
    P.st.style_axis(ax)  # 7 pt ticks, see the docstring
    start = mdates.date2num(dates[0])
    image = ax.imshow(
        np.repeat(np.repeat(share.T, REPEAT[0], axis=0), REPEAT[1], axis=1),
        aspect="auto",
        origin="lower",
        interpolation="none",
        extent=(start, start + len(dates), 0.5, share.shape[1] + 0.5),
        cmap="magma",
        vmin=0,
        vmax=100,
    )
    for day in (F.TRAIN_END, F.VALIDATION_END):
        P.st.reference_line(ax, mdates.date2num(day) + 1.0, axis="x")
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_yticks([1, 20, 40, 60, 77])
    ax.set_ylabel("Site (in order of mean import)")
    bar = fig.colorbar(image, ax=ax, pad=0.015, fraction=0.03, aspect=18)
    bar.set_label("Half-hours with a reading\n(% of the day)")
    bar.outline.set_linewidth(P.st.AXIS_LINEWIDTH)
    bar.ax.tick_params(width=P.st.TICK_WIDTH, length=P.st.TICK_LENGTH)
    fig.subplots_adjust(left=0.07, right=1.0, top=0.97, bottom=0.12)
    data = pd.DataFrame(share.round(2), index=dates.strftime("%Y-%m-%d"), columns=sites.index)
    data = data.rename_axis(index="date", columns="site").stack().rename("share_pct").reset_index()
    P.save(fig, "fig1d_record_raster", data=data)
    print(f"site-days complete {(share == 100).mean():.1%}, empty {(share == 0).mean():.1%}")


if __name__ == "__main__":
    main()
