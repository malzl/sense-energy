"""Figure 1a: how long and how complete the records are (v2 panel).

One row for each of the 77 sites (anonymous index, in order of pre-test mean import: 1, at the
bottom, is the smallest site), one column for each local date from 7 December 2022 to 8 May 2026.
Shade: share of the day's 48 half-hours that hold an original reading (a reading at every member
meter that is not missing, estimated, interpolated, zero or screened out as an outlier).

The thin bars above the strip mark the periods of the forecast design (training 1 June 2023 to
30 March 2025, validation 1 April to 30 May 2025, test 1 June 2025 to 8 May 2026) and, on a
second line, the window of the 2024 visit study (1 April to 31 December 2024; the study used 31
of the sites, which are not marked). The bars are named in the legend; the panel carries no text.
"""

import _fig1 as F
import _paper as P
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

# The image goes into the PDF as it is (interpolation "none"); each cell is repeated so that a
# viewer's smoothing stays inside the cell.
REPEAT = (10, 3)  # rows, columns
BAR = 0.8  # height of a period bar within its line of the bar strip


def period_bars(ax):
    """Bars of the forecast periods (upper line) and of the 2024 visit window (lower line)."""
    lines = [(1.0, name, span, P.SPLIT_COLORS[name]) for name, span in P.SPLITS.items()]
    lines.append((0.0, "2024 visit study", P.VISIT_2024, P.VISIT_COLOR))
    for level, _, (lo, hi), colour in lines:
        start = mdates.date2num(pd.Timestamp(lo))
        width = mdates.date2num(pd.Timestamp(hi)) + 1.0 - start
        ax.broken_barh([(start, width)], (level - BAR / 2, BAR), facecolor=colour, linewidth=0)
    ax.set_ylim(-0.6, 1.6)
    ax.axis("off")
    return [Patch(facecolor=c, linewidth=0, label=n) for _, n, _, c in lines]


def main():
    kwh, days, sites = F.load()
    share = 100.0 * np.isfinite(kwh).mean(axis=1)  # date x site (index 1..77)
    dates = pd.DatetimeIndex(days.date)

    fig = plt.figure(figsize=P.st.SINGLE_COLUMN)
    grid = fig.add_gridspec(
        2, 2, height_ratios=(1.0, 11.0), width_ratios=(30.0, 1.0), hspace=0.06, wspace=0.05
    )
    ax = fig.add_subplot(grid[1, 0])
    bars = fig.add_subplot(grid[0, 0], sharex=ax)
    cax = fig.add_subplot(grid[1, 1])
    P.st.style_axis(ax)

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
    handles = period_bars(bars)
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=(4, 7, 10)))
    ax.set_xlim(start, start + len(dates))
    ax.set_yticks([1, 20, 40, 60, 77])
    ax.set_xlabel("Local date")
    ax.set_ylabel("Site (by pre-test mean import)")

    bar = fig.colorbar(image, cax=cax)
    bar.set_label("Original half-hours (% of day)")
    bar.set_ticks([0, 50, 100])
    bar.outline.set_linewidth(P.st.AXIS_LINEWIDTH)
    bar.ax.tick_params(width=P.st.TICK_WIDTH, length=P.st.TICK_LENGTH)

    P.st.add_bottom_legend(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=4)
    fig.subplots_adjust(left=0.14, right=0.86, top=0.98, bottom=0.27)
    F.pin_width(fig)

    data = pd.DataFrame(share.round(2), index=dates.strftime("%Y-%m-%d"), columns=sites.index)
    data = data.rename_axis(index="date", columns="site").stack().rename("share_pct").reset_index()
    period = days.assign(date=days.date.dt.strftime("%Y-%m-%d")).set_index("date")
    data["split"] = data.date.map(period.split)
    data["visit_2024_window"] = data.date.between(*P.VISIT_2024)
    P.save(fig, "fig1a_coverage", data=data)
    print(
        f"site-days complete {(share == 100).mean():.1%}, empty {(share == 0).mean():.1%}, "
        f"mean share {share.mean():.1f}%"
    )


if __name__ == "__main__":
    main()
