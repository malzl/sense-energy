"""Supplementary figure: availability of the half-hourly meter readings (v2 panel).

Data: the frozen ``advance_information_ncomms/figures/fig1a_coverage_data.csv`` (one row per site
and local date, 7 December 2022 to 8 May 2026: share of the day's 48 half-hours with an original
reading, the forecast period of the date and whether it lies in the 2024 visit window). Sites
carry only the anonymous index 1..77 in order of pre-test mean import (1, at the bottom, smallest).

Drawn at 102.5 mm wide, the width at which ``supplement.tex`` includes it (0.61 of the text
width), so it prints 1:1. Bars above the strip: the forecast periods (upper line: training,
validation, test) and the 2024 visit window (lower line, the visits colour); named in the legend.
Shade: a specification sequential map (magma), 0 to 100 %; the cells are embedded unsmoothed.
"""

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from _descriptive import N
from matplotlib.patches import Patch

WIDTH = 102.5  # mm; = 0.61 x 168 mm text width
HEIGHT = 72.0
MARGIN = dict(left=13.0, right=15.0, top=6.5)  # top: room for the two period bars
BAR_MM, BAR_GAP_MM = 1.4, 0.6  # height of a period bar and the space between the two lines
CBAR_GAP_MM, CBAR_W_MM = 2.0, 2.2
REPEAT = (10, 3)  # each cell repeated (rows, columns) so a viewer's smoothing stays inside it


def main():
    data = pd.read_csv(N.V2_FIG / "fig1a_coverage_data.csv", parse_dates=["date"])
    share = data.pivot(index="site", columns="date", values="share_pct")
    assert share.shape == (77, 1249) and share.notna().all().all()
    dates = pd.DatetimeIndex(share.columns)
    assert (np.diff(dates.asi8) == 86_400 * 10**9).all()  # one column per consecutive date
    days = data.drop_duplicates("date").set_index("date").sort_index()

    fig, ax = N.panel(
        WIDTH, HEIGHT, left=MARGIN["left"], right=MARGIN["right"], top=MARGIN["top"], legend_rows=1
    )
    N.style_axis(ax)
    x0, y0, w, h = ax.get_position().bounds
    start = mdates.date2num(dates[0])
    image = ax.imshow(
        np.repeat(np.repeat(share.to_numpy(), REPEAT[0], axis=0), REPEAT[1], axis=1),
        aspect="auto",
        origin="lower",
        interpolation="none",
        cmap=N.CMAP_SHARE,
        vmin=0,
        vmax=100,
        extent=(start, start + len(dates), 0.5, share.shape[0] + 0.5),
    )
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=(4, 7, 10)))
    ax.set_xlim(start, start + len(dates))
    ax.set_yticks([1, 20, 40, 60, 77])
    ax.set_xlabel(N.LABELS["date"])
    ax.set_ylabel(N.LABELS["site_order"])

    # Period bars above the strip, sharing its date axis.
    W, H = fig._nature_size
    bars = fig.add_axes([x0, y0 + h + 0.8 / H, w, (2 * BAR_MM + BAR_GAP_MM) / H], sharex=ax)
    spans = {name: (g.index.min(), g.index.max()) for name, g in days.groupby("split")}
    visit = days.index[days.visit_2024_window]
    spans["2024 visit study"] = (visit.min(), visit.max())
    unit = BAR_MM + BAR_GAP_MM
    for name, (lo, hi) in spans.items():
        level = 0.0 if name == "2024 visit study" else unit
        bars.broken_barh(
            [(mdates.date2num(lo), (hi - lo).days + 1.0)],
            (level, BAR_MM),
            facecolor=N.PERIOD[name],
            linewidth=0,
        )
    bars.set_ylim(0, 2 * BAR_MM + BAR_GAP_MM)
    bars.axis("off")

    cax = fig.add_axes([x0 + w + CBAR_GAP_MM / W, y0, CBAR_W_MM / W, h])
    cbar = fig.colorbar(image, cax=cax)
    cbar.set_label(N.LABELS["reading_share"])
    cbar.set_ticks([0, 50, 100])
    cbar.outline.set_linewidth(N.LW["axis"])
    cbar.ax.tick_params(width=N.LW["tick"], length=N.TICK_LENGTH)

    order = ["training", "validation", "test", "2024 visit study"]
    handles = [Patch(facecolor=N.PERIOD[n], linewidth=0) for n in order]
    N.legend_below(fig, handles, order, handlelength=1.4)

    out = data.assign(date=data.date.dt.strftime("%Y-%m-%d"))
    N.save(fig, "fig1a_coverage", out)
    print({k: (str(a.date()), str(b.date())) for k, (a, b) in spans.items()})


if __name__ == "__main__":
    main()
