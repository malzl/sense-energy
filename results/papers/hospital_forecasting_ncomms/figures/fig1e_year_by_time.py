"""Figure 1e: the year by time of day.

Median over the sites of the half-hourly import, in % of each site's mean over the 12 months
shown, for every local day (x) and half-hour of the day (y). The 12 months are those with the
most complete records among all windows of 12 calendar months in the record: 1 June 2023 to
31 May 2024 (99.1% of half-hours hold an original reading; it is also the first year of the
training period). All days are shown, so weekends appear as vertical stripes. A cell needs
readings at 39 or more of the 77 sites; other cells are light grey (the hour that the clocks
skip in spring, and the whole clock-change day of 31 March 2024, which most meters estimate).

Colour limits are fixed at 60 to 180% (the 1st and 99th percentiles of the cells are 66 and
171%; 0.4% of the cells lie above 180%).
"""

import warnings

import _fig1 as F
import _paper as P
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

MIN_SITES = 39
LIMITS = (60.0, 180.0)
# The image goes into the PDF as it is (interpolation "none"): at the default resolution of the
# vector export a third of the days would be dropped. Each cell is repeated so that a viewer's
# smoothing stays inside the cell.
REPEAT = (20, 8)  # rows, columns


def best_year(arr, dates):
    """The window of 12 calendar months with the largest share of original readings."""
    have = np.isfinite(arr)
    best = None
    for start in pd.date_range(dates[0], dates[-1], freq="MS"):
        end = start + pd.DateOffset(years=1, days=-1)
        if start < dates[0] or end > dates[-1]:
            continue
        share = have[(dates >= start) & (dates <= end)].mean()
        if best is None or share > best[2]:
            best = (start, end, share)
    return best


def main():
    y, sites = F.load()
    arr, dates = F.cube(y)
    start, end, share = best_year(arr, dates)
    year = arr[(dates >= start) & (dates <= end)]
    days = dates[(dates >= start) & (dates <= end)]
    scaled = 100.0 * year / F.nanmean(year, axis=(0, 1))
    counts = np.isfinite(scaled).sum(axis=2)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # cells without any reading
        median = np.where(counts >= MIN_SITES, np.nanmedian(scaled, axis=2), np.nan)

    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    cmap = P.st.mpl.colormaps["viridis"].copy()
    cmap.set_bad(P.st.COLORS["light_grey"])
    x0 = mdates.date2num(days[0])
    image = ax.imshow(
        np.ma.masked_invalid(np.repeat(np.repeat(median.T, REPEAT[0], axis=0), REPEAT[1], axis=1)),
        aspect="auto",
        origin="lower",
        interpolation="none",
        extent=(x0, x0 + len(days), 0, 24),
        cmap=cmap,
        vmin=LIMITS[0],
        vmax=LIMITS[1],
    )
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(6, 8, 10, 12, 2, 4)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator())
    ax.tick_params(axis="x", which="minor", length=2, width=P.st.TICK_WIDTH)
    ax.set_xlabel(f"Month ({start:%B %Y} to {end:%B %Y})")
    ax.set_yticks([0, 6, 12, 18, 24], ["00:00", "06:00", "12:00", "18:00", "24:00"])
    ax.set_ylabel("Time of day (local time)")
    bar = fig.colorbar(image, ax=ax, pad=0.03, fraction=0.05, aspect=22)
    bar.set_label("Grid import (% of site annual mean)")
    bar.outline.set_linewidth(P.st.AXIS_LINEWIDTH)
    bar.ax.tick_params(width=P.st.TICK_WIDTH, length=P.st.TICK_LENGTH)
    fig.subplots_adjust(left=0.17, right=0.89, top=0.97, bottom=0.30)
    data = pd.DataFrame(
        median.round(2),
        index=days.strftime("%Y-%m-%d"),
        columns=pd.date_range("00:00", periods=F.SLOTS, freq="30min").strftime("%H:%M"),
    )
    data = data.rename_axis(index="date", columns="time").stack(future_stack=True)
    data = data.rename("median_pct").reset_index()
    data["sites"] = counts.ravel()
    F.pin_width(fig)
    P.save(fig, "fig1e_year_by_time", data=data)
    print(f"window {start.date()} to {end.date()}, {len(days)} days, readings {share:.3%}")
    print(
        f"cells shown {np.isfinite(median).mean():.2%}, range {np.nanmin(median):.1f} to "
        f"{np.nanmax(median):.1f}, 1st and 99th percentile "
        f"{np.nanpercentile(median, 1):.1f} and {np.nanpercentile(median, 99):.1f}"
    )


if __name__ == "__main__":
    main()
