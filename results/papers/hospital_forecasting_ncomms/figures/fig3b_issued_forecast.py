"""Figure 3b: one issued forecast. Readings, median and 10th to 90th percentile, one site-day.

The example of the briefing (``verification_examples.example_day``): the first scheduled Wednesday
of the test period with complete records (11 June 2025) and the site closest to the median
training demand among the eligible sites. Chronos-3 Large, one day ahead, 32,768 past half-hours.
The 10th, 50th and 90th percentiles of the 13-level archive equal those of the 103-level archive
on this day.

Time axis: the meter stamps are local wall-clock time (``P.wall_clock``), drawn at the start of
each half-hour. The design read them as UTC, so on this summer day the issue is at 15:30 and the 48
scored half-hours run from 23:00 on 10 June to 23:00 on 11 June. The briefing calls the reading
stamped 11:00 "noon". Readings are shown from the start of the issue day.
"""

import _fig3 as F
import _paper as P
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

LEVELS = {"p10": 1, "median": 6, "p90": 11}  # columns of the 13 benchmark levels


def example():
    from chronos3_verification import large_grid
    from design import load
    from verification_examples import example_day

    out, keys, arrays = load("main")
    test = keys.loc[keys.split.eq("test")].reset_index(drop=True)
    panel = F.site_panel()
    grid = large_grid(out, 1, panel.mask)
    _, _, row, _ = example_day(test, arrays, panel, grid)
    if str(row.day.date()) != "2025-06-11":
        raise ValueError("The example day differs from the briefing")
    clock = P.wall_clock(pd.to_datetime(arrays["utc"], unit="ns", utc=True))
    first, last = int(row["first"]), int(row["last"])
    start = int(clock.get_loc(clock[last].normalize()))
    span = np.arange(start, first + 48)
    data = pd.DataFrame({"local_time": clock[span], "reading_kwh": arrays["y"][span, row.j]})
    data["known_at_issue"] = span <= last
    for name, column in LEVELS.items():
        data[f"forecast_{name}_kwh"] = np.nan
        data.loc[span >= first, f"forecast_{name}_kwh"] = grid[row.name, :48, column]
    site = P.site_table().set_index("site_code").loc[row.site, "site"]
    data.insert(0, "site", int(site))
    return data, data.local_time[data.known_at_issue].iloc[-1] + np.timedelta64(30, "m")


def main():
    data, issue = example()
    blue = P.ROLE_COLORS["foundation"]
    fig, ax = P.st.figure(P.st.WIDE_SINGLE)
    ax.axvline(issue, **P.st.REFERENCE_LINE, zorder=1)
    ax.fill_between(
        data.local_time,
        data.forecast_p10_kwh,
        data.forecast_p90_kwh,
        color=blue,
        alpha=P.st.BAND_ALPHA,
        lw=0,
    )
    ax.plot(
        data.local_time,
        data.reading_kwh,
        color=P.ROLE_COLORS["observed"],
        lw=P.st.LINEWIDTH["secondary"],
        label="reading",
    )
    ax.plot(data.local_time, data.forecast_median_kwh, color=blue, label="forecast median")
    start = mdates.date2num(data.local_time.iloc[0])
    ax.set(
        xlim=(start, start + 2),
        ylim=(0, 16),
        xlabel="Local time, 10 and 11 June 2025",
        ylabel="Grid import (kWh per half-hour)",
    )
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_yticks(range(0, 17, 4))
    P.st.style_axis(ax, grid="y")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(color=blue, alpha=P.st.BAND_ALPHA, lw=0))
    labels.append("10th to 90th percentile")
    P.st.add_bottom_legend(ax, handles=handles, labels=labels, anchor_y=-0.17, bottom=0.24)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.975)
    P.save(fig, "fig3b_issued_forecast", data=data.round(4))


if __name__ == "__main__":
    main()
