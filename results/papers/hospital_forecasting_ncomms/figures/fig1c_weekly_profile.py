"""Figure 1c: the weekly rhythm by site use.

For each of the 77 sites, the mean week of the training period (1 June 2023 to 30 March 2025):
the mean import in each of the 336 half-hours from Monday 00:00 to Sunday 23:30 (local time) over
the ordinary weeks (Monday-to-Sunday weeks without a bank holiday), in % of the mean of the
site's 336 values. The lines are the median over the sites of each use.
"""

import _fig1 as F
import _paper as P
import numpy as np
import pandas as pd

DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def site_weeks(arr, days):
    """Mean ordinary week of each site, % of its own mean: array (336, sites)."""
    keep = (days.train & days.ordinary_week).to_numpy()
    dow = days.dow.to_numpy()
    week = np.concatenate([F.nanmean(arr[keep & (dow == d)], axis=0) for d in range(7)])
    return 100.0 * week / week.mean(axis=0, keepdims=True)


def main():
    y, sites = F.load()
    arr, dates = F.cube(y)
    days = F.day_table(dates)
    week = site_weeks(arr, days)
    assert np.isfinite(week).all()
    data = pd.DataFrame(
        {
            "day": np.repeat(DAY_NAMES, F.SLOTS),
            "time": np.tile(
                pd.date_range("00:00", periods=F.SLOTS, freq="30min").strftime("%H:%M"), 7
            ),
        }
    )
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    x = np.arange(7 * F.SLOTS) / F.SLOTS
    for use in P.USE_ORDER:
        member = sites.use.eq(use).to_numpy()
        data[use] = np.median(week[:, member], axis=1)
        ax.plot(x, data[use], color=P.USE_COLORS[use], lw=P.st.LINEWIDTH["secondary"], label=use)
    P.st.reference_line(ax, 100.0)
    ax.set_xlim(0, 7)
    ax.set_xticks(np.arange(7) + 0.5, DAY_NAMES)
    ax.set_xticks(np.arange(8), minor=True)
    ax.tick_params(axis="x", which="major", length=0)
    ax.tick_params(axis="x", which="minor", length=P.st.TICK_LENGTH, width=P.st.TICK_WIDTH)
    ax.set_xlabel("Day of the week (local time)")
    ax.set_ylabel("Grid import (% of site mean)")
    P.st.add_bottom_legend(ax, ncol=2, bottom=0.30)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.97)
    weeks = int(days[days.train & days.ordinary_week].week.nunique())
    F.pin_width(fig)
    P.save(fig, "fig1c_weekly_profile", data=data)
    print("ordinary weeks:", weeks, "sites by use:", sites.use.value_counts().to_dict())
    print(data.set_index(["day", "time"]).agg(["min", "max"]).round(1).to_string())


if __name__ == "__main__":
    main()
