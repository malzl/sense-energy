"""Figure 5a: the bank-holiday profile of the readings and of Chronos-3 Large, without and with a
known bank-holiday flag.

One-day-ahead forecasts on the 7 bank holidays of the test year, 30 sites drawn on each (210
site-days, special-day study of 2026-12-11). Mean over site-days of the reading and of the
forecast median at each local half-hour, each site-day in % of the mean of its readings on that
day. The half-hour is the wall-clock stamp of the meter.
"""

import _fig5 as F
import _paper as P


def main():
    profile, info = F.bank_holiday_profile()
    print(info)
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    hours = profile.local_hour + 0.25  # middle of the half-hour
    blue = P.ROLE_COLORS["foundation"]
    width = P.st.LINEWIDTH["primary"]
    ax.plot(
        hours, profile.reading, color=P.ROLE_COLORS["observed"], linewidth=width, label="reading"
    )
    ax.plot(hours, profile.uni, color=blue, linewidth=width, label="Chronos-3 Large")
    ax.plot(
        hours,
        profile.flag,
        color=blue,
        linewidth=width,
        linestyle=(0, (3, 1.5)),
        label="with bank-holiday flag",
    )
    ax.set(
        xlim=(0, 24),
        xticks=range(0, 25, 6),
        ylim=(80, 150),
        yticks=range(80, 151, 10),
        xlabel="Local time (hour of day)",
        ylabel="Grid import (% of the site's\nmean reading on that day)",
    )
    P.st.style_axis(ax, grid="y")
    P.st.add_bottom_legend(ax, lowercase=False)
    fig.subplots_adjust(left=0.17, right=0.975, top=0.975, bottom=0.3)
    F.full_canvas(fig)
    data = profile.rename(
        columns={
            "reading": "reading_pct",
            "uni": "chronos3_large_pct",
            "flag": "chronos3_large_flag_pct",
        }
    )
    P.save(fig, "fig5a_holiday_profile", data=data.round(3))


if __name__ == "__main__":
    main()
