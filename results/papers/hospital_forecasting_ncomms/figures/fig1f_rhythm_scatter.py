"""Figure 1f: how the sites differ in their daily and weekly rhythm.

One point for each of the 77 sites, training period (1 June 2023 to 30 March 2025), local time.
x: night import, the mean of the half-hours from 02:00 to 04:00 on all days, in % of the site's
   mean from 10:00 to 16:00 on ordinary weekdays (Monday to Friday, not a bank holiday).
y: weekend daytime import, the mean from 10:00 to 16:00 on Saturdays and Sundays, in % of the
   same weekday daytime mean.
Colour: site use. Open points: sites with on-site combined heat and power, where grid import is
demand minus own generation. Both ratios are within a site, so the double-counted meter does
not matter.

Exclusion from the plotted range (recorded here and in the caption, kept in the data file): one
mental health site with on-site combined heat and power has a night import of 253% of its
weekday daytime import (weekend daytime import 61%); the x axis ends at 160% so that the other
76 sites stay readable.
"""

import _fig1 as F
import _paper as P
import pandas as pd
from matplotlib.lines import Line2D

X_MAX = 160.0


def ratios(arr, days):
    """Night and weekend-daytime import of each site, % of its ordinary weekday daytime import."""
    train = days.train.to_numpy()
    weekday = train & days.ordinary.to_numpy()
    weekend = train & (days.dow >= 5).to_numpy()
    day = F.nanmean(arr[weekday, F.DAY_SLOTS], axis=(0, 1))
    night = F.nanmean(arr[train, F.NIGHT_SLOTS], axis=(0, 1))
    rest = F.nanmean(arr[weekend, F.DAY_SLOTS], axis=(0, 1))
    return 100.0 * night / day, 100.0 * rest / day


def main():
    y, sites = F.load()
    arr, dates = F.cube(y)
    night, weekend = ratios(arr, F.day_table(dates))
    data = pd.DataFrame(
        {
            "site": sites.index,
            "use": sites.use.to_numpy(),
            "chp": sites.chp.to_numpy(),
            "night_pct": night,
            "weekend_daytime_pct": weekend,
        }
    )
    data["in_plotted_range"] = data.night_pct <= X_MAX
    assert (~data.in_plotted_range).sum() == 1
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    size = P.st.MARKER_SIZE
    handles = []
    for use in P.USE_ORDER:
        colour = P.USE_COLORS[use]
        for chp, part in data[data.use.eq(use) & data.in_plotted_range].groupby("chp"):
            ax.scatter(
                part.night_pct,
                part.weekend_daytime_pct,
                s=size**2,
                facecolor="white" if chp else colour,
                edgecolor=colour if chp else "white",
                linewidth=1.0 if chp else 0.4,
                zorder=4 if chp else 3,
            )
        handles.append(Line2D([], [], ls="none", marker="o", ms=size, mfc=colour, mec=colour))
    grey = P.st.COLORS["grey"]
    handles.append(Line2D([], [], ls="none", marker="o", ms=size, mfc="white", mec=grey, mew=1.0))
    P.st.reference_line(ax, 100.0)
    P.st.reference_line(ax, 100.0, axis="x")
    ax.set_xlim(0, X_MAX)
    ax.set_ylim(0, 108)
    ax.set_xticks(range(0, 161, 40))
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("Night import (% of weekday daytime import)")
    ax.set_ylabel("Weekend daytime import\n(% of weekday daytime import)")
    P.st.add_bottom_legend(
        ax, handles=handles, labels=[*P.USE_ORDER, P.st.CHP_NAMES[True]], ncol=2, bottom=0.30
    )
    fig.subplots_adjust(left=0.19, right=0.97, top=0.97)
    F.pin_width(fig)
    P.save(fig, "fig1f_rhythm_scatter", data=data.round(2))
    print(data[["night_pct", "weekend_daytime_pct"]].describe().round(1).to_string())
    print(data.groupby("use")[["night_pct", "weekend_daytime_pct"]].median().round(1).to_string())
    print(data[~data.in_plotted_range].drop(columns="site").round(1).to_string(index=False))


if __name__ == "__main__":
    main()
