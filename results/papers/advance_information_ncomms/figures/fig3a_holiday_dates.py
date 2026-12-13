"""Figure 3a: every weekday bank holiday, scored without and with the holiday calendar.

One column per weekday bank holiday from 2 January 2023 to 4 May 2026 (29 dates, in date
order; a one-date gap separates the 22 confirmatory holidays from the 7 of the test year).
Grey: Chronos-3 Large reading meter history only (arm A); blue: the same model with the
bank-holiday indicator as a past and future input (arm B); both with all available history up
to 32,768 half-hours, one-day lead. Each point is the equal-site mean of site-scaled WIS (% of
the site's mean import over the training period) over the sites with an eligible case on that date; a thin line
joins the two arms of a date. Filled points: confirmatory dates; open points: test-year
(development) dates. Ticks mark the dates; the year stands under its dates.

Source: ``P.ADVANCE/holiday_dates.csv``. WIS is a magnitude, so the axis starts at zero.
"""

import _fig3 as F
import _paper as P
import numpy as np
from matplotlib.lines import Line2D


def main():
    data = F.holiday_dates()
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    size = P.st.MARKER_SIZE
    for r in data.itertuples():
        ax.plot(
            [r.x, r.x],
            [r.wis_a, r.wis_b],
            color=P.st.COLORS["light_grey"],
            lw=P.st.LINEWIDTH["secondary"],
            zorder=2,
            solid_capstyle="butt",
        )
    for split, part in data.groupby("split"):
        for cal, col in (("none", "wis_a"), ("flag", "wis_b")):
            colour = P.ARM_COLORS[cal]
            filled = split == "confirm"
            ax.scatter(
                part.x,
                part[col],
                s=size**2,
                facecolor=colour if filled else "white",
                edgecolor="white" if filled else colour,
                linewidth=0.4 if filled else 1.0,
                zorder=3,
            )

    # Dates as ticks; each year written once under its dates (a categorical axis in date order).
    ax.set_xticks(data.x, minor=True)
    years = data.groupby(data.day.dt.year).x.agg(["min", "max"])
    ax.set_xticks((years["min"] + years["max"]) / 2, [str(y) for y in years.index])
    ax.tick_params(axis="x", which="major", length=0)
    ax.tick_params(axis="x", which="minor", length=2, width=P.st.TICK_WIDTH)
    ax.set_xlim(data.x.min() - 0.8, data.x.max() + 0.8)
    ax.set_ylim(0, 32)
    ax.set_yticks(np.arange(0, 31, 5))
    ax.grid(True, axis="y", which="major", linewidth=P.st.GRID_LINEWIDTH, alpha=P.st.GRID_ALPHA)
    ax.set_xlabel("Weekday bank holiday, in date order")
    ax.set_ylabel("WIS (% of training-period mean import)")

    handles = [
        Line2D([], [], ls="none", marker="o", ms=size, mfc=P.ARM_COLORS[c], mec="white")
        for c in ("none", "flag")
    ]
    grey = P.st.COLORS["grey"]
    handles.append(Line2D([], [], ls="none", marker="o", ms=size, mfc="white", mec=grey, mew=1.0))
    labels = [P.CALENDAR_NAMES["none"], P.CALENDAR_NAMES["flag"], "test-year date"]
    P.st.add_bottom_legend(ax, handles=handles, labels=labels, ncol=3, bottom=0.30)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.97)
    F.pin_width(fig)

    out = data.assign(day=data.day.dt.strftime("%Y-%m-%d"))
    out = out[["day", "period", "split", "x", "wis_a", "wis_b", "change"]].round(4)
    P.save(fig, "fig3a_holiday_dates", data=out)
    print(out.groupby("split")[["wis_a", "wis_b", "change"]].mean().round(2))
    print(
        "dates where B is worse:",
        out.loc[out.change > 0, ["day", "wis_a", "wis_b"]].to_dict("records"),
    )


if __name__ == "__main__":
    main()
