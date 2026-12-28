"""Fig. 3c: what daily visits look like, 20 May to 2 June 2024 (a different year from a and b).

Data (``profiles``): ``activity_fortnight.csv`` (daily visit estimates) and
``fortnight_profiles.csv`` (half-hourly grid demand), both for the same 15 sites with complete
records on every date (``code/scripts/hospital_profiles/linked.py``). Each series is indexed
within site to its ordinary weekday mean in 2024 (visits: daily denominator; demand: the site's
ordinary weekday mean per half-hour), then summarised across the 15 sites: lines are medians,
bands the 25th-75th percentiles across sites.

Footfall leads (upper track): one flat step per date, so one estimate occupies one day and nothing
is interpolated to half-hours. Grid demand below (half-hourly medians at interval midpoints),
on the same date axis. Weekends (25-26 May, 1-2 June) and the bank holiday (Monday 27 May) are
shaded in two restrained grey tones across both tracks; dashed lines at 100 mark the weekday
mean. Temperature is left out (brief: only if the year break is unmistakable). Adapted from the
first Fig. 1 proof (``../framework/figure1/fig1c_fortnight.py``, unchanged). Checks from the
brief are asserted: 15 sites, 27 May the only holiday, visits 110.2 and 77.6 on 20 and 27 May.

Mobile-phone footfall estimates can include staff and repeat visits; they observe neither patient
arrivals nor simultaneous occupancy.
"""

import numpy as np
import pandas as pd
from _fig3 import CREDIT_VISITS, FULL, HOLIDAY, LABEL, PROFILES, WEEKEND, N, axes_mm, figure

NAME = "fig3c_visits"
HEIGHT = 44.0
LEFT, RIGHT = 13.0, 4.0  # mm (the left edge of the full-width panels in the draft)
FIRST = pd.Timestamp("2024-05-20")
DAYS = 14
TRACKS = {"visits": (25.0, 13.5), "demand": (6.6, 13.5)}  # bottom, height (mm)
FACET = {
    "visits": "Daily visits (% of weekday mean)",
    "demand": "Grid demand, half-hourly (% of weekday mean)",
}


def load():
    hh = pd.read_csv(PROFILES / "fortnight_profiles.csv", parse_dates=["date"]).sort_values(["date", "slot"])
    daily = pd.read_csv(PROFILES / "activity_fortnight.csv", parse_dates=["date"]).sort_values("date")
    assert pd.DatetimeIndex(daily.date).equals(pd.date_range(FIRST, periods=DAYS))
    assert daily.sites.eq(15).all() and hh.sites.eq(15).all() and len(hh) == DAYS * 48
    assert daily.loc[daily.holiday, "date"].tolist() == [pd.Timestamp("2024-05-27")]
    ref = daily.set_index("date")
    assert round(ref.loc["2024-05-20", "visits"], 1) == 110.2
    assert round(ref.loc["2024-05-27", "visits"], 1) == 77.6
    return hh, daily


def track(fig, key, daily):
    bottom, height = TRACKS[key]
    ax = axes_mm(fig, LEFT, bottom, FULL - LEFT - RIGHT, height)
    N.style_axis(ax)
    for k, row in enumerate(daily.itertuples()):
        if row.holiday:
            ax.axvspan(k, k + 1, color=HOLIDAY, lw=0, zorder=0)
        elif row.date.dayofweek >= 5:
            ax.axvspan(k, k + 1, color=WEEKEND, lw=0, zorder=0)
    ax.set_xlim(0, DAYS)
    ax.set_xticks(np.arange(DAYS + 1))
    ax.tick_params(axis="x", labelbottom=False)
    ax.text(0, 1 + 0.9 / height, FACET[key], transform=ax.transAxes, ha="left", va="bottom", fontsize=LABEL)
    N.reference(ax, y=100)
    return ax


def main():
    hh, daily = load()
    fig = figure(FULL, HEIGHT)

    ax = track(fig, "visits", daily)
    edges = np.repeat(np.arange(DAYS + 1), 2)[1:-1]

    def steps(col):
        return np.repeat(daily[col].to_numpy(float), 2)

    ax.fill_between(edges, steps("visits_q25"), steps("visits_q75"), color=N.VISITS, alpha=N.BAND_ALPHA, lw=0, zorder=1)
    ax.plot(edges, steps("visits"), color=N.VISITS, lw=N.LW["primary"], solid_capstyle="butt", zorder=3)
    ax.set_ylim(0, 150)
    ax.set_yticks([0, 50, 100, 150])

    ax = track(fig, "demand", daily)
    x = (hh.date - FIRST).dt.days.to_numpy() + (hh.slot.to_numpy() + 0.5) / 48
    ax.fill_between(x, hh.lower, hh.upper, color=N.IMPORT, alpha=0.3, lw=0, zorder=1)
    ax.plot(x, hh["median"], color=N.IMPORT, lw=N.LW["secondary"], zorder=3)
    ax.set_ylim(40, 170)
    ax.set_yticks([50, 100, 150])
    ax.tick_params(axis="x", labelbottom=True)
    ax.set_xticklabels([])
    ax.set_xticks(np.arange(DAYS) + 0.5, minor=True)
    ax.set_xticklabels([f"{d:%a} {d.day}" for d in pd.date_range(FIRST, periods=DAYS)], minor=True)
    ax.tick_params(axis="x", which="minor", length=0)
    ax.set_xlabel("Date in May and June 2024")

    data = hh.merge(daily[["date", "holiday", "visits_q25", "visits", "visits_q75"]], on="date").rename(
        columns={"lower": "demand_q25", "median": "demand_median", "upper": "demand_q75"}
    )
    data = data.assign(weekend=data.date.dt.dayofweek >= 5, attribution=CREDIT_VISITS)
    N.save(fig, NAME, data=data, credit=CREDIT_VISITS)


if __name__ == "__main__":
    main()
