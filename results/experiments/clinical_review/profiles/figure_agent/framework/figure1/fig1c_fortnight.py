"""Fig. 1c: the same 15 sites for two weeks around the spring bank holiday, 20 May to 2 June 2024.

Three tracks on one time axis (descriptive; separate from the forecast in d):
- half-hourly imports: ``fortnight_profiles.csv`` ``median`` at the middle of each local
  half-hour, band ``lower``-``upper`` (25th and 75th percentiles across the 15 sites). 100 is each
  site's mean half-hourly import on ordinary weekdays in 2024 (never kW);
- daily visits: ``activity_fortnight.csv`` ``visits`` once per date (a flat step across the date,
  so the daily resolution stays visible), band ``visits_q25``-``visits_q75``; 100 is each site's
  ordinary weekday mean of daily visits in 2024;
- ``temperature_c``: median across the sites of the daily mean 2 m air temperature forecast the
  previous day (ECMWF control), on its own scale in degrees C.
Weekends (25-26 May, 1-2 June) and the bank holiday (Monday 27 May) are shaded across all tracks
in two grey tones. Dashed lines at 100 mark the weekday mean. Checks from the brief are asserted
(visits 110.2 and 77.6, daily imports 87.3 and 71.2 on 20 and 27 May).
"""

import numpy as np
import pandas as pd
from _fig1 import (
    AXIS_W,
    CREDIT,
    FULL,
    HOLIDAY,
    LABEL,
    LEFT,
    PROFILES,
    WEEKEND,
    F,
    N,
    axes_mm,
    figure,
)

NAME = "fig1c_fortnight"
HEIGHT = 54.0
FIRST = pd.Timestamp("2024-05-20")
DAYS = 14
# Tracks: (key, bottom, height) in mm, and the facet name written above each.
TRACKS = {"imports": (33.8, 16.5), "visits": (18.6, 10.5), "temperature": (6.6, 7.8)}
FACET = {
    "imports": "Half-hourly import (% of weekday mean)",
    "visits": "Daily visits (% of weekday mean)",
    "temperature": "Day-ahead forecast of daily mean air temperature (°C)",
}
FACET_GAP = 0.7  # mm between a track's top and its facet name


def load():
    hh = pd.read_csv(PROFILES / "fortnight_profiles.csv", parse_dates=["date"]).sort_values(
        ["date", "slot"]
    )
    daily = pd.read_csv(PROFILES / "activity_fortnight.csv", parse_dates=["date"]).sort_values(
        "date"
    )
    dates = pd.date_range(FIRST, periods=DAYS)
    assert pd.DatetimeIndex(daily.date).equals(dates) and daily.sites.eq(15).all()
    assert hh.sites.eq(15).all() and len(hh) == DAYS * 48
    assert daily.loc[daily.holiday, "date"].tolist() == [pd.Timestamp("2024-05-27")]
    ref = daily.set_index("date")
    assert (
        round(ref.loc["2024-05-20", "visits"], 1) == 110.2
        and round(ref.loc["2024-05-27", "visits"], 1) == 77.6
    )
    assert (
        round(ref.loc["2024-05-20", "imports"], 1) == 87.3
        and round(ref.loc["2024-05-27", "imports"], 1) == 71.2
    )
    return hh, daily


def shade(ax, daily):
    for k, row in enumerate(daily.itertuples()):
        if row.holiday:
            ax.axvspan(k, k + 1, color=HOLIDAY, lw=0, zorder=0)
        elif row.date.dayofweek >= 5:
            ax.axvspan(k, k + 1, color=WEEKEND, lw=0, zorder=0)


def track(fig, key, daily):
    bottom, height = TRACKS[key]
    ax = axes_mm(fig, LEFT, bottom, AXIS_W, height)
    N.style_axis(ax)
    shade(ax, daily)
    ax.set_xlim(0, DAYS)
    ax.set_xticks(np.arange(DAYS + 1))
    ax.tick_params(axis="x", labelbottom=False)
    y = 1 + FACET_GAP / height  # facet name FACET_GAP mm above the track
    F.text(ax, 0, y, FACET[key], size=LABEL, transform=ax.transAxes, va="bottom", ha="left")
    return ax


def steps(values):
    """x and y of a flat step across each date (0..DAYS)."""
    x = np.repeat(np.arange(DAYS + 1), 2)[1:-1]
    return x, np.repeat(np.asarray(values, float), 2)


def main():
    hh, daily = load()
    fig = figure(FULL, HEIGHT)

    # Imports, half-hourly.
    ax = track(fig, "imports", daily)
    x = (hh.date - FIRST).dt.days.to_numpy() + (hh.slot.to_numpy() + 0.5) / 48
    ax.fill_between(x, hh.lower, hh.upper, color=N.IMPORT, alpha=0.3, lw=0, zorder=1)
    ax.plot(x, hh["median"], color=N.IMPORT, lw=N.LW["secondary"], zorder=3)
    N.reference(ax, y=100)
    ax.set_ylim(40, 170)
    ax.set_yticks([50, 100, 150])

    # Visits, daily.
    ax = track(fig, "visits", daily)
    sx, lo = steps(daily.visits_q25)
    _, hi = steps(daily.visits_q75)
    _, med = steps(daily.visits)
    ax.fill_between(sx, lo, hi, color=N.VISITS, alpha=N.BAND_ALPHA, lw=0, zorder=1)
    ax.plot(sx, med, color=N.VISITS, lw=N.LW["primary"], solid_capstyle="butt", zorder=3)
    N.reference(ax, y=100)
    ax.set_ylim(15, 150)
    ax.set_yticks([50, 100, 150])

    # Temperature forecast, daily.
    ax = track(fig, "temperature", daily)
    sx, temp = steps(daily.temperature_c)
    ax.plot(sx, temp, color=N.OBSERVED, lw=N.LW["primary"], solid_capstyle="butt", zorder=3)
    ax.set_ylim(10.5, 14.5)
    ax.set_yticks([11, 13])

    # Date axis on the lowest track.
    ax.tick_params(axis="x", labelbottom=True)
    ax.set_xticklabels([])
    ax.set_xticks(np.arange(DAYS) + 0.5, minor=True)
    labels = [f"{d:%a} {d.day}" for d in pd.date_range(FIRST, periods=DAYS)]
    ax.set_xticklabels(labels, minor=True)
    ax.tick_params(axis="x", which="minor", length=0)
    ax.set_xlabel("Date in May and June 2024")

    data = hh.merge(
        daily[["date", "holiday", "visits_q25", "visits", "visits_q75", "temperature_c"]], on="date"
    ).rename(columns={"lower": "import_q25", "median": "import_median", "upper": "import_q75"})
    data = data.assign(weekend=data.date.dt.dayofweek >= 5, attribution=CREDIT)
    N.save(fig, NAME, data=data, credit=CREDIT)


if __name__ == "__main__":
    main()
