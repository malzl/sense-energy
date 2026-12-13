"""Shared loading and day definitions for the panels of Figure 1 (the hospital electricity data).

All panels read the 77-site forecasting panel of ``_paper.panel()``: half-hourly grid import in
kWh, NaN where no original reading exists, indexed by local wall-clock time (the stored stamps
are read as they are, never converted). Sites carry only their anonymous index (1..77); no site
code, trust or postcode leaves this module in a figure or a data file.

Definitions used by every panel and by ``fig1_statistics.py``:
- training period 1 June 2023 to 30 March 2025 (``_paper.TRAIN``);
- ordinary weekday: Monday to Friday that is not a bank holiday in England; ordinary week: a
  Monday-to-Sunday week without a bank holiday;
- complete day: at least 44 of its 48 half-hours hold an original reading; its daily import is
  the mean of those readings (kWh per half-hour);
- one site holds the same meter twice (two meter numbers with identical readings on every shared
  half-hour, added in the processed panel): ``double_counted_sites`` finds it, and levels in kW
  are halved for it. Quantities scaled by the site's own mean are unaffected.
"""

import itertools

import _paper as P
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

TRAIN_START, TRAIN_END = (pd.Timestamp(d) for d in P.TRAIN)
TRAIN_LAST_STAMP = pd.Timestamp(f"{P.TRAIN[1]} 23:30")
VALIDATION_END = pd.Timestamp(P.VALIDATION[1])
SLOTS = 48
MIN_READINGS = 44
DAY_SLOTS = slice(20, 32)  # 10:00 to 16:00
NIGHT_SLOTS = slice(4, 8)  # 02:00 to 04:00
BIN_EDGES = np.arange(-6.0, 30.1, 2.0)  # daily mean temperature, degrees C
REFERENCE_BIN = (14.0, 16.0)


def pin_width(fig):
    """Keep the exported panel at its full nominal width. The tight crop of the export would
    otherwise give the panels of one row different widths, and LaTeX, which sets them to one
    width, different scales and axes that do not line up. An invisible rule does it."""
    fig.add_artist(Line2D([0, 1], [0.5, 0.5], transform=fig.transFigure, alpha=0.0, linewidth=0))


def load():
    """(kwh, sites): half-hourly import with the anonymous site index as columns, and the site
    table indexed by the same index (site_code and trust are kept for joins only)."""
    y, sites = P.panel()
    if "site_code" not in sites:
        sites = sites.rename(columns={"index": "site_code"})
    assert (sites.site_code.to_numpy() == y.columns.to_numpy()).all()
    y.columns = sites.site.to_numpy()
    y = y.sort_index(axis=1)
    sites = sites.set_index("site").sort_index()
    assert len(y) % SLOTS == 0 and y.index[0] == y.index[0].normalize()
    return y, sites


def cube(y):
    """Readings as an array (day, half-hour of the day, site) and the local dates."""
    dates = pd.DatetimeIndex(y.index.normalize().unique())
    return y.to_numpy("float64").reshape(len(dates), SLOTS, y.shape[1]), dates


def day_table(dates):
    """Kind of each local date: weekday number, bank holiday, ordinary weekday, training."""
    days = pd.DataFrame(index=dates)
    days["dow"] = dates.dayofweek
    days["holiday"] = dates.isin(P.bank_holidays())
    days["ordinary"] = (days.dow < 5) & ~days.holiday
    days["train"] = (dates >= TRAIN_START) & (dates <= TRAIN_END)
    monday = dates - pd.to_timedelta(days.dow.to_numpy(), unit="D")
    days["week"] = monday
    full = days.groupby("week").holiday.agg(["size", "sum"])
    days["ordinary_week"] = days.week.map((full["size"] == 7) & (full["sum"] == 0)).to_numpy()
    return days


def nanmean(a, axis):
    """Mean of the readings that exist; NaN where there is none (no warning)."""
    n = np.isfinite(a).sum(axis=axis)
    return np.where(n > 0, np.nansum(a, axis=axis) / np.maximum(n, 1), np.nan)


def daily_import(arr):
    """Mean import of each complete day and site (kWh per half-hour); NaN for other days."""
    return np.where(np.isfinite(arr).sum(axis=1) >= MIN_READINGS, nanmean(arr, axis=1), np.nan)


def double_counted_sites(sites):
    """Anonymous indices of the sites whose import holds one meter twice: two meter numbers of
    the site with identical readings on every half-hour that both report."""
    codes = sites.site_code
    meters = pd.read_parquet(
        P.INTERIM / "consumption_halfhourly.parquet",
        columns=["mpxn", "site_code", "datetime", "consumption_kwh"],
        filters=[("energy_type", "==", "elec"), ("site_code", "in", list(codes))],
    )
    several = meters.groupby("site_code").mpxn.nunique().loc[lambda n: n > 1].index
    found = []
    for code in several:
        wide = meters[meters.site_code.eq(code)].pivot_table(
            index="datetime", columns="mpxn", values="consumption_kwh", aggfunc="first"
        )
        for a, b in itertools.combinations(wide.columns, 2):
            both = wide[[a, b]].dropna()
            if len(both) > 1000 and np.array_equal(both[a].to_numpy(), both[b].to_numpy()):
                found.append(int(codes.index[codes.eq(code)][0]))
    return sorted(set(found))


def site_mean_kw(y, sites):
    """Mean import of each site in the training period in kW (kWh per half-hour times 2), with
    the double-counted meter removed (that site's level halved)."""
    kw = 2.0 * y.loc[TRAIN_START:TRAIN_LAST_STAMP].mean()
    doubled = double_counted_sites(sites)
    assert len(doubled) == 1, f"expected one double-counted site, found {len(doubled)}"
    kw.loc[doubled] = kw.loc[doubled] / 2.0
    return kw.rename("mean_kw"), doubled


def daily_temperature(sites, dates):
    """Daily mean 2 m temperature (ERA5, degrees C) at each site for each local date. ERA5 is in
    true UTC: its hours are converted to Europe/London before the day is formed."""
    era = pd.read_parquet(
        P.INTERIM / "weather_reanalysis.parquet",
        columns=["site_code", "datetime", "t2m"],
        filters=[("site_code", "in", list(sites.site_code))],
    )
    era["date"] = era.datetime.dt.tz_convert("Europe/London").dt.tz_localize(None).dt.normalize()
    era["site"] = era.site_code.map(pd.Series(sites.index, index=sites.site_code))
    daily = era.groupby(["date", "site"]).t2m.agg(["mean", "size"])
    daily = daily.loc[daily["size"] >= 23, "mean"] - 273.15
    return daily.unstack("site").reindex(index=dates, columns=sites.index)


def temperature_response(arr, dates, sites, period=None, min_days=3):
    """Each site's mean daily import on ordinary weekdays in 2 degree bins of the daily mean
    temperature, as % of its mean on ordinary weekdays of 14 to 16 degrees C.

    Returns (response, days): frames with one row for each bin (left edge) and one column for
    each site; a bin with fewer than ``min_days`` complete days at a site is NaN."""
    days = day_table(dates)
    keep = days.ordinary & (days.train if period is None else period)
    load_day = pd.DataFrame(daily_import(arr), index=dates, columns=sites.index)[keep.to_numpy()]
    temp = daily_temperature(sites, dates)[keep.to_numpy()]
    left = BIN_EDGES[:-1]
    resp = pd.DataFrame(index=left, columns=sites.index, dtype=float)
    count = pd.DataFrame(index=left, columns=sites.index, dtype=float)
    for site in sites.index:
        ok = load_day[site].notna() & temp[site].notna()
        bins = pd.cut(temp.loc[ok, site], BIN_EDGES, right=False, labels=left)
        grouped = load_day.loc[ok, site].groupby(bins, observed=False)
        mean, n = grouped.mean(), grouped.size()
        ref = mean.loc[REFERENCE_BIN[0]] if n.loc[REFERENCE_BIN[0]] >= min_days else np.nan
        resp[site] = (100.0 * mean / ref).where(n >= min_days).to_numpy()
        count[site] = n.to_numpy()
    return resp, count
