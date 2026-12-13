"""Shared drawing of Fig. 3c,d: 2024 visits from mobile-phone data against daily grid imports.

Data: for each site, period (day of the week, or calendar month of ordinary weekdays) and series,
the site's mean daily visits or daily import in the period, in % of its own mean on ordinary
weekdays in 2024 (23 sites, 22 in March; bank holidays and the two clock-change Sundays left out;
both series on the same site-days). The frozen ``visits/visits_week_data.csv`` and
``visits_month_data.csv`` of the draft hold only medians and quartiles across sites, so
``site_values`` recomputes the per-site values with the code path that wrote them
(``visits/visits_data.py``) and asserts every frozen aggregate and the numbers of the text.

Form (replaces lines with interquartile bands): for each period, two distributions side by side,
visits (``N.VISITS``, left) and electricity imports (``N.IMPORT``, grey, right): a narrow violin,
the sites as points and a bar at the median. Dashed line, 100 %.

Restricted data: no site, trust or postcode identifier leaves this module; the data file lists
the plotted values sorted within each period and series, without any site index. Licence: the
supplier's attribution (column ``attribution`` of the frozen tables) is written into the file
metadata and the data file, never into the artwork, as in the old panels.
"""

from __future__ import annotations

import sys

import _descriptive as D
import numpy as np
import pandas as pd
from _descriptive import N
from matplotlib.lines import Line2D

SERIES = [("visits", "visits", N.VISITS), ("import", "electricity import", N.IMPORT)]
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
OFFSET = 0.21  # distance of each distribution from the category centre (categories are 1 apart)
VIOLIN = 0.38  # violin width
MEDIAN_HALF = 0.15  # half-length of the median bar


def site_values(name: str) -> dict[str, np.ndarray]:
    """Per-site values of ``visits_week`` or ``visits_month``: period -> array (sites, 2) of
    visits and import in % (NaN where a site has no paired day in the period)."""
    path = str(N.DRAFT / "visits")
    if path not in sys.path:
        sys.path.append(path)
    import visits_data as vd

    N.configure()
    days, holiday, _change, paired, _visits = vd.paired_days()
    weekday = (days.weekday < 5) & ~holiday
    scale = vd.mean(paired[weekday])
    if name == "visits_week":
        masks = {p: (days.weekday == i) & ~holiday for i, p in enumerate(WEEKDAYS)}
    else:
        masks = {p: weekday & (days.month == i) for i, p in enumerate(MONTHS, 1)}
    values = {p: 100 * vd.mean(paired[m]) / scale for p, m in masks.items()}
    # Every frozen aggregate of the draft, recomputed from the per-site values.
    frozen = pd.read_csv(D.VISITS / f"{name}_data.csv").set_index("period")
    assert list(frozen.index) == list(values)
    site_days = {p: int(np.isfinite(paired[m, :, 0]).sum()) for p, m in masks.items()}
    assert list(site_days.values()) == frozen.site_days.tolist()
    assert sum(site_days.values()) == {"visits_week": 7691, "visits_month": 5568}[name]
    for p, v in values.items():
        assert np.isfinite(v).all(axis=1).sum() == frozen.loc[p, "sites"]
        for k, (col, _, _) in enumerate(SERIES):
            q = np.nanpercentile(v[:, k], [25, 50, 75])
            ref = frozen.loc[p, [f"{col}_p25_pct", f"{col}_median_pct", f"{col}_p75_pct"]]
            np.testing.assert_allclose(q, ref.to_numpy(float), atol=1e-5)
    # The numbers of the text and caption: weekends (Saturdays and Sundays pooled within each
    # site) 55 % of weekday visits and 86 % of weekday imports; December 148 % and 106 %.
    if name == "visits_week":
        weekend = (days.weekday >= 5) & ~_change
        pooled = np.median(100 * vd.mean(paired[weekend]) / scale, axis=0)
        assert np.round(pooled).tolist() == [55, 86], pooled
    else:
        assert np.round(np.nanmedian(values["Dec"], axis=0)).tolist() == [148, 106]
    return values


def median_bar(ax, pos: float, value: float, colour: str) -> None:
    """Median as a short bar in the series colour on a white underlay (legible over points)."""
    x = [pos - MEDIAN_HALF, pos + MEDIAN_HALF]
    ax.plot(x, [value, value], color="white", lw=2.4, solid_capstyle="butt", zorder=5)
    ax.plot(x, [value, value], color=colour, lw=1.25, solid_capstyle="butt", zorder=6)


def draw(name: str, xlabel: str, ticklabels: list[str], ylim, yticks, legend: bool = False):
    attribution = pd.read_csv(D.VISITS / f"{name}_data.csv").attribution
    assert (attribution == attribution.iloc[0]).all()
    values = site_values(name)
    fig, ax = N.panel("half", D.ROW["fig2"], legend_rows=1)
    N.style_axis(ax)
    N.reference(ax, y=100)
    rows = []
    for x, (period, v) in enumerate(values.items()):
        for k, (_col, label, colour) in enumerate(SERIES):
            pos = x + (2 * k - 1) * OFFSET
            s = v[np.isfinite(v[:, k]), k]
            assert s.min() > ylim[0] and s.max() < ylim[1]
            N.distribution(ax, pos, s, colour, width=VIOLIN, median=False, seed=x * 2 + k)
            median_bar(ax, pos, float(np.median(s)), colour)
            rows += [dict(period=period, series=label, pct=val) for val in np.sort(s)]
    ax.set_xticks(np.arange(len(values)), ticklabels)
    ax.set_xlim(-0.55, len(values) - 0.45)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(N.LABELS["daily_pct_weekday"])
    if legend:
        handles = [
            Line2D([], [], ls="none", marker="o", ms=N.MARKER, mew=0, color=c) for _, _, c in SERIES
        ]
        N.legend_below(fig, handles, [label for _, label, _ in SERIES], handlelength=1.0)
    data = pd.DataFrame(rows).assign(attribution=attribution.iloc[0])
    medians = data.groupby(["period", "series"], sort=False).pct.median().unstack().round(1)
    print(medians.to_string())
    N.save(fig, name, data.round(4), credit=attribution.iloc[0])
