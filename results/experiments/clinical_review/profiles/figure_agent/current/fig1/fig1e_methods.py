"""Fig. 1e: how the four kinds of forecasting model work, on one real week.

Request of 22 December 2026: simple, forecasts that differ visibly, and the readings that followed.
Same anonymous site as c and d; issue 16:30 on Thursday 9 April 2026, after the Easter bank
holidays (``example_models.py``). Black: readings before and after the issue. Blue: one model's
median and central 80 % interval, from the paper's seven-day benchmark (quantiles are blue for every
model; the titles tell them apart). Grey: weekends and bank holidays, as in c and d.

    Persistence        Repeats the last week            previous week: repeats both closures
    Climatology        Averages past weeks              mean by weekday and half-hour
    Fitted model       Learns from NHS records          LightGBM
    Pretrained model   Learns from other time series    Chronos-3 Large

Readings and quantiles are drawn as 2.5-hour centred means, for legibility only; no score uses them.
"""

import numpy as np
import pandas as pd
from _layout import (
    FULL,
    HOLIDAY,
    LABEL,
    PRIVATE,
    QUANTILES,
    WEEKEND,
    F,
    N,
    axes_mm,
    canvas,
    figure,
    private_csv,
    swatch,
)

NAME = "fig1e_methods"
HEIGHT = 44.0
LEFT, RIGHT, GAP = 13.0, 2.5, 5.0  # mm; left edge as c and d
COL_W = (FULL - LEFT - RIGHT - 3 * GAP) / 4
AX = dict(y=12.0, h=23.0)
WINDOW = 5  # half-hours of the centred mean
YMAX = 3.0  # as c and d
MODELS = [  # key, title, how it works
    ("persistence", "Persistence", "Repeats the last week"),
    ("climatology", "Climatology", "Averages past weeks"),
    ("fitted", "Fitted model", "Learns from NHS records"),
    ("pretrained", "Pretrained model", "Learns from other time series"),
]


def smooth(v):
    return v.rolling(WINDOW, center=True, min_periods=1).mean()


def load():
    d = pd.read_csv(PRIVATE / "example_models.csv")
    assert len(d) == 672 and d.start_local.iloc[336] == "2026-04-09 16:30"
    assert d.observed_kwh.notna().all() and (np.diff(d.day) > 0).all()
    d["observed"] = smooth(d.observed_kwh)
    ahead = d.day >= 0
    for key, *_ in MODELS:
        for q in ("q10", "q50", "q90"):
            col = f"{key}_{q}"
            assert d.loc[ahead, col].notna().all() and d.loc[~ahead, col].isna().all()
            d[col] = smooth(d.loc[ahead, col])  # the forecast alone, never mixed with history
        assert d.loc[ahead, f"{key}_q90"].max() < YMAX
    assert d.observed.max() < YMAX
    return d


def shaded_days(d):
    """(start, end, tone) of weekends and bank holidays, in days from issue."""
    out, holidays = [], []
    for date, g in d.groupby(d.start_local.str[:10]):
        holiday = g.holiday.gt(0).all()
        if holiday or pd.Timestamp(date).dayofweek >= 5:
            out.append((g.day.min(), g.day.max() + 1 / 48, HOLIDAY if holiday else WEEKEND))
        holidays += [date] if holiday else []
    assert holidays == ["2026-04-03", "2026-04-06"] and len(out) == 6
    return out


def main():
    d = load()
    x = d.day + 1 / 96  # interval centres
    fig = figure(FULL, HEIGHT)
    cv = canvas(fig)
    for i, (key, title, how) in enumerate(MODELS):
        x0 = LEFT + i * (COL_W + GAP)
        F.text(cv, x0, HEIGHT - 0.8, title, size=LABEL, va="top")
        F.text(cv, x0, HEIGHT - 4.4, how, va="top")
        ax = axes_mm(fig, x0, AX["y"], COL_W, AX["h"])
        N.style_axis(ax)
        for lo, hi, tone in shaded_days(d):
            ax.axvspan(lo, hi, color=tone, lw=0, zorder=0)
        ax.fill_between(
            x,
            d[f"{key}_q10"],
            d[f"{key}_q90"],
            color=QUANTILES,
            alpha=N.BAND_ALPHA,
            lw=0,
            zorder=1,
        )
        ax.plot(x, d.observed, color=N.OBSERVED, lw=0.5, zorder=4)
        ax.plot(x, d[f"{key}_q50"], color=QUANTILES, lw=N.LW["primary"], zorder=3)
        ax.axvline(0, color=F.INK, lw=N.LW["reference"], zorder=2)
        ax.set_xlim(-7, 7)
        ax.set_ylim(0, YMAX)
        ax.set_xticks([-7, 0, 7])
        ax.set_yticks([0, 1, 2, 3])
        if i:
            ax.tick_params(axis="y", labelleft=False)
    F.text(cv, 4.6, AX["y"] + AX["h"] / 2, "Grid demand\n(kWh per half-hour)", size=LABEL,
           rotation=90, ha="center", va="center", linespacing=1.1)  # fmt: skip
    F.text(cv, (LEFT + FULL - RIGHT) / 2, 4.6, "Days from issue", size=LABEL,
           ha="center", va="bottom")  # fmt: skip
    y = 1.4
    for x0, colour, lw, text in ((36.0, N.OBSERVED, 0.5, "observed"),
                                 (55.5, QUANTILES, N.LW["primary"], "median forecast")):  # fmt: skip
        cv.plot([x0, x0 + 3.4], [y, y], color=colour, lw=lw)
        F.text(cv, x0 + 4.4, y, text, va="center")
    swatch(cv, 82.0, y, QUANTILES, "central 80 %", alpha=N.BAND_ALPHA)
    swatch(cv, 104.5, y, WEEKEND, "weekend")
    swatch(cv, 122.0, y, HOLIDAY, "bank holiday")
    N.save(fig, NAME)
    private_csv(d, NAME)


if __name__ == "__main__":
    main()
