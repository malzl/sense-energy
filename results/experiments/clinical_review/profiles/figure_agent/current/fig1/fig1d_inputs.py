"""Fig. 1d: what the models receive at the issue of c (request of 22 December 2026).

Same anonymous site and issue as c, 16:30 on Thursday 30 April 2026. Five input rows on one time
axis, 14 days before the issue to 7 days after it (``private/inputs_example.csv`` from
``inputs_example.py``); the vertical line is the issue. The axis and the key stand where they do in c.

1 Meter history (kWh per half-hour): the readings before the issue; nothing after it.
2 Earlier visits (% of the weekday mean): daily estimates from mobile phones, median of 23 sites, in
  the same weeks of 2024 (728 days earlier, so weekdays and the bank holiday match), up to the last
  day known at the issue (``private/visits_example.csv`` from ``visits_example.py``).
3 Calendar: weekends and bank holidays, shaded as in c.
4 Temperature forecast (deg C): the model input (control member of the ECMWF 00 UTC ensemble run;
  before the issue each day's own run, after it the issue day's run), with the central 50 % and
  80 % ranges of the 51 members of the same runs (blue, as every quantile).
5 Typical temperature (deg C): the control input of the comparison (mean of the 31 runs centred one
  year earlier, same lead), with the 10th-90th percentile range of those 31 values.
Rows 4 and 5 share one scale. Issue times were dropped on 22 December (Nicolas).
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

NAME = "fig1d_inputs"
HEIGHT = 56.4
ISSUE = pd.Timestamp("2026-04-30 16:30")
T0, T1 = ISSUE - pd.Timedelta(14, unit="D"), ISSUE + pd.Timedelta(7, unit="D")
X, W = 13.0, 126.0  # shared time axis (as in c)
KEY_X, KEY_PITCH = 146.0, 3.5  # key (mm), as in c
ROWS = [  # key, label, height (mm)
    ("history", "Meter history (kWh per half-hour)", 7.0),
    ("visits", "Earlier visits, same weeks of 2024 (% of weekday mean)", 5.8),
    ("calendar", "Calendar: weekends and bank holidays", 2.2),
    ("forecast", "Temperature forecast (\u00b0C)", 8.0),
    ("typical", "Typical temperature (\u00b0C)", 8.0),
]
TOP, LABEL_H, GAP = HEIGHT - 1.0, 3.0, 1.2
LINE = "#000000"


def days(ts):
    return (pd.to_datetime(ts) - T0) / pd.Timedelta(1, unit="D")


def load():
    d = pd.read_csv(PRIVATE / "inputs_example.csv")
    start = pd.to_datetime(d.start_local)
    assert (
        len(d) == 21 * 48
        and start.iloc[0] == T0
        and start.iloc[-1] == T1 - pd.Timedelta(30, unit="min")
    )
    assert d.after_issue.sum() == 336 and d.loc[~d.after_issue, "history_kwh"].notna().all()
    assert d.loc[d.after_issue, "history_kwh"].isna().all()
    for col in ("temp", "typical"):
        lo, hi = f"{col}_q10", f"{col}_q90"
        assert (d[lo] <= d[hi]).all()
    assert (d.temp_q25 <= d.temp_q75).all()
    return d, start


def row_frames():
    y, out = TOP, {}
    for key, label, h in ROWS:
        y -= LABEL_H
        out[key] = (y - h, h, label)
        y -= h + GAP
    return out


def main():
    d, start = load()
    edges = np.append(days(start).to_numpy(), 21.0)
    x = days(start).to_numpy() + 1 / 96  # interval centres
    issue = days(ISSUE)
    fig = figure(FULL, HEIGHT)
    cv = canvas(fig)
    frames = row_frames()
    temp_cols = ["temp_q10", "temp_q90", "typical_q10", "typical_q90", "temp_c", "typical_c"]
    t_lo = np.floor(d[temp_cols].min().min() / 5) * 5
    t_hi = np.ceil(d[temp_cols].max().max() / 5) * 5
    axes = {}
    for key, (y0, h, label) in frames.items():
        ax = axes_mm(fig, X, y0, W, h)
        N.style_axis(ax)
        axes[key] = ax
        ax.set_xlim(0, 21)
        F.text(cv, X, y0 + h + 0.6, label, size=LABEL, va="bottom")
        ax.axvline(issue, color=F.INK, lw=N.LW["reference"], zorder=5)
        ax.set_xticks(np.arange(22))
        ax.tick_params(axis="x", labelbottom=False, length=N.TICK_LENGTH * 0.6)

    ax = axes["history"]
    ax.stairs(d.history_kwh.fillna(0)[~d.after_issue], edges[: (~d.after_issue).sum() + 1],
              color=N.OBSERVED, lw=N.LW["reference"] * 1.3, baseline=None)  # fmt: skip
    ax.set_ylim(0, 3)
    ax.set_yticks([0, 3])

    ax = axes["calendar"]
    shade = []
    for day in pd.date_range(T0.normalize(), T1.normalize()):
        hol = d.loc[d.start_local.str[:10].eq(str(day.date())), "holiday"]
        tone = HOLIDAY if len(hol) and hol.eq(1).all() else WEEKEND if day.dayofweek >= 5 else None
        if tone:
            lo, hi = max(days(day), 0), min(days(day) + 1, 21)
            ax.axvspan(lo, hi, color=tone, lw=0, zorder=0)
            shade.append((str(day.date()), "bank holiday" if tone == HOLIDAY else "weekend"))
    assert [s for s in shade if s[1] == "bank holiday"] == [("2026-05-04", "bank holiday")], shade
    assert len(shade) == 7, shade  # three weekends and the bank holiday
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)

    for key, col, bands in (
        ("forecast", "temp", (("q10", "q90"), ("q25", "q75"))),
        ("typical", "typical", (("q10", "q90"),)),
    ):
        ax = axes[key]
        for lo, hi in bands:
            ax.fill_between(x, d[f"{col}_{lo}"], d[f"{col}_{hi}"], color=QUANTILES,
                            alpha=N.BAND_ALPHA, lw=0, zorder=1)  # fmt: skip
        ax.plot(x, d[f"{col}_c"], color=LINE, lw=N.LW["reference"] * 1.3, zorder=3)
        ax.set_ylim(t_lo, t_hi)
        ax.set_yticks(np.arange(t_lo, t_hi + 1, 10))

    # Shared date axis under the last row: day ticks, Thursday labels.
    ax = axes["typical"]
    ax.tick_params(axis="x", labelbottom=True)
    labels = [
        f"{day:%a} {day.day} {day:%b}" if day.dayofweek == 3 else ""
        for day in pd.date_range(T0.normalize(), periods=22)
    ]
    ax.set_xticks(np.arange(22) - days(T0) + days(T0.normalize()))
    ax.set_xticklabels(labels)
    for a in axes.values():
        a.set_xticks(np.arange(22) - days(T0) + days(T0.normalize()))
        a.set_xlim(0, 21)

    v = pd.read_csv(PRIVATE / "visits_example.csv", parse_dates=["panel_date", "date"])
    assert len(v) == 14 and v.sites.eq(23).all()
    assert (v.panel_date.dt.dayofweek == v.date.dt.dayofweek).all()
    ve = np.append(days(v.panel_date), days(v.panel_date.iloc[-1]) + 1)
    ax = axes["visits"]
    ax.stairs(v["median"], ve, color=N.VISITS, lw=N.LW["secondary"], baseline=None)
    ax.set_ylim(0, 150)
    ax.set_yticks([0, 100])
    assert ve[-1] <= issue and v["median"].max() < 150

    yk = frames["calendar"][0] + frames["calendar"][1] / 2
    swatch(cv, KEY_X, yk, WEEKEND, "weekend")
    swatch(cv, KEY_X, yk - KEY_PITCH, HOLIDAY, "bank holiday")
    yk -= 2 * KEY_PITCH
    cv.plot([KEY_X, KEY_X + 3.4], [yk, yk], color=LINE, lw=N.LW["reference"] * 1.3)
    F.text(cv, KEY_X + 4.4, yk, "model input", va="center")
    swatch(cv, KEY_X, yk - KEY_PITCH, QUANTILES, "central 50 %", layers=2, alpha=N.BAND_ALPHA)
    swatch(cv, KEY_X, yk - 2 * KEY_PITCH, QUANTILES, "central 80 %", alpha=N.BAND_ALPHA)

    N.save(fig, NAME)
    private_csv(d.assign(x_start_days=edges[:-1].round(6)), NAME)
    after = d[d.after_issue]
    print(
        "temperature axis", t_lo, t_hi,
        "| forecast 10-90 width, day 1 and day 7:",
        round((after.temp_q90 - after.temp_q10).iloc[:48].mean(), 2),
        round((after.temp_q90 - after.temp_q10).iloc[-48:].mean(), 2),
    )  # fmt: skip


if __name__ == "__main__":
    main()
