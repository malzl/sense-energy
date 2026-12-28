"""Fig. 1d with one temperature row, tall enough to show the ensemble on both sides of the issue.

Brief: ``../temperature_brief.md`` (22 December 2026). Replaces ``../fig1/fig1d_inputs.py`` (kept):
the "Typical temperature" row is gone and its height goes to the temperature forecast. Same site,
issue (16:30 on Thursday 30 April 2026), time axis, axis width and key position as before.

1 Meter history (kWh per half-hour), up to the issue.
2 Earlier visits (% of the weekday mean): median of 23 sites in the same weeks of 2024, up to the
  last full day known at the issue.
3 Calendar: weekends and bank holidays, shaded as in c.
4 Temperature forecast (deg C), 19 mm: control member of the ECMWF ensemble (fine black line) and the
  central 50 % and 80 % of its 51 members (blue). Before the issue each half-hour comes from the
  latest run then available (00 UTC runs, assumed available from 08 UTC: 15 runs); after it all 336
  come from the run of 30 April. Quantile boundaries are drawn as they are: no minimum width, no
  smoothing, no centring on the control. Limits come from the plotted temperature columns alone.

Data (this machine only): ``../fig1/private/inputs_example.csv`` and ``visits_example.csv``. Plotted
values go to ``../fig1/private/fig1d_temperature_data.csv`` (mode 600).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "fig1"))

from _layout import (  # noqa: E402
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

N.OUT = HERE / "out"
NAME = "fig1d_temperature"
HEIGHT = 52.6
ISSUE = pd.Timestamp("2026-04-30 16:30")
T0, T1 = ISSUE - pd.Timedelta(14, unit="D"), ISSUE + pd.Timedelta(7, unit="D")
X, W = 13.0, 126.0  # shared time axis (mm), as in c
KEY_X, KEY_PITCH = 146.0, 3.5  # key (mm), as in c
ROWS = [  # key, label, height (mm)
    ("history", "Meter readings (kWh per half-hour)", 6.3),
    ("visits", "Earlier visits, same weeks of 2024 (% of weekday mean)", 5.0),
    ("calendar", "Calendar: weekends and bank holidays", 2.2),
    ("forecast", "Temperature forecast (\u00b0C)", 19.0),
]
TOP, LABEL_H, GAP = HEIGHT - 0.6, 3.0, 1.1
CONTROL = dict(color="#000000", lw=0.35)  # fine, so that the narrow bands before issue show
BANDS = [("temp_q10", "temp_q90", 0.80, 0.35), ("temp_q25", "temp_q75", 0.50, 0.80)]  # tint of blue
WIDTHS = {  # brief: mean width (deg C) of the central 50 % and 80 %
    "before issue": (0.504, 0.954),
    "first 24 hours": (0.477, 0.901),
    "last 24 hours": (2.389, 4.473),
}


def days(ts):
    return (pd.to_datetime(ts) - T0) / pd.Timedelta(1, unit="D")


def load():
    d = pd.read_csv(PRIVATE / "inputs_example.csv")
    start = pd.to_datetime(d.start_local)
    after = d.after_issue.astype(bool)
    assert len(d) == 1008 and start.iloc[0] == T0 and after.sum() == 336
    assert start[after].iloc[0] == ISSUE and start.diff().dropna().eq("30min").all()
    assert d.loc[~after, "history_kwh"].notna().all() and d.loc[after, "history_kwh"].isna().all()
    assert d.loc[~after, "run_utc"].nunique() == 15
    assert d.loc[after, "run_utc"].unique().tolist() == ["2026-04-30T00:00Z"]
    # Availability: no run is used before 08:00 UTC of its own day.
    assert d.loc[~after, "lead_h"].between(8.0, 31.5).all()
    q = d[["temp_q10", "temp_q25", "temp_q75", "temp_q90"]].to_numpy()
    assert np.isfinite(q).all() and (np.diff(q, axis=1) >= 0).all()
    w50, w80 = d.temp_q75 - d.temp_q25, d.temp_q90 - d.temp_q10
    assert (w50 > 0).all() and (w80 > 0).all()
    n = np.arange(len(d)) - 672
    parts = {
        "before issue": n < 0,
        "first 24 hours": (n >= 0) & (n < 48),
        "last 24 hours": n >= 288,
    }
    for name, m in parts.items():
        got = (round(w50[m].mean(), 3), round(w80[m].mean(), 3))
        assert got == WIDTHS[name], (name, got)
        print(
            f"{name:15s} mean width 50 %: {got[0]:.3f}, 80 %: {got[1]:.3f} deg C ({m.sum()} half-hours)"
        )
    return d, start, after


def row_frames():
    y, out = TOP, {}
    for key, label, h in ROWS:
        y -= LABEL_H
        out[key] = (y - h, h, label)
        y -= h + GAP
    return out


def main():
    d, start, after = load()
    edges = np.append(days(start).to_numpy(), 21.0)
    x = days(start).to_numpy() + 1 / 96  # interval centres
    fig = figure(FULL, HEIGHT)
    cv = canvas(fig)
    frames = row_frames()
    ticks = np.arange(22) + days(T0.normalize())
    axes = {}
    for key, (y0, h, label) in frames.items():
        ax = axes_mm(fig, X, y0, W, h)
        N.style_axis(ax)
        ax.axvline(days(ISSUE), color=F.INK, lw=N.LW["reference"], zorder=5)
        ax.set_xticks(ticks)
        ax.set_xlim(0, 21)
        ax.tick_params(axis="x", labelbottom=False, length=N.TICK_LENGTH * 0.6)
        F.text(cv, X, y0 + h + 0.6, label, size=LABEL, va="bottom")
        axes[key] = ax

    ax = axes["history"]
    ax.stairs(d.history_kwh[~after], edges[: (~after).sum() + 1], color=N.OBSERVED,
              lw=N.LW["reference"] * 1.3, baseline=None)  # fmt: skip
    ax.set_ylim(0, 3)
    ax.set_yticks([0, 3])

    v = pd.read_csv(PRIVATE / "visits_example.csv", parse_dates=["panel_date", "date"])
    assert len(v) == 14 and v.sites.eq(23).all() and v["median"].max() < 150
    assert (v.panel_date.dt.dayofweek == v.date.dt.dayofweek).all()
    ve = np.append(days(v.panel_date), days(v.panel_date.iloc[-1]) + 1)
    assert ve[-1] <= days(ISSUE)
    ax = axes["visits"]
    ax.stairs(v["median"], ve, color=N.VISITS, lw=N.LW["secondary"], baseline=None)
    ax.set_ylim(0, 150)
    ax.set_yticks([0, 100])

    ax = axes["calendar"]
    shade = []
    for day in pd.date_range(T0.normalize(), T1.normalize()):
        holiday = d.loc[d.start_local.str[:10].eq(str(day.date())), "holiday"].eq(1).all()
        if holiday or day.dayofweek >= 5:
            ax.axvspan(max(days(day), 0), min(days(day) + 1, 21), lw=0, zorder=0,
                       color=HOLIDAY if holiday else WEEKEND)  # fmt: skip
            shade.append((str(day.date()), bool(holiday)))
    assert len(shade) == 7 and [s for s, hol in shade if hol] == ["2026-05-04"], shade
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)

    ax = axes["forecast"]
    cols = ["temp_c", "temp_q10", "temp_q25", "temp_q75", "temp_q90"]
    lo, hi = np.floor(d[cols].min().min()), np.ceil(d[cols].max().max())
    for a, b, _, tint in BANDS:
        ax.fill_between(x, d[a], d[b], color=F.tint(QUANTILES, tint), lw=0, zorder=2)
    ax.plot(x, d.temp_c, zorder=3, **CONTROL)
    ax.set_ylim(lo, hi)
    ax.set_yticks(np.arange(np.ceil(lo / 5) * 5, hi + 0.1, 5))
    ax.tick_params(axis="x", labelbottom=True)
    ax.set_xticklabels([
        f"{day:%a} {day.day} {day:%b}" if day.dayofweek == 3 else ""
        for day in pd.date_range(T0.normalize(), periods=22)
    ])  # fmt: skip

    yk = frames["calendar"][0] + frames["calendar"][1] / 2
    swatch(cv, KEY_X, yk, WEEKEND, "weekend")
    swatch(cv, KEY_X, yk - KEY_PITCH, HOLIDAY, "bank holiday")
    yk -= 2 * KEY_PITCH
    cv.plot([KEY_X, KEY_X + 3.4], [yk, yk], **CONTROL)
    F.text(cv, KEY_X + 4.4, yk, "control forecast", va="center")
    for k, (_, _, level, tint) in enumerate(reversed(BANDS), start=1):
        swatch(
            cv, KEY_X, yk - k * KEY_PITCH, F.tint(QUANTILES, tint), f"central {100 * level:.0f} %"
        )

    N.save(fig, NAME)
    private_csv(d.drop(columns=[c for c in d if c.startswith("typical")])
                .assign(x_start_days=edges[:-1].round(6)), NAME)  # fmt: skip
    (PRIVATE / f"{NAME}_data.csv").chmod(0o600)
    mm = frames["forecast"][1] / (hi - lo)
    w = (d.temp_q90 - d.temp_q10)[~after]
    outside = ((d.temp_c < d.temp_q10) | (d.temp_c > d.temp_q90)).groupby(after).sum()
    print(f"temperature axis {lo:g} to {hi:g} deg C, {mm:.2f} mm per deg C; before issue the 80 % band is "
          f"{mm * w.mean():.2f} mm high on average ({mm * w.min():.2f} to {mm * w.max():.2f})")  # fmt: skip
    print("control outside the central 80 %, half-hours before / after:", outside.tolist())


if __name__ == "__main__":
    main()
