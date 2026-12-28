"""Fig. 1d: what the forecaster could know at 16:30, and the forecast for the whole next day.

Data: ``../forecast_example.csv`` (the anonymous inpatient site and week of the original Fig. 1c;
checked by ``code/scripts/hospital_profiles/framework_inputs.py``). Chronos-3 Large with meter
readings alone, issued 16:30 on Wednesday 8 October 2025 for Thursday 9 October.

- Visible history: Tuesday 00:00 to the issue (an excerpt; the brief allows shortening the
  history so that Thursday is wide: it takes one third of the axis, about 51 mm).
- One black observation line throughout (history, the 7.5 hours to midnight and Thursday).
  Readings after the issue sit on a light grey background; the issue is a vertical rule whose
  time is a tick label (16:30). The gap to midnight is readable from the ticks 16:30 and 00:00.
- Forecast: median as a blue dashed line, central 50 % (q25-q75) and 80 % (q10-q90) bands.
Values are drawn at the middle of each half-hour. Checks from the brief are asserted.
"""

import numpy as np
import pandas as pd
from _fig1 import AFTER_ISSUE, AXIS_W, FRAMEWORK, FULL, LEFT, F, N, axes_mm, figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

NAME = "fig1d_forecast"
HEIGHT = 45.0
AX_BOTTOM, AX_H = 12.0, 31.0  # mm
T0 = pd.Timestamp("2025-10-07")  # left edge of the axis (Tuesday 00:00)
DAYS = 3  # Tuesday to Friday 00:00
ISSUE = 1 + 16.5 / 24  # Wednesday 16:30, in days from T0
MEDIAN_DASH = (0, (3.2, 1.6))


def load():
    d = pd.read_csv(FRAMEWORK / "forecast_example.csv")
    d["t"] = (pd.to_datetime(d.date + " " + d.start_local) - T0) / pd.Timedelta(
        1, unit="D"
    ) + 1 / 96
    target = d[d.role.eq("target")]
    assert len(target) == 48 and (target.date == "2025-10-09").all()
    assert d.loc[d.role.eq("gap"), "t"].between(ISSUE, 2).all()
    assert d.loc[d.role.eq("history"), "t"].max() < ISSUE
    r = target.set_index("start_local").loc["10:30"]
    assert (round(r.observed_kwh, 2), round(r.q50_kwh, 2)) == (3.50, 2.21)
    assert (round(r.q10_kwh, 2), round(r.q90_kwh, 2)) == (1.80, 2.98)
    assert (
        target.crps_kwh.max() == r.crps_kwh
        and round(r.crps_kwh, 3) == 0.955
        and int(target.inside_80.sum()) == 41
    )
    return d


def main():
    d = load()
    shown = d[d.t >= 0]
    target = shown[shown.role.eq("target")]
    fig = figure(FULL, HEIGHT)
    ax = axes_mm(fig, LEFT, AX_BOTTOM, AXIS_W, AX_H)
    N.style_axis(ax)
    blue = N.ROLE["foundation"]

    ax.axvspan(ISSUE, DAYS, color=AFTER_ISSUE, lw=0, zorder=0)
    ax.axvline(ISSUE, color=F.INK, lw=N.LW["reference"], zorder=2)
    for lo, hi in (("q10", "q90"), ("q25", "q75")):
        ax.fill_between(
            target.t,
            target[f"{lo}_kwh"],
            target[f"{hi}_kwh"],
            color=blue,
            alpha=N.BAND_ALPHA,
            lw=0,
            zorder=1,
        )
    ax.plot(target.t, target.q50_kwh, color=blue, lw=N.LW["secondary"], ls=MEDIAN_DASH, zorder=3)
    ax.plot(shown.t, shown.observed_kwh, color=N.OBSERVED, lw=N.LW["secondary"], zorder=4)

    ax.set_xlim(0, DAYS)
    ax.set_ylim(0, 4)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_ylabel(N.LABELS["import_kwh"])
    ticks = [0, 0.5, 1, 1.5, ISSUE, 2, 2.5, 3]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["00:00", "12:00", "00:00", "12:00", "16:30", "00:00", "12:00", "24:00"])
    ax.set_xticks(np.arange(DAYS) + 0.5, minor=True)
    days = pd.date_range(T0, periods=DAYS)
    ax.set_xticklabels([f"{x:%A} {x.day} {x:%B}" for x in days], minor=True)
    ax.xaxis.remove_overlapping_locs = False  # the day names sit on the 12:00 positions
    ax.tick_params(axis="x", which="minor", length=0, pad=10.5)

    handles = [
        Line2D([], [], color=N.OBSERVED, lw=N.LW["secondary"]),
        Line2D([], [], color=blue, lw=N.LW["secondary"], ls=MEDIAN_DASH),
        Patch(facecolor=blue, alpha=1 - (1 - N.BAND_ALPHA) ** 2, lw=0),
        Patch(facecolor=blue, alpha=N.BAND_ALPHA, lw=0),
    ]
    labels = ["observed import", "forecast median", "central 50% interval", "central 80% interval"]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.2 / HEIGHT),
        bbox_transform=fig.transFigure,
        ncol=4,
        frameon=False,
    )

    data = shown.drop(columns=["t"]).assign(
        x_days_from_tuesday=shown.t.round(6), known_at_issue=shown.t < ISSUE
    )
    N.save(fig, NAME, data=data)


if __name__ == "__main__":
    main()
