"""Fig. 1c (float fig_framework): one forecast, issued at 16:30 local time, on real data.

Data: ``figures/fig2a_fan_data.csv`` (frozen; the anonymous example inpatient site and week of
the accuracy figure; no site index is written). Shown: the meter readings from Monday 6 October
2025 to the issue at 16:30 on Wednesday 8 October (black), the later readings (black, dotted;
not available at issue) and the forecast for Thursday 9 October issued at that time (lead of one
day; Chronos-3 Large: median and central 50% and 80% intervals). The first target half-hour
begins 7.5 hours after issue (Methods, "Forecast dates and meter history").

Right of the data:
- the 13 quantile levels of every forecast (0.05 to 0.95; Methods, "Assessment of forecast
  accuracy") on a probability scale, shaded like the fan (0.10 to 0.90 and 0.25 to 0.75) with the
  median line, so that the bands of the data read as quantiles;
- the target dates 1, 2, 7 and 14 days after the date of issue (day 0), with the issue at 16:30.
"""

import _framework as F
import numpy as np
import pandas as pd
from _framework import N
from matplotlib.patches import Rectangle

NAME = "meta_framework_c"
ISSUE = 2 + F.ISSUE_HOUR / 24  # Wednesday 16:30, in days from Monday 6 October
TARGET = (3.0, 4.0)  # Thursday: the forecast issued on Wednesday at 16:30
WINDOW = (0.0, 4.0)  # Monday 00:00 to Friday 00:00
AX = dict(x=F.GRID_X, y=9.6, w=82.0, h=28.4)  # data axes (mm)
YMAX = 4.8
LADDER = dict(x=113.5, w=1.8)  # quantile scale (mm); vertical extent set from the axes
LEADS = (1, 2, 7, 14)
STRIP = dict(x=127.0, w=39.0, h=3.2)  # target dates, days 0 to 14 (mm)


def main():
    d = pd.read_csv(F.FROZEN / "fig2a_fan_data.csv").sort_values(["date", "slot"])
    t = d.x_days_from_monday.to_numpy()
    obs = d.observed_kwh.to_numpy()
    days = pd.to_datetime(d.date.unique())
    target = (t > TARGET[0]) & (t < TARGET[1])

    fig, canvas = F.canvas("full", F.ROW["task"])
    ax = F.axes_mm(fig, **AX)
    N.style_axis(ax)
    blue = N.ROLE["foundation"]
    lw = N.LW["secondary"]
    for lo, hi in (("q10", "q90"), ("q25", "q75")):
        ax.fill_between(
            t[target],
            d[f"{lo}_kwh"][target],
            d[f"{hi}_kwh"][target],
            color=blue,
            alpha=N.BAND_ALPHA,
            lw=0,
            zorder=1,
        )
    ax.plot(t[target], d.q50_kwh[target], color=blue, lw=lw, zorder=2)
    known = (t <= ISSUE) & (t >= WINDOW[0])
    ax.plot(t[known], obs[known], color=N.OBSERVED, lw=lw, zorder=3)
    later = np.flatnonzero((t > ISSUE) & (t < WINDOW[1]))
    later = np.r_[later[0] - 1, later]  # join the dotted line to the last known reading
    ax.plot(
        t[later], obs[later], color=N.OBSERVED, lw=N.LW["reference"], ls=(0, (1, 1.2)), zorder=3
    )

    N.reference(ax, x=ISSUE)
    ax.set_xlim(*WINDOW)
    ax.set_ylim(0, YMAX)
    ax.set_yticks([0, 2, 4])
    ax.set_xticks(np.arange(WINDOW[0], WINDOW[1] + 1))
    ax.set_xticklabels([])
    ax.set_xticks(np.arange(WINDOW[0], WINDOW[1]) + 0.5, minor=True)
    ax.set_xticklabels([f"{x:%a} {x.day} {x:%b}" for x in days[: int(WINDOW[1])]], minor=True)
    ax.tick_params(axis="x", which="minor", length=0)
    ax.set_xlabel(N.LABELS["local_time"])
    ax.set_ylabel(N.LABELS["import_kwh"])

    top = YMAX - 0.2
    F.text(ax, 1.25, top, "Meter history", ha="center", va="top")
    F.text(ax, ISSUE - 0.04, top, "Issue, 16:30", ha="right", va="top")
    yb = top - 0.45
    ax.plot(
        [TARGET[0], TARGET[0], TARGET[1], TARGET[1]],
        [yb - 0.2, yb, yb, yb - 0.2],
        color=F.INK,
        lw=N.LW["reference"],
        clip_on=False,
    )
    F.text(ax, sum(TARGET) / 2, yb + 0.12, "Target date, 48 half-hours", ha="center", va="bottom")
    ax.annotate(
        "",
        xy=(TARGET[0], 0.42),
        xytext=(ISSUE, 0.42),
        arrowprops=dict(
            arrowstyle="<->",
            lw=N.LW["reference"],
            color=F.INK,
            shrinkA=0,
            shrinkB=0,
            mutation_scale=5,
        ),
    )
    F.text(ax, TARGET[0] + 0.03, 0.42, "7.5 h", ha="left", va="center")

    # Quantile levels on a probability scale, shaded like the fan.
    p0, p1 = AX["y"] + 2.0, AX["y"] + AX["h"] - 7.0
    y_of = lambda p: p0 + p * (p1 - p0)  # noqa: E731
    x0 = LADDER["x"] - LADDER["w"] / 2
    canvas.add_patch(Rectangle((x0, p0), LADDER["w"], p1 - p0, fc="white", **F.OUTLINE, zorder=1))
    for lo, hi in ((0.10, 0.90), (0.25, 0.75)):
        canvas.add_patch(
            Rectangle(
                (x0, y_of(lo)),
                LADDER["w"],
                y_of(hi) - y_of(lo),
                fc=blue,
                alpha=N.BAND_ALPHA,
                ec="none",
                zorder=2,
            )
        )
    canvas.plot([x0, x0 + LADDER["w"]], [y_of(0.5)] * 2, color=blue, lw=lw, zorder=3)
    for p in F.LEVELS:
        canvas.plot(
            [x0 + LADDER["w"], x0 + LADDER["w"] + 1.0],
            [y_of(p)] * 2,
            color=F.INK,
            lw=N.LW["reference"],
            solid_capstyle="butt",
            zorder=3,
        )
    for p in (0.05, 0.5, 0.95):
        F.text(canvas, x0 + LADDER["w"] + 1.6, y_of(p), f"{p:.2f}", va="center")
    F.text(canvas, LADDER["x"] + 1.5, p1 + 2.0, "13 quantiles", ha="center", va="bottom")

    # Target dates: day 0 is the date of issue.
    cell = STRIP["w"] / 15
    ys = AX["y"] + AX["h"] / 2 - STRIP["h"] / 2
    light = F.tint(N.SECONDARY, 0.45)
    for k in range(15):
        x = STRIP["x"] + k * cell
        is_target = k in LEADS
        canvas.add_patch(
            Rectangle(
                (x, ys),
                cell,
                STRIP["h"],
                fc=F.tint(blue, 0.8) if is_target else "white",
                ec="white" if is_target else light,
                lw=N.LW["reference"] * 0.8,
                zorder=2 if is_target else 1,
            )
        )
        if is_target:
            F.text(canvas, x + cell / 2, ys - 0.9, f"{k}", ha="center", va="top")
    xi = STRIP["x"] + cell * F.ISSUE_HOUR / 24  # 16:30 on the date of issue
    canvas.plot(
        [xi, xi],
        [ys - 0.7, ys + STRIP["h"] + 0.7],
        color=F.INK,
        lw=N.LW["secondary"],
        solid_capstyle="butt",
        zorder=3,
    )
    F.text(canvas, xi, ys + STRIP["h"] + 1.1, "Issue", ha="center", va="bottom")
    F.text(
        canvas,
        STRIP["x"] + STRIP["w"] / 2,
        ys - 4.6,
        N.LABELS["lead"],
        ha="center",
        va="top",
        size=F.LABEL,
    )

    data = d.loc[(t >= WINDOW[0]) & (t < WINDOW[1])].drop(columns=["site"])
    x = data.x_days_from_monday
    data = data.assign(known_at_issue=x <= ISSUE, forecast_shown=(x > TARGET[0]) & (x < TARGET[1]))
    N.save(fig, NAME, data=data)


if __name__ == "__main__":
    main()
