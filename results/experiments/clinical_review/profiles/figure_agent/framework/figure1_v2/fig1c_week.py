"""Fig. 1c: one real forecast, seven days, from one issue.

Data: ``data/example_week.csv`` (written by ``example_week.py`` from the private cache; anonymous).
Chronos-3 Large with the site's meter history alone, issued 16:30 local time on Monday
6 October 2025 for Tuesday 7 to Monday 13 October (336 half-hours, one forecast origin).

- Observations: one black line from Saturday 00:00 through Monday 13 October, drawn at the middle
  of each half-hour; readings after the issue (the 7.5 hours to midnight and the seven target
  days) sit on a light grey background. The issue is a vertical rule at 16:30.
- Forecast: median (blue dashed) and central 50 % and 80 % bands from the 25th/75th and 10th/90th
  of 103 native quantile levels; nothing is drawn in the 7.5 hours before midnight (no forecast
  retained there).
- Top axis: hours after issue, 0 to 168 at the 16:30 instants (lead 168 h is 16:30 on Monday 13,
  not the final midnight). Bottom axis: dates.
- Right: the quantile key of the original panel on a continuous scale (no tick per level), with
  the median line; and a key line for the observed readings.
"""

import numpy as np
import pandas as pd
from _layout import AFTER_ISSUE, DATA, FULL, F, N, axes_mm, canvas, figure
from matplotlib.patches import Rectangle

NAME = "fig1c_week"
HEIGHT = 47.0
AX = dict(x=13.0, y=7.0, w=126.0, h=30.0)  # data axes (mm)
T0 = pd.Timestamp("2025-10-04")  # Saturday 00:00
DAYS = 10  # to Tuesday 14 October 00:00
ISSUE = pd.Timestamp("2025-10-06 16:30")
MEDIAN_DASH = (0, (3.2, 1.6))
KEY = dict(x=146.0, w=2.2)  # quantile key (mm); vertical extent from the axes
YMAX = 4.5


def days_since_t0(ts):
    return (pd.to_datetime(ts) - T0) / pd.Timedelta(1, unit="D")


def main():
    d = pd.read_csv(DATA / "example_week.csv")
    assert len(d) == 129 + 15 + 336 and d.role.value_counts().to_dict() == {
        "target": 336,
        "history": 129,
        "gap": 15,
    }
    d["t"] = days_since_t0(d.start_local) + 1 / 96  # middle of each half-hour
    t = d[d.role.eq("target")]
    issue = days_since_t0(ISSUE)
    assert d.loc[d.role.eq("history"), "t"].max() < issue < d.loc[d.role.eq("gap"), "t"].min()
    assert np.isfinite(d.observed_kwh).all() and d.observed_kwh.max() < YMAX

    fig = figure(FULL, HEIGHT)
    cv = canvas(fig)
    ax = axes_mm(fig, **AX)
    N.style_axis(ax)
    blue = N.ROLE["foundation"]
    lw = N.LW["secondary"]
    ax.axvspan(issue, DAYS, color=AFTER_ISSUE, lw=0, zorder=0)
    ax.axvline(issue, color=F.INK, lw=N.LW["reference"], zorder=2)
    for lo, hi in (("q10", "q90"), ("q25", "q75")):
        ax.fill_between(
            t.t, t[f"{lo}_kwh"], t[f"{hi}_kwh"], color=blue, alpha=N.BAND_ALPHA, lw=0, zorder=1
        )
    ax.plot(t.t, t.q50_kwh, color=blue, lw=lw, ls=MEDIAN_DASH, zorder=3)
    ax.plot(d.t, d.observed_kwh, color=N.OBSERVED, lw=N.LW["reference"] * 1.3, zorder=4)

    ax.set_xlim(0, DAYS)
    ax.set_ylim(0, YMAX)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_ylabel("Grid demand (kWh per half-hour)")
    ax.set_xticks(np.arange(DAYS + 1))
    ax.set_xticklabels([])
    ax.set_xticks(np.arange(DAYS) + 0.5, minor=True)
    days = pd.date_range(T0, periods=DAYS)
    ax.set_xticklabels(
        [f"{x:%a} {x.day}" + (f" {x:%b}" if k == 0 else "") for k, x in enumerate(days)], minor=True
    )
    ax.tick_params(axis="x", which="minor", length=0)

    top = ax.secondary_xaxis("top")
    leads = np.arange(0, 169, 24)
    top.set_xticks(issue + leads / 24)
    top.set_xticklabels([str(h) for h in leads])
    top.set_xlabel("Hours after issue", labelpad=2.0)
    top.spines["top"].set_visible(False)
    top.tick_params(axis="x", length=N.TICK_LENGTH, width=N.LW["tick"])

    # Quantile key: continuous scale of quantile levels, shaded like the fan, median dashed.
    p0, p1 = AX["y"] + 6.0, AX["y"] + AX["h"]
    y_of = lambda p: p0 + p * (p1 - p0)  # noqa: E731
    x0 = KEY["x"]
    cv.add_patch(Rectangle((x0, p0), KEY["w"], p1 - p0, fc="white", **F.OUTLINE, zorder=1))
    for lo, hi in ((0.10, 0.90), (0.25, 0.75)):
        cv.add_patch(
            Rectangle(
                (x0, y_of(lo)),
                KEY["w"],
                y_of(hi) - y_of(lo),
                fc=blue,
                alpha=N.BAND_ALPHA,
                ec="none",
                zorder=2,
            )
        )
    cv.plot([x0, x0 + KEY["w"]], [y_of(0.5)] * 2, color=blue, lw=lw, ls=MEDIAN_DASH, zorder=3)
    for p in (0.10, 0.25, 0.50, 0.75, 0.90):
        cv.plot(
            [x0 + KEY["w"], x0 + KEY["w"] + 0.8],
            [y_of(p)] * 2,
            color=F.INK,
            lw=N.LW["tick"],
            zorder=3,
        )
        F.text(cv, x0 + KEY["w"] + 1.3, y_of(p), f"{round(100 * p)}", va="center")
    F.text(cv, x0 + KEY["w"] + 7.2, (p0 + p1) / 2, N.LABELS["quantile_level"], size=F.LABEL,
           rotation=90, ha="center", va="center")  # fmt: skip
    yk = AX["y"] + 1.8
    cv.plot([x0 - 1.2, x0 + 3.4], [yk, yk], color=N.OBSERVED, lw=N.LW["reference"] * 1.3)
    F.text(cv, x0 + 4.4, yk, "observed", va="center")

    out = d.drop(columns=["t"]).assign(
        x_days_from_saturday=d.t.round(6), revealed_after_issue=d.t > issue
    )
    N.save(fig, NAME, data=out)
    tt = t.assign(day=t.start_local.str[:10])
    print("inside 80% by day:", tt.groupby("day").inside_80.sum().astype(int).tolist(), "of 48")


if __name__ == "__main__":
    main()
