"""Fig. 1d (float fig_framework): the forecasts compared and the information each receives.

Rows: the forecasts of the draft in its order and with its names (Supplementary Table of all
forecasts; group colours by role, ``_nature.ROLE``), plus the ridge regressions of the trust
comparison. Columns: the information levels of Table 2 (meter readings, calendar, typical
temperature, daily temperature). Filled: always used; open: added in a separate comparison.

Sources (Methods and Supplementary Methods):
- reference forecasts (latest reading, historical mean by weekday and half-hour, latest matching
  weekday and half-hour, weighted mean over eight weeks): meter readings only;
- seasonal ARIMA: meter readings; LEAR: weekday indicators and the bank holiday indicator;
  kernel density by day of week (holidays as the corresponding weekday) and with holidays as
  Sundays (calendar);
- ridge regressions (site, trust total and peak; trust comparison only): calendar and daily
  temperature forecasts;
- LightGBM: recent readings; plus time of day, weekday and holiday indicator; plus 52 weeks;
  the same refitted every 28 days. Both 52-week models were also compared with typical and with
  daily temperatures in addition to the calendar ("We repeated both temperature comparisons with
  LightGBM refitted every 28 days");
- pretrained models without estimation on NHS data: Chronos-2, Chronos-3 Base, Chronos-3 Large;
  Chronos-3 Large also with the calendar, and with the calendar plus typical or daily
  temperatures (one day ahead).
"""

import _framework as F
import pandas as pd
from _framework import N
from matplotlib.patches import Rectangle

NAME = "meta_framework_d"
COLUMNS = ["Meter\nreadings", "Calendar", "Typical\ntemperature", "Daily\ntemperature"]
COL_X = (53.0, 60.5, 68.0, 75.5)  # column centres (mm)
USED, ADDED = 2, 1
# (role, group label or None, [(row label, marks)]); a group without a label is a single row.
GROUPS = [
    ("rule", None, [("Four reference forecasts", (2, 0, 0, 0))]),
    (
        "statistical",
        "Statistical models",
        [
            ("Seasonal ARIMA", (2, 0, 0, 0)),
            ("Regression by half-hour (LEAR)", (2, 2, 0, 0)),
            ("Kernel density by day of week", (2, 0, 0, 0)),
            ("Kernel density with holidays as Sundays", (2, 2, 0, 0)),
            ("Ridge regression", (2, 2, 0, 2)),
        ],
    ),
    (
        "trained",
        "LightGBM fitted across sites",
        [
            ("Recent readings", (2, 0, 0, 0)),
            ("Recent readings and calendar", (2, 2, 0, 0)),
            ("Additional predictors from 52 weeks", (2, 2, 1, 1)),
            ("Same predictors, refitted every 28 days", (2, 2, 1, 1)),
        ],
    ),
    (
        "foundation",
        "Pretrained models",
        [
            ("Chronos-2", (2, 0, 0, 0)),
            ("Chronos-3 Base", (2, 0, 0, 0)),
            ("Chronos-3 Large", (2, 1, 1, 1)),
        ],
    ),
]
TOP = 47.0  # baseline of the column headings (mm)
PITCH = 2.65  # row pitch (mm)
GAP = 0.7  # extra space between groups (mm)


def mark(ax, x, y, colour, kind):
    if kind == USED:
        ax.plot(x, y, marker="o", ms=F.marker_size("o"), color=colour, mec="none", ls="none")
    elif kind == ADDED:
        ax.plot(
            x,
            y,
            marker="o",
            ms=F.marker_size("o"),
            mfc=N.OPEN_FACE,
            mec=colour,
            mew=N.OPEN_EDGE,
            ls="none",
        )


def main():
    fig, ax = F.canvas("half", F.ROW["bottom"])
    width = fig._nature_size[0]
    for x, head in zip(COL_X, COLUMNS, strict=True):
        F.text(ax, x, TOP, head, rotation=90, ha="center", va="bottom", linespacing=1.1)

    rows = []
    y = TOP - 2.2
    for role, label, members in GROUPS:
        colour = N.ROLE[role]
        lines = len(members) + (1 if label else 0)
        top, bottom = y + PITCH / 2, y - (lines - 1) * PITCH - PITCH / 2
        ax.add_patch(
            Rectangle(
                (0, bottom), width, top - bottom, fc=F.tint(colour, 0.12), ec="none", zorder=0
            )
        )
        ax.add_patch(Rectangle((0, bottom), 1.0, top - bottom, fc=colour, ec="none", zorder=1))
        if label:
            F.text(ax, 2.2, y, label, va="center")
            y -= PITCH
        for name, marks in members:
            F.text(ax, 3.6 if label else 2.2, y, name, va="center")
            for x, kind in zip(COL_X, marks, strict=True):
                mark(ax, x, y, colour, kind)
            rows.append(
                dict(
                    role=role,
                    group=label or name,
                    forecast=name,
                    **{
                        c.replace("\n", " "): {2: "used", 1: "added", 0: ""}[k]
                        for c, k in zip(COLUMNS, marks, strict=True)
                    },
                )
            )
            y -= PITCH
        y -= GAP

    assert y + GAP + PITCH / 2 >= 1.0, "rows overflow the panel"

    # Key, in the free corner above the row names.
    for k, (kind, words) in enumerate(((USED, "used"), (ADDED, "added in a separate comparison"))):
        ky = TOP + 8.0 - k * 3.0
        mark(ax, 2.2, ky, F.INK, kind)
        F.text(ax, 3.8, ky, words, va="center")
    N.save(fig, NAME, data=pd.DataFrame(rows))


if __name__ == "__main__":
    main()
