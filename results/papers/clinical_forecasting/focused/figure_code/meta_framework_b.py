"""Fig. 1b (float fig_framework): calendar of the record and of the forecast design.

Rows on one calendar axis (December 2022 to May 2026):
- meter readings from 7 December 2022 to 8 May 2026 (Results), with the estimation period
  (1 June 2023 to 30 March 2025), validation (1 April to 30 May 2025) and test period (1 June 2025
  to 8 May 2026; Methods, "Forecast dates and meter history"), in the period colours of the
  coverage figure (``_nature.PERIOD``); readings before June 2023 serve as history only;
- the 29 weekday bank holidays analysed: 22 from 2 January 2023 to 26 May 2025 and seven in the
  test period (Methods, "Calendar and temperature forecasts"), from the project's England and
  Wales calendar (``sense_energy.experiments.features._holiday_set``, read only); the counts are
  asserted;
- the histories read by the pretrained models, 672, 8,192 and 32,768 half-hours (Methods,
  "Forecasts for comparison"), drawn ending at the forecast of panel c (issued 16:30 on
  8 October 2025), in the colour of the pretrained models.
"""

import _framework as F
import pandas as pd
from _framework import N
from matplotlib.patches import Rectangle

NAME = "meta_framework_b"
START, END = pd.Timestamp("2022-12-01"), pd.Timestamp("2026-06-01")  # axis limits
RIGHT = 79.0  # right end of the calendar (mm)
RECORD = (pd.Timestamp("2022-12-07"), pd.Timestamp("2026-05-09"))  # end exclusive
PERIODS = [  # (label, first day, day after the last, colour key)
    ("estimation", "2023-06-01", "2025-03-31", "training"),
    ("validation", "2025-04-01", "2025-05-31", "validation"),
    ("test", "2025-06-01", "2026-05-09", "test"),
]
ISSUE = pd.Timestamp("2025-10-08 16:30")  # the forecast shown in c
HISTORIES = (32768, 8192, 672)  # half-hours, longest first (top to bottom)
Y = {"readings": 28.4, "holidays": 19.6, "history": (13.9, 11.7, 9.5), "years": 4.2}
BAR = 3.2  # height of the readings bar (mm)
HBAR = 1.4  # height of the history bars (mm)


def x_of(t) -> float:
    t = pd.Timestamp(t)
    return F.GRID_X + (t - START) / (END - START) * (RIGHT - F.GRID_X)


def holidays() -> pd.DatetimeIndex:
    from sense_energy.experiments.features import _holiday_set

    days = pd.DatetimeIndex(sorted(pd.to_datetime(list(_holiday_set(range(2022, 2027))))))
    days = days[days.dayofweek < 5]
    early = days[(days >= "2023-01-02") & (days <= "2025-05-26")]
    test = days[(days >= "2025-06-01") & (days <= "2026-05-08")]
    assert len(early) == 22 and len(test) == 7, (len(early), len(test))
    return early.append(test)


def main():
    fig, ax = F.canvas("half", F.ROW["top"])
    rows = []

    # Light year rules behind the rows.
    years = [pd.Timestamp(f"{y}-01-01") for y in range(2023, 2027)]
    for t in years:
        ax.plot(
            [x_of(t)] * 2,
            [Y["years"] + 2.0, Y["readings"] + BAR / 2],
            color=F.LIGHT_RULE,
            lw=N.GRID["linewidth"],
            zorder=0,
        )
        F.text(ax, x_of(t), Y["years"], f"{t.year}", ha="center", va="center")

    # Readings: history only, then estimation, validation and test.
    y0 = Y["readings"] - BAR / 2
    ax.add_patch(
        Rectangle(
            (x_of(RECORD[0]), y0),
            x_of(PERIODS[0][1]) - x_of(RECORD[0]),
            BAR,
            fc="white",
            **F.OUTLINE,
            zorder=2,
        )
    )
    for label, a, b, key in PERIODS:
        x0, x1 = x_of(a), x_of(b)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, BAR, fc=N.PERIOD[key], ec="none", zorder=2))
        rows.append(dict(row="readings", label=label, start=a, end_exclusive=b))
        if label == "validation":
            F.text(
                ax, (x0 + x1) / 2, Y["readings"] + BAR / 2 + 0.5, label, ha="center", va="bottom"
            )
        else:
            F.text(ax, (x0 + x1) / 2, Y["readings"], label, ha="center", va="center", color="white")
    rows.append(
        dict(
            row="readings",
            label="record",
            start=str(RECORD[0].date()),
            end_exclusive=str(RECORD[1].date()),
        )
    )
    mask = dict(fc="white", ec="none", pad=0.4)  # hides the year rules behind the dates
    F.text(ax, x_of(RECORD[0]), y0 - 0.5, "7 Dec 2022", ha="left", va="top", bbox=mask)
    F.text(ax, x_of(RECORD[1]), y0 - 0.5, "8 May 2026", ha="right", va="top", bbox=mask)
    F.text(ax, 0, Y["readings"], "Meter readings", va="center")

    # Bank holidays.
    for d in holidays():
        ax.plot(
            [x_of(d)] * 2,
            [Y["holidays"] - 1.3, Y["holidays"] + 1.3],
            color=F.INK,
            lw=N.LW["reference"],
            solid_capstyle="butt",
            zorder=2,
        )
        rows.append(dict(row="bank holiday", label="", start=str(d.date()), end_exclusive=""))
    F.text(ax, 0, Y["holidays"], "Bank holidays", va="center")

    # Histories read by the pretrained models, ending at the issue of panel c.
    blue = N.ROLE["foundation"]
    for n, y in zip(HISTORIES, Y["history"], strict=True):
        first = ISSUE - pd.to_timedelta(30 * int(n), unit="min")
        x0, x1 = x_of(first), x_of(ISSUE)
        ax.add_patch(Rectangle((x0, y - HBAR / 2), x1 - x0, HBAR, fc=blue, ec="none", zorder=2))
        F.text(ax, x0 - 0.8, y, f"{n:,}", ha="right", va="center")
        rows.append(
            dict(row="history", label=f"{n} half-hours", start=str(first), end_exclusive=str(ISSUE))
        )
    F.text(ax, 0, Y["history"][1], "History (half-hours)", va="center")

    N.save(fig, NAME, data=pd.DataFrame(rows))


if __name__ == "__main__":
    main()
