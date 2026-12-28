"""Fig. 1b: which information overlaps in time, on one date axis.

Rows (top to bottom):
- meter readings, 7 December 2022 to 8 May 2026 (``cohort.json``), split into earlier history
  (to 31 May 2023, outlined), estimation for fitted methods (1 June 2023 to 30 March 2025),
  validation (1 April to 30 May 2025) and testing (1 June 2025 to 8 May 2026), the target windows
  of ``support.csv`` (asserted); the one-day gaps after 30 March and 30 May 2025 are kept;
- daily visit estimates, 2024 only (ends five months before testing starts);
- the 29 weekday bank holidays analysed: 22 from 2 January 2023 to 26 May 2025 and seven in the
  test period (project calendar, asserted).
The examples in c (20 May to 2 June 2024) and d (forecast for 9 October 2025) are marked above
the readings at their dates by the letters of those panels. The three bars of model histories in
the earlier panel are gone (brief).
"""

import json

import pandas as pd
from _fig1 import HALF, PROFILES, TOP_ROW, F, N, bank_holidays, figure
from matplotlib.patches import Rectangle

NAME = "fig1b_dates"
START, END = pd.Timestamp("2022-12-01"), pd.Timestamp("2026-06-01")  # axis limits
RIGHT = 79.0  # right end of the date axis (mm)
RECORD = ("2022-12-07", "2026-05-08")
PERIODS = [  # (label, first day, last day, colour key, label inside the bar)
    ("history", "2022-12-07", "2023-05-31", None, False),
    ("estimation", "2023-06-01", "2025-03-30", "training", True),
    ("validation", "2025-04-01", "2025-05-30", "validation", False),
    ("test", "2025-06-01", "2026-05-08", "test", True),
]
VISITS = ("2024-01-01", "2024-12-31")
EXAMPLES = [("c", "2024-05-20", "2024-06-02"), ("d", "2025-10-09", "2025-10-09")]
Y = {"readings": 19.2, "visits": 12.2, "holidays": 7.4, "years": 1.6}
BAR = 3.0  # readings bar (mm)
VBAR = 1.5  # visits bar (mm)
DAY = pd.Timedelta(1, unit="D")


def x_of(t) -> float:
    t = pd.Timestamp(t)
    return F.GRID_X + (t - START) / (END - START) * (RIGHT - F.GRID_X)


def checks():
    cohort = json.loads((PROFILES / "cohort.json").read_text())
    assert (cohort["first_metered"], cohort["last_metered"]) == RECORD
    support = pd.read_csv(PROFILES / "support.csv")
    for period, key in (("train", "estimation"), ("validation", "validation"), ("test", "test")):
        s = support.loc[support.period.eq(period)]
        first, last = next((a, b) for lab, a, b, _, _ in PERIODS if lab == key)
        assert s.start.eq(first).all() and s.end.eq(last).all(), period
    days = bank_holidays()
    early = days[(days >= "2023-01-02") & (days <= "2025-05-26")]
    test = days[(days >= "2025-06-01") & (days <= "2026-05-08")]
    assert len(early) == 22 and len(test) == 7, (len(early), len(test))
    return early.append(test)


def main():
    holidays = checks()
    fig = figure(HALF, TOP_ROW)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, HALF)
    ax.set_ylim(0, TOP_ROW)
    ax.axis("off")
    rows = []

    # Year rules and labels.
    for year in range(2023, 2027):
        t = pd.Timestamp(f"{year}-01-01")
        ax.plot(
            [x_of(t)] * 2,
            [Y["years"] + 1.6, Y["readings"] + BAR / 2],
            color=F.LIGHT_RULE,
            lw=N.GRID["linewidth"],
            zorder=0,
        )
        F.text(ax, x_of(t), Y["years"], str(year), ha="center", va="center")

    # Meter readings by period (end of each bar = end of its last day).
    y0 = Y["readings"] - BAR / 2
    for label, a, b, key, inside in PERIODS:
        x0, x1 = x_of(a), x_of(pd.Timestamp(b) + DAY)
        face = "white" if key is None else N.PERIOD[key]
        edge = F.OUTLINE if key is None else dict(ec="none")
        ax.add_patch(Rectangle((x0, y0), x1 - x0, BAR, fc=face, zorder=2, **edge))
        if inside:
            F.text(ax, (x0 + x1) / 2, Y["readings"], label, ha="center", va="center", color="white")
        else:
            F.text(ax, (x0 + x1) / 2, y0 + BAR + 0.6, label, ha="center", va="bottom")
        rows.append(dict(row="meter readings", label=label, first=a, last=b))
    F.text(ax, 0, Y["readings"], "Meter readings", va="center")

    # Daily visit estimates (2024).
    x0, x1 = x_of(VISITS[0]), x_of(pd.Timestamp(VISITS[1]) + DAY)
    ax.add_patch(
        Rectangle((x0, Y["visits"] - VBAR / 2), x1 - x0, VBAR, fc=N.VISITS, ec="none", zorder=2)
    )
    F.text(ax, 0, Y["visits"], "Daily visits", va="center")
    rows.append(dict(row="daily visits", label="2024", first=VISITS[0], last=VISITS[1]))

    # Bank holidays analysed.
    for d in holidays:
        ax.plot(
            [x_of(d + DAY / 2)] * 2,
            [Y["holidays"] - 1.2, Y["holidays"] + 1.2],
            color=F.INK,
            lw=N.LW["reference"],
            solid_capstyle="butt",
            zorder=2,
        )
        rows.append(dict(row="bank holiday", label="", first=str(d.date()), last=str(d.date())))
    F.text(ax, 0, Y["holidays"], "Bank holidays", va="center")

    # Examples shown in c and d, at their dates above the readings.
    for letter, a, b in EXAMPLES:
        xm = (x_of(a) + x_of(pd.Timestamp(b) + DAY)) / 2
        top = y0 + BAR
        ax.plot(
            [xm, xm],
            [top, top + 1.0],
            color=F.INK,
            lw=N.LW["reference"],
            solid_capstyle="butt",
            zorder=3,
        )
        F.text(ax, xm, top + 1.2, letter, ha="center", va="bottom")
        rows.append(dict(row="example", label=letter, first=a, last=b))

    N.save(fig, NAME, data=pd.DataFrame(rows))


if __name__ == "__main__":
    main()
