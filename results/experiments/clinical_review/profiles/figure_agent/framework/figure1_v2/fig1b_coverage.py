"""Fig. 1b: the sources on one calendar, each row aligned with its inventory row in a.

Proportional date axis, December 2022 to June 2026, years at the top. Beside the site symbols of
a, a band divides the meter record into periods: initial history to 31 May 2023 (outlined),
estimation 1 Jun 2023-30 Mar 2025, validation 1 Apr-30 May 2025, test 1 Jun 2025-8 May 2026
(support.csv, asserted; one-day gaps after 30 Mar and 30 May kept). Rows (``ROW_Y``), aligned with
the inventory of a:
1. Electricity demand from the grid: 7 Dec 2022-8 May 2026 (cohort.json).
2. Buildings and energy systems: the three financial years described by the ERIC returns,
   Apr 2023-Mar 2024, Apr 2024-Mar 2025, Apr 2025-Mar 2026, as adjacent bars (periods described,
   not release dates: 19 Dec 2024, 16 Oct 2025 and 15 Oct 2026, from estate_coverage.csv).
3. Calendar variables: the full record, with ticks for the 22 earlier and 7 test weekday bank
   holidays analysed (project calendar, asserted).
4. Weather forecasts: TIGGE control and perturbed forecasts, all fields, runs from 1 Dec 2022 to
   31 May 2026 complete for the 77 sites (weather_fields.csv). A thinner bar below marks the
   shorter archive of downward solar irradiance from the IFS open-data ensemble, first 00 UTC run
   6 Mar 2024 (every 00 UTC run date present to 31 May 2026; 21 runs incomplete for some site,
   member or step: no date gaps to draw).
5. Visitation data: 1 Jan-31 Dec 2024 only, labelled "2024 footfall"; ends before testing.
The previous proof's pointers to panels are removed. Coverage is the observation or forecast
period; it does not mean every site reported in every interval.
"""

import json

import pandas as pd
from _layout import HALF, PROFILES, ROW_Y, SOURCE_BAR, TOP_H, F, N, bank_holidays, canvas, figure
from matplotlib.patches import Rectangle

NAME = "fig1b_coverage"
START, END = pd.Timestamp("2022-12-01"), pd.Timestamp("2026-06-01")
X_LEFT, X_RIGHT = 2.0, 79.0  # date axis (mm)
DAY = pd.Timedelta(1, unit="D")
MAIN_BAR, BAR, THIN = 4.0, 1.6, 0.7  # bar heights (mm)
YEARS_Y = TOP_H - 6.5  # year labels
BAND_Y = TOP_H - 16.0  # centre of the period band
METERED = ("2022-12-07", "2026-05-08")
PERIODS = [  # (label, first, last, colour key or None, label inside)
    ("history", "2022-12-07", "2023-05-31", None, False),
    ("estimation", "2023-06-01", "2025-03-30", "training", True),
    ("validation", "2025-04-01", "2025-05-30", "validation", False),
    ("test", "2025-06-01", "2026-05-08", "test", True),
]
YEARS_ERIC = [
    ("2023-04-01", "2024-03-31"),
    ("2024-04-01", "2025-03-31"),
    ("2025-04-01", "2026-03-31"),
]
WEATHER = ("2022-12-01", "2026-05-31")
SOLAR = ("2024-03-06", "2026-05-31")
VISITS = ("2024-01-01", "2024-12-31")


def x_of(t) -> float:
    return X_LEFT + (pd.Timestamp(t) - START) / (END - START) * (X_RIGHT - X_LEFT)


def span(t0, t1):
    """x and width of a bar from the start of day t0 to the end of day t1."""
    a, b = x_of(t0), x_of(pd.Timestamp(t1) + DAY)
    return a, b - a


def checks():
    cohort = json.loads((PROFILES / "cohort.json").read_text())
    assert (cohort["first_metered"], cohort["last_metered"]) == METERED
    support = pd.read_csv(PROFILES / "support.csv")
    for period, key in (("train", "estimation"), ("validation", "validation"), ("test", "test")):
        first, last = next((a, b) for lab, a, b, _, _ in PERIODS if lab == key)
        s = support.loc[support.period.eq(period)]
        assert s.start.eq(first).all() and s.end.eq(last).all(), period
    eric = pd.read_csv(PROFILES / "estate_coverage.csv").query("group == 'all'")
    assert eric.year.tolist() == ["2023/24", "2024/25", "2025/26"]
    assert eric.release.tolist() == ["2024-12-19", "2025-10-16", "2026-10-15"]
    w = pd.read_csv(PROFILES / "weather_fields.csv")
    tigge = w[w["product"].str.startswith("TIGGE") & w.cycle_utc.eq(0)]
    assert (
        tigge.first_any.str.startswith(WEATHER[0]).all()
        and tigge.last_any.str.startswith(WEATHER[1]).all()
    )
    assert (tigge.runs_any == tigge.runs_any.max()).all()
    solar = w[
        w["product"].eq("IFS Open Data perturbed")
        & w.field.eq("downward_solar")
        & w.cycle_utc.eq(0)
    ].iloc[0]
    assert solar.first_any.startswith(SOLAR[0]) and solar.last_any.startswith(SOLAR[1])
    days = (pd.Timestamp(SOLAR[1]) - pd.Timestamp(SOLAR[0])).days + 1
    assert solar.runs_any == days, "a missing 00 UTC run date would need a gap in the bar"
    return eric


def bar(ax, x, w, y, h, **kw):
    ax.add_patch(Rectangle((x, y - h / 2), w, h, zorder=2, **kw))


def main():
    checks()
    early, test = bank_holidays()
    fig = figure(HALF, TOP_H)
    ax = canvas(fig)
    rows = []

    bottom = ROW_Y[-1] - 2.0
    for year in range(2023, 2027):
        x = x_of(f"{year}-01-01")
        ax.plot(
            [x, x], [bottom, YEARS_Y - 1.4], color=F.LIGHT_RULE, lw=N.GRID["linewidth"], zorder=0
        )
        F.text(ax, x, YEARS_Y, str(year), ha="center", va="center")

    # Periods of the meter record.
    y = BAND_Y
    for label, a, b, key, inside in PERIODS:
        x, w = span(a, b)
        if key is None:
            bar(ax, x, w, y, MAIN_BAR, fc="white", **F.OUTLINE)
        else:
            bar(ax, x, w, y, MAIN_BAR, fc=N.PERIOD[key], ec="none")
        if inside:
            F.text(ax, x + w / 2, y, label, ha="center", va="center", color="white")
        else:
            F.text(ax, x + w / 2, y + MAIN_BAR / 2 + 0.5, label, ha="center", va="bottom")
        rows.append(dict(row=0, source="periods", segment=label, first=a, last=b))

    # 1. Electricity demand from the grid.
    y = ROW_Y[0]
    x, w = span(*METERED)
    bar(ax, x, w, y, BAR, fc=SOURCE_BAR, ec="none")
    rows.append(
        dict(
            row=1,
            source="grid demand",
            segment="half-hourly readings",
            first=METERED[0],
            last=METERED[1],
        )
    )

    # 2. Buildings and energy systems: three adjacent financial years.
    y = ROW_Y[1]
    for a, b in YEARS_ERIC:
        x, w = span(a, b)
        bar(ax, x, w - 0.25, y, BAR, fc=SOURCE_BAR, ec="none")
        rows.append(
            dict(row=2, source="estates returns", segment="financial year", first=a, last=b)
        )

    # 3. Calendar variables: the record, with the bank holidays analysed.
    y = ROW_Y[2]
    x, w = span(*METERED)
    bar(ax, x, w, y, THIN, fc=SOURCE_BAR, ec="none")
    for d in early.append(test):
        xd = x_of(d + DAY / 2)
        ax.plot(
            [xd, xd],
            [y - 1.2, y + 1.2],
            color=F.INK,
            lw=N.LW["reference"],
            solid_capstyle="butt",
            zorder=3,
        )
        rows.append(
            dict(
                row=3,
                source="calendar",
                segment="bank holiday",
                first=str(d.date()),
                last=str(d.date()),
            )
        )

    # 4. Weather forecasts, with the shorter downward-solar archive beneath.
    y = ROW_Y[3]
    x, w = span(*WEATHER)
    w = min(w, X_RIGHT - x)
    bar(ax, x, w, y + 0.45, BAR * 0.8, fc=SOURCE_BAR, ec="none")
    x, w = span(*SOLAR)
    w = min(w, X_RIGHT - x)
    bar(ax, x, w, y - 0.85, THIN, fc=SOURCE_BAR, ec="none")
    rows.append(
        dict(
            row=4,
            source="weather forecasts",
            segment="TIGGE, all fields",
            first=WEATHER[0],
            last=WEATHER[1],
        )
    )
    rows.append(
        dict(
            row=4,
            source="weather forecasts",
            segment="IFS downward solar",
            first=SOLAR[0],
            last=SOLAR[1],
        )
    )

    # 5. Visitation data, 2024 only.
    y = ROW_Y[4]
    x, w = span(*VISITS)
    bar(ax, x, w, y, BAR, fc=N.VISITS, ec="none")
    F.text(ax, x + w + 1.0, y, "2024 footfall", va="center")
    rows.append(
        dict(row=5, source="visitation", segment="2024 footfall", first=VISITS[0], last=VISITS[1])
    )

    N.save(fig, NAME, data=pd.DataFrame(rows))


if __name__ == "__main__":
    main()
