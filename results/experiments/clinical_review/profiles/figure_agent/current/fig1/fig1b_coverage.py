"""Fig. 1b: the time split, and one labelled coverage line per input.

Requested by Nicolas on 22 December 2026: the inputs move here from a (no text inventory there).
Proportional date axis, December 2022 to June 2026, year ticks at the top. All dates come from the
brief's tables in ``../data`` and are asserted here.

- Period band (``fig1_periods.csv``, main cohort): earlier meter history 7 Dec 2022-31 May 2023
  (outlined), estimation 1 Jun 2023-30 Jan 2025, validation 1 Feb-30 Mar 2025, test
  1 Apr 2025-8 May 2026. The one-day buffers of 31 January and 31 March are left as gaps.
- One line per input, its name and variables above it (``fig1_coverage.csv``, ``fig1_holidays.csv``):
  1. grid demand, 7 Dec 2022-8 May 2026;
  2. buildings and energy systems, three adjacent financial years Apr 2023-Mar 2026 (release
     dates recorded in the table, not drawn);
  3. calendar, with ticks for the 31 weekday bank holidays (11 in the test);
  4. weather forecasts, one continuous line: 1,249 daily 00 UTC runs, five principal variables;
  5. visits, 2024 only (their own November-December 2024 test belongs in the caption notes).
"""

import pandas as pd
from _layout import DATA, HALF, SOURCE_BAR, TOP_H, F, N, bank_holidays, canvas, figure
from matplotlib.patches import Rectangle

NAME = "fig1b_coverage"
START, END = pd.Timestamp("2022-12-01"), pd.Timestamp("2026-06-01")
X_LEFT, X_RIGHT = 2.0, 79.0  # date axis (mm)
DAY = pd.Timedelta(1, unit="D")
MAIN_BAR, BAR, THIN = 4.0, 1.6, 0.7  # bar heights (mm)
YEARS_Y = TOP_H - 3.0  # year labels
BAND_Y = TOP_H - 11.5  # centre of the period band
LABEL_INSIDE = {"history": False, "estimation": True, "validation": False, "test": True}
COLOUR = {"history": None, "estimation": "training", "validation": "validation", "test": "test"}
EXPECTED = {
    "history": ("2022-12-07", "2023-05-31"),
    "estimation": ("2023-06-01", "2025-01-30"),
    "validation": ("2025-02-01", "2025-03-30"),
    "test": ("2025-04-01", "2026-05-08"),
}


def x_of(t) -> float:
    return X_LEFT + (pd.Timestamp(t) - START) / (END - START) * (X_RIGHT - X_LEFT)


def span(t0, t1):
    """x and width of a bar from the start of day t0 to the end of day t1."""
    a, b = x_of(t0), x_of(pd.Timestamp(t1) + DAY)
    return a, b - a


def tables():
    periods = pd.read_csv(DATA / "fig1_periods.csv").query("cohort == 'main'")
    main = periods[periods.period.ne("buffer")]
    assert {r.period: (r.start, r.end) for r in main.itertuples()} == EXPECTED
    assert periods.loc[periods.period.eq("buffer"), "start"].tolist() == [
        "2025-01-31",
        "2025-03-31",
    ]
    cov = pd.read_csv(DATA / "fig1_coverage.csv")
    one = lambda s: cov.loc[cov.source.eq(s)].iloc[0]  # noqa: E731
    grid, calendar, weather, visits = (
        one(s) for s in ("Grid demand", "Calendar variables", "Weather forecasts", "Visitation")
    )
    eric = cov.loc[cov.source.eq("ERIC")]
    assert (grid.start, grid.end) == ("2022-12-07", "2026-05-08") == (calendar.start, calendar.end)
    assert eric.coverage.tolist() == ["2023/24", "2024/25", "2025/26"]
    assert eric.release.tolist() == ["2024-12-19", "2025-10-16", "2026-10-15"]
    runs = (pd.Timestamp(weather.end) - pd.Timestamp(weather.start)).days + 1
    assert (weather.start, weather.end, runs) == ("2022-12-07", "2026-05-08", 1249)
    assert (visits.start, visits.end) == ("2024-01-01", "2024-12-31")
    return main, grid, eric, calendar, weather, visits


ROWS = [  # label above each coverage line
    "Grid demand: half-hourly meter readings, 84 meters",
    "Buildings: floor area, heating, on-site generation, capacity",
    "Calendar: time of day, weekday, bank holidays",
    "Weather forecasts: temperature, precipitation, wind, irradiance",
    "Visits: daily estimates from mobile phones, 23 sites",
]
ROW_TOP, ROW_PITCH, LINE_DROP = (
    TOP_H - 20.0,
    7.3,
    1.35,
)  # label baseline of row 1, pitch, label-to-line (mm)
LINE = 1.1  # coverage line height (mm)


def bar(ax, x, w, y, h, **kw):
    ax.add_patch(Rectangle((x, y - h / 2), w, h, zorder=2, **kw))


def main():
    periods, grid, eric, calendar, weather, visits = tables()
    early, test = bank_holidays()
    fig = figure(HALF, TOP_H)
    ax = canvas(fig)
    rows = []
    line_y = [ROW_TOP - k * ROW_PITCH - LINE_DROP for k in range(len(ROWS))]

    for year in range(2023, 2027):
        x = x_of(f"{year}-01-01")
        ax.plot(
            [x, x],
            [line_y[-1] - 1.5, YEARS_Y - 1.4],
            color=F.LIGHT_RULE,
            lw=N.GRID["linewidth"],
            zorder=0,
        )
        F.text(ax, x, YEARS_Y, str(year), ha="center", va="center")

    # Periods of the meter record (buffers left as one-day gaps).
    y = BAND_Y
    for r in periods.itertuples():
        x, w = span(r.start, r.end)
        if COLOUR[r.period] is None:
            bar(ax, x, w, y, MAIN_BAR, fc="white", **F.OUTLINE)
        else:
            bar(ax, x, w, y, MAIN_BAR, fc=N.PERIOD[COLOUR[r.period]], ec="none")
        if LABEL_INSIDE[r.period]:
            F.text(ax, x + w / 2, y, r.period, ha="center", va="center", color="white")
        else:
            F.text(ax, x + w / 2, y + MAIN_BAR / 2 + 0.5, {"history": "input only"}.get(r.period, r.period), ha="center", va="bottom")
        rows.append(dict(row=0, source="periods", segment=r.period, first=r.start, last=r.end))

    # Labels: white backing so the year rules do not run through the text.
    for k, label in enumerate(ROWS):
        F.text(ax, X_LEFT, line_y[k] + LINE_DROP, label, va="bottom",
               bbox=dict(fc="white", ec="none", pad=0.4))  # fmt: skip

    x, w = span(grid.start, grid.end)
    bar(ax, x, w, line_y[0], LINE, fc=SOURCE_BAR, ec="none")
    rows.append(
        dict(row=1, source="grid demand", segment=grid.coverage, first=grid.start, last=grid.end)
    )

    for r in eric.itertuples():
        x, w = span(r.start, r.end)
        bar(ax, x, w - 0.25, line_y[1], LINE, fc=SOURCE_BAR, ec="none")
        rows.append(
            dict(
                row=2,
                source="estates returns",
                segment=r.coverage,
                first=r.start,
                last=r.end,
                release=r.release,
            )
        )

    y = line_y[2]
    x, w = span(calendar.start, calendar.end)
    bar(ax, x, w, y, THIN, fc=SOURCE_BAR, ec="none")
    for d in early.append(test):
        xd = x_of(d + DAY / 2)
        ax.plot(
            [xd, xd],
            [y - 1.0, y + 1.0],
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

    x, w = span(weather.start, weather.end)
    bar(ax, x, w, line_y[3], LINE, fc=SOURCE_BAR, ec="none")
    rows.append(
        dict(
            row=4,
            source="weather forecasts",
            segment="1,249 daily 00 UTC runs",
            first=weather.start,
            last=weather.end,
        )
    )

    x, w = span(visits.start, visits.end)
    bar(ax, x, w, line_y[4], LINE, fc=N.VISITS, ec="none")
    rows.append(
        dict(row=5, source="visits", segment="2024 footfall", first=visits.start, last=visits.end)
    )

    # Labels must fit the panel.
    fig.canvas.draw()
    inv = ax.transData.inverted()
    for t in ax.texts:
        x1 = inv.transform(t.get_window_extent().get_points())[1, 0]
        assert x1 <= HALF - 0.3, (t.get_text(), round(x1, 1))
    N.save(fig, NAME, data=pd.DataFrame(rows))


if __name__ == "__main__":
    main()
