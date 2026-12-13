"""Figure 6b: the forecast of Chronos-3 Large on the first day of a CHP stop.

The first day (26 July 2025) of a two-day step at the site of panel a: the step whose first-day
error one day ahead is the median of the seven scored first days (a typical case, not the worst).
Half-hourly readings from the midnight before, and the median forecast and the 10th to 90th
percentile of Chronos-3 Large (zero-shot, meter history only) for the 48 half-hours of the
forecast day. Dashed line: time of issue (half an hour after the last reading the forecast used).
Import is drawn in % of the plant's electrical capacity, as in panel a.

The day before is shown because the plant stopped during it: a step day is a day whose mean
lies above the threshold, so the first step day is the first full day of a stop, and the
forecast was issued after import had already risen.

Forecast: frozen result of the step analysis (``drivers/plant/h2_step_example_day.csv``, kW =
2 x kWh in the half-hour). Readings and the last reading used: the benchmark panel and its
issue table (checked against the frozen readings). All times are wall-clock times. In summer
time the forecast day of the benchmark design runs from 23:00 the evening before to 23:00 and the
forecast is issued at 15:30 (the design converted the stored stamps, which are local time
already), so the forecast starts one hour before midnight.
"""

import _paper as P
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

RESULTS = P.DRIVERS / "plant"
BLUE = P.ROLE_COLORS["foundation"]


def series() -> tuple[pd.DataFrame, float]:
    from design import load

    forecast = pd.read_csv(RESULTS / "h2_step_example_day.csv", parse_dates=["date"])
    daily = pd.read_csv(RESULTS / "h2_step_example_daily.csv", parse_dates=["date"])
    events = pd.read_csv(RESULTS / "h2_step_events.csv", parse_dates=["start", "end"])
    capacity = float(daily.capacity_kw.iloc[0])
    day = forecast.date.iloc[0]
    assert len(forecast) == 48 and forecast.date.eq(day).all()
    assert day == daily.loc[daily.in_step, "date"].min()
    match = events[
        events.rule.eq("absolute") & events.start.eq(day) & np.isclose(events.chp_elec_kw, capacity)
    ]
    assert len(match) == 1, "the example step must identify one site"
    code = match.site_code.iloc[0]  # a join key only, never written

    _, keys, arrays = load("main")
    stamps = P.wall_clock(arrays["utc"])
    row = keys[keys.split.eq("test") & keys.site.eq(code) & keys.day.eq(day)].iloc[0]
    target = slice(row["first"], row["first"] + row["n"])
    start = stamps.get_loc(day - pd.to_timedelta(1, unit="D"))
    window = slice(start, target.stop)
    out = pd.DataFrame(
        {
            "hour": (stamps[window] - day) / pd.to_timedelta(1, unit="h"),
            "reading_pct": 100 * 2 * arrays["y"][window, row["j"]] / capacity,
            "known_at_issue": np.arange(start, target.stop) <= row["last"],
        }
    )
    in_target = np.arange(start, target.stop) >= target.start
    assert np.allclose(out.reading_pct[in_target], 100 * forecast.reading_kw / capacity, atol=1e-3)
    for column, name in (("median_kw", "median"), ("q10_kw", "q10"), ("q90_kw", "q90")):
        out[f"{name}_pct"] = np.nan
        out.loc[in_target, f"{name}_pct"] = 100 * forecast[column].to_numpy() / capacity
    issue = (stamps[row["last"]] - day) / pd.to_timedelta(1, unit="h") + 0.5
    return out, float(issue)


def main():
    data, issue = series()
    fig, ax = P.st.figure()
    fig.subplots_adjust(top=0.97)
    P.st.reference_line(ax, issue, axis="x")
    ax.fill_between(data.hour, data.q10_pct, data.q90_pct, color=BLUE, alpha=P.st.BAND_ALPHA, lw=0)
    ax.plot(data.hour, data.median_pct, color=BLUE)
    ax.plot(data.hour, data.reading_pct, color=P.ROLE_COLORS["observed"])
    ax.set_xlim(-24, 24)
    ax.set_xticks(range(-24, 25, 12))
    ax.set_ylim(0, None)
    ax.set_xlabel("Time from the start of the first step day (h)")
    ax.set_ylabel("Grid import (% of plant capacity)")
    handles = [
        Line2D([], [], color=P.ROLE_COLORS["observed"]),
        Line2D([], [], **P.st.REFERENCE_LINE),
        Line2D([], [], color=BLUE),
        Patch(color=BLUE, alpha=P.st.BAND_ALPHA, lw=0),
    ]
    labels = ["reading", "time of issue", "median forecast", "10th to 90th percentile"]
    P.st.add_bottom_legend(ax, handles=handles, labels=labels, ncol=2, anchor_y=-0.24, bottom=0.42)
    P.save(fig, "fig6b_step_day_forecast", data=data.round(2))


if __name__ == "__main__":
    main()
