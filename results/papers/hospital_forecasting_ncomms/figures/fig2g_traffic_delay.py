"""Figure 2g: how old the road traffic counts are when they enter a forecast.

Daily vehicle counts of one National Highways counter (WebTRIS; the counter of the 2024 study with
the most complete days in 2024, not named) over the 19 weeks before one target day, Wednesday
6 November 2024, the first Wednesday of the test window of the 2024 visit study. The traffic input
of a forecast for that day is the median count of the same weekday 10 to 17 weeks before the
target day (at least four of the eight days, complete days only). Counts are in % of the counter's
median daily count in 2024, so that the series is not tied to a published count.

Printed for the text: the counters of the 2024 study, their distance, their complete days, and how
far the input lies from the count of the target day on the 61 test days.
"""

import _fig2 as F
import _paper as P
import numpy as np
import pandas as pd

TARGET = pd.Timestamp("2024-11-06")
WEEKS_SHOWN = 19
WINDOW = range(10, 18)  # weeks before the target day


def main():
    link, flows = F.road_counters()
    example = link.sort_values(["complete_2024", "distance_km"], ascending=[False, True]).iloc[0]
    flow = flows[example.detector_id]
    scale = flow.loc[F.YEAR_2024[0] : F.YEAR_2024[1], "vehicles"].median() / 100
    days = pd.date_range(TARGET - pd.Timedelta(7 * WEEKS_SHOWN, unit="D"), TARGET)
    count = flow.vehicles.reindex(days) / scale
    weeks_before = (TARGET - days).days / 7
    used_days = pd.DatetimeIndex([TARGET - pd.Timedelta(7 * w, unit="D") for w in WINDOW])
    used = flow.vehicles.reindex(used_days) / scale
    value = used.median()
    # The study's input for a one-day-ahead forecast: the stored median at the day one week before.
    stored = flow.historical_vehicles.loc[TARGET - pd.Timedelta(7, unit="D")] / scale
    assert used.notna().sum() >= 4 and np.isclose(value, stored)

    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    ax.axvspan(
        max(WINDOW) + 0.5,
        min(WINDOW) - 0.5,
        color=F.COVARIATE_COLOR,
        alpha=P.st.BAND_ALPHA,
        linewidth=0,
    )
    ax.plot(
        weeks_before,
        count,
        color=P.st.COLORS["grey"],
        linewidth=P.st.LINEWIDTH["reference"],
        label="daily count",
    )
    ax.plot(
        list(WINDOW),
        used,
        linestyle="none",
        marker="o",
        markersize=P.st.MARKER_SIZE,
        color=F.COVARIATE_COLOR,
        label="eight same weekdays used",
    )
    ax.plot(
        0,
        value,
        linestyle="none",
        marker="D",
        markersize=P.st.MARKER_SIZE + 0.5,
        markerfacecolor="white",
        markeredgecolor=F.COVARIATE_COLOR,
        markeredgewidth=P.st.LINEWIDTH["secondary"],
        label="their median: the input",
    )
    ax.plot(
        0,
        count.iloc[-1],
        linestyle="none",
        marker="o",
        markersize=P.st.MARKER_SIZE,
        color=P.ROLE_COLORS["observed"],
        label="count on the target day",
    )
    top = 20 * np.ceil(count.max() / 20)
    ax.set(
        xlim=(WEEKS_SHOWN + 0.4, -0.8),
        xticks=range(18, -1, -2),
        ylim=(0, top),
        xlabel="Weeks before the target day",
        ylabel="Vehicles per day (% of the\ncounter's median in 2024)",
    )
    P.st.style_axis(ax, grid="y")
    F.finish(fig, ax, ncol=2)

    data = pd.DataFrame(
        {
            "weeks_before_target": weeks_before,
            "day_of_week": days.day_name(),
            "count_pct_of_2024_median": count.to_numpy(),
            "enters_the_input": days.isin(used_days),
        }
    )
    data = pd.concat(
        [
            data,
            pd.DataFrame(
                {
                    "weeks_before_target": [0.0],
                    "day_of_week": ["input for the target day"],
                    "count_pct_of_2024_median": [value],
                    "enters_the_input": [False],
                }
            ),
        ],
        ignore_index=True,
    )
    print(
        f"example counter: {example.complete_2024} complete days in 2024, "
        f"{example.distance_km:.1f} km from its site; median {scale * 100:,.0f} vehicles a day"
    )
    print(
        f"target {TARGET.date()}: input {value:.1f}%, count {count.iloc[-1]:.1f}% of the 2024 "
        f"median; window {used_days.min().date()} to {used_days.max().date()} "
        f"({(TARGET - used_days.max()).days} to {(TARGET - used_days.min()).days} days before)"
    )
    describe(link, flows)
    P.save(fig, "fig2g_traffic_delay", data=data.round(2))


def describe(link, flows):
    """Numbers for the text on the 21 counters of the 2024 study."""
    start, end = link.attrs["window"]
    print(
        f"sites with a counter within 5 km: {len(link)} of {len(F.sites_2024())}; distance "
        f"median {link.distance_km.median():.1f} km (range {link.distance_km.min():.1f} to "
        f"{link.distance_km.max():.1f}); archive {start.date()} to {end.date()}"
    )
    print(
        f"complete days in 2024 (of 366): median {link.complete_2024.median():.0f}, "
        f"range {link.complete_2024.min()} to {link.complete_2024.max()}"
    )
    test = pd.date_range(*F.TEST_2024)
    week = pd.Timedelta(7, unit="D")
    rows = []
    for counter in link.detector_id:
        flow = flows[counter]
        actual = flow.vehicles.reindex(test).to_numpy()
        late = flow.historical_vehicles.reindex(test - week).to_numpy()
        recent = flow.vehicles.reindex(test - week).to_numpy()
        both = np.isfinite(actual) & np.isfinite(late) & np.isfinite(recent)
        rows.append(
            {
                "input_days": int(np.isfinite(late).sum()),
                "paired_days": int(both.sum()),
                "late_error_pct": np.median(100 * np.abs(late - actual)[both] / actual[both])
                if both.sum() >= 20
                else np.nan,
                "week_error_pct": np.median(100 * np.abs(recent - actual)[both] / actual[both])
                if both.sum() >= 20
                else np.nan,
            }
        )
    table = pd.DataFrame(rows)
    share = table.input_days.sum() / (len(table) * len(test))
    print(
        f"test days {test[0].date()} to {test[-1].date()} ({len(test)}): an input on "
        f"{100 * share:.1f}% of counter-days; on all days at "
        f"{int(table.input_days.eq(len(test)).sum())} of {len(table)} counters"
    )
    ok = table.dropna()
    print(
        f"absolute difference from the count of the target day, median over days, then over "
        f"{len(ok)} counters with 20 or more paired days: input (10 to 17 weeks before) "
        f"{ok.late_error_pct.median():.1f}%, same weekday one week before "
        f"{ok.week_error_pct.median():.1f}%"
    )


if __name__ == "__main__":
    main()
