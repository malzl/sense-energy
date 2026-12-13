"""Figure 2b: the calendar in the meter data. Half-hourly import of the median site on ordinary
weekdays, Saturdays, Sundays and weekday bank holidays.

Training period (1 June 2023 to 30 March 2025), 77 sites, wall-clock time of the meter stamps.
Only days with at least 44 of the 48 half-hours read at the site. Each site is divided by its mean
on ordinary weekdays (Monday to Friday without English bank holidays; mean of the daily means).
For each kind of day and half-hour: the mean over the days of that kind at each site, then the
median over the sites. The data file also holds the quartiles over sites and, for each kind of
day, the daily level of the median site (``daily_level_pct``; not drawn).
"""

import _fig2 as F
import _paper as P
import pandas as pd


def profiles():
    y, _ = P.panel()
    y = y.loc[P.TRAIN[0] : P.TRAIN[1]]  # date strings: the last day is included whole
    day = y.index.normalize()
    slot = y.index.hour * 2 + y.index.minute // 30
    complete = y.notna().groupby(day).sum().ge(44)
    y = y.where(complete.reindex(day).to_numpy())
    holiday = day.isin(P.bank_holidays())
    weekday = day.dayofweek
    kinds = dict(
        zip(
            P.DAY_KINDS,
            [
                (weekday < 5) & ~holiday,
                (weekday == 5) & ~holiday,
                (weekday == 6) & ~holiday,
                (weekday < 5) & holiday,
            ],
            strict=True,
        )
    )
    daily = y.groupby(day).mean()
    base = daily.loc[daily.index.isin(day[kinds["weekday"]])].mean()
    rows, levels = [], []
    for kind, mask in kinds.items():
        by_slot = 100 * y.loc[mask].groupby(slot[mask]).mean() / base
        table = F.quartiles(by_slot).rename(columns={"median": "import_pct"})
        days = int(pd.Index(day[mask]).nunique())
        level = 100 * daily.loc[daily.index.isin(day[mask])].mean() / base
        levels.append(
            {
                "kind": kind,
                "daily_level_pct": level.median(),
                "daily_level_q25": level.quantile(0.25),
                "daily_level_q75": level.quantile(0.75),
                "days": days,
            }
        )
        rows.append(
            table.assign(
                kind=kind, half_hour=table.index, days=days, daily_level_pct=level.median()
            )
        )
    data = pd.concat(rows, ignore_index=True)
    data["local_time_h"] = data.half_hour / 2
    return data, pd.DataFrame(levels)


def main():
    data, levels = profiles()
    print(levels.round(2).to_string())
    wide = data.pivot(index="local_time_h", columns="kind", values="import_pct")
    print(wide.loc[[3.0, 12.0, 12.5, 18.0]].round(1).to_string())
    print(
        "noon, weekday minus Sunday:",
        (wide["weekday"] - wide["Sunday"]).loc[12.0].round(1),
        "| 00:00-06:00 mean, Sunday minus weekday:",
        (wide["Sunday"] - wide["weekday"]).loc[:5.5].mean().round(2),
    )
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    for kind in P.DAY_KINDS:
        part = data.loc[data.kind.eq(kind)]
        ax.plot(
            part.local_time_h + 0.25,
            part.import_pct,
            color=P.DAY_COLORS[kind],
            linewidth=P.st.LINEWIDTH["primary"],
            label=kind,
        )
    ax.set(
        xlim=(0, 24),
        xticks=range(0, 25, 6),
        ylim=(60, 140),
        xlabel="Local time (hour of day)",
        ylabel="Grid import (% of the site's\nmean on ordinary weekdays)",
    )
    P.st.style_axis(ax, grid="y")
    F.finish(fig, ax, lowercase=False)
    out = data[
        ["kind", "local_time_h", "import_pct", "q25", "q75", "sites", "days", "daily_level_pct"]
    ]
    P.save(fig, "fig2b_calendar_profile", data=out.round(3))


if __name__ == "__main__":
    main()
