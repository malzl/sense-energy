"""Figure 2f: site visits and grid import by day of the week at the 31 sites of the 2024 study.

Visits: daily counts of visits to the site outline from aggregated mobile-phone data (supplied by
The Oxford Partnership), 1 January to 31 December 2024. Import: daily mean of the half-hourly
meter readings of the same site in the same period (wall-clock days with at least 44 of 48
half-hours read). Ordinary days only: no English bank holidays, no 24 December to 2 January.
For each site and quantity: the mean on each day of the week, in % of the mean of the seven
weekday means. Lines: median over the 31 sites; bands: 25th to 75th percentile of sites.

Attribution (required wording of the data licence; it stays in the figure caption):
This product contains data provided by The Oxford Partnership. Other than providing certain data
sets, The Oxford Partnership has not been involved in the development of this product and accepts
no responsibility whatsoever for the accuracy, completeness or reliability of this product, nor
for any advice contained within it or for the use or reliance any reader may give to it.
"""

import _fig2 as F
import _paper as P
import numpy as np
import pandas as pd


def main():
    visits, info = F.visit_counts()
    y = F.import_2024().loc[F.YEAR_2024[0] : F.YEAR_2024[1]]
    daily = F.complete_daily_mean(y)
    profiles = {"visits": F.weekday_profile(visits), "import": F.weekday_profile(daily)}
    ordinary = F.ordinary_days(visits.index)
    print(
        info,
        "| days",
        len(visits),
        "ordinary",
        int(ordinary.sum()),
        "| site-days with a count",
        int(visits.notna().sum().sum()),
        "| site-days with a complete import day",
        int(daily.notna().sum().sum()),
    )
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    x = np.arange(7)
    colors = {"visits": F.COVARIATE_COLOR, "import": P.ROLE_COLORS["observed"]}
    names = {"visits": "site visits", "import": "grid import"}
    markers = {"visits": "s", "import": "o"}
    rows = []
    for key in ("import", "visits"):
        table = F.quartiles(profiles[key])
        ax.fill_between(
            x, table.q25, table.q75, color=colors[key], alpha=P.st.BAND_ALPHA, linewidth=0
        )
        ax.plot(
            x,
            table["median"],
            color=colors[key],
            marker=markers[key],
            markersize=P.st.MARKER_SIZE,
            linewidth=P.st.LINEWIDTH["primary"],
            label=names[key],
        )
        rows.append(table.assign(quantity=names[key], day=F.WEEKDAYS))
        weekend = profiles[key].loc[[5, 6]].mean()
        working = profiles[key].loc[:4].mean()
        print(
            f"{names[key]}: weekend day {weekend.median():.1f}% of the weekly mean (quartiles "
            f"{weekend.quantile(0.25):.1f} to {weekend.quantile(0.75):.1f}); weekday "
            f"{working.median():.1f}%; weekend over weekday, median site "
            f"{100 * (weekend / working).median():.1f}%"
        )
    ax.set(
        xlim=(-0.3, 6.3),
        ylim=(0, 140),
        xlabel="Day of the week",
        ylabel="Daily level (% of the site's\nmean over the seven days)",
    )
    ax.set_xticks(x, F.WEEKDAYS)
    P.st.style_axis(ax, grid="y")
    P.st.reference_line(ax, 100)
    F.finish(fig, ax)
    data = pd.concat(rows, ignore_index=True)[["quantity", "day", "median", "q25", "q75", "sites"]]
    data = data.rename(columns={"median": "median_pct", "q25": "q25_pct", "q75": "q75_pct"})

    # The briefing's measure: median count of a weekday over the site's median daily count.
    counts = visits.loc[ordinary]
    by_day = 100 * counts.groupby(counts.index.dayofweek).median() / counts.median()
    print(
        f"briefing measure (medians): weekend {by_day.loc[[5, 6]].mean().median():.1f}%, "
        f"weekday {by_day.loc[:4].mean().median():.1f}% of the site's median daily count; "
        f"median site has {counts.median().median():.0f} visits a day"
    )
    P.save(fig, "fig2f_visits_weekday", data=data.round(3))


if __name__ == "__main__":
    main()
