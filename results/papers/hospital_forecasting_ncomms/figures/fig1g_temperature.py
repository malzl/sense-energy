"""Figure 1g: daily import against temperature.

For each site, the mean daily import on ordinary weekdays (Monday to Friday, not a bank holiday)
of the training period (1 June 2023 to 30 March 2025) in 2 degree bins of the daily mean
temperature, in % of the site's mean on ordinary weekdays of 14 to 16 degrees C. Temperature: ERA5
2 m temperature at the site, hourly values in UTC converted to Europe/London, mean of the local
day. A site enters a bin with 3 or more complete days. Lines: median over the sites of a group;
bands: 25th to 75th percentile of the sites. A bin is drawn for a group when at least half of
its sites enter it. Groups: sites without (66) and with (11) on-site combined heat and power.

Nothing is adjusted for season, daylight or trend: this is the raw association.
Colours: the plant colours of the project style helper (``style.CHP_COLORS``).
"""

import _fig1 as F
import _paper as P
import pandas as pd

MIN_SHARE = 0.5


def main():
    y, sites = F.load()
    arr, dates = F.cube(y)
    resp, _ = F.temperature_response(arr, dates, sites)
    centre = resp.index.to_numpy() + 1.0
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    rows = []
    for chp in (False, True):
        name = P.st.CHP_NAMES[chp]
        part = resp.loc[:, (sites.chp == chp).to_numpy()]
        stat = pd.DataFrame(
            {
                "group": name,
                "bin_from_c": resp.index,
                "bin_to_c": resp.index + 2.0,
                "sites": part.notna().sum(axis=1),
                "sites_in_group": part.shape[1],
                "q25": part.quantile(0.25, axis=1),
                "median": part.median(axis=1),
                "q75": part.quantile(0.75, axis=1),
            }
        )
        stat["drawn"] = stat.sites >= MIN_SHARE * part.shape[1]
        rows.append(stat[stat.sites > 0])
        show = stat.drawn.to_numpy()
        colour = P.st.CHP_COLORS[name]
        ax.fill_between(
            centre[show], stat.q25[show], stat.q75[show], color=colour, alpha=P.st.BAND_ALPHA, lw=0
        )
        ax.plot(
            centre[show],
            stat["median"][show],
            color=colour,
            lw=P.st.LINEWIDTH["primary"],
            marker="o",
            ms=3,
            label=name,
        )
    P.st.reference_line(ax, 100.0)
    ax.set_xticks(range(-2, 23, 4))
    ax.set_xlabel("Daily mean temperature (°C)")
    ax.set_ylabel("Daily grid import\n(% of import at 14 to 16 °C)")
    P.st.add_bottom_legend(ax, bottom=0.30)
    fig.subplots_adjust(left=0.19, right=0.97, top=0.97)
    data = pd.concat(rows, ignore_index=True)
    F.pin_width(fig)
    P.save(fig, "fig1g_temperature", data=data.round(2))
    print(data.round(1).to_string())


if __name__ == "__main__":
    main()
