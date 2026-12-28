"""Put the two weather figures (Figs. 5 and 6, Supplementary Fig. 8) into the article (one time, 22 December 2026).

    .venv/bin/python results/experiments/clinical_review/profiles/figure_agent/current/apply_figure5.py --folder FOLDER

Every edit names the passage it replaces; if one is missing, nothing is written. Numbers are read
from fig5_weather/data.
"""

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "fig5_weather/data"
sys.path.insert(0, str(HERE / "fig3_benchmark"))
from revise import between, swap  # noqa: E402

PANELS = [
    "weather_temperature",
    "weather_irradiance",
    "weather_precipitation",
    "weather_wind",
    "weather_latitude",
    "weather_season",
    "forecast_places",
]
PANELS += [
    "gain_half_hours",
    "gain_peaks",
    "peak_exceedance_inputs",
    "weather_inputs_key",
    "weather_profiles_groups",
]
ERA5 = """
@article{era5,
  author  = {Hersbach, Hans and Bell, Bill and Berrisford, Paul and Hirahara, Shoji and Hor{\\'a}nyi, Andr{\\'a}s and others},
  title   = {The {ERA5} global reanalysis},
  journal = {Quarterly Journal of the Royal Meteorological Society},
  volume  = {146},
  pages   = {1999--2049},
  year    = {2020},
  doi     = {10.1002/qj.3803}
}
"""


def text(name):
    return (HERE / "captions" / name).read_text().strip() + "\n"


def check(file, run):
    d = pd.read_csv(DATA / f"exceed99_check_{file}.csv")
    return d[d.run.eq(run)].set_index("day").above_pct


def results():
    p = pd.read_csv(DATA / "profiles.csv").groupby(["variable", "group", "sd"])["mean"].mean()
    a = (
        pd.read_csv(DATA / "adjusted.csv")
        .set_index(["variable", "group", "adjusted_for", "sd"])
        .sort_index()
    )
    k = (
        pd.read_csv(DATA / "peak_gains.csv")
        .query("day == 'all' and service == 'All'")
        .set_index("run")
    )
    e = pd.read_csv(DATA / "exceed99_inputs.csv")

    def level(v, g, sd):
        return f"{p[v, g, sd]:.0f}\\%"

    def diff(v, g, how, sd, name=False):
        x = a.loc[(v, g, how, sd)]
        ci = "95\\% confidence interval, " if name else ""
        return f"{x.difference_pp:.1f}", f"({ci}{x.lo95:.1f}--{x.hi95:.1f})"

    cold = diff("temperature", "All", "season", -2, True)
    hot = diff("temperature", "Acute", "season", 2)
    dark = diff("irradiance", "All", "season and temperature", -1)
    small = max(
        a.xs((v, "All", "season and temperature")).difference_pp.abs().max()
        for v in ("precipitation", "wind")
    )
    assert small < 2.05
    place = pd.read_csv(DATA / "latitude_temperature.csv").query("version == 'observed'")
    place = place.set_index(["band", "temperature"])["mean"]
    observed = (
        "\\subsection{Demand was highest on cold days and also high on hot days at acute hospitals}\n\n"
        "We first related demand to the weather that occurred, using the ERA5 reanalysis~\\cite{era5}. At "
        "each site we grouped ordinary weekdays by how far the daily mean temperature lay from the site's "
        "mean, in standard deviations. On days about two standard deviations below the mean, close to "
        f"1\\,$^\\circ$C, demand averaged {level('temperature', 'All', -2)} of each site's weekday mean, "
        f"compared with {level('temperature', 'All', 0)} on days near the mean temperature of "
        "11\\,$^\\circ$C. Demand was higher throughout the day (Fig.~\\ref{fig:realised}a). On days about two "
        "standard deviations above the mean, near 21\\,$^\\circ$C, acute hospitals used "
        f"{level('temperature', 'Acute', 2)} of their weekday mean and demand was highest at 15:00 instead "
        "of in the morning. The other two groups used less than on days near the mean temperature.\n\n"
        "Part of these differences reflects the time of year. Within the same month, demand on the coldest "
        f"days was {cold[0]} percentage points higher than near the mean temperature {cold[1]} "
        "(Fig.~\\ref{fig:realised}f). At acute "
        f"hospitals it was {hot[0]} points higher on the hottest days {hot[1]}, although the change differed "
        "widely between hospitals (Supplementary Results). Days with little sunlight also had higher "
        f"demand, at {level('irradiance', 'All', -1)} of the weekday mean (Fig.~\\ref{{fig:realised}}b). After "
        f"accounting for month and temperature the difference was {dark[0]} points {dark[1]}. For "
        "precipitation and wind the corresponding differences were at most 2 points "
        "(Fig.~\\ref{fig:realised}c,d and Supplementary Fig.~\\suppref{fig:weatherprofiles}).\n\n"
        "We then compared the latitude thirds at the same temperature. Near 0\\,$^\\circ$C, demand averaged "
        f"{place['northern', 0]:.0f}\\% of the weekday mean in the northern third and {place['southern', 0]:.0f}\\% in the "
        f"southern third, and near 21\\,$^\\circ$C it was {place['northern', 21]:.0f}\\% and {place['southern', 21]:.0f}\\% "
        "(Fig.~\\ref{fig:realised}e). The middle third had the highest value in the cold, at "
        f"{place['middle', 0]:.0f}\\%, so the response to cold did not increase steadily towards the north.\n\n"
        "\\begin{figure}[p]\n"
        "\\captionsetup{skip=3pt}\n"
        "\\panelrow{\\panel{a}{weather_temperature}}\n"
        "\\panelrow{\\panel{b}{weather_irradiance}\\hfill\\panel{c}{weather_precipitation}\\hfill\\panel{d}{weather_wind}}\n"
        "\\panelrow{\\panel{e}{weather_latitude}\\hfill\\panel{f}{weather_season}}\n"
        + text("fig5_weather.tex")
        + "\\label{fig:realised}\n\\end{figure}\n\\clearpage\n\n"
    )
    c, t = k.loc["flag"], k.loc["temperature"]
    late = e[e.service.eq("All") & e.day.eq("7")].set_index("run").above_pct
    warm = e[e.service.eq("All") & e.run.eq("temperature") & e.day.ne("all")].above_pct
    acute = e[e.service.eq("Acute") & e.run.eq("temperature") & e.day.eq("all")].above_pct.item()
    typical = check("normal", "normal")
    assert late["large"] < 0.1 and late["flag"] < 0.1
    peaks = (
        "Both inputs also improved direct forecasts of the daily maximum. Over seven dates, mean CRPS fell "
        f"from {k.crps_pct['large']:.2f}\\% with meter history to {c.crps_pct:.2f}\\% with the calendar and "
        f"{t.crps_pct:.2f}\\% with the calendar and temperature (Fig.~\\ref{{fig:sources}}c). Adding "
        f"temperature reduced it by {-t.change_pp:.2f} percentage points (95\\% confidence interval, "
        f"{-t.change_hi95:.2f}--{-t.change_lo95:.2f}) and improved forecasts at {t.sites_improved:.0f} of 77 "
        "sites. Temperature also brought the upper tail closer to the observed frequency. Without it, fewer than 0.1\\% of daily maxima "
        "exceeded the forecast 99th percentile on the seventh date. With it, the share stayed between "
        f"{warm.min():.2f}\\% and {warm.max():.2f}\\% on all seven dates, close to the expected 1\\% "
        "(Fig.~\\ref{fig:sources}d). A seasonal average in place of the forecast gave "
        f"{typical[1]:.2f}\\% on the first date and {typical[7]:.2f}\\% on the seventh. At acute hospitals the "
        f"share over the week with the forecast was {acute:.2f}\\%.\n\n"
    )
    return observed, peaks


def renumber(tex):
    tex = swap(
        tex,
        "\\DisplayNumber{fig:sources}{5}\n\\DisplayNumber{fig:additions}{6}\n",
        "\\DisplayNumber{fig:realised}{5}\n\\DisplayNumber{fig:sources}{6}\n\\DisplayNumber{fig:additions}{7}\n",
    )
    return tex


def main_text(tex):
    observed, peaks = results()
    tex = renumber(tex)
    tex = swap(
        tex,
        "\\DisplayNumber{fig:leads}{7}\n",
        "\\DisplayNumber{fig:leads}{7}\n\\DisplayNumber{fig:weatherprofiles}{8}\n",
    )
    head = "\\subsection{Local temperature forecasts improved accuracy at all 77 sites for Chronos-3 Large}\n"
    tex = swap(tex, head, observed + head)
    old = "Hospitals with different services can share the same local weather forecast. The grid point in Fig.~\\ref{fig:sources}b served"
    tex = swap(
        tex,
        old,
        "When a demand forecast is issued, only a forecast of the weather is available. Hospitals with different "
        "services can share the same local weather forecast. The grid point with the temperature forecast in Fig.~\\ref{fig:sources}a served",
    )
    tex = swap(
        tex,
        "spanning 27.4--31.3\\,$^\\circ$C (Fig.~\\ref{fig:sources}a,b)",
        "spanning 27.4--31.3\\,$^\\circ$C (Fig.~\\ref{fig:sources}a)",
    )
    tex = swap(
        tex,
        "All 77 sites improved over the week (Table~\\ref{tab:localweather})",
        "All 77 sites improved over the week (Fig.~\\ref{fig:sources}b and Table~\\ref{tab:localweather})",
    )
    old = "Solar irradiance gave little further improvement on average (Supplementary Table~\\suppref{tab:moreinputs}).\n\n"
    tex = swap(tex, old, old + peaks)
    start = "\\panelrow{\\panel{a}{fig3a_map}\\hfill\\panel{b}{fig3b_traces}}\n"
    rows = (
        "\\captionsetup{skip=3pt}\n"
        "\\panelrow{\\panel{a}{forecast_places}}\n"
        "\\panelrow{\\panel{b}{gain_half_hours}\\hfill\\panel{c}{gain_peaks}\\hfill\\panel{d}{peak_exceedance_inputs}}\n"
        "\\panelrow{\\includegraphics{figures/weather_inputs_key.pdf}}\n"
    )
    tex = between(tex, start, "\\label{fig:sources}", rows + text("fig6_forecasts.tex"))
    old = "For all future half-hours we used the run available at issue.\n"
    tex = swap(
        tex,
        old,
        old
        + "\nTo describe demand under the weather that occurred (Fig.~\\ref{fig:realised}a--d), we used hourly "
        "ERA5 values at the nearest $0.25^\\circ$ grid point~\\cite{era5}. For each local calendar day from 1 June "
        "2023 to 8 May 2026 we calculated mean 2\\,m temperature, mean downward solar irradiance, total "
        "precipitation and mean 10\\,m wind speed. We standardised each variable at each site over all days and "
        "assigned complete ordinary weekdays to the nearest whole standard deviation. Sites had equal weight. For the latitude thirds (Supplementary Results) we grouped days in steps of 3\\,$^\\circ$C and required three days per site. No "
        "ERA5 value entered a forecast.\n",
    )
    old = (
        "For LightGBM, the figure was 3.89\\% (Supplementary Results). In the separate calendar-day"
    )
    tex = swap(
        tex,
        old,
        "For LightGBM, the figure was 3.89\\% (Supplementary Results). For daily maxima, adding temperature "
        "forecasts brought the share close to 1\\% on all seven dates (Fig.~\\ref{fig:sources}d). In the separate calendar-day",
    )
    old = "\\href{https://confluence.ecmwf.int/spaces/TIGGE/overview}{TIGGE}~\\cite{tigge}, "
    return swap(
        tex, old, old + "\\href{https://doi.org/10.24381/cds.adbb2d47}{ERA5}~\\cite{era5}, "
    )


def supplement(tex):
    a = (
        pd.read_csv(DATA / "adjusted.csv")
        .set_index(["variable", "group", "adjusted_for", "sd"])
        .sort_index()
    )

    def of(v, g, how, sd):
        x = a.loc[(v, g, how, sd)]
        return f"{x.difference_pp:.1f} ({x.lo95:.1f}--{x.hi95:.1f})"

    tex = renumber(tex)
    tex = swap(
        tex,
        "\\DisplayNumber{fig:leads}{7}\n",
        "\\DisplayNumber{fig:leads}{7}\n\\DisplayNumber{fig:weatherprofiles}{8}\n",
    )
    tex = swap(
        tex,
        "Figure~\\paperref{fig:sources}a shows the median of 51",
        "The map in Fig.~\\paperref{fig:sources}a shows the median of 51",
    )
    tex = swap(
        tex,
        "For Fig.~\\paperref{fig:sources}b we selected the most frequently assigned of 35 nearest points on a separate 0.25$^\\circ$ grid.",
        "The plots show four points of a separate 0.25$^\\circ$ grid, each the nearest to at least four sites. We chose them for their "
        "distance from one another. The point with the temperature forecast serves the most sites.",
    )
    old = (
        "Within each member we took the magnitude of the 10\\,m wind vector and differenced successive six-hour "
        "accumulations. We divided downward solar energy by 21,600\\,s. We set five negative precipitation increments "
        "of at most 0.0077\\,mm in magnitude to zero to account for rounding."
    )
    tex = swap(
        tex,
        old,
        "We read the same forecast from the Dynamical archive, three-hourly to 144 hours and six-hourly thereafter. Within each member we "
        "took the magnitude of the 10\\,m wind vector. Temperature and wind speed are values at the forecast times. "
        "Solar irradiance and precipitation are means over the preceding step, placed at the middle of the "
        "interval. Straight lines join successive values.",
    )
    base, with_t = check("base", "baseflag"), check("base", "basetemperature")
    old = "\n\nAt the 13 common quantiles in Table~\\paperref{tab:temperature}, the issued forecast improved"
    tex = swap(
        tex,
        old,
        "\n\nWe also checked the share of daily maxima above the forecast 99th percentile "
        "(Fig.~\\paperref{fig:sources}d) with the smaller Chronos-3 Base. On the seventh date it was "
        f"{base[7]:.2f}\\% with the calendar and {with_t[7]:.2f}\\% with the calendar and temperature forecast."
        + old,
    )
    both = "season and temperature"
    new = (
        "\\subsection{Demand under the weather that occurred}\n\n"
        "Cold, dark, wet and windy days are more common in winter, so the profiles in "
        "Fig.~\\paperref{fig:realised}a--d also carry seasonal differences. To assess them, we regressed the daily "
        "mean demand of each site on indicators for the weather groups and for each month of each year. For "
        "irradiance, precipitation and wind we added a piecewise linear function of daily mean temperature with "
        "knots at 5, 10, 15 and 20\\,$^\\circ$C. We averaged the coefficients across sites and obtained 95\\% "
        "confidence intervals from 1,999 draws of weights on 14-day blocks.\n\n"
        "Differences are in percentage points of each site's weekday mean, relative to days near the mean of the "
        "variable. On days about two standard deviations below the mean temperature, the difference across 77 "
        f"sites was {of('temperature', 'All', 'none', -2)} before adjustment and {of('temperature', 'All', 'season', -2)} "
        "within the same month. On days about two standard deviations above the mean, the difference at acute "
        f"hospitals was {of('temperature', 'Acute', 'none', 2)} and {of('temperature', 'Acute', 'season', 2)}, "
        "respectively. The unadjusted change ranged from $-31.2$ to 80.0 points across the 11 acute hospitals, "
        "with a median of 8.5. On days about one standard deviation below the mean irradiance, the difference fell "
        f"from {of('irradiance', 'All', 'none', -1)} to {of('irradiance', 'All', both, -1)} after accounting for "
        "month and temperature. On the wettest days it was "
        f"{of('precipitation', 'All', both, 3)} and on days about two standard deviations above the mean wind "
        f"speed {of('wind', 'All', both, 2)}. These associations do not isolate the effect of any one variable.\n\n"
        "Few days lay further from the mean temperature. Only 31 site-days were about three standard deviations "
        "above it. As a check on spatial resolution, we repeated the temperature groups with the 5.5\\,km CERRA "
        "reanalysis\\textsuperscript{\\ref{slit:cerra}}. Daily mean temperatures from the two sources had a mean "
        "correlation of 0.996 across sites, and mean demand in each group differed by less than one percentage point.\n\n"
        "\\begin{figure}[p]\n\\panelrow{\\includegraphics{figures/weather_profiles_groups.pdf}}\n"
        + text("fig_weatherprofiles.tex")
        + "\\label{fig:weatherprofiles}\n\\end{figure}\n\n"
    )
    head = "\\subsection{Settings of the transformer}\n"
    tex = swap(tex, head, new + head)
    end = "\\end{enumerate}}\n\\end{document}"
    item = (
        "\\item\\label{slit:cerra}Copernicus Climate Change Service. "
        "\\href{https://doi.org/10.24381/cds.622a565a}{CERRA sub-daily regional reanalysis data for Europe on "
        "single levels from 1984 to present}. Climate Data Store (2021).\n"
    )
    return swap(tex, end, item + end)


def apply(folder):
    main, extra = (folder / "main.tex").read_text(), (folder / "supplements.tex").read_text()
    bib = (folder / "references.bib").read_text()
    assert "{era5," not in bib
    main, extra = main_text(main), supplement(extra)
    (folder / "main.tex").write_text(main)
    (folder / "supplements.tex").write_text(extra)
    (folder / "references.bib").write_text(bib.rstrip() + "\n" + ERA5)
    for n in PANELS:
        shutil.copyfile(HERE / f"fig5_weather/out/{n}.pdf", folder / f"figures/{n}.pdf")
    print(f"Updated {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    apply(parser.parse_args().folder)
