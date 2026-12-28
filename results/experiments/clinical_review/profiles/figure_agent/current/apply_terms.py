"""Call weather inputs "… forecast" and observed weather "realised …" in main.tex and supplements.tex.

User, 22 December 2026: "When we talk about weather forecast, we call it a weather forecast, like
temperature forecast, precipitation forecast … and otherwise it's realized."

    python apply_terms.py FOLDER [--dry]

Every old phrase must occur exactly once (or the stated number of times). Nothing is written if one
does not. Run once: a second run fails on purpose.
"""

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TF = "the temperature forecast"

MAIN = [
    # abstract
    ("On cold days, demand was higher at all types of site. On hot days, it was much higher only at acute hospitals,",
     "When realised temperatures were low, demand was higher at all types of site. When they were high, it was much higher only at acute hospitals,"),
    # realised weather and demand
    ("by local outdoor temperature using the ERA5 reanalysis~\\cite{era5}.",
     "by \\emph{realised temperature}, the local outdoor temperature in the ERA5 reanalysis~\\cite{era5}. We call weather \\emph{realised} when it comes from a reanalysis of past conditions and a \\emph{forecast} when it was issued in advance."),
    ("we measured temperature in standard deviations", "we measured realised temperature in standard deviations"),
    ("weekday demand at daily mean temperatures near", "weekday demand at realised daily mean temperatures near"),
    ("Temperature and daylight vary together over the year. On days with little sunshine, demand was 14.3 percentage points higher than on days near the local mean irradiance. Accounting for month and temperature reduced",
     "Realised temperature and irradiance vary together over the year. On days with low realised irradiance, demand was 14.3 percentage points higher than on days near the local mean. Accounting for month and realised temperature reduced"),
    ("The corresponding differences for wet and windy days were", "The corresponding differences for days with high realised precipitation or wind speed were"),
    ("is larger for solar irradiance than for precipitation or wind.", "is larger for realised irradiance than for realised precipitation or wind speed."),
    ("from the local mean temperature and days near it.", "from the local mean realised temperature and days near it."),
    ("We used ERA5 from 1 June 2023 to 8 May 2026.", "Realised weather comes from ERA5 for 1 June 2023 to 8 May 2026."),
    ("Averaging each site's mean and s.d. gave", "Averaging each site's mean and s.d. of the realised values gave"),
    # temperature forecasts
    ("Adding temperature to meter history and the calendar", f"Adding {TF} to meter history and the calendar"),
    ("For Chronos-3 Large, temperature brought the coverage", f"For Chronos-3 Large, {TF} brought the coverage"),
    ("Adding solar irradiance gave little", "Adding the irradiance forecast gave little"),
    ("with both the calendar and temperature (Fig.", f"with both the calendar and {TF} (Fig."),
    ("With temperature the share was 0.89", f"With {TF} the share was 0.89"),
    ("of mean demand with temperature, compared", f"of mean demand with {TF}, compared"),
    ("Over all seven dates temperature improved on the calendar at", f"Over all seven dates {TF} improved on the calendar alone at"),
    ("& With temperature (\\%) &", "& With temperature forecast (\\%) &"),
    ("How much does advance information about local temperature add to the meter record?", "How much does the local temperature forecast add to the meter record?"),
    ("Irradiance and precipitation are interval means.", "Irradiance and precipitation forecasts are interval means."),
    ("The advantage of temperature grows", f"The advantage of {TF} grows"),
    # hot and cold forecasts
    ("At acute hospitals the average profile on hot days peaks at 15:00", "At acute hospitals the average profile on days with high realised temperatures peaks at 15:00"),
    ("We compared cold and hot days with nearby dates", "We compared days with cold and hot forecasts with nearby dates"),
    ("At acute hospitals, cold and hot days accounted for", "At acute hospitals, days with cold and hot forecasts accounted for"),
    ("when forecast afternoon temperatures exceeded the local 90th percentile. On moderate afternoons matched",
     "when the temperature forecast for the afternoon exceeded the local 90th percentile. On afternoons with moderate forecasts matched"),
    ("Cold mornings showed little shift", "Mornings with cold forecasts showed little shift"),
    ("All sites met the local threshold for heat on", "The temperature forecasts met the local threshold for heat at all sites on"),
    ("Once meter history, the calendar and temperature were available", f"Once meter history, the calendar and {TF} were available"),
    # geography
    ("age, combined heat and power and temperature (Fig.", "age, combined heat and power and realised temperature (Fig."),
    ("age, combined heat and power and temperature (filled)", "age, combined heat and power and realised temperature (filled)"),
    ("The northern sites were on average 0.87\\,$^\\circ$C cooler.", "Realised temperatures at the northern sites were on average 0.87\\,$^\\circ$C lower."),
    ("gave both groups the same weather on each date", "gave both groups the same realised weather on each date"),
    ("After weather adjustment these shares", "After adjustment for realised weather these shares"),
    ("At similar outdoor temperatures, the northern", "At similar realised temperatures, the northern"),
    ("mean temperature correlations fell", "mean correlations of realised temperature fell"),
    ("after adjustment for local weather (Supp", "after adjustment for realised local weather (Supp"),
    ("intervals compares demand at similar outdoor temperatures.", "intervals compares demand at similar realised temperatures."),
    ("more than matching the weather.", "more than matching the realised weather."),
    # discussion
    ("used meter readings, the calendar and temperature. Mobile", "used meter readings, the calendar and temperature forecasts. Mobile"),
    ("A visible association with weather need not", "A visible association with realised weather need not"),
    ("with differences in temperature and season. Once we supplied the calendar and temperature, a forecast of solar irradiance added little on average. Even the value of temperature depended",
     f"with differences in realised temperature and season. Once we supplied the calendar and {TF}, an irradiance forecast added little on average. Even the value of {TF} depended"),
    ("its accuracy fell when we added temperature (", f"its accuracy fell when we added {TF} ("),
    # methods
    ("across sites and with local weather (Figs.", "across sites and with realised local weather (Figs."),
    ("examined holidays, temperature and peaks at", "examined holidays, temperature forecasts and peaks at"),
    ("to the mean weather terms across the 77", "to the mean realised weather terms across the 77"),
    ("We used reanalyses only to describe past weather.", "We took realised weather from reanalyses and used it only to describe the past."),
    ("The analyses of temperature, peaks and dependence", "The analyses of temperature forecasts, peaks and dependence"),
    ("for the history, calendar, temperature and irradiance comparisons", "for the comparisons of meter history, the calendar and the temperature and irradiance forecasts"),
    ("We added the local 2\\,m temperature from the ECMWF", "The temperature forecast is the local 2\\,m temperature from the ECMWF"),
    ("to calculate daily mean 2\\,m temperature,", "to calculate the realised daily mean 2\\,m temperature,"),
    ("we used 3\\,$^\\circ$C intervals and required", "we used 3\\,$^\\circ$C intervals of realised temperature and required"),
    ("We then added ensemble mean irradiance to", "We then added the ensemble mean irradiance forecast to"),
    ("retained the calendar and forecast temperature when", f"retained the calendar and {TF} when"),
    ("Public holidays and temperature in the calendar-day analysis", "Public holidays and temperature forecasts in the calendar-day analysis"),
    ("then adding the calendar and temperature (Figs.", f"then adding the calendar and {TF} (Figs."),
    ("Forecasts with daily temperatures used inputs assumed available by", "We assumed that temperature forecasts were available by"),
    ("Local temperature thresholds used June", "Local thresholds for the temperature forecasts used June"),
    ("the value of local temperature and recent readings", "the value of local temperature forecasts and recent readings"),
]

SUPP = [
    ("to 18.36\\% with temperature, an", f"to 18.36\\% with {TF}, an"),
    ("The seven-day weather inputs came from", "The seven-day weather forecasts came from"),
    ("included the calendar and issued temperature.", f"included the calendar and {TF}."),
    ("We matched each site to the nearest point on the 0.25$^\\circ$ grid of the hourly ERA5", "For realised weather we matched each site to the nearest point on the 0.25$^\\circ$ grid of the hourly ERA5"),
    ("within year and the six weather terms.", "within year and the six realised weather terms."),
    ("latitude and service group after weather adjustment.", "latitude and service group after adjustment for realised weather."),
    ("with the local temperature terms and finally all six weather terms.", "with the local realised temperature terms and finally all six realised weather terms."),
    ("reported CHP output and mean ERA5 temperature from", "reported CHP output and mean realised temperature (ERA5) from"),
    ("iterations without temperature and 314 to 2,782 with temperature.", "iterations without temperature forecasts and 314 to 2,782 with them."),
    ("For the temperature comparison, the model", "For the comparison with temperature forecasts, the model"),
    ("the temperature forecast and temperature departures below", "the temperature forecast and its departures below"),
    ("The models with temperature also used four six-hour mean temperature forecasts and", "The models with temperature forecasts also used their four six-hour means and"),
    ("used site temperatures weighted by", "used site temperature forecasts weighted by"),
    ("Bank holidays and temperature in the next-calendar-day analysis.", "Bank holidays and temperature forecasts in the next-calendar-day analysis."),
    ("Imports on cold and hot days relative to nearby dates of", "Imports on days with cold and hot forecasts relative to nearby dates of"),
    ("Latitude, service mix and local weather}", "Latitude, service mix and realised weather}"),
    ("dates mean outdoor temperatures were", "dates mean realised temperatures were"),
    ("and received 0.58\\,mm more daily precipitation (0.23--1.00).", "and its realised daily precipitation was 0.58\\,mm higher (0.23--1.00)."),
    ("even before weather adjustment.", "even before adjustment for realised weather."),
    ("higher after weather and service adjustment", "higher after adjustment for realised weather and services"),
    ("After calendar adjustment, temperature correlations averaged", "After calendar adjustment, realised temperature correlations averaged"),
    ("after temperature adjustment and 0.081 and 0.072 after all weather terms.", "after adjustment for realised temperature and 0.081 and 0.072 after all realised weather terms."),
    ("to 0.92\\% with the calendar and temperature.", f"to 0.92\\% with the calendar and {TF}."),
    ("for holidays and June 2024 for temperature.", "for holidays and June 2024 for temperature forecasts."),
    ("Local thresholds for June 2023 to May 2024 identified", "Local thresholds of the temperature forecast for June 2023 to May 2024 identified"),
    ("Contributions of meter readings, the calendar and temperature to", "Contributions of meter readings, the calendar and temperature forecasts to"),
    ("{Forecast temperature}", "{Temperature forecast}"),
    ("Temperature generally raised the median forecast", "The temperature forecast generally raised the median demand forecast"),
    ("came from temperature variation common to the 77 sites.", "came from variation in the temperature forecasts common to the 77 sites."),
    ("from 10.814\\% without temperature to", "from 10.814\\% without temperature forecasts to"),
    ("The last two retain local temperatures and", "The last two retain local temperature forecasts and"),
    ("with the calendar and daily temperatures cover", "with the calendar and daily temperature forecasts cover"),
    ("for refitted LightGBM with daily temperatures.", "for refitted LightGBM with daily temperature forecasts."),
    ("we classified mean forecast temperatures below", "we classified mean temperature forecasts below"),
    ("Daily forecasts also reduced mean CRPS", "Daily temperature forecasts also reduced mean CRPS"),
    ("Temperature thresholds use data from", "Thresholds for the temperature forecast use data from"),
    ("& With temperature (h) &", "& With temperature forecast (h) &"),
    ("The daily forecast with temperature improved on", "Chronos-3 Large with daily temperature forecasts improved on"),
    ("{Weather ensembles in the data overview}", "{Weather forecast ensembles in Fig.~\\paperref{fig:sources}a}"),
    ("shows the median of 51 temperatures on", "shows the median of 51 temperature forecasts on"),
    ("with the calendar and forecast temperature.", f"with the calendar and {TF}."),
    ("{Seasonal differences in the weather profiles}", "{Seasonal differences in the realised weather profiles}"),
    ("For the other weather variables we used", "For the other realised weather variables we used"),
    ("linear function of daily mean temperature with", "linear function of realised daily mean temperature with"),
    ("standard deviations below the mean temperature,", "standard deviations below the mean realised temperature,"),
    ("standard deviation below the mean irradiance,", "standard deviation below the mean realised irradiance,"),
    ("after accounting for month and temperature. On the wettest days", "after accounting for month and realised temperature. On the days with the most realised precipitation"),
    ("above the mean wind speed", "above the mean realised wind speed"),
    ("Few days lay further from the mean temperature.", "Few days lay further from the mean realised temperature."),
    ("under similar local weather conditions.", "under similar realised weather."),
    ("departures from the local weather mean as", "departures from the local mean of the realised weather as"),
    ("floor area, age, CHP and temperature the", "floor area, age, CHP and realised temperature the"),
    ("\\textbf{Temperature and demand by month", "\\textbf{Realised temperature and demand by month"),
    ("with distance for temperature than for electricity.", "with distance for realised temperature than for electricity."),
    ("and for local weather in the filled", "and for realised local weather in the filled"),
    ("received ensemble mean irradiance in the first", "received the ensemble mean irradiance forecast in the first"),
    ("\\emph{Adding solar irradiance}", "\\emph{Adding the irradiance forecast}"),
    ("the holiday calendar and issued temperature.", f"the holiday calendar and {TF}."),
    ("using ERA5 and 14\\,kW ($-73$ to 119) using CERRA temperature and humidity.", "using ERA5 and 14\\,kW ($-73$ to 119) using realised temperature and humidity from CERRA."),
    ("or 0.011 with CERRA temperature and humidity.", "or 0.011 with realised temperature and humidity from CERRA."),
    ("For the temperature series and classification in", "For the temperature forecast series and classification in"),
    ("within the temperature groups in", "within the temperature forecast groups in"),
    ("The mean correlation of daily values across sites", "The mean correlation of realised daily values across sites"),
    ("LightGBM also received irradiance spread and a solar index.", "LightGBM also received the spread of the irradiance forecasts and a solar index."),
    ("adds each input to LightGBM without irradiance. The baseline for visits also excludes irradiance and", "adds each input to LightGBM without the irradiance forecast. The baseline for visits also excludes this forecast and"),
]
ROWS = [  # table rows of the supplement, with the number expected
    (r"(?m)^(.*&) Daily temperature &", r"\1 Temperature forecast &", 19),
    (r"(?m)& Calendar and daily temperature &", "& Calendar and temperature forecast &", 1),
    (r"LightGBM, daily temperature & Chronos-3 Large, daily temperature &", "LightGBM, temperature forecast & Chronos-3 Large, temperature forecast &", 1),
    (r"(?m)^Temperature \(8\) &", "Temperature forecast (8) &", 2),
]


def main():
    folder, dry = Path(sys.argv[1]), "--dry" in sys.argv
    out, bad = {}, []
    for name, pairs in (("main.tex", MAIN), ("supplements.tex", SUPP)):
        s = (folder / name).read_text()
        for a, b in pairs:
            if s.count(a) != 1:
                bad.append(f"{name}: {s.count(a)} x {a}")
            s = s.replace(a, b)
        if name == "supplements.tex":
            for pattern, new, expected in ROWS:
                s, n = re.subn(pattern, new, s)
                if n != expected:
                    bad.append(f"{name}: {n} rows, expected {expected}: {pattern}")
        out[name] = s
    print("\n".join(bad) or "all phrases found")
    if not bad and not dry:
        for name, s in out.items():
            (folder / name).write_text(s)
        print("written")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
