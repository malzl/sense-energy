"""Writes part_events.tex. The macros are filled by build_second.py from the tables."""
from pathlib import Path

def c(sc, m, season="summer", days="extreme", g="All sites", out="mean", ci=True, f=".1f"):
    q = f"scenario=='{sc}' and model=='{m}' and season=='{season}' and days=='{days}' and issues=='own' and outcome=='{out}' and group=='{g}' and lead==0"
    return f"\\ci{{rich_changes|{q}|change,lo,hi|{f}}}\\%" if ci else f"\\val{{rich_changes|{q}|change|{f}}}\\%"

def e(ssp, period="2081-2100", g="All sites", season="summer", days="extreme", f=".1f", m="large"):
    q = f"model=='{m}' and season=='{season}' and days=='{days}' and outcome=='mean' and group=='{g}' and scenario=='{ssp}' and period=='{period}'"
    return f"\\val{{emission_scenarios|{q}|change|{f}}}\\%"

def o(m, season="summer", weather="issued", ci=True, f="a.1f"):
    q = f"season=='{season}' and weather=='{weather}' and model=='{m}'"
    return f"\\ci{{outside_sites|{q}|difference,lo,hi|{f}}}" if ci else f"\\val{{outside_sites|{q}|difference|{f}}}"

def r(sc, col, season="summer"):
    return f"\\val{{outside_range|scenario=='{sc}' and season=='{season}'|{col}|.0f}}"

def s(level, sc="s2026", season="summer", g="All sites", ci=True, f=".0f"):
    """Change of a quantile of the daily peak (Chronos-3 Base)."""
    q = f"model=='base' and scenario=='{sc}' and season=='{season}' and days=='extreme' and group=='{g}' and outcome=='peak' and abs(level-{level})<1e-6"
    return f"\\ci{{distribution_shift|{q}|change,lo,hi|{f}}}\\%" if ci else f"\\val{{distribution_shift|{q}|change|{f}}}\\%"


def wide(m, sc="s2026", ci=True):
    q = f"model=='{m}' and scenario=='{sc}' and group=='All sites' and level!=level"
    return f"\\ci{{distribution_half|{q}|change,lo,hi|.0f}}\\%" if ci else f"\\val{{distribution_half|{q}|change|.0f}}\\%"


def t(m, level, days="hot", outcome="half-hour", ci=False, f=".0f"):
    """Share of the readings below a quantile."""
    q = f"model=='{m}' and outcome=='{outcome}' and days=='{days}' and abs(level-{level})<1e-6"
    return f"\\ci{{distribution_tails|{q}|below,lo,hi|{f}}}\\%" if ci else f"\\val{{distribution_tails|{q}|below|{f}}}\\%"


def h(col, sc="s2026", f=".1f"):
    q = f"model=='base' and scenario=='{sc}' and season=='summer' and days=='extreme' and group=='All sites except acute with CHP'"
    return f"\\val{{new_highs|{q}|{col}|{f}}}\\%"


def k(col, f=".1f"):
    return f"\\val{{new_highs_check|days=='summer' and group=='All sites except acute with CHP'|{col}|{f}}}\\%"


def w(m, lead=0, ci=True):
    q = f"model=='{m}' and group=='All sites' and lead=={lead}"
    return f"\\ci{{rich_weather_errors|{q}|difference,lo,hi|a.2f}}" if ci else f"\\val{{rich_weather_errors|{q}|difference|a.2f}}"


def x(source, beyond, side="heat", ci=True, f="a.1f"):
    q = f"side=='{side}' and source=='{source}' and outcome=='median' and beyond=={beyond}"
    return f"\\ci{{extrapolation|{q}|change,lo,hi|{f}}}\\%" if ci else f"\\val{{extrapolation|{q}|change|{f}}}\\%"


def slope(source, where, side="heat"):
    q = f"side=='{side}' and source=='{source}' and outcome=='median, slope {where}'"
    return f"\\ci{{extrapolation|{q}|change,lo,hi|.1f}}\\%"


def ref(model, group):
    """Change on the hottest days of summer 2026 in the first report, for example expected from the readings."""
    q = f"scenario=='s2026' and model=='{model}' and season=='summer' and days!='all' and issues=='all' and outcome=='mean' and group=='{group}' and lead==0"
    return f"\\val{{scenario_changes|{q}|change|.0f}}\\%"


def cl(kind, col, f=".0f", ci=True):
    q = f"kind=='{kind}'"
    return f"\\ci{{clinical_heating|{q}|{col},{col}_lo,{col}_hi|{f}}}\\%" if ci else f"\\val{{clinical_heating|{q}|{col}|{f}}}"


A, W = "Acute hospitals", "winter"
text = rf"""\section{{Heat and cold with five weather variables}}

The first report changed only temperature. Heat waves, however, are also sunny and dry, and cold spells can be windy. We therefore repeated the runs with all five weather variables that the models of the article receive: temperature, irradiance, humidity, wind speed and precipitation. We gave the dates of the test period the weather of four past events and of climates that are 2, 3 and 4\,$^\circ$C warmer than before industry. Sites, periods, issue time and lead times did not change, and no model was trained again.

Heat and cold both increase demand, and cold increases it more. Chronos-3 Large, the most accurate model of the article, gives an increase of {c("s2026","large")} on the hottest 5\% of days in the weather of summer 2026 (Fig.~\ref{{fig:events}}). The linear regression gives almost the same value, {c("s2026","regression")}, although it works in a different way, and Chronos-3 Base gives {c("s2026","base")}. At acute hospitals, the values are {c("s2026","large",g=A)} and {c("s2026","regression",g=A)}. On the coldest days of the winter of 2010 to 2011, Chronos-3 Large gives {c("w2010","large",W,ci=False)}, TimeXer {c("w2010","timexer",W,ci=False)} and the regression {c("w2010","regression",W,ci=False)}. These cold days come from three fortnights, which is too few for a confidence interval.

The daily peak increases more than the mean in all six models. With Chronos-3 Large, the highest half-hour of the median forecast increases by {c("s2026","large",out="peak",ci=False)} on the hottest days and by {c("w2010","large",W,out="peak",ci=False)} on the coldest days. Extreme weather is therefore first a question of the capacity of the connection and only then one of energy.

A warmer climate makes the same summer worse. If a summer like that of 2026 occurred in a climate that is 4\,$^\circ$C warmer than before industry, demand on its hottest days would increase by {c("s2026g4","large")} with Chronos-3 Large, and by {c("s2026g4","large",g=A)} at acute hospitals. A winter like that of 2010 to 2011 would still increase demand on its coldest days by {c("w2010g4","large",W,ci=False)}, instead of {c("w2010","large",W,ci=False)} today. Cold spells therefore remain important for plans, even in a much warmer climate.

Three models react less. On the hottest days, LightGBM gives {c("s2026","lightgbm")}, Chronos-2 {c("s2026","chronos2")} and TimeXer {c("s2026","timexer")}. The next section shows that these models already react weakly to temperatures that they know.

\begin{{figure}}[t]
\single{{night_events}}
\caption{{\textbf{{Change in demand in the weather of four past events.}} Each panel shows how mean demand changes when the dates of the test period receive the weather of a past event, compared with the forecasts for the weather of the test period. We show the hottest or coldest 5\% of days of each site. All five weather variables change together. The three Chronos models ran on every second or third issue. Lines show 95\% confidence intervals from fortnights. They are absent where the days come from fewer than four fortnights.}}
\label{{fig:events}}
\end{{figure}}

\begin{{figure}}[t]
\single{{night_variables}}
\caption{{\textbf{{Contribution of each weather variable.}} Only one variable at a time receives the values of the past event, and the others keep the values of the test period. The last column changes all five together. Temperature explains most of the change in all models except TimeXer in hot weather. For Chronos-3 Large we ran only temperature and all five variables, and for Chronos-3 Base also irradiance. Lines show 95\% confidence intervals from fortnights. They are absent for the winter because its coldest days come from three fortnights.}}
\label{{fig:variables}}
\end{{figure}}

Temperature is the variable that matters most. When only temperature changed, demand on the hottest days increased by {c("s2026@temp","large",ci=False)} with Chronos-3 Large, compared with {c("s2026","large",ci=False)} for all five variables (Fig.~\ref{{fig:variables}}). In cold weather, the values were {c("w2010@temp","large",W,ci=False)} and {c("w2010","large",W,ci=False)}. With the regression, LightGBM, TimeXer and Chronos-2, temperature alone gave nearly the full effect in cold weather. More irradiance reduced demand on the hottest days in three models: by {c("s2026@sun","regression",f="a.1f")} with the regression, {c("s2026@sun","chronos2",f="a.1f")} with Chronos-2 and {c("s2026@sun","base",f="a.1f")} with Chronos-3 Base. A possible reason is that sites with solar panels then buy less from the grid. Wind and precipitation had little effect. TimeXer is an exception in heat: it hardly reacted to temperature alone. For plans, this means that a good temperature scenario matters most, and that a sunny heat wave needs slightly less electricity from the grid than a cloudy one.

\begin{{figure}}[t]
\single{{night_errors}}
\caption{{\textbf{{Realised weather and weather forecasts.}} The first two panels show the change in demand on the hottest and coldest days when the models receive the realised weather of the event (solid) or the same weather with the errors of real weather forecasts (dashed). The third panel shows how much the CRPS changes in the test period when the realised weather replaces the weather forecast. Values below zero mean a better forecast. The values of Chronos-3 Large vary more from day to day because it ran on every third issue. Chronos-3 Large with realised weather is missing in the third panel, because this run was not complete. Lines show 95\% confidence intervals from fortnights.}}
\label{{fig:errors}}
\end{{figure}}

The errors of weather forecasts change the result for extreme days only slightly. When we added the errors that weather forecasts had on the same dates, the change in demand on the hottest days of 2026 was {c("s2026f","large",ci=False)} instead of {c("s2026","large",ci=False)} with Chronos-3 Large, and {c("s2026f","regression",ci=False)} instead of {c("s2026","regression",ci=False)} with the regression (Fig.~\ref{{fig:errors}}). On the coldest days of 2010 to 2011, it was {c("w2010f","large",W,ci=False)} instead of {c("w2010","large",W,ci=False)} with Chronos-3 Large.

For everyday forecasts, a better weather forecast helps mainly at long lead times, and only models that use temperature well can benefit. With Chronos-3 Base, realised weather reduced the CRPS by {w("base")} percentage points on average and by {w("base",7)} points on the seventh day, which is about 5\% of the error on that day. On the first day we found no gain. The values for Chronos-2 and the regression are smaller but show the same pattern. For LightGBM and TimeXer, the difference was close to zero.

\section{{Beyond the temperatures that the models know}}\label{{sec:beyond}}

Most extreme days in our scenarios are outside the observed range, so the models must continue a relation that they could not learn there. In summer 2026, {r("s2026","outside_extreme")}\% of the hottest days were hotter than every day of the estimation period at the same site. For the coldest days of 2010 to 2011, the value is {r("w2010","outside_extreme",W)}\%. Each scenario is a counterfactual forecast: the hospital, the date and all past readings stay the same, and only the weather after the time of issue changes. To see what the models do outside the known range, we combined all scenarios into one curve for each model (Fig.~\ref{{fig:beyond}}).

In heat, Chronos-3 continues almost in a straight line. Demand increases by {slope("large","inside")} for each $^\circ$C just below the hottest day of the estimation period and by {slope("large","outside")} for each $^\circ$C above it. We found no sign that the reaction stops at the edge of the known range. The scenarios reach about 8\,$^\circ$C beyond this edge. LightGBM and TimeXer react weakly on both sides of the edge. In cold weather, the interval of Chronos-3 Large beyond the edge includes zero, so results for extreme cold are less certain than those for extreme heat.

The readings are steeper than all models. In the last 4\,$^\circ$C below the edge, measured demand increased by {x("readings, all years",-4)} in three summers. In the scenarios of Chronos-3 Large, the same step gives only {x("large",-4)}. Its usual forecasts for days that were really hot give {x("large, usual forecasts",-4,ci=False)}. A possible reason for this difference is that the readings before a real heat wave already contain some of the additional demand, but in a scenario they do not. In cold weather, the step from 12\,$^\circ$C above the edge to the edge increases demand by {x("readings, all years",-12,"cold")} in the readings and by {x("large",-12,"cold")} in the scenarios.

\begin{{figure}}[t]
\single{{night_extrapolation}}
\caption{{\textbf{{Demand inside and outside the range of temperatures that the models know.}} The horizontal axis shows how far the temperature of a day is from the hottest (left) or coldest (right) day of the same site in the training data. All values are relative to demand at this edge. Coloured lines show the six models in all scenarios together. The black line shows the readings from June 2023 to May 2026. It ends at the edge because few days were more extreme. All models react less than the readings, and Chronos-3 and the regression continue outside the range with a similar slope in heat. Acute hospitals with combined heat and power are not included. Areas and thin lines show 95\% confidence intervals from fortnights.}}
\label{{fig:beyond}}
\end{{figure}}

The few measured days beyond the edge confirm this. In summer 2025, some days were hotter than the whole estimation period. On these days, demand was {o("measured")}\% higher than on other days at the median site, but the median error of the models was between {o("regression",ci=False)}\% (regression) and {o("chronos2",ci=False)}\% (Chronos-2) of mean demand, always too low. For Chronos-3 Large it was {o("large")}\%. A perfect weather forecast did not change this (LightGBM, {o("lightgbm",weather="realised",ci=False)}\% instead of {o("lightgbm",ci=False)}\%). The values in Fig.~\ref{{fig:events}} are therefore lower estimates for heat. The first report used a relation that was fitted to the readings and that continues beyond the edge. For the hottest days of 2026, it gives {ref("relation","Other inpatient")} at other inpatient sites and {ref("relation","Other clinical")} at other clinical sites, more than twice the values of Chronos-3 Large ({c("s2026","large",g="Other inpatient sites",ci=False,f=".0f")} and {c("s2026","large",g="Other clinical sites",ci=False,f=".0f")}). This comparison excludes acute hospitals with combined heat and power, because an outage of their own plant also increases demand on the grid.

\section{{Extreme weather also makes demand less certain}}\label{{sec:distribution}}

A plan for extreme days needs more than the most likely demand. It needs the demand that is rarely exceeded. Chronos-3 fits this question well. It predicts 103 quantiles between 0.1 and 99.9\%, and its design keeps them in order, so that they never cross. Each forecast is therefore a complete distribution, from which we can read any probability. In addition, Chronos-3 predicts the distribution of the daily peak directly. We used Chronos-3 Base for the daily peak, because the daily distributions of Chronos-3 Large for the weather of the test period were not available for this draft. The CRPS of both models is almost the same (9.1\%).

Extreme weather makes the range of demand wider, and not only higher. On the hottest days of summer 2026, the median of the daily peak increases by {s(0.5)}, but its 99\% quantile increases by {s(0.99)} (Fig.~\ref{{fig:distribution}}). At acute hospitals, the values are {s(0.5,g=A)} and {s(0.99,g=A)}. The range that contains 80\% of the half-hourly demand becomes {wide("large")} wider with Chronos-3 Large and {wide("base")} wider with Chronos-3 Base. Chronos-2 and TimeXer show the same direction, although the interval of Chronos-2 includes zero in 2026. The regression and LightGBM cannot show it, because the width of their range hardly depends on the weather. A plan that adds the usual reserve to a higher median would therefore be too low on extreme days.

\begin{{figure}}[t]
\single{{night_distribution}}
\caption{{\textbf{{Change in the full distribution of demand.}} The upper panels show how much each quantile of the daily peak changes in the weather of a past event, on the hottest or coldest 5\% of days of each site (Chronos-3 Base). The 99\% quantile is the peak that is exceeded with a probability of 1\%. It increases much more than the median, so extreme days need a larger reserve. The lower left panel shows the change in the width of the range that contains 80\% of the half-hourly demand, for all models. The lower right panel compares the forecasts with readings on days in the test period that were hotter than all training data. The black line shows correct quantiles. Points below it mean that demand was higher than predicted more often than it should be. The highest quantiles of the neural models stay closer to the line than those of LightGBM. Areas and lines show 95\% confidence intervals from fortnights. They are absent where the days come from fewer than four fortnights.}}
\label{{fig:distribution}}
\end{{figure}}

The readings support the upper quantiles of Chronos-3. On usual summer days, {t("large",0.99,"usual",f=".1f")} of the half-hourly readings were below its 99\% quantile and {t("large",0.5,"usual",f=".1f")} were below its median, so the distribution is almost exactly correct. On days that were hotter than all training data, only {t("large",0.5,ci=True)} were below the median, which confirms that the median reacts too weakly. However, {t("large",0.99,ci=True)} were still below the 99\% quantile. TimeXer gave the same value, but LightGBM only {t("lightgbm",0.99,ci=True)}. For the daily peak, the 99\% quantile of Chronos-3 Base contained {t("base",0.99,outcome="daily peak",ci=True)} of the readings on these days. For extreme days, the 99\% quantile of the daily peak is therefore a safer basis for plans than the median.

The distribution also shows how often a site would exceed its previous limits. In the weather of summer 2026, the probability that the peak of one of the hottest days is above the highest demand of the estimation period increases from {h("now")} to {h("then")}. In a climate that is 4\,$^\circ$C warmer, it increases to {h("then","s2026g4")}. These values exclude acute hospitals with combined heat and power, whose highest readings come from outages of their own plant. The ratio is more reliable than the level: in the summer of the test period, Chronos-3 Base predicted {k("forecast")} on average, but such peaks occurred on only {k("measured")} of the days.

\section{{Why other clinical sites react so strongly to cold}}\label{{sec:clinical}}

The group of other clinical sites shows by far the largest change in cold weather (Fig.~\ref{{fig:distribution}}). It contains 40 sites without inpatients: 15 general healthcare sites, 12 treatment centres and clinics, 6 community hospitals without beds, 3 day hospitals and 4 others. To find the cause, we divided the sites by their measured reaction to cold in the estimation period only, and then looked at later readings and at the scenarios. Ten sites in eight trusts increased their demand by at least 3\% for each $^\circ$C colder. We call this a strong reaction.

These ten sites explain the pattern. On the coldest days of the winter of 2010 to 2011, the 99\% quantile of their daily peak increases by {cl("other clinical, strong","w2010_99")} (Fig.~\ref{{fig:clinical}}). At the other 30 sites, it increases by {cl("other clinical, weak","w2010_99")}, which is similar to acute hospitals ({cl("acute","w2010_99",ci=False)}\%) and to most other inpatient sites ({cl("other inpatient, weak","w2010_99",ci=False)}\%). Three other inpatient sites also react strongly. The clinical group is therefore not special, but it contains more sites of this kind.

Electric heating is the most likely reason. At the ten sites, demand increases mainly between 08:00 and 16:00, when clinics are open and heated. Of the five sites with an energy return, three report no fuel for heating, compared with one of 20 sites with a weak reaction. In all of England, about 14\% of the sites without inpatients report no fuel or bought heat, and these sites use almost twice as much electricity per floor area as the others (median, 95 and 51\,kWh per m$^2$). However, the energy certificates do not confirm electric heating at the ten sites, and they can describe another building at the same address. We therefore see heating as a likely explanation and not as a proven one.

\begin{{figure}}[t]
\single{{night_clinical}}
\caption{{\textbf{{Sites that react strongly to cold.}} The left panel compares the measured reaction of each site in the estimation period (June 2023 to January 2025) with the change that Chronos-3 Base predicts for the coldest days of the winter of 2010 to 2011. The centre panel shows at what time of day demand increases when it is colder, for the two kinds of other clinical sites in the test period. The right panel shows how each quantile of the daily peak changes. The ten sites with a strong reaction explain why the group of other clinical sites looks different. The other 30 sites react like acute and most other inpatient sites. Areas show 95\% confidence intervals from trusts.}}
\label{{fig:clinical}}
\end{{figure}}

The readings show that the forecasts for these sites are reasonable. On the coldest tenth of the winter days in the test period, 98\% (90 to 100) of the measured daily peaks were below the 99\% quantile. The sites are small: together they use {cl("other clinical, strong","share_of_demand",".1f",ci=False)}\% of the electricity of our sample. They therefore matter for the connection of each site and not for the total. They also show what electric heating could mean for larger hospitals: peak demand would then depend strongly on the coldest days. One caution remains. At one of the ten sites, the strong reaction was no longer visible in the test period, but the model still predicts a large increase. Without this site, the mean change of the 99\% quantile is 140\%.

\section{{Emission scenarios of the IPCC}}

To connect these results with climate policy, we read them at the warming that the IPCC gives for each emission scenario (Sixth Assessment Report, Working Group I, Table SPM.1). The effect depends mostly on the scenario only after the middle of the century. With Chronos-3 Large, mean demand on the hottest days changes by {e("SSP1-2.6")} in 2081 to 2100 in SSP1-2.6, by {e("SSP2-4.5")} in SSP2-4.5 and by {e("SSP5-8.5")} in SSP5-8.5, compared with today (Fig.~\ref{{fig:emission}}). At acute hospitals, the values are {e("SSP1-2.6",g=A)}, {e("SSP2-4.5",g=A)} and {e("SSP5-8.5",g=A)}. The regression gives the same value at acute hospitals ({e("SSP5-8.5",g=A,m="regression")} in SSP5-8.5), but a higher one for all sites ({e("SSP5-8.5",m="regression")}). On the coldest days, demand decreases by {e("SSP5-8.5",season="winter",f="a.1f")} in SSP5-8.5. Over a full year, the two effects almost cancel for all sites together ({e("SSP5-8.5",season="year",days="all")} in SSP5-8.5), but demand at acute hospitals increases by {e("SSP5-8.5",g=A,season="year",days="all")}. A warmer climate therefore changes when hospitals need electricity more than how much they need.

\begin{{figure}}[t]
\single{{night_emission}}
\caption{{\textbf{{Change in demand in four emission scenarios.}} Change against a climate that is 1.5\,$^\circ$C warmer than before industry, which stands for the present. Hospitals, equipment and efficiency stay as they are today, so the figure shows the effect of weather only. Symbols show the best estimate of global warming and lines its very likely range. They do not include the uncertainty of the demand model. Values above 4\,$^\circ$C continue the step from 3 to 4\,$^\circ$C. Values are from Chronos-3 Large, which ran on every eighth issue.}}
\label{{fig:emission}}
\end{{figure}}
"""
if __name__ == "__main__":
    Path(__file__).with_name("part_events.tex").write_text(text)
