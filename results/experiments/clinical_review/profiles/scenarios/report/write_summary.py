"""Writes part_summary.tex and part_end.tex with the same macros as the section on extreme weather."""
from pathlib import Path

from write_events import A, W, c, e, o, s, t

HERE = Path(__file__).parent
L = "hierarchy/levels|model=='large' and inputs=='temperature' and lead==0 and "
summary = rf"""\noindent\textbf{{Main results}}
\begin{{itemize}}\setlength{{\itemsep}}{{1pt}}
\item \textbf{{Extreme weather.}} On the hottest days in the weather of summer 2026, mean demand increases by {c("s2026","large")} with Chronos-3 Large, and by {c("s2026","large",g=A)} at acute hospitals. The linear regression gives almost the same values. Three other models give 2 to 3\%. The coldest days of a winter like that of 2010 to 2011 need more: {c("w2010","large",W,ci=False)}. Temperature causes most of this.
\item \textbf{{The range becomes wider.}} Chronos-3 predicts 103 quantiles that never cross, so we can read the full distribution. On the hottest days, the median of the daily peak increases by {s(0.5,ci=False)}, but the peak that is exceeded with a probability of 1\% increases by {s(0.99,ci=False)}. Plans that add the usual reserve to a higher median would be too low.
\item \textbf{{Plan with the upper quantiles.}} On days hotter than the training data, demand at the median site was {o("measured",ci=False)}\% higher than usual, and the median forecasts missed at least half of this increase, even with perfect weather forecasts. The 99\% quantile of the daily peak still contained {t("base",0.99,outcome="daily peak")} of the readings.
\item \textbf{{Beyond the known range.}} About 95\% of the most extreme scenario days are outside the training data. In heat, Chronos-3 continues its relation there without a break. However, measured demand outside acute hospitals reacts about twice as strongly as in the scenarios, so our values are lower estimates.
\item \textbf{{Other clinical sites.}} Ten small sites, probably with electric heating, cause the strong reaction of this group to cold. The other 30 sites react like the rest of the estate.
\item \textbf{{Emission scenarios.}} By the end of the century, demand on the hottest days changes by {e("SSP1-2.6")} with low emissions and by {e("SSP5-8.5")} with very high emissions. Demand over the full year hardly changes.
\item \textbf{{From meter to region.}} The best method is to forecast each meter and add up. For Chronos-3 Large, this reduced the CRPS of the sum of all sites by \val{{{L}level=='total' and method=='bottom'|change|a.1f}}\%. Combining the forecasts of all levels did not improve single sites. The 99\% quantiles of the sites must not be added: for all sites together, this gives a reserve that is more than twice as large as necessary.
\item \textbf{{Why.}} Each hospital has its own errors. Sites of the same trust do not miss together more often than other sites, although the trust explains a small part of their annual use.
\item \textbf{{Place.}} We found no difference between north and south, London and the rest, or towns and countryside that we can attribute to the location. Kriging and the deprivation of the surroundings did not explain demand either. The trust and the type of hospital matter more than the location.
\item \textbf{{A problem in the data.}} Six of our 26 other inpatient sites report no inpatient rooms or meals and have the working week of a clinic. This affects numbers in the article.
\end{{itemize}}
"""
end = r"""\clearpage
\section{What this means for the article}

Three results could support the article directly. First, extreme weather increases demand and also makes it less certain. The median forecast reacts too weakly to weather that the models have not seen, but the upper quantiles hold much better, and the readings confirm both. Part three can therefore give a clear message: plan extreme days with the full distribution and not with the median. Second, a trust or a region can add up the forecasts of its sites, but it must add draws from the distributions and not the quantiles. This needs no further model. Third, the absence of regional patterns answers a question that reviewers are likely to ask. The other results fit better in the supplement.

\medskip\noindent\textbf{Decisions for you}
\begin{enumerate}\setlength{\itemsep}{1pt}
\item Should the six sites without inpatients move from ``other inpatient'' to ``other clinical''? We recommend a sensitivity analysis in the supplement and no change of the groups, because the groups follow the official site types and the CRPS hardly changes.
\item Should part three contain extreme weather and the sum from meter to region, or only extreme weather? We recommend both, with one figure each.
\end{enumerate}

\section{Limits}

\begin{itemize}\setlength{\itemsep}{1pt}
\item The scenarios show the reaction of models, not measured demand. Only the days in summer 2025 that were hotter than the training data allow a direct check. They come from four fortnights.
\item The coldest days of the past winters fall in two or three fortnights. We therefore give no confidence intervals for them.
\item Hospitals, equipment and behaviour stay as they are. New cooling or heat pumps would change the reaction to weather.
\item The distribution of the daily peak is from Chronos-3 Base. We will add the values of Chronos-3 Large. The probability of new highest values is too high in level, so only its ratio should be used.
\item The runs of the Chronos models cover every second to eighth issue, and the run of Chronos-3 Large with realised weather was not completed.
\item For humidity, wind and precipitation, we used the median change of 12 climate models, but not the differences between these models. Four of their files were not available.
\item The sums cover 67 or 77 sites of our sample, not all hospitals in England. London has four sites, rural areas have eight, and the 10 northern sites belong to two trusts.
\item We planned the runs, the comparison of joint forecasts and the hypotheses about deprivation before we saw their results. The clusters, the check on days beyond the training data, the analysis of the full distribution, the curves beyond the known range, the division of the other clinical sites, the sums of quantiles and the analysis of shared errors in heat are exploratory.
\end{itemize}

\noindent{\small\textbf{Sources.} Weather: ERA5 (Copernicus Climate Change Service) and forecasts of ECMWF. Climate change: NEX-GDDP-CMIP6 (NASA). Warming of the emission scenarios: IPCC, Climate Change 2021: The Physical Science Basis, Summary for Policymakers, Table SPM.1. Estates: ERIC (NHS England). Beds: KH03 (NHS England). Neighbourhoods: English Indices of Deprivation 2025, Census 2021 and sub-regional fuel poverty data.\par}
"""
(HERE / "part_summary.tex").write_text(summary)
(HERE / "part_end.tex").write_text(end)
