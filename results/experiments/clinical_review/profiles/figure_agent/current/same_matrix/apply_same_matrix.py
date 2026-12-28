"""One-time edit of 25 December 2026: every main-text forecast number from the daily seven-day test.

Do not rerun. Exact replacements only; the backup is in ../backup_before_same_matrix.
"""

import hashlib
from pathlib import Path

import pandas as pd

REV = Path(__file__).resolve().parents[3] / "revision"
EXPECT = {"main.tex": "0227f17bcf62449b", "supplements.tex": "37fd2edd98aa2f"}
T = {n: (REV / n).read_text() for n in EXPECT}
for n, h in EXPECT.items():
    assert hashlib.sha256(T[n].encode()).hexdigest().startswith(h), n


def sub(name, old, new):
    assert T[name].count(old) == 1, (name, T[name].count(old), old[:70])
    T[name] = T[name].replace(old, new)


M, S = "main.tex", "supplements.tex"
for n in (M, S):
    sub(n, "\\DisplayNumber{tab:placedetails}{21}\n",
        "\\DisplayNumber{tab:placedetails}{21}\n\\DisplayNumber{tab:calibrated}{22}\n\\DisplayNumber{tab:twotests}{23}\n")  # fmt: skip

# ---------------------------------------------------------------- article, Results
sub(M, "In an additional test, we predicted the next calendar day (i.e., midnight to midnight) and included 22 earlier bank holidays. For each 10 percentage points of weekend decrease, the CRPS on bank holidays decreased by a further 3.21 percentage points (95\\% CI, 2.41--4.01).",
    "Across all sites and the 11 bank holidays, the CRPS decreased by a further 2.18 percentage points for each 10 percentage points of weekend decrease (95\\% CI, 1.22--3.15).")  # fmt: skip
sub(M, "although a temperature forecast is less accurate at a long lead time. The effect was larger when hot or cold weather continued for several days. In the test for the next calendar day, we defined a spell as three or more consecutive days with a hot forecast or with a cold forecast. The CRPS decreased by 0.81 percentage points (0.64--1.19) in cold spells and by 0.80 (0.56--1.17) in hot spells, compared with 0.47 (0.41--0.54) on days with a moderate forecast.",
    "although a temperature forecast is less accurate at a long lead time. A different temperature forecast, the mean of four calibrated forecasts, also decreased the weekly CRPS at all 77 sites (0.64; 0.51--0.81). The effect was larger when hot or cold weather continued for several days. We defined a spell as three or more consecutive days with a hot forecast or with a cold forecast. On the first complete day after issue (i.e., midnight to midnight), the CRPS decreased by 0.85 percentage points (0.58--1.27) in cold spells and by 0.88 (0.72--1.10) in hot spells, compared with 0.47 (0.41--0.53) on days with a moderate forecast.")  # fmt: skip
sub(M, "With a hot forecast, 46.8\\% of the daily peaks occurred between noon and 18:00, compared with 23.6\\% with a moderate forecast. The difference was 23.2 percentage points (95\\% CI, 7.5--39.5).",
    "With a hot forecast, 48.9\\% of the daily peaks occurred between noon and 18:00, compared with 22.6\\% with a moderate forecast. The difference was 26.4 percentage points (95\\% CI, 15.0--36.6).")  # fmt: skip
sub(M, "included the peak on 75.8\\% of the days. A fixed period for each hospital included it on 68.8\\% of the days (difference, 6.9 percentage points; 1.1--15.6).",
    "included the peak on 74.0\\% of the days. A fixed period for each hospital included it on 67.4\\% of the days (difference, 6.7 percentage points; 1.2--15.5).")  # fmt: skip
sub(M, "(Spearman rank correlation, 0.65). The same was true for hot days (0.64). However, the reaction to cold gave no information about hot days ($-0.01$), and the reaction to heat gave no information about cold days (0.01). A trust should therefore examine the two reactions separately. The meter readings of one earlier year are sufficient for this, and they show",
    "(Spearman rank correlation, 0.49). The same was true for hot days (0.61). However, the reaction to cold gave little information about hot days (0.09), and the reaction to heat gave little information about cold days (0.06). A trust should therefore examine the two reactions separately. The 20 months of meter readings in the estimation period were sufficient for this, and they show")  # fmt: skip

# ---------------------------------------------------------------- article, Discussion
sub(M, "One fortnight contained 64\\% of the observations in cold spells (Supplementary Figs.~\\suppref{fig:covariates} and~\\suppref{fig:weather}). When we excluded this fortnight, the temperature forecast decreased the CRPS even more. The hot afternoons in the test period occurred in only six fortnights. The results were similar in the previous year (Supplementary Tables~\\suppref{tab:peaktime} and~\\suppref{tab:windowchecks}) and with typical seasonal temperatures as the reference (Supplementary Table~\\suppref{tab:temperaturechecks}). The relation with earlier cold and hot days was also present for LightGBM on cold days, but its confidence interval included zero on hot days (Supplementary Fig.~\\suppref{fig:weatherhistory}).",
    "The cold spells occurred in only seven fortnights, and one of them contained 37\\% of the observations. When we excluded this fortnight, the temperature forecast decreased the CRPS even more. The hot afternoons occurred in only nine fortnights. The results for Chronos-3 Large were similar with a calibrated temperature forecast (Supplementary Table~\\suppref{tab:calibrated}) and in a separate next-day test with different dates for estimation (Supplementary Table~\\suppref{tab:twotests}, Supplementary Figs.~\\suppref{fig:covariates} and~\\suppref{fig:weather}). They were also similar in the previous year (Supplementary Tables~\\suppref{tab:peaktime} and~\\suppref{tab:windowchecks}) and with typical seasonal temperatures as the reference (Supplementary Table~\\suppref{tab:temperaturechecks}). The relation with earlier cold and hot days was also present for LightGBM, but it was weaker (Supplementary Fig.~\\suppref{fig:weatherhistory}).")  # fmt: skip

# ---------------------------------------------------------------- article, Methods
sub(M, "We then used our framework in two tests. The seven-day test followed each forecast from the time of issue to the end of one week (Figs.~\\ref{fig:benchmark},~\\ref{fig:errors} and~\\ref{fig:sources}). The next-day test covered the next calendar day from midnight to midnight, so we could compare complete days, including bank holidays. We also used the next-day test to examine hot and cold spells, the time of the daily peak and peaks across the sites of a trust. Some observations occurred in both tests, although the dates for estimation, validation and the test differed.",
    "We then used our framework in one seven-day test. Each model gave one forecast per day at 16:30, and we followed each forecast from the time of issue to the end of one week (Figs.~\\ref{fig:benchmark},~\\ref{fig:errors} and~\\ref{fig:sources}). All models had the same dates for estimation, validation and the test, and in each comparison they had the same sources of information. To examine hot and cold spells and the time of the daily peak, we used the first complete day of each forecast, from midnight to midnight. Only the test of visits used other dates, because the visit estimates cover only 2024. As a check, we also did a separate next-day test with different dates for estimation, validation and the test.")  # fmt: skip
sub(M, "For the next-day test, we used later dates for estimation and validation. We estimated the models",
    "For the separate next-day test, we used later dates for estimation and validation. We estimated the models")  # fmt: skip
sub(M, "The next-day analyses of temperature forecasts, peaks and dependence were exploratory. We specified the spatial comparisons, peak calibration and schedules after we examined the forecasts. To check the results for a different period, we made the same comparisons for the previous year.",
    "The analyses of hot and cold days, peaks and dependence were exploratory. We specified the spatial comparisons, peak calibration and schedules after we examined the forecasts. We did these analyses first with the next-day test and then with the seven-day test. To check the results for a different period, we made the same next-day comparisons for the previous year.")  # fmt: skip
sub(M, "We used realised weather from reanalyses only to describe past conditions.",
    "We used realised weather from reanalyses only to describe past conditions and to calibrate the temperature forecasts in one robustness check.")  # fmt: skip
sub(M, "\\subsection{Next-day test of the calendar and temperature forecasts}",
    "\\subsection{Bank holidays, hot and cold days and peak times}")  # fmt: skip
sub(M, "We examined seven test holidays and 22 earlier holidays. We regressed the decrease in CRPS on the percentage decrease in daytime demand at weekends in the previous 12 weeks. We resampled complete holiday periods to keep common dates together.",
    "The test period had 11 weekday bank holidays. We regressed the decrease in CRPS in the first 24 hours on the percentage decrease in daytime demand at weekends in the previous 12 weeks. We resampled complete holiday periods to keep common dates together. The separate next-day test also included 22 earlier holidays.")  # fmt: skip
sub(M, "For the next-day test, we compared Chronos-3 Large and LightGBM with temperature forecasts from the THORPEX Interactive Grand Global Ensemble (TIGGE) archive~\\cite{tigge}. We selected the ECMWF control forecast of air temperature at 2\\,m and assumed that the 00:00 UTC forecast was available eight hours later. We calculated local percentiles of daily mean temperature forecasts from June 2023 to May 2025. Cold days",
    "To examine hot and cold days, we used the first complete day of each seven-day forecast, which starts 7.5 hours and ends 31.5 hours after issue. We used the same temperature forecast as the models and calculated local percentiles of its daily mean in the estimation period. For the separate next-day test, we used the ECMWF control forecast from the THORPEX Interactive Grand Global Ensemble (TIGGE) archive~\\cite{tigge} and percentiles from June 2023 to May 2025. Cold days")  # fmt: skip
sub(M, "We also tested if high demand on earlier cold or hot days predicted later decreases in CRPS.",
    "We also tested if high demand on cold or hot days in the estimation period predicted later decreases in CRPS. We used the 76 sites with five or more matched days of each type.")  # fmt: skip
sub(M, "We had complete readings and 28 earlier days of errors for 21,240 daily site records on 311 dates.",
    "At the 11 acute hospitals, we had complete readings and 28 earlier days of errors for 3,483 daily records on 370 dates from 30 April 2025.")  # fmt: skip
sub(M, "For the fixed period, we used complete days from 7 December 2022 to 31 May before each forecast period.",
    "For the fixed period, we used complete days in the estimation period.")  # fmt: skip
sub(M, "Local temperature forecast thresholds used June 2023 to May 2024 for the earlier forecasts. For test forecasts, they used June 2023 to May 2025. We used observed peaks",
    "Local temperature forecast thresholds came from the estimation period. We used observed peaks")  # fmt: skip
sub(M, "To estimate uncertainty in the difference between the two schedules, we applied",
    "To estimate uncertainty in the differences between the two schedules and between hot and moderate afternoons, we applied")  # fmt: skip
sub(M, "We tested local temperature forecasts and recent readings at other sites.",
    "We repeated the seven-day test with a different temperature forecast, i.e., the mean of four ensemble members that we calibrated with earlier forecasts and ERA5 data. We tested local temperature forecasts and recent readings at other sites.")  # fmt: skip

# ---------------------------------------------------------------- supplement
sub(S, "We used each pretrained model separately at each site. Chronos-2 used up to 8,192 previous half-hours and the two Chronos-3 models used up to 32,768.",
    "We used each pretrained model separately at each site. Chronos-2 used up to 8,192 previous half-hours and the two Chronos-3 models used up to 32,768. With the same limit as Chronos-2, Chronos-3 Large had a weekly CRPS of 10.41\\%, compared with 10.96\\% for Chronos-2 (difference, 0.55 percentage points; 95\\% interval, 0.46--0.64).")  # fmt: skip
sub(S, "For Chronos, the irradiance forecast was the mean downward shortwave flux across available members. We excluded missing values. For the full ensemble test,",
    "For all five models, the irradiance forecast was the mean downward shortwave flux across available members. We excluded missing values. When we also gave LightGBM the spread across members and a solar index, its weekly CRPS was 12.48\\%, compared with 12.47\\% for the mean alone. When we added only the bank holiday inputs to a LightGBM model with the half-hour, weekday and month, weekly CRPS decreased by 0.16 percentage points (95\\% interval, 0.04--0.31). For the full ensemble test,")  # fmt: skip
sub(S, "In a separate test for calendar days, we excluded each trust in turn.\n",
    r"""In a separate test for calendar days, we excluded each trust in turn.

\subsection{Calibrated weather forecasts}

To check if the results depended on the choice of temperature forecast, we repeated the seven-day test with a calibrated forecast. We used members 1 to 4 of the ECMWF ensemble at the nearest grid point for each site. As before, we used the 00:00 UTC run from 08:00 UTC. We calibrated temperature and irradiance separately.

We fitted ensemble model output statistics\textsuperscript{\ref{slit:emos}} at each grid point and for each range of lead times. Predictors were the ensemble mean, the ensemble variance and the time of day. Every 30 days, we updated the fit with up to 365 days of earlier forecasts and matching ERA5 values. We allowed 100 days after each valid time for the final ERA5 data to become available.

We averaged the calibrated forecasts at the 12.5th, 37.5th, 62.5th and 87.5th percentiles. Each variable gave one input series to the demand model. We fitted LightGBM and TimeXer again with these inputs. The dates, sites, issue times and target half-hours stayed the same.
""")  # fmt: skip
sub(S, "\\section{Supplementary Results}\n",
    "\\section{Supplementary Results}\n\nThe forecast results in the article come from the seven-day test with one issue per day at 16:30. The results below for calendar days come from the separate next-day test, which had later dates for estimation, validation and testing. We used it as a check. Supplementary Table~\\ref{tab:twotests} compares the results of the two tests.\n")  # fmt: skip
sub(S, "All five models in the first group used the ensemble mean irradiance forecast. LightGBM also used its spread and a solar index. The other tests",
    "All five models in the first group used the ensemble mean irradiance forecast. The other tests")  # fmt: skip
sub(S, "\\clearpage\n\n\\subsection{Number of quantiles in peak forecasts for calendar days}", r"""\clearpage
\subsection{Calibrated temperature forecasts and results in two tests}

The choice of temperature forecast had a small effect on the demand forecasts (Supplementary Table~\ref{tab:calibrated}). The three pretrained models again gave more accurate demand forecasts with temperature than with the calendar alone. We found no clear change for LightGBM, and the CRPS of TimeXer increased. For Chronos-3 Large, the calibrated forecast decreased weekly CRPS by a further 0.03 percentage points [0.01, 0.04] relative to the control forecast. This difference was 0.10 points on day seven.

\begin{table}[!ht]
\caption{\textbf{Forecast error with and without the calibrated temperature forecast.}
Weekly continuous ranked probability score (CRPS) for the sites, issues and half-hours in Table~\paperref{tab:localweather}, as a percentage of mean demand in the estimation period. The temperature input is the mean of four calibrated forecasts in place of the control forecast. A negative change shows that it made the demand forecast more accurate. Paired 95\% intervals use 14-day blocks of issue dates.}
\label{tab:calibrated}
\centering\footnotesize
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.1}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}
\toprule
Model & Calendar (\%) & With temperature forecast (\%) & Change (points) & 95\% CI for change & Sites improved\\
\midrule
CALIBRATED\bottomrule
\end{tabular*}
\end{table}

Irradiance also decreased the weekly CRPS of Chronos-3 Large with the calibrated inputs, but the decrease was smaller. It was 0.03 percentage points [0.01, 0.06], compared with 0.10 points in Supplementary Table~\ref{tab:moreinputs}. The original irradiance forecast averaged 51 members, and the calibrated forecast used only four. The test cannot separate the effect of calibration from the number of members.

The results for bank holidays, hot and cold days and peak times were similar in the seven-day test and in the separate next-day test (Supplementary Table~\ref{tab:twotests}). The two tests used different dates, sources of temperature forecasts and thresholds. The correlation between earlier demand on cold days and the later decrease in CRPS was smaller in the seven-day test.

\begin{table}[!ht]
\caption{\textbf{Results for bank holidays, hot and cold days and peak times in two tests.}
The seven-day test gives the results in the article for Chronos-3 Large. For hot and cold days and peak times, we used the first complete day of each forecast. Thresholds and fixed periods came from the estimation period, 1 June 2023 to 30 January 2025. The next-day test had later dates for estimation and temperature forecasts from the TIGGE archive. It included 22 earlier bank holidays.
\newline Decreases in continuous ranked probability score (CRPS) are percentage points of mean demand. Peak times cover 11 acute hospitals. The highest peaks are above the 90th percentile of past daily peaks. Brackets give 95\% intervals.}
\label{tab:twotests}
\centering\footnotesize
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.1}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrr@{}}
\toprule
Result & Seven-day test & Next-day test\\
\midrule
\multicolumn{3}{@{}l}{\emph{Decrease in CRPS with the bank holiday indicator}}\\
For each 10 points of weekend decrease & 2.18 [1.22, 3.15] & 3.21 [2.41, 4.01]\\
\addlinespace[3pt]
\multicolumn{3}{@{}l}{\emph{Decrease in CRPS with the temperature forecast}}\\
Cold spells & 0.85 [0.58, 1.27] & 0.81 [0.64, 1.19]\\
Hot spells & 0.88 [0.72, 1.10] & 0.80 [0.56, 1.17]\\
Moderate days & 0.47 [0.41, 0.53] & 0.47 [0.41, 0.54]\\
\addlinespace[3pt]
\multicolumn{3}{@{}l}{\emph{Rank correlation of earlier demand differences with this decrease}}\\
Earlier and later cold days & 0.49 & 0.65\\
Earlier and later hot days & 0.61 & 0.64\\
Earlier cold days and later hot days & 0.09 & $-0.01$\\
Earlier hot days and later cold days & 0.06 & 0.01\\
\addlinespace[3pt]
\multicolumn{3}{@{}l}{\emph{Daily peaks between noon and 18:00 (\%)}}\\
Hot afternoons & 48.9 & 46.8\\
Moderate afternoons & 22.6 & 23.6\\
Difference (points) & 26.4 [15.0, 36.6] & 23.2 [7.5, 39.5]\\
\addlinespace[3pt]
\multicolumn{3}{@{}l}{\emph{Daily peaks in the selected four hours (\%)}}\\
Selected with the forecast & 74.0 & 75.8\\
Fixed for each hospital & 67.4 & 68.8\\
Difference (points) & 6.7 [1.2, 15.5] & 6.9 [1.1, 15.6]\\
Difference for the highest peaks (points) & 1.8 [$-17.7$, 24.1] & $-0.1$ [$-11.0$, 15.2]\\
\bottomrule
\end{tabular*}
\end{table}

\clearpage

\subsection{Number of quantiles in peak forecasts for calendar days}""")  # fmt: skip
d = pd.read_csv(REV.parent / "rolling/ensemble/ifs4/paired_daily.csv")
d = d[d.comparison.eq("calendar_to_calibrated_temperature") & d.lead.eq("week")].set_index("model")
rows = "".join(
    f"{m} & {r.original:.2f} & {r.alternative:.2f} & ${r.change:+.2f}$ & $[{r.lower95:.2f}, {r.upper95:.2f}]$ & {r.sites_improved} of {r.sites}\\\\\n"
    for m, r in d.loc[["LightGBM", "TimeXer", "Chronos-2", "Chronos-3 Base", "Chronos-3 Large"]].iterrows()
)
sub(S, "CALIBRATED\\bottomrule", rows + "\\bottomrule")
last = "Climate Data Store (2021)."
i = T[S].index("\\item\\label{slit:cerra}")
j = T[S].index("\n", i) + 1
T[S] = T[S][:j] + "\\item\\label{slit:emos}Gneiting, T., Raftery, A. E., Westveld, A. H. \\& Goldman, T. \\href{https://doi.org/10.1175/MWR2904.1}{Calibrated probabilistic forecasting using ensemble model output statistics and minimum CRPS estimation}. \\emph{Mon. Weather Rev.} \\textbf{133}, 1098--1118 (2005).\n" + T[S][j:]  # fmt: skip

# LightGBM with the same irradiance input as the other models, line by line in the data file.
new = pd.read_pickle("/tmp/claude-1018/s/666138716090/scratchpad/clean/lgb_new.pkl")
path = REV / "supplementary_data_3.csv"
lines = path.read_text().splitlines(keepends=True)
head = lines[0].strip().split(",")
key = {(r.lead_window, r.service): r for r in new.itertuples(index=False)}
fresh = new.to_csv(index=False, float_format="%.8g").splitlines()[1:]
fresh = {(f.split(",")[5], f.split(",")[6]): f + "\n" for f in fresh}
done = 0
for k, line in enumerate(lines):
    c = line.split(",")
    if c[2:4] == ["cpu_control", "cpu_solar"]:
        lines[k] = fresh[c[5], c[6]]
        assert len(lines[k].split(",")) == len(c) == len(head)
        done += 1
assert done == 44
path.write_text("".join(lines))
for n in T:
    (REV / n).write_text(T[n])
print("applied")
