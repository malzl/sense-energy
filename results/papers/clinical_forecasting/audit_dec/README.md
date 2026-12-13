# How much do earlier electricity imports tell us about the value of temperature forecasts?

The most promising finding is that the difference in imports on cold days in one year identifies sites where temperature forecasts improve accuracy on cold days in the next year. The same relation holds for hot days. The two measures carry different information.

[Comparison by site group](temperature_by_history.pdf) · [Paired scores](forecast_gains.csv) · [Correlations on the same sites](cold_vs_hot.csv) · [All rank comparisons](year_to_year.csv)

## Evidence from the 77 clinical sites

I rescored the archived Chronos-3 Large forecasts one day ahead on 1,304,592 half-hours from 1 June 2024 to 31 May 2025 and 1,199,016 half-hours from 1 June 2025 to 8 May 2026. Each site receives equal weight. The continuous ranked probability score (CRPS) is expressed as a percentage of mean half-hourly imports at the site during estimation. A positive reduction in the table favours the daily temperature forecasts.

| Reference forecast | Earlier reduction in CRPS, percentage points [95% interval] | Later reduction [95% interval] |
|---|---:|---:|
| Meter readings and calendar | 0.52 [0.45, 0.59] | 0.54 [0.46, 0.64] |
| Meter readings, calendar and typical temperatures | 0.48 [0.41, 0.55] | 0.50 [0.41, 0.60] |

The forecasts with daily temperatures improved on the calendar at all 77 sites in both periods. Site rankings by the size of the reduction were similar across years (Spearman ρ = 0.83, 95% interval [0.70, 0.94]). The correlation was 0.90 when the reduction was expressed relative to calendar CRPS, which cancels the shared site scale. The earlier calendar CRPS alone had a weaker association with the later reduction (ρ = 0.36). Twelve of the 16 sites with the largest earlier reductions were among the top 16 in the later period.

The result persists when the dates or sites change. Excluding 2 January 2026 changed the later reduction relative to typical temperatures from 0.500 to 0.499 points. Excluding all 18 dates selected for the earlier event analysis left a reduction of 0.45 points [0.39, 0.52]. Restricting the sample to the 46 sites that reported zero combined heat and power units in ERIC gave 0.47 points [0.39, 0.57]. Eleven sites reported at least one unit and 20 had unknown status.

## Which sites benefited most?

For each site, I compared daily imports on cold or hot days with imports on the same weekday up to four weeks before and after, when the forecast temperature was more moderate. I used the nearest eligible date on each side and interpolated between them. The comparison required 48 original readings on all three dates and excluded bank holidays. For each site, the measure is the difference of the mean daily totals as a percentage of the mean matched total.

I ranked sites by this **metered difference in the earlier year** without using any forecast errors to form the groups. A site needed at least five earlier matches for the corresponding condition. The lowest and highest groups each contain 16 of 77 sites for cold days and 15 of 72 for hot days. The [full results](by_group.csv) include the middle three groups. The following comparisons use the calendar as the reference and all eligible half-hours on later cold or hot days.

| Later conditions | Model | Lowest fifth | Highest fifth | Difference in CRPS reductions, points [95% range] |
|---|---|---:|---:|---:|
| Cold | Chronos-3 Large | 0.25 | 2.24 | 1.99 [1.77, 2.34] |
| Hot | Chronos-3 Large | 0.22 | 1.98 | 1.76 [1.03, 2.75] |
| Cold | LightGBM | −0.01 | 1.58 | 1.60 [0.59, 2.15] |
| Hot | LightGBM | 0.19 | 0.98 | 0.79 [−0.08, 1.60] |

The strongest check uses the same 72 sites in 18 trusts for both conditions. For Chronos-3 Large, the earlier cold measure correlated with the later cold gain (ρ = 0.65), while the earlier hot measure had little association with that gain (ρ = 0.01). For the later hot gain, the correlations were 0.64 with the earlier hot measure and −0.01 with the earlier cold measure. The paired differences in correlations were 0.64 [0.32, 0.90] for cold and 0.64 [0.30, 1.00] for heat. The corresponding differences for LightGBM were 0.53 [0.12, 0.88] and 0.36 [−0.01, 0.68].

The [matched observations](matched_days.csv) also show that a tendency to underestimate the increase in imports can coexist with better forecasts. In the later period, the median difference between observed and predicted increases on cold days fell from 3.33 to 1.01 percentage points of matched imports when we added daily temperature forecasts. On hot days it fell from 3.23 to 1.29. This calculation sums the 48 forecast medians and compares the resulting changes on identical dates. It describes residuals of the half-hourly medians. A sum of marginal medians need not equal the median of a daily total.

## Checks on the supplied results

- **Sampling and model comparisons.** The [older cold bin](../../../../code/reports/audit_2026_12/paper1_temp_binned_lag1_scores.csv) contains one date, 2 January 2026. The five-day schedule intersected one of eight recorded cold-spell dates and none of the six dates [selected by temperature](../../../../code/scripts/temperature_policy/run_tsfm_temp_response.py#L434-L475). The first column of the pasted table uses a different forecast run from the other columns. The headline entries are normalised absolute errors. Even the separate column labelled nCRPS uses [nine equally weighted quantile losses and a pooled denominator](../../../../code/scripts/temperature_policy/audit_paper1_deep.py#L163-L184). Those entries cannot be compared directly with the scores above.
- **The 15 °C comparison.** The [forecast code](../../../../code/scripts/temperature_policy/run_tsfm_temp_response.py#L510-L535) switches between issued weather and reanalysis and changes dew point in the reference. The denominator is a fitted group curve. Matched observations exist for 289 of 948 hot and 372 of 474 cold site-days in the older subgroup. In a [sensitivity check](reference_sensitivity.csv), the T0-gamma heat ratio changed from 64% to 74% when both paths used reanalysis. This check uses realised weather. The claim that all models captured less than two thirds of the response does not survive the change.
- **Temperature curves.** The [fitted associations](../../../../code/reports/audit_2026_12/binning_spec_ladder.csv) support higher imports at both ends of the temperature range. The inpatient estimate in the coldest bin falls from 24.9% to 10.0% with date effects. The [check on site coverage](../../../../code/scripts/temperature_policy/audit_paper2_binning_and_jesson.py#L205-L232) uses less extreme thresholds than the reported tails. The magnitudes depend on the comparison.
- **Site rankings.** Earlier event history and the regression with two temperature slopes both rank later changes well. The [ranking calculations](ranking_checks.csv) reproduce the reported values. In the cold comparison, 74 of 78 certificate scores equal zero after 15 missing values were set to zero. Averaging over ties changes the score from −0.2% to 12.1% of the maximum. These rankings describe changes in imports. No intervention benefit was observed.
- **Heating and network capacity.** Among the 44 sites with increased heat pump counts, the [size groups](../../../../code/reports/audit_2026_12/paper2_eric_size_binned_heterogeneity.csv) show strong concentration of baseline gas use. Total gas use fell by 1.30% at these sites and 3.47% among controls, a raw difference of +2.17 points. The [pretrend interval](../../../../code/reports/audit_2026_12/paper2_eric_timing_and_pretrend_placebo.csv) covers a wide range and belongs to the unweighted estimate. The [simulation](../../../../code/scripts/temperature_policy/audit_paper2_retrofits_screening_grid.py#L536-L566) caps a modelled heating load at a share of its own peak. It cannot establish gas displacement under actual grid constraints. Annual generation also cannot show whether a generator ran at the time of peak imports.

## Interpretation and reproduction

These are exploratory comparisons of the same selected sites in two periods. The earlier period overlaps site selection and estimation of scale. Typical temperatures exclude the target year but include later dates for the earlier comparison. Only the calendar comparison enters the site rankings above. Both the temperature history and future temperature inputs change. The analysis cannot attribute gains to future temperature alone or identify heating or cooling demand. LightGBM uses the completed fit with 52 weeks of predictors, assessed only in the later period. The analysis uses no partial refits.

Cold and hot days fall below the 10th or above the 90th percentile of the daily forecast mean at each site. Each cutoff uses dates from June 2023 to the end of May before the period in question. I computed CRPS from the 13 quantiles with linear interpolation and constant tails. Annual intervals resample paired 14-day blocks. The [group comparisons](high_minus_low.csv) use positive exponential weights on the same blocks to retain sites with few extreme dates. The ranges condition on the earlier groups. The correlation intervals resample whole trusts. All use 3,999 draws. They describe the observed years and sites. Performance at new hospitals remains untested.

Run [weather_checks.py](weather_checks.py), [source_checks.py](source_checks.py) and [plot.py](plot.py) with the project Python environment. The first script checks paired yearly results against the project scorer and both models against the archived test CRPS. The other scripts check selected source claims and render the figure. The manuscript is unchanged.
