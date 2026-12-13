# Figure feedback for the hospital electricity manuscript

Use the [26-page manuscript](../../../main.pdf) for figure numbers. Keep the six main figures, two supplementary figures and current analyses. The main question is when information available at issue improves forecasts of electricity imports at a site or across a trust. Keep the map, the example week and the matched visits and imports. Give the reader more help with the forecast comparisons.

**First pass.** Correct the CRPS illustration in Figure 1e, resolve which LightGBM forecast appears in Figure 4 and distinguish the samples in Figure 5c and d. Then simplify the study design and make the result on peaks easier to read in Figure 6. Preserve the estimates and their uncertainty.

## Figure 1 · Study design · p. 2

**Make the forecast example central.** Give 1c most of the row. Keep the 16:30 issue, 7.5 h gap, target day and prediction intervals. Replace the miniature quantile scale and calendar grid with a short key for the median and the 50% and 80% intervals. Give the four leads in the caption and state that forecasts were scored at 13 probabilities. Keep the full list in Methods. The 9 October example reappears in 4a.

**Correct the score illustration.** The equation is right. The blue fill between the distribution function and the observation step shows the absolute gap. CRPS integrates the squared gap. Remove the fill. Use the extra space to show how the 48 simultaneous sums give the trust peak. Keep the formula, scaling and resampling details in Methods. Trust scores weight trusts equally and the holiday comparison resamples holiday periods.

**Clarify the forecast inputs.** In 1d change “Calendar” to “Bank holiday information”. Some reference forecasts already use the day of the week. Shorten the model list by leaving the individual variants in the supplementary table. In 1b label the start of the test period, 1 June 2025. Cite Figure 1 before Figure 2a in the opening paragraph.

**Files** — meta_framework_b.py through meta_framework_e.py, fig_framework.tex and results.tex.

## Figure 2 · Clinical sites and daily profiles · p. 3

**Keep the map and the distribution of site sizes.** Retain the 10 km rounding, the 48 locations and circle areas proportional to counts. In 2b use “Reported combined heat and power” for open symbols. The other symbols include 20 sites with unknown equipment status as well as 46 with zero units reported.

**Give daily profiles a time scale.** Add a noon tick within each day in 2d so the reader can compare the morning increase on weekdays, weekends and bank holidays. Raise the upper limit to 165%. The inpatient upper quartile reaches 160.43%, just above the current limit of 160%.

**Distinguish the site groups.** In 2b and 2c the red circle denotes 11 acute hospitals. In 2d the line of the same colour combines them with 26 other inpatient sites. Label the two lines “All inpatient sites (37)” and “Other clinical sites (40)”. Use the same group names in 4d and 5b.

**Files** — fig1b_scale.py, fig1c_day_profiles.py and fig1_float.tex.

## Figure 3 · Seasonality, peak times and visits · p. 4

**Label the three distributions directly.** In 3b put “Acute”, “Other inpatient” and “Other clinical” beside the corresponding rows. Keep a common scale. The acute group has 29% of weekday peaks between 10:00 and 11:00. That comparison should be accessible in greyscale.

**Keep the matched visits comparison.** Use a distinct symbol for each series in 3c and 3d and centre one key below the pair. Retain the same vertical limits and the 100% weekday reference. The weekend separation is particularly informative. Label the phone measure “Estimated visits” because it can include staff and repeat visits.

**Suggested caption sentence.** “At the 23 sites with paired records, median weekend visits were 55% of the weekday mean, compared with 86% for electricity imports.” Keep the sample year, 2024, visible. These are daily counts and provide no evidence on occupancy within a day.

**Files** — fig2b_timing.py, _visits.py and fig_seasons.tex.

## Figure 4 · Forecast accuracy · p. 6

**Name the comparator on the plot.** Panels 4b–e use LightGBM fitted once (one-day CRPS 9.73%). The 0.98-point difference in Results uses LightGBM refitted every 28 days (9.58%) against Chronos-3 Large (8.60%). Retain the existing data and label the green series “LightGBM, fitted once”. State the comparison in 4d as “Chronos-3 Large minus LightGBM fitted once”. The mean difference shown is −1.13 points. All 77 point estimates favour Chronos-3 Large. Six pointwise intervals include zero.

**Restore the true history length.** In 4c remove the factor of 1.2 that puts Chronos-3 Base at 39,322 half-hours. Base and Large both use 32,768. Use an open square around a smaller filled circle at the actual coordinates. The caption can give 8.65% and 8.60%. Explain that 52 weeks is the longest rolling window for LightGBM. Its holiday summaries also use earlier observations.

**Help readers follow the curves.** Label 4a “Chronos-3 Large, meter readings alone”. Put the common model key below 4b and 4c as one figure-wide key. Distinguish the three square-marked lines in 4e by symbol or line style. Keep the horizontal zero reference.

**Files** — _benchmark.py, _nature.py, fig2c_history.py, fig2d_sites.py and fig2_float.tex.

## Figure 5 · Bank holidays and temperature · p. 8

**Make the holiday comparison explicit.** Separate the 22 earlier holidays from the seven test holidays with a small gap. Keep the single earlier date on which accuracy deteriorated, 7 April 2023. In 5b label the grey line “Fit to site days”. The points are 77 site means and the line uses 2,140 observations.

**Separate description from forecasting.** In 5c the matched sample comprises 1,658 cold and 2,414 hot site days. In 5d the forecast comparison uses all 1,920 cold and 3,738 hot site days. Label each sample in its own caption clause. Spell days form subsets of cold or hot days. Indent those rows or group them under the corresponding days. One fortnight accounts for 64% of cold spell observations.

**Emphasise the comparison with typical temperatures.** Keep filled points for daily versus typical temperatures and open points for daily temperatures versus the calendar alone. All three forecasts include the bank holiday indicator. State that daily temperatures replace both the historical and future series. Keep the change in CRPS in percentage points, with negative values indicating improvement.

**Files** — fig3a_holiday_dates.py, fig3d_working_week.py, temperature_crps.py and fig_covariates.tex.

## Figure 6 · Peaks across sites · p. 11

**Give readers one example from the curves.** Keep 6a and replace “Exceedance (% of days)” with “Days above threshold (%)”. A caption sentence can explain the horizontal axis. “The coincident peak was more than 10% below the sum of site peaks on 1%, 18% and 53% of days, on average, in trusts with 2, 3–6 and 7–16 participating sites, respectively.” These are averages over trusts in each group.

**Give the dependence comparison more space.** In 6b put the two rows that compare historical ranks with a common rank and with shuffled sites together at the top. For coincident peaks, CRPS fell by 2.14 and 0.05 points, respectively. Give both values in the caption because the second symbol almost covers zero. The first contrast compares 28 historical profiles with the common rank evaluated at 13 probabilities. With 28 levels for both, the supplementary analysis gives 2.11 points.

**Separate the ridge forecasts.** Separate the ridge rows at the bottom of 6b and 6c with a little white space. The direct ridge peak forecast predicts the peak itself. Use a single key for both panels, with “Half-hourly total” and “Coincident peak”. Retain the nominal 80% line. With daily temperatures and historical ranks, coverage was 79.6% for totals and 73.3% for peaks.

**Files** — coincidence.py, changes.py, coverage.py and fig_trusts.tex.

## Supplementary Figure 1 · Meter coverage · p. 20

**Align the period labels.** Replace “training” with “estimation” as in Figure 1b. Name the pink bar “Visit forecast study, Apr–Dec 2024”. The descriptive visit series in Figure 3 covers the full calendar year.

**Keep the daily resolution.** Retain all 77 rows and the continuous 0–100% colour scale. Make the colour bar label “Half-hours with original readings (%)”. State that mean imports before the test period increase from the bottom row to the top.

**Files** — fig1a_coverage.py, _nature.py and supplement.tex.

## Supplementary Figure 2 · Earlier temperature differences · p. 24

**Give the groups a physical interpretation.** Retain the five ordered groups. Add the group means of earlier import differences as a second row of tick labels or give the last two in the caption. From group 4 to 5 these means rise from 9.5% to 32.7% on cold days and from 7.0% to 25.1% on hot days. Equal spacing denotes rank.

**Identify the forecasts.** Use blue circles for Chronos-3 Large and green squares for LightGBM fitted once. Keep the common scale and zero line. The y axis reports a reduction, so positive values favour daily temperature forecasts. State this beside the axis or at the start of the caption. Give the comparison with the calendar alone clearly.

**Files** — temperature_by_history.py and temperature.tex. The group means are in the mean_earlier_difference_pct column of the plotted CSV.

## Before the next handoff

- Work in focused/figure_code. Use the manuscript numbers above because some script names retain earlier numbering. Retain the vector PDFs, shared typography, attribution and site anonymity. Keep supplementary checks and experimental Monte Carlo results outside the main figures.
- Update the captions used for previews and the actual LaTeX floats together. The supplementary captions live in supplement.tex and temperature.tex. Run the command below from the repository root. The default preview omits the study design and both supplementary figures.
- Review the compiled pages at print size and in greyscale. Check all axes against the plotted CSVs, including interval endpoints. Check the figure references after pagination. Keep the main and focused PDFs identical and rebuild the source ZIP from the current files. Check that the archive reproduces the manuscript.

```bash
.venv/bin/python results/papers/clinical_forecasting/focused/figure_code/preview.py fig_framework fig1_float fig_seasons fig2_float fig_covariates fig_trusts supplement_coverage supplement_temperature
```
