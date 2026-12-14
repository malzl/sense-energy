# Information from other clinical sites in forecasts of electricity imports

The analysis asks three questions. Do sites exceed their forecasts at the same time? Can information available at other sites by 16:30 improve a forecast for the following day? Can the relation between the predicted daily profile and errors in the forecast of the peak be estimated across sites or trusts?

The comparisons are exploratory. We developed them after examining forecasts in the main test period. We estimated the additional calibration models on earlier dates. The test period provides a chronological comparison within the existing study. Independent assessment of the selected method would require another period or another sample.

## Daily peaks

Table 1 shows what we can estimate from other trusts when we have earlier records for the target site or trust. Each row for a given target uses the same dates. The original forecasts use Chronos-3 Large, the bank holiday calendar and the issued temperature forecast. The profiles use error ranks on the same 28 earlier dates across half-hours and, for trusts, across sites. The mean continuous ranked probability score (CRPS) and the mean width of the central 80% interval are percentages of mean half-hourly imports during estimation. Lower CRPS indicates greater accuracy.

**Table 1. Forecasts one day ahead on 21,240 site-days and 1,924 trust-days.** Each site or trust receives equal weight. The 77 sites belong to 18 trusts. The coincident peaks cover 71 sites in 12 trusts with several sites. The peak comparison covers 311 dates, with the first 28 complete dates in each series reserved for earlier error ranks. See [the full comparisons and intervals](conditional_peaks.csv).

| Peak | Calibration | Mean CRPS (%) | Coverage (%) | Width (%) |
|---|---|---:|---:|---:|
| Site | Original | 13.33 | 69.9 | 43.6 |
| Site | Local intercepts alone | 13.17 | 76.6 | 51.1 |
| Site | Separate slopes | 13.20 | 75.8 | 49.7 |
| Site | Common slopes | 13.09 | 78.0 | 50.5 |
| Site | Slopes from other trusts | 13.12 | 77.9 | 50.5 |
| Trust | Original | 11.57 | 73.3 | 39.8 |
| Trust | Local intercepts alone | 11.50 | 78.5 | 44.1 |
| Trust | Separate slopes | 11.56 | 76.9 | 43.1 |
| Trust | Common slopes | 11.29 | 79.9 | 44.3 |
| Trust | Slopes from other trusts | 11.36 | 80.1 | 44.6 |

- Relative to the original forecasts, common slopes with local intercepts reduced mean CRPS by 0.239 percentage points [0.184, 0.299] at sites and 0.284 [0.174, 0.410] at trusts. CRPS fell at 57 of 77 sites and eight of 12 trusts. The intervals widened. Coverage remained below 80% on average at sites.
- Relative to local intercepts alone, common slopes reduced mean CRPS by 0.073 points [0.039, 0.107] at sites and 0.209 [0.132, 0.294] at trusts. When we estimated slopes using only other trusts, the respective gains were 0.050 [0.017, 0.082] and 0.136 [0.047, 0.227]. Both comparisons retained local intercepts. The reductions persisted with seven-day and 28-day blocks.
- Relative to separate slopes with the same five predictors, the gains were 0.110 points [0.012, 0.208] and 0.274 [0.020, 0.521]. With 28-day blocks both intervals included zero. These results leave uncertainty about the advantage of shared slopes over separate fits.
- When the entire calibration including the intercepts came from other trusts, mean CRPS for coincident peaks was 11.63%, compared with 11.57% originally. The results with local intercepts require earlier observations at the target. They do not establish accuracy at a new hospital with no local history.

### Estimation and verification

[The calculation of peak distributions](peak_calibration.py) starts each period with a separate history of earlier errors. A profile for target date D can use errors only through D−2. Ranks of earlier errors determine the 28 sequences of quantiles for the 48 half-hours. We sum site imports at each half-hour before taking the maximum. The code reproduces the original CRPS and coverage in the [site](../analysis/site_peaks.csv) and [trust](../hierarchy/scores.csv) results. Replacing forecast quantiles with [pooled quantiles of standardised errors](peak_calibration.csv) gave 80.01% coverage for site peaks but increased mean CRPS to 13.40%. We therefore report both interval width and CRPS.

[The calibration](conditional_peaks.py) adjusts location and spread. For a forecast median m, interval width w and forecast quantile q, the adjusted value is the larger of zero and m + wa + b(q − m). We bound w below at 1% of the scale used to score forecasts. The two regressions predict a and b − 1, with b restricted to [0.2, 3]. We use five features of the forecast that are available before the peak occurs. They measure relative interval width, the difference between the median peak and the maximum half-hourly median, average half-hourly uncertainty, the difference between maximum and mean half-hourly medians, and the asymmetry of the interval. [Method details](../shared_details.tex) gives their units and denominators. We standardise on the fitting sample and truncate at five standard deviations.

The earlier record spans 1 June 2024 to 30 May 2025 and supplies 23,640 site-days and 2,579 trust-days after the history requirement. We fit sites and trusts separately. We fit local intercepts and common slopes jointly by numerical minimisation of the mean scaled CRPS before multiplication by 100. The ridge penalty is 0.001 times the sum of squared slopes plus the mean squared intercepts, for each regression. The optimiser starts at the original forecast. The loss and its derivatives are checked against the study scorer and numerical differences in [calibration.py](calibration.py). With other trusts as the source, we refit the predictor scales and slopes without the target trust, freeze these estimates and fit local intercepts on earlier data at the target. The peak adjustments are marginal. They leave the 28 original profiles unchanged and do not supply a new joint distribution of the half-hourly imports.

The file uses the names original, constant_local, profile_local, shared_slopes and other_slopes for the rows of Table 1, respectively. The held_out comparison excludes the target trust from estimation of both intercepts and slopes. The columns omit_min and omit_max describe omission of a trust from the average after fitting. These omissions differ from refitting on other trusts.

## Dependence and geographical proximity

- [Daily errors](dependence.csv). Across 2,924 pairs with at least 28 common complete dates, the average correlation of daily mean errors was 0.0983 with the calendar and 0.0475 with the calendar and issued temperature. The reduction was 0.0508 [0.0383, 0.0645]. Mean correlations with temperature were 0.058, 0.072 and 0.042 at distances of less than 10 km, 10 to less than 50 km, and at least 50 km.
- [Simultaneous exceedances](simultaneous.csv). For each site, rank the other sites by geographical distance and separately by the correlation of standardised half-hourly errors in the earlier year. Exclude the same postcode centroid and require 1,344 common observations. Compare ranks one to four with a reading for all three sites at the same time. Conditional on an exceedance of the 90th percentile at the first site, 10.71% of observations at nearby sites and 11.85% at sites selected by earlier errors also exceeded their own forecast 90th percentile. The difference was 1.14 points [0.67, 1.60], or 0.90 [0.44, 1.28] when both sets were restricted to other trusts. A half-hour can contribute to several pairs. The event at the first site was unknown at issue.
- [Pairing of daily profiles](trust_paths/README.md). Matching earlier dates across sites reduced mean CRPS for coincident peaks by 0.050 points [0.018, 0.087] relative to random pairing. It raised coverage from 70.2% to 73.3%. Five alternatives that changed the pairing, including shrinkage of the covariance matrix, gave no further reduction in mean CRPS with temperature. This test preserves individual site profiles.

## Information available at 16:30

The [main comparison](calibration_temp.csv) uses all 1,199,016 original observations at 77 sites on 340 dates from 1 June 2025 to 8 May 2026. We exclude clock changes and use the same fixed panel and meter checks as the manuscript. We assume prompt receipt of the latest reading. The retrospective study uses forecasts from a pretrained model released after the study period.

We divide signed errors of the median by the width of the central 80% interval with a floor of 1% of mean imports, and truncate the result to [−2, 2]. We use means of these errors and their absolute values over 6, 24 and 168 hours to 16:30. We require half the slots in each window and at least 40 contributing sites for the corresponding measure. We centre on the mean over the period to September 2024 and use zero for missing centred inputs. The local predictors include weekend and holiday indicators and the logarithm of relative mean forecast width. All other-site summaries exclude the target. We estimate the location and spread regressions on 862,210 observations from 1 October 2024 to 30 May 2025 and then hold the coefficients fixed.

- [Shared and separate estimation](pooling.csv). With identical local inputs, sharing coefficients reduced mean CRPS from 8.113% to 7.950% and improved accuracy at 72 sites. The [April and May validation comparison](pooling_validation.csv) favoured the fully shared fit. The original forecast scored 7.949%. Sharing reduced the loss due to separate fitting and did not improve on the original forecast.
- Adding the average over other sites to the shared fit gave 7.949%. Simple kriging from the eight nearest eligible sites increased CRPS by 0.0019 points [0.0005, 0.0032] relative to this reference. We used the unrounded postcode centroids, a Matérn covariance with smoothness 3/2, a 60 km length parameter, unit spatial variance and a nugget of 0.35. Replacing distance with estimated correlations changed mean CRPS by +0.0007 points [−0.0007, 0.0019]. The correlation matrix uses the preceding 112 dates with an update every 28 dates and a diagonal addition of 0.35. The file also includes trust membership, sites outside the trust, permuted coordinates and combinations. [Calendar alone](calibration_flag.csv) provides a second set of comparisons.
- [Ridge regression](peers/README.md) and [LightGBM](trees/README.md) use the meter readings at other sites as direct predictors. Both scored all 1,199,016 observations. Kriging changed CRPS by +0.0006 points [−0.0029, 0.0040] and +0.0181 [0.0121, 0.0243], respectively. The matched LightGBM comparison uses a stratified training sample and fewer trees than the main paper. The links include the checks on inputs and timing.
- The [initial comparison](forecasts.csv) estimated a single correction to each daily level by least squares. It required complete readings and started in July 2025, which left 997,392 observations. It uses a different sample from the full comparison.

## Alternatives to kriging

The following comparisons isolate different sources of information. The half-hourly comparisons cover the same 1,199,016 observations at 77 sites. The [supplementary figure](../focused/figure_code/preview/supplement_spatial.pdf) shows the correlations of daily errors and the matched comparisons within the ridge regression. All differences in CRPS are percentage points with 95% intervals.

- [Geographical variation in temperature](local_weather/README.md). Local temperature forecasts reduced CRPS by 0.0104 points [0.0052, 0.0158] relative to the mean forecast across the 77 sites at each half-hour. This was 0.097% of the reference score in the ridge regression. The comparison does not estimate this contribution for Chronos-3.
- [The four nearest sites](neighbours/README.md). We compared local information alone with recent imports and changes at the nearest sites or at sites chosen after one random reassignment of locations. Adding the nearby sites changed CRPS by +0.00003 points [−0.01332, 0.01268] relative to local information alone. All three LightGBM forecasts used median regression and half-hourly quantiles of validation errors. The attempt to estimate all seven quantiles directly for this comparison stopped before completion. The separate [seven quantile comparison](trees/README.md) with different predictors found that estimates based on historical covariance increased CRPS by 0.0128 points [0.0047, 0.0202] relative to local information alone.
- [Delayed meter readings](delay/README.md). We withheld the latest 33 half-hours at one target site at a time. The four nearest locations recovered 1.0% of the increase in CRPS, compared with 3.0% for the average across all other locations. The reductions were 0.0058 points [−0.0018, 0.0142] and 0.0170 points [0.0035, 0.0303], respectively.
- [Geographical variation in peak calibration](regional/README.md). On 21,240 site-days, allowing slopes to vary by location changed CRPS by −0.0011 points [−0.0165, 0.0133] relative to common slopes with separate intercepts at each site. In 12 of 19 random reassignments of locations the fitted model had a lower CRPS than the model with the observed locations.

## Reproduction

Run these commands from the repository root with the governed input files, archived forecasts under results/experiments/hospital_forecast_v2, the original project code and the project Python environment. The scripts save aggregate tables only. The final check also works from the analysis folder alone with pandas and NumPy.

~~~bash
p=results/papers/clinical_forecasting/proximity
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for script in compute dependence simultaneous; do
    .venv/bin/python -B "$p/$script.py" || exit 1
done
for inputs in temp flag; do
    .venv/bin/python -B "$p/calibration.py" "$inputs" || exit 1
done
for script in pooling peak_calibration conditional_peaks peers/check_inputs peers/transfer trees/compare trees/verify trust_paths/compare local_weather/compare delay/compare regional/compare neighbours/compare neighbours/verify verify; do
    .venv/bin/python -B "$p/$script.py" || exit 1
done
~~~

In the CSVs, temp includes both the calendar and the issued temperature forecast. The label flag denotes the calendar alone. For CRPS, change is the alternative minus the reference in percentage points. Negative changes correspond to the positive reductions in the paper. We used 3,999 paired draws of the same 14-day calendar blocks across sites or trusts. The sensitivity checks with 28-day blocks retained 3,985 draws for site peaks and 3,957 for trust peaks that included all contributing series. Correlations and simultaneous exceedances use exponential weights on the same blocks. The intervals condition on fitted forecasts, apply to individual comparisons and exclude uncertainty from the choice of model.
