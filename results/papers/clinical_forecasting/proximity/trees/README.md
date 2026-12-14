# Other sites as predictors in pooled quantile regressions

This exploratory comparison estimates whether recent departures at other sites improve a forecast that already uses local history, the calendar, issued temperature and recent departures at the target site. It uses the same 77 clinical sites and 1,199,016 original observations on 340 test dates as the one day comparison. Each model pools the sites during estimation. Transfer by a common set of model parameters therefore occurs in every comparison.

## Forecast inputs

The reference uses the 37 predictors of the LightGBM model with issued temperature in `code/scripts/hospital_forecast_v2/trees.py`. It also receives three local predictors. At 16:30 on the day before the target, we compare readings over the past six hours, 24 hours and seven days with the mean at the same half-hour in the four preceding weeks. For each window, we divide the sum of departures by the sum of reference values, with a lower limit of 0.1 kWh per contributing half-hour for the reference. At least two earlier observations must contribute to each reference and at least 75% of half-hours in the window must have a reading and a reference. We clip the ratios to the interval from −2 to 2.

We restrict other sites to those with all three local predictors available at issue. The target site cannot supply any of these additional predictors. Separate models add the following information.

- **Geography** uses simple kriging of each ratio from the eight nearest eligible sites by distance between postcode centroids in the British National Grid. The Matérn covariance has smoothness 3/2, length parameter 60 km, unit spatial variance and a nugget of 0.35. The length parameter imposes no distance cutoff.
- **Covariance** uses the eight sites with the highest historical correlation of the 24-hour ratios. We centre the ratios, set missing centred observations to zero and scale each vector to unit Euclidean norm. We use the resulting inner products in place of the geographic covariance, with the same nugget. We update the covariance every 28 days over the estimation period and hold it fixed for validation and testing. Each update uses up to 365 earlier dates and excludes the most recent seven days.
- **All** adds the mean of each ratio across the other eligible sites. **Permuted** repeats geographic kriging after one common random permutation of site coordinates. **Joint** adds both geographical and historical covariance estimates.

## Estimation and verification

All variants use the same stratified sample of 203,745 training observations, one randomly selected observed half-hour per six-hour period for each site and date with data. This includes all 50,949 training site-days with any observations on 669 dates from 1 June 2023 to 30 March 2025. We used 203,933 validation observations from 1 April to 30 May 2025. We scored all eligible observations from 1 June 2025 to 8 May 2026 after the exclusion of dates when the clocks changed. The model uses up to 200 trees per quantile, 31 leaves, a learning rate of 0.075, 127 histogram bins, all predictors and a patience of 25 trees. The implementation uses seed 413. Many fits reach the tree limit. These lighter models provide a matched comparison within this experiment. They differ from the main LightGBM forecasts in model settings, training sample and the three extra local predictors.

We estimate seven quantiles, order them, interpolate to 13 probabilities and compute CRPS with the manuscript procedure. Each site receives equal weight after scaling by the mean import during estimation. Differences in [contrasts.csv](contrasts.csv) are model minus reference in percentage points. Negative values indicate greater accuracy. Intervals use 3,999 paired resamples of 14-day blocks across all sites. They condition on the fitted models and the training sample. [scores.csv](scores.csv) records the mean CRPS and number of trees per quantile.

From the project root, run `.venv/bin/python -B results/papers/clinical_forecasting/proximity/trees/compare.py` and `.venv/bin/python -B results/papers/clinical_forecasting/proximity/trees/verify.py`. The latter replaces every later reading after a specified issue in each of the training, validation and test periods. All local and cross-site predictors through the issue remained identical in these three checks.

## Forecast accuracy

Table 1 compares the additional predictors with the same model fitted to local predictors alone. The reference had a mean scaled CRPS of 9.7764%. Lower values indicate more accurate forecasts.

| Additional predictors | Mean scaled CRPS (%) | Difference (percentage points) | 95% interval | Sites with lower CRPS out of 77 |
|---|---:|---:|---:|---:|
| Geographical kriging | 9.7945 | +0.0181 | [0.0121, 0.0243] | 22 |
| Historical covariance | 9.7892 | +0.0128 | [0.0047, 0.0202] | 34 |
| Geography and covariance | 9.7939 | +0.0174 | [0.0113, 0.0237] | 29 |
| Mean at other sites | 9.7925 | +0.0160 | [0.0060, 0.0266] | 23 |
| Permuted coordinates | 9.7843 | +0.0079 | [0.0015, 0.0146] | 29 |

All five extensions increased mean CRPS relative to the local predictors. The difference between geographical kriging and the mean at other sites was 0.0020 percentage points [−0.0042, 0.0077]. This comparison does not address the benefit of pooling the original training data because all models share that information.
