# Does the correction to daily peak forecasts transfer to another period?

The same adjustment to level and spread improved the coverage of the 80% interval in both periods. **The reduction in CRPS did not repeat in the earlier period.** That distinction matters because larger intervals alone can raise coverage.

![Changes in CRPS and coverage for the daily peak](peak_diagnostics.png)

[PDF figure](peak_diagnostics.pdf) · [Paired comparisons](comparisons.csv) · [Dependence and tail checks](../dependence/README.md)

**a** Each point shows the share of the improvement in continuous ranked probability score (CRPS) from preserving historical ranks across the day that remains when the ranks stay together only within shorter blocks. The dashed line marks full days. **b** For each forecast of the daily maximum, the points show the proportion of peaks below the 10th percentile and above the 90th percentile. The dashed line marks the nominal 10% rate on each side. The first two panels use the test archive. **c** Changes in scaled CRPS compare each method with the unadjusted capped forecast in the same period. Negative changes indicate lower CRPS. Bars in a and c are paired 95% intervals from a calendar block bootstrap. Estimates give each of 77 sites equal weight.

## Results

The capped forecast holds each half-hourly quantile function constant above its 95th percentile. The normal extension extrapolates from its two highest quantiles. All four forecasts use the same 28 historical error profiles. Calibration adjusts the level and spread of the daily peak distribution after the maximum has been taken.

| Period | Margins and calibration | Scaled CRPS | Change (95% interval) | Coverage (%) | Below (%) | Above (%) | Width |
|---|---|---:|---|---:|---:|---:|---:|
| Test | Capped | 13.334 | Reference | 69.93 | 12.02 | 18.05 | 43.59 |
| Test | Capped, calibrated | 13.095 | −0.239 (−0.299 to −0.184) | 78.01 | 8.81 | 13.18 | 50.45 |
| Test | Normal | 13.275 | −0.058 (−0.113 to −0.004) | 76.66 | 12.44 | 10.90 | 54.51 |
| Test | Normal, calibrated | 13.035 | −0.299 (−0.381 to −0.221) | 79.57 | 9.78 | 10.65 | 53.50 |
| Earlier | Capped | 15.156 | Reference | 70.74 | 12.30 | 16.97 | 48.47 |
| Earlier | Capped, calibrated | 15.245 | +0.089 (−0.074 to 0.284) | 76.88 | 10.65 | 12.48 | 53.73 |
| Earlier | Normal | 15.106 | −0.050 (−0.160 to 0.067) | 76.83 | 12.64 | 10.53 | 59.79 |
| Earlier | Normal, calibrated | 15.194 | +0.039 (−0.134 to 0.258) | 78.21 | 11.59 | 10.20 | 55.91 |

The combined adjustment increased coverage by 9.64 percentage points (8.92–10.36) in the test period and 7.47 points (6.74–8.30) in the earlier period. It reduced CRPS at 60 and 45 sites respectively. Average coverage close to 80% does not establish calibration at other probabilities. The observed exceedance rates above the predicted 95th percentile remained high at 7.19% and 7.41%, against a nominal 5%.

## Chronology and limitations

* Test comparison. We used 23,640 cases from 30 June 2024 to 30 May 2025 for calibration, then evaluated 21,240 cases across 311 dates from 30 June 2025 to 8 May 2026. Each archive first supplies 28 complete days for the historical ranks. The original code developed the correction after examination of the test forecasts.
* Earlier comparison. The first six calendar months of the earlier archive supplied 10,816 calibration cases through 29 November 2024. The last six months supplied 12,747 evaluation cases across 180 dates from 1 December 2024 to 30 May 2025. All 77 sites contributed. One site supplied eight calibration cases. Excluding that site from the score average leaves the combined change in CRPS at +0.028 points. This exclusion does not refit the shared coefficients.
* At issue time, 16:30 on day D−1, observations for D−2 are complete. No calibration target or rank donor extends past that cutoff. Calibration coefficients stay fixed through evaluation, while ranks update from the most recent 28 complete days. The earlier comparison recalculates site scales from 1 June 2023 through 29 November 2024 and recomputes the ranks. No forecast row changed under the alternative scale. Scales from the original study apply to the test comparison.
* The sites, meter screens and half-hourly forecast archive were already available. Some choices used the full earlier period. The earlier evaluation also covers fewer seasons and has less calibration history. It provides a retrospective check of temporal transfer. **Neither period constitutes untouched confirmation.** Score changes within each period support paired comparisons. Absolute scores across periods also reflect the different site scales and seasons.

## Calculation

For each forecast we calculated the median and width of its central 80% interval. Width for the calibration inputs has a floor of 1% of the site scale. Five predictors describe the daily forecast. These are log width relative to the site scale, the gap between the peak median and the highest half-hourly median, average half-hourly interval width, the difference between the highest and average half-hourly medians, and the difference between upper and lower distances from the peak median. The last four use peak width as denominator. We standardised predictors on the calibration cases, clipped the standardised values at ±5 and fitted separate coefficients for location and spread. Each component has a site intercept and five common slopes. The location shift multiplies the peak width. The spread multiplier on deviations from the peak median is restricted to 0.2–3. Quantiles have a floor of zero.

We reused the project optimiser for site-weighted scaled CRPS with its original quadratic penalty of 0.001. An additional fit uses only site intercepts. The script reproduces 90 archived estimates and interval endpoints to 1e−7. For comparison with the archived fit see proximity/conditional_peaks.py. The separate proximity/peak_calibration.py experiment replaces the quantiles with empirical quantiles of standardised residuals. The archived change to 13.09 and 78.0% uses the shared slopes.

The bootstrap resamples non-overlapping 14-day calendar blocks across all sites with the same weights for each method. Of 3,999 candidate draws, all test draws and 3,993 earlier draws include every site. Intervals use these draws and condition on the fitted correction and forecasts. Results at seven and 28 days are in comparisons.csv. Width and CRPS are divided by the site mean half-hourly imports during estimation, then multiplied by 100. Coverage and misses are percentages.

## Reproduction

Run the [dependence scripts](../dependence/README.md) first, then execute these commands from the repository root.

```bash
.venv/bin/python results/experiments/clinical_review/calibration/validate.py
.venv/bin/python results/experiments/clinical_review/calibration/plot.py
```

The two local NPZ files contain restricted site-day observations and aligned peak quantiles. Keep them private. Comparisons in the CSV subtract the reference. The flat and normal labels describe the half-hourly tails, while raw, local and shared denote no correction, site intercepts only and site intercepts with common slopes.
