# Electricity forecasts when the latest readings at one site are delayed

This exploratory comparison simulates a delay at one target site at a time. At 16:30 on the issue date, we withhold the first 33 half-hours of that date at the target. Other sites continue to report as usual. The last available target reading ends at midnight at the start of the issue date. We assess all 48 half-hours of the following day.

## Forecasts

We used the [pooled ridge regression](../peers/README.md) with local meter history, the calendar and issued local temperature forecasts. Every variant used the same 52,605 training profiles available by the first test issue. For estimation and calibration we assessed meter eligibility at midnight at every target, which accounts for the slight difference between this timely control and the original ridge comparison. The requirement was at least 269 original readings out of 336, including at least one of the most recent 48. The delayed regression omits the 33 latest readings and the four local departures during those half-hours. It scales imports by the preceding seven complete days through midnight. The timely control uses the seven days through 16:30.

For each other site, we calculated departures from the median profile over the preceding four matching weekdays, divided by its daily mean. We used four periods from midnight to 06:00, 06:00 to 10:00, 10:00 to 14:00 and 14:00 to 16:30. Each period contributed the mean departure and the difference between average departures in the last and first halves, excluding the middle half-hour from the latter calculation for the final period. We truncated each measure to [−1, 1], standardised it by site and period on earlier dates and truncated the result to [−4, 4]. We updated the standardisation every 28 dates before testing and held it fixed from the first test issue.

We required all 33 original readings from a contributing site and excluded issue dates when the clocks changed. We excluded sites at the target postcode centroid and retained one eligible site per other centroid in stable roster order. We averaged the eight predictors over the nearest four locations, all other locations, the nearest four in other trusts only or four selected after one fixed random permutation of coordinates (seed 413). In the permutation we retained all exclusions based on the original coordinates. We used zero for standardised predictors in the absence of eligible sites.

We refitted the forecasts for each input set. Quantiles used errors from the most recent 28 complete eligible dates that had ended before issue. The earliest forecasts used rolling estimates from the preceding 84 dates with the same cutoff. As in the original comparison, we used pooled earlier errors when fewer than 14 local profiles were available (122 cases). A check replaced all 33 withheld values at each target and issue in turn. The local predictors, scales and reference profiles were identical before and after replacement. The script also verifies the cutoff and test case order against the original delay comparison.

## Results

Table 1 compares forecasts for the 1,199,016 original observations at 77 sites over 340 test dates. The mean continuous ranked probability score (CRPS) is a percentage of mean imports during estimation, with sites weighted equally. The table gives changes from the delayed local forecast in percentage points. Negative changes indicate greater accuracy. The 95% intervals use 3,999 paired resamples of 14-day calendar blocks across sites.

| Additional information at 16:30 | Mean CRPS (%) | Change [95% interval] | Delay cost recovered |
|---|---:|---:|---:|
| None | 11.32084 | Reference | 0% |
| Four nearest locations | 11.31508 | −0.00576 [−0.01423, 0.00178] | 1.00% |
| All other locations | 11.30380 | −0.01704 [−0.03031, −0.00345] | 2.96% |
| Four locations after permutation | 11.32206 | +0.00122 [−0.00644, 0.00873] | −0.21% |
| Four nearest locations in other trusts | 11.31735 | −0.00349 [−0.01104, 0.00356] | 0.61% |
| Timely target readings | 10.74504 | −0.57580 [−0.67942, −0.48061] | 100% |

We divided the reduction relative to the delayed local forecast by the increase in CRPS from the simulated delay. The broader average improved on the nearest four locations by 0.01128 points [0.00083, 0.02193]. The nearest four improved on the single permutation by 0.00698 points [0.00019, 0.01428]. With timely readings at the target, adding the four nearest locations changed CRPS by +0.00055 points [−0.00282, 0.00361].

We retained the original study sample for comparison with the other delay analyses. Restricting the sample further to 1,197,058 observations that also met the earlier midnight eligibility requirement gave recovery of 0.98% with the four nearest locations and 2.99% with all other locations. The intervals condition on the fitted models and the chosen permutation and refer to individual comparisons. The study lacks delivery times and does not establish how often such delays occur.

## Reproduction

Run the following command at the repository root with access to the project inputs.

~~~sh
.venv/bin/python -B results/papers/clinical_forecasting/proximity/delay/compare.py
~~~

The [aggregate results](comparison.csv) contain the model minus reference differences for both samples. No individual forecasts, coordinates or identifiers are exported.
