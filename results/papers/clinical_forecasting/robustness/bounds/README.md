# Supplementary analysis of missing import readings

## What is identified

We held the sites, forecast eligibility, histories, issued quantiles, training means and observed outcomes fixed. We asked how much paired CRPS could change if every eligible half-hour had a measured import. We allowed each missing outcome to take any nonnegative value, including zero, using the same value for both forecasts. This requires no assumption that readings are missing at random. It excludes clock-change dates and cannot address excluded sites, ineligible forecasts or forecasts that would have changed with more complete histories.

At one day, 25,226 eligible site-days contributed 1,210,848 potential readings. Of these, 11,832 (0.98%) were missing across 1,739 partly observed days and 20 days with no observed readings. The observed comparison uses 1,199,016 readings. The completed comparison divides each site's summed losses by **48 times its number of eligible days**, then by its fixed training mean, and averages equally across sites. The holiday analysis follows the paper by averaging sites within dates and then weighting dates equally. The table reports improvements in percentage points, calculated as reference CRPS minus alternative CRPS.

| Comparison | Missing / potential readings | Observed improvement | Sharp bounds |
|---|---:|---:|---:|
| Chronos-3 Large history over refitted LightGBM, 1 day | 11,832 / 1,210,848 | 0.977 | [0.857, 1.049] |
| Same comparison, 14 days | 18,003 / 1,215,456 | 0.883 | [0.692, 1.023] |
| Calendar over history, all test dates | 11,832 / 1,210,848 | 0.110 | [0.099, 0.123] |
| Calendar over history, 22 earlier holidays | 696 / 78,144 | 7.869 | [7.788, 7.976] |
| Calendar over history, 7 test holidays | 552 / 24,768 | 4.958 | [4.669, 5.035] |
| Calendar over history, non-holiday targets | 11,280 / 1,186,080 | 0.0113 | [0.0057, 0.0222] |
| Same comparison, excluding holiday issue dates | 10,989 / 1,165,104 | 0.0010 | [−0.0044, 0.0117] |
| Issued temperature over calendar | 11,832 / 1,210,848 | 0.545 | [0.452, 0.578] |
| Issued over typical temperature | 11,832 / 1,210,848 | 0.500 | [0.420, 0.533] |
| Issued over typical temperature, June 2024–May 2025 | 9,264 / 1,313,856 | 0.481 | [0.409, 0.510] |
| Static LightGBM, issued temperature over calendar | 11,832 / 1,210,848 | 0.119 | [0.077, 0.156] |

Unless specified, comparisons use Chronos-3 Large one day ahead on the 340 test dates. All 77 sites favoured history over refitted trees on observed readings. At least 75 still favour it under any completion. For issued versus typical temperature the corresponding counts are 75 and 70. All completions preserve the direction of the calendar comparison on each holiday, with gains on 21 of 22 earlier dates and all seven test dates. These are **finite-sample identification bounds**. Uncertainty across dates is a separate question, assessed by the paper's block and holiday-period resampling.

## Calculation

For alternative and reference CDFs \(F,G\), write \(d(y)=\mathrm{CRPS}(F,y)-\mathrm{CRPS}(G,y)\). Then

\[
d(y)=d(0)+2\int_0^y [F(t)-G(t)]\,dt .
\]

Both quantile functions interpolate the 13 archived levels linearly and remain constant in the tails. Between adjacent distinct forecast knots the CDF difference is affine, so the extrema of \(d\) occur at zero, a knot or an interior CDF crossing. We used one-sided CDF limits at atoms, including repeated quantiles. Beyond the larger upper endpoint the paired difference is constant even though either individual loss can grow without bound. We added the minimum or maximum possible difference for every missing reading to the observed sum and applied the fixed weights. All weights are positive and missing outcomes are unrestricted across slots, so both endpoints are attainable for each contrast separately.

Run [compute_bounds.py](compute_bounds.py) with the repository's Python environment. It checks every optimiser against [crps13](../../../../../code/scripts/hospital_forecast_v2/score.py), tests point masses, ties, forecast swaps and a dense grid, and reconciles observed contrasts with the paper's archived tables. The [aggregate CSV](bounds.csv) includes both signs, all four leads and additional comparisons. In rows weighted by date, the final three counts refer to dates. In rows weighted by site, they refer to sites. The later holiday and routine forecast archives cover the same seven test holidays and must be counted only once.
