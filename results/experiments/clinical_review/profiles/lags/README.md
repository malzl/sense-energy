# Do wet conditions precede higher electricity imports?

**Decision for the paper.** Keep the observed weather comparison in Part I and the feature test in the supplement. We find a small association around heavy rain, with little reliable extra day-ahead forecast information in these lag features. We cannot identify an emergency attendance mechanism.

## Import profiles before the test period

The [daily comparison](observed.csv) covers 52,858 complete site-days at 77 sites from June 2023 to May 2025. ERA5 hourly accumulations are assigned to the start of the corresponding hour in UK local time. We subtract snowfall water equivalent from total precipitation to estimate liquid rain, bounded below at zero. Relative humidity is the daily mean of hourly estimates from temperature and dew point.

The table reports the difference associated with meeting the threshold at each lag, in percentage points of the site's own mean daily imports. All 12 exposure terms enter together. Lag one means the weather was on the day before the import outcome. These are exploratory thresholds. They have no clinical interpretation.

| Exposure | Same day | One day later | Two days later | Three days later |
|---|---:|---:|---:|---:|
| At least 10 mm liquid rain | +0.85 | +0.84 | +0.27 | +0.45 |
| At least 1 mm snowfall water equivalent | −3.70 | −2.11 | +0.49 | +2.15 |
| Mean relative humidity at least 90% | +1.21 | +0.12 | +0.43 | −0.08 |

The model absorbs separate calendar month-by-year, weekday, bank holiday and nonlinear current temperature terms for each site. Common terms cover wind, solar energy and temperature history. Every site has the same total weight. The approximate intervals use a sandwich estimator grouping scores into shared 14-day calendar blocks. Treat the intervals as pointwise sensitivity information given the multiple outcomes and lags. The table also reports leave-one-trust-out ranges.

- Liquid rain met the threshold on 3,585 site-days across 179 dates. The next-day estimate was +0.84 points (approximate 95% interval +0.01 to +1.66). Replacing all three thresholds with continuous measurements gave +0.32 (−0.42 to +1.06) for an increase from zero to 10 mm using log(1 + rain). At acute hospitals the one-day threshold estimate was +1.01 (−2.53 to +4.56). The association depends on how rain is represented.
- The same-day rain difference was +1.64 points during 14:00–18:00 local, relative to each site's average for those hours. The corresponding next-day estimate was +0.63 (−0.32 to +1.57).
- Snow met the threshold on only 20 dates across eight 14-day blocks. The threshold and the continuous results differ substantially. Avoid generalising the signed estimates to other winters.
- The humidity threshold association was strongest on the same day. At a one-day lag the interval spans zero. In the continuous fit the humidity unit is ten percentage points and snowfall uses one millimetre of water equivalent.

The [hourly comparison](hourly.md) found 5,104 matched episodes. In the six hours before rain started, imports were already 1.91 points lower than under dry conditions. This gap narrowed by 0.91 points (0.16 to 1.66) over the next 24 hours, mainly during the first 12 hours. The pre-existing gap complicates any interpretation of the daily comparison.

### Can hospital activity explain this?

The available [A&E records](activity_sources.csv) are monthly. The daily winter reports record closures and diversions, and the 24 positive diversion reports all came from one trust. A daily arrival series cannot be inferred. Three independent comparisons help describe what we do observe.

1. For the 23 sites with paired visit estimates, the next-day rain comparison was +2.12 points for daily visits (−2.87 to +7.12) and −0.76 for daily imports (−3.66 to +2.14). The smaller sample is limited to 2024. The estimates include scheduled visits and other activity.
2. [Daily winter beds](activity_lags.csv) cover 3,459 matched trust-days at ten trusts. The median within-trust partial correlation between prior-day log precipitation and occupied general and acute beds was −0.016. Prior-day humidity was weakly positive (+0.053) at nine of ten trusts. This analysis uses issued forecasts of trust-area weather. Occupancy measures patients present across a trust.
3. [Nearby injury collisions](collisions.md) were counted once each. The 28,907 collisions within 5 km of a study location showed no clear increase one to three days after heavy rain. The adjusted same-day count ratio was 1.069 (0.998 to 1.145). Individual injuries and hospital destinations are unlinked.

## Internal forecast check

The [retrospective residual analysis](residuals.md) applies observed weather to errors from meter-only Chronos-3 Large on 23,467 complete site-days. The additional underprediction on a heavy-rain day was 1.72 points of the site's pre-test mean. At lags one to three each estimate changed sign when individual trusts were omitted. Weather on the outcome day and the complete previous day was unavailable at issue.

The paired **operational** comparison instead uses model forecasts for every weather feature. The electricity baseline is frozen Chronos-3 Large with load history, holiday information and issued temperature. A robust regression adjusts the location of each distribution in four six-hour bands. A second analysis also changes the spread. It tests a specific way to add information to an existing forecast. No Chronos weights were trained. Both the baseline and the correction exclude service type. The service labels are only used for subgroup summaries here.

The adjustment was fitted on 27,282 eligible site-days from 1 June 2024 through 30 May 2025 with at least one original half-hour. Each band needs 12 observed training slots. Testing includes all 1,199,016 original half-hours across 25,206 site-days, 1 June 2025 to 8 May 2026. Scores average within site, divide by the fixed pre-test mean and weight sites equally. The full **103 native quantiles** on the test set define piecewise linear quantile functions with constant tails. Training uses the median and 10th and 90th percentiles from the earlier 13-level archive. Nominal interval coverage is 80%.

| Model or feature addition | CRPS | MAE | Coverage |
|---|---:|---:|---:|
| Frozen Chronos-3 Large | 7.9273 | 10.8529 | 81.25% |
| Calendar and weather controls | 7.9571 | 10.8834 | 79.79% |
| Controls and raw target-day rain, snow and humidity | 7.9571 | 10.8822 | 79.78% |
| Controls and transformed target-day fields | 7.9572 | 10.8828 | 79.77% |
| Transformed fields plus rain lags | 7.9566 | 10.8815 | 79.77% |
| Transformed fields plus all three daily lags of each field | 7.9583 | 10.8836 | 79.75% |
| Transformed fields plus short windows | 7.9563 | 10.8810 | 79.77% |
| Transformed fields plus all lagged and short-window features | 7.9588 | 10.8843 | 79.74% |

[Location results](forecast.csv) and [location and spread results](forecast_spread.csv) include case counts and the reference for each comparison. Lower CRPS and MAE are better. The combined location adjustment changed CRPS by +0.0016 percentage points compared with the transformed current-day model (paired 95% range −0.0021 to +0.0055). The spread adjustment gave +0.0020 (−0.0017 to +0.0061). The unadjusted foundation model scored best overall. The correction itself can make calibration worse. These results cannot rule out gains from a different forecaster.

### Timing and transforms

- Each target date uses the **preceding 00 UTC** ECMWF control forecast. Daily lagged values are the analogous archived forecasts for earlier dates. The six-hourly short windows end at noon UTC on the issue date, 3.5–4.5 hours before the 16:30 local issue. These weather inputs are forecast estimates even for elapsed periods.
- The [TIGGE audit](snow_qc.csv) checks all 77 sites, 1,079 runs and nine steps from 0 to 48 hours. We difference total precipitation and snowfall within a run, clip small packing reversals and calculate liquid rain for each interval. For each local day we prorate interval amounts by overlap. Relative humidity uses six-hour endpoint means and air and dew point temperatures. The interval boundaries accommodate BST.
- Controls include calendar terms, daily forecast temperature, heating and cooling terms, previous temperature, net solar energy, wind and cloud. The transformed block includes log(1 + mm) for each precipitation type, relative humidity and the three thresholds. The short block includes 6 h and 24 h rain, maximum six-hour amount, wet interval count, 24 h snow, average humidity, humid interval count and change in humidity.
- The robust fit uses forecast errors divided by the 80% interval width with a 5% median-based floor. It uses standardised features, a fixed ridge penalty and seven Huber reweighting steps. The spread version models relative absolute error in each six-hour band. Paired 95% ranges use 1,999 common exponential weights over 14-day blocks. Sparse subgroups with fewer than 30 distinct dates have no interval.

### Reproduce

Run the scripts under [hospital_profiles](../../../../../code/scripts/hospital_profiles/) with the repository Python. Use `lag_observed.py`, `lag_hourly.py`, `lag_activity.py`, `lag_collisions.py`, `lag_residuals.py`, `snow.py` and `lag_forecast.py`. Access to the local v2 and clinical review archives is required. All outputs are aggregate summaries.

This product contains data provided by The Oxford Partnership. Other than providing certain data sets, The Oxford Partnership has not been involved in the development of this product and accepts no responsibility whatsoever for the accuracy, completeness or reliability of this product, nor for any advice contained within it or for the use or reliance any reader may give to it.
