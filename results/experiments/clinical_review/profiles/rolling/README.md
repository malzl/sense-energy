# Fresh forecasts for hospital electricity demand

[Demand calibration and site-specific weather](recalibration/README.md) · [Calibration jobs](recalibration/matrix.csv) · [Original and recalibrated scores](recalibration/demand.csv)

[Live counts](fresh_summary.csv) · [All configurations](fresh_progress.csv) · [Test scores](cadence_scores/) · [Full history for frozen models](cadence_scores_full/) · [Implementation](../../../../../code/scripts/hospital_rolling/) · [Earlier pilot](PILOT.md)

[Plan for forecasting energy, peak and minimum demand at individual sites and meters](aggregates/README.md) · [Filterable experiment matrix](aggregates/experiment_matrix.xlsx)

## Which dates count?

All dates in this table are inclusive, in England local time. Each period is defined by the timestamp of the predicted reading. The six-hourly study reuses the 77 hospitals in the original article. All 77 still pass the eligibility screen on the shortened estimation period. Two other sites would pass a fresh screen. They are outside this fixed cohort.

| Panel | Estimation | Validation | Held-out targets |
|---|---|---|---|
| 77 hospitals, 18 trusts | 1 Jun 2023 – 30 Jan 2025 | 1 Feb – 30 Mar 2025 | **1 Apr 2025 – 8 May 2026** |
| 31 sites with visit data, 15 trusts | 1 Apr – 29 Sep 2024 | 1–30 Oct 2024 | 1 Nov – 31 Dec 2024 |

The main test spans 403 calendar days. Leave 31 January and 31 March as one-day buffers. Use past readings through the last completed half-hour at every issue, including newly observed readings during validation and testing. An issue may precede the start of a period. The first main forecast is issued on 31 March at 16:30. Scoring starts at midnight. Validation supplies the error distributions of fitted point forecasts. The sampled regressions leave eight days at the beginning of each fitting window so that sampled origins and their targets lie inside that window. The expanding LightGBM comparison refits every 28 days using only completed observations. Other regression fits stay fixed.

Determine meter inclusion, duplicates and extreme-reading filters using records available by 30 January 2025. Compute the scale for each site from its own estimation readings. The earlier threshold had admitted one additional reading in January 2026. Recalculate affected local forecasts for that meter's site. Other histories and the history eligibility masks are unchanged. The weekly history screen requires 269 of the last 336 original readings and at least one of the last 48. A missing target never counts as an observed reading.

## Forecasts and verification

Issue a fresh distribution at 16:30, then add 04:30, then add 22:30 and 10:30. All times are local. Forecast the next 336 half-hours at each issue. Daily and twice-daily reports use the corresponding subset of the six-hourly issues. Do not add these counts. There are no carried-forward forecasts or rotating samples in this analysis. The four daily cycles touching the October and March clock changes are excluded. Target sequences stop before a clock change or the end of the record. Check elapsed time in UTC.

| Main refresh | Issues per configuration | Eligible site, issue and lead combinations |
|---|---:|---:|
| 24 hours | 399 | 9,584,082 |
| 12 hours | 798 | 19,136,015 |
| 6 hours | 1,596 | 38,237,341 |

Each main test method uses the same eligible observations at each lead. Only this test supports comparisons between fitted and frozen models. Compare forecasts within their information set. A site with telemetry available at issue has the same last available meter interval for every method. Each method uses that information according to its model specification.

The separate full-history report covers all six-hourly issues with sufficient history from the December 2022 meter archive through 8 May 2026. These descriptive results overlap estimation, validation and test. Earlier records naturally have shorter contexts. The first eligible main forecast is on 14 December 2022. The previous-year temperature control has no temperature input in the first year. Visit analyses use a separate 2024 population and calendar. The full-year visit analysis starts with no released counts until the first daily publication. No site ranking combines either full-history panel with the main test.

### Reading the results

- The main test contains 32 conventional or trained specifications and 15 frozen specifications. The visit test adds three of each. The configurations differ by model and available inputs. The design includes univariate models, calendar, site characteristics, weather transformations, surveillance and footfall information. See the [complete list](fresh_progress.csv). Individual weather, pollution, traffic and beds features are primarily tested with LightGBM. The repeated model names with different inputs are distinct specifications.
- Chronos-3 Large and Base take up to 32,768 readings. Chronos-2 takes up to 8,192. The sole extra context setting, `medium`, supplies an 8,192-reading history-only Chronos-3 Large comparison with Chronos-2. Exclude it from primary rankings. The seasonal autoregression labelled `cpu_sarima` is a weekly differenced autoregressive benchmark. The small MLP reached its 40-iteration cap.
- Use all 103 Chronos-3 quantiles and all 21 Chronos-2 quantiles. The CPU distributions use 103 levels. CRPS integrates a linear quantile function with constant tails. Scores are averaged by site after division by the mean half-hour import over estimation. The kW columns convert half-hour energy to mean power. Positive signed error indicates overprediction. Coverage at 50%, 80% and 90% is distinct from the 95% confidence interval for mean CRPS, calculated with 3,999 draws of 14-day block weights. Suppress intervals with fewer than eight blocks. The visit test contains five blocks.
- Each published file contains 336 elapsed half-hour leads. At 16:30 the extra seven calendar-day rows describe the next seven dates. Day one and the first 24 elapsed hours differ. The reliability files give observed frequencies at each probability. The issue counts include clock and availability screens as described above.
- Read `report_ready` before using a score. The private site tables verify counts separately at every site and lead, then give daily and weekly CRPS and MAE, uncertainty measures and observed minima. Minima are descriptive and provisional while models are pending. They do not measure future performance after model selection.
- The weather archive supplies issued ensemble forecasts through the last lead. The assumed publication time of the daily run is 08:00 UTC. Visit totals become available at 16:30 the next day. KH03 uses the most recent quarter available at issue, including when an older quarter receives a later revision. [Weather support](weather_support.csv) describes the earlier pilot, whose test dates differ.

## Storage

Only compressed Chronos prediction arrays are sent to the private London bucket. Each object has an opaque key and an independently permuted row order. All meter readings, site codes, model inputs, time and row mappings, residuals, score files and classical forecasts remain local. The latter include persistence, which can reproduce a meter reading. Keep the private keys and receipts on this machine. The archive verifies the lossless transform and S3 checksum before releasing any temporary forecast. The [CPU archive guide](../../../../../code/scripts/hospital_rolling/CPU_RESIDUALS.md) explains how to recover all trained-model quantiles.

The earlier `scores/`, `groups/`, `progress.csv` and `gpu_progress.csv` are historical. The current reports are in `cadence_scores/` and `cadence_scores_full/`. No manuscript claims have been changed.
