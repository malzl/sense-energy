# Calibrating hospital electricity forecasts

**Does observing our own forecast errors improve the next forecast?** We test this on each demand model, from persistence to Chronos. A separate experiment changes the local temperature input. This separation lets us ask whether a gain comes from the weather information or from correcting the electricity distribution after the model runs.

[Live matrix](matrix.csv) · [Demand scores and paired intervals](demand.csv) · [Quantile reliability](reliability.csv) · [Local weather](site_weather.csv) · [Temperature trajectories](weather_paths.csv) · [Implementation](../../../../../../code/scripts/hospital_rolling/)

## Additional checks on electricity forecasts

[Isotonic scores](isotonic.csv) · [Within-site copulas](copulas.csv) · [Matched sensitivities](copula_checks.csv) · [Queue status](dependence_progress.csv) · [Local run guide](../../../../../../code/scripts/hospital_rolling/CALIBRATION.md)

These are research checks outside the paper. The matrix of 84 source configurations was defined before the separate TimeXer and SARIMA order checks. Each of four independent daily issue slots enters the table as it becomes available. The coverage of the elapsed-day experiments is reported separately. Use the complete schedules in the aggregate tables.

### Does the adjustment transfer between models?

On the 399 daily issues, a site and time-of-day isotonic correction reduced the seven-day CRPS of history-only LightGBM from 12.87 to 12.13. With the calendar, temperature and solar inputs, LightGBM improved at 75 of 77 sites, from 12.48 to 11.77 overall. Coverage rose from 75.1% to 79.1% and interval width from 44.5% to 47.9% of mean demand. The Brier score for exceeding the historical 95th percentile fell from 0.03052 to 0.02913. The gain over the earlier site and clock PIT correction was only 0.072 percentage points [0.040, 0.115]. Applying the same isotonic adjustment to the solar Chronos-3 Large forecast increased CRPS from 9.08 to 9.23. Only eight sites improved. No common correction dominated.

For each adjacent pair of native quantiles, use its width in scaled demand as weight. The response is the proportion of that interval above the observation. Fit a monotone curve against the midpoint probability using the pool-adjacent-violators algorithm, with a 14-day prior towards the identity. Interpolate the anchored curve, invert it and evaluate the result on the original quantile grid. This approximates the integrated squared CDF loss during fitting. Evaluation integrates the corrected quantile function exactly. We fit by lead day with a 56-day rolling history of completed lead days, separately for entire cohort, individual site and site by six-hour local time group. This calibrates a forecast CDF. [Isotonic distributional regression](https://academic.oup.com/jrsssb/article/83/5/963/7056107) instead learns distributions under an order constraint on predictors. A separate [isotonic event calibration](https://pmc.ncbi.nlm.nih.gov/articles/PMC7923594/) pools 1 percentage point bins for the chance of exceeding a site's estimation-period 95th percentile, with the same prior and one additional identity observation per bin. It is scored only by Brier score.

### Which half-hours are likely to be high together?

The next local date comparison uses 25,283 complete site-days at 77 sites with sufficient history. For Chronos-3 Large with calendar and temperature, the same half-hourly quantile functions gave the following results at 16:30. Lower CRPS is better. The target for coverage is 80%.

| Dependence | Peak CRPS (kW) | Peak coverage (%) | Noon to 18:00 CRPS (kWh) |
|---|---:|---:|---:|
| Independent | 40.09 | 53.2 | 69.77 |
| Same rank all day | 18.94 | 70.9 | 59.82 |
| Historical demand ranks | 16.61 | 86.9 | 59.61 |
| Historical standardised error ranks | 16.42 | 81.1 | 59.69 |
| Gaussian | 19.94 | 80.7 | 60.30 |
| Student t, four degrees of freedom | 17.49 | 79.3 | 59.94 |
| First-order Gaussian Markov | 26.71 | 71.3 | 61.78 |
| Exchangeable Gumbel | 23.89 | 65.6 | 62.33 |

The paired peak difference between historical demand and error ranks was 0.19 kW [−0.27, 0.76]. The main result is the cost of ignoring persistence across hours. These estimates come from the April 2025 split and 128 trajectories. The separate calendar-day study in the article uses different samples, lead windows, profiles and scoring units.

We construct 128 equally weighted midpoint samples from each native distribution, checking that every probability contributes. Each method permutes those same samples across paths. These are demand quantiles without weather member identities. The [Schaake shuffle](https://arxiv.org/abs/2204.10154) borrows complete observed demand profiles. Its error variant divides observed demand minus the forecast median by the 80% width, floored at 1% of the estimation mean. Use balanced reuse and random tie-breaking for the empirical templates. The Gaussian and t versions use normal-score correlations of errors with 10% shrinkage towards independence. The Markov version keeps only adjacent correlations. The Gumbel sensitivity uses one parameter derived from the mean pairwise concordance under a Gaussian approximation. We also checked 1% shrinkage and a second seed for the solar Chronos model.

Templates update every 14 days over the preceding 112 days at the same hospital and issue slot. The full verification window must have ended before the update. The primary rows marked mature require at least 14 complete profiles. Rows marked all include the independent fallback for the learned methods during warm-up. Paths never join different hospitals. Peak power is twice the maximum half-hourly kWh. The next-date energy target covers noon to 18:00 local time. Each elapsed day instead sums all 48 half-hours. Normalised scores divide by the corresponding mean power or mean half-hourly load times the number of intervals. The [variogram score](https://repository.library.noaa.gov/view/noaa/22327/noaa_22327_DS1.pdf) averages order-one-half scores at 30 minutes, three hours and twelve hours. Intervals use the existing shared block weights. The short visits study has too few blocks for intervals.

## Early results for forecasts issued daily

These rows use the original inputs, all 77 hospitals and all available half-hours from 399 daily issues, through day seven. Each model contributes 9,584,082 scored half-hours. CRPS is a percentage of each hospital's mean half-hourly demand during estimation. Changes are calibrated minus original, in percentage points. Negative values favour calibration. Coverage refers to the central 80% interval. The two adjustments shown throughout are the same for every row. They do not select a winner separately for each model.

| Model and inputs | Original CRPS | Pooled change [95% interval] | Local change by time of day [95% interval] | Original → local coverage |
|---|---:|---:|---:|---:|
| Previous week | 15.590 | −0.010 [−0.089, 0.070] | −0.422 [−0.536, −0.301] | 76.6 → 79.5% |
| Exponentially weighted mean of eight previous weeks | 14.595 | −0.360 [−0.620, −0.139] | −1.346 [−1.683, −1.043] | 72.5 → 78.9% |
| SARIMA | 15.440 | −0.016 [−0.090, 0.061] | −0.463 [−0.573, −0.345] | 76.6 → 79.5% |
| LightGBM, history | 12.867 | −0.075 [−0.181, 0.017] | −0.660 [−0.818, −0.525] | 75.5 → 79.4% |
| LightGBM, calendar | 12.491 | −0.024 [−0.078, 0.025] | −0.582 [−0.705, −0.468] | 76.0 → 79.4% |
| LightGBM, calendar and temperature | 12.502 | −0.056 [−0.118, −0.006] | −0.646 [−0.773, −0.536] | 75.0 → 79.3% |
| LightGBM, also solar | 12.477 | −0.057 [−0.116, −0.008] | −0.640 [−0.760, −0.531] | 75.1 → 79.3% |
| LightGBM, temperature, calendar, air pollution, pollen and beds | 12.570 | −0.090 [−0.168, −0.028] | −0.703 [−0.838, −0.582] | 75.0 → 79.4% |
| Chronos-3 Large, history | 9.991 | −0.015 [−0.030, 0.002] | +0.105 [0.064, 0.156] | 82.7 → 79.8% |
| Chronos-3 Large, also holidays | 9.790 | −0.033 [−0.052, −0.013] | +0.083 [0.037, 0.136] | 84.0 → 80.1% |
| Chronos-3 Large, also temperature | 9.175 | −0.005 [−0.016, 0.005] | +0.088 [0.055, 0.126] | 79.4 → 79.1% |
| Chronos-3 Large, also solar | 9.078 | +0.0003 [−0.010, 0.008] | +0.091 [0.059, 0.126] | 78.6 → 78.9% |

The local adjustment reduced CRPS at 74 of 77 sites for both history-only and solar LightGBM. For solar Chronos-3 it did so at seven. For history-only LightGBM, the width of the central interval increased from 45.49 to 51.60% of mean demand. The original intervals often missed the observation. The pooled adjustment to the solar Chronos forecast increased coverage from 78.61 to 79.73% and width from 37.52 to 38.98%. Its CRPS barely moved. The average score and the frequency with which a particular interval contains the reading answer different questions.

The direction of the change was consistent across the three service groups. Among the 11 acute hospitals, nine improved with local calibration of LightGBM and one improved with local calibration of Chronos-3. The corresponding counts were 25 and three among 26 other inpatient sites, and 40 and three among 40 other clinical sites. These comparisons use each model's solar specification. Chronos-3 receives the ensemble mean irradiance. LightGBM also receives its spread and a solar index. Site classifications are descriptive here.

The difference persisted through day seven. For solar LightGBM, the local correction reduced day-one CRPS by 0.709 [0.643, 0.791] and day-seven CRPS by 0.580 [0.417, 0.739]. For solar Chronos-3, it increased day-one CRPS by 0.024 [0.017, 0.031] and day-seven CRPS by 0.161 [0.101, 0.236]. Pooling gave a useful alternative for Chronos-3 at day seven. It brought coverage from 77.43 to 79.48% with a CRPS change of −0.006 [−0.025, 0.010].

In the history-only Chronos-3 comparison, conditional forest, distributional network and Bernstein network recalibration gave scores of 10.002, 10.009 and 10.009, respectively. All three intervals for the change include zero. These are exploratory comparisons. Confidence intervals are pointwise across the many models and inputs. Treat any retrospective minimum as descriptive. Keep the unadjusted forecasts available in every comparison.

For Chronos-3 Large with holiday, temperature and irradiance inputs, no adjustment lowered the seven-day mean CRPS. QRF came closest to nominal coverage and increased the width of the central interval. The paired interval for its CRPS change lay just above zero.

| Output correction | CRPS | Change [95% interval] | Coverage | Width as % of mean |
|---|---:|---:|---:|---:|
| Original | 9.0784 | Reference | 78.61% | 37.52 |
| Pooled PIT | 9.0787 | +0.0003 [−0.0101, 0.0084] | 79.73% | 38.98 |
| Site PIT | 9.1621 | +0.0837 [0.0536, 0.1176] | 79.14% | 38.58 |
| Site and time of day | 9.1691 | +0.0907 [0.0592, 0.1262] | 78.94% | 38.60 |
| Shift and scale | 9.1290 | +0.0506 [0.0376, 0.0659] | 78.54% | 37.66 |
| QRF | 9.0919 | +0.0136 [0.0008, 0.0258] | 80.03% | 39.47 |
| DRN | 9.0832 | +0.0048 [−0.0046, 0.0147] | 79.40% | 38.41 |
| BQN | 9.0848 | +0.0064 [−0.0028, 0.0157] | 79.31% | 38.43 |

## Which step helped?

The first complete comparison of input and output corrections uses LightGBM with calendar, temperature and solar predictors. The fitted demand model is identical in all four cases. For the output correction we use the site's recent calibration errors by lead day and time of day.

| Forecast temperature | Original demand distribution | Recalibrated demand distribution |
|---|---:|---:|
| ECMWF control | 12.4770 | 11.8373 |
| Site-specific EMOS mean | 12.4868 | 11.8355 |

Replacing the temperature input alone raised CRPS by 0.0097 [0.0041, 0.0164]. After calibration of demand, the same change was −0.0017 [−0.0058, 0.0015]. Combining both steps reduced CRPS by 0.6415 [0.5312, 0.7654] relative to the original forecast. Nearly all of this gain came from the demand correction. This is a fixed-model input substitution. A demand model retrained with the corrected temperatures could respond differently. [Paired input contrasts](input_contrasts.csv) include the site counts.

## What is running

- The [live matrix](matrix.csv) has **54 original configurations**. There are 47 in the main benchmark, six in the separate footfall comparison and the additional LightGBM comparison combining temperature, calendar, air quality, pollen and beds. The separate joint model originally had daily issues only. We are generating its missing issues from its saved fit.
- **30 additional configurations** replace the temperature input with the site-specific EMOS estimate. These include the 20 fitted weather specifications and ten Chronos specifications that use issued temperature. Other predictors, fit parameters and source-model histories are held fixed apart from the temperature series itself. Models receiving ensemble summaries also get the calibrated standard deviation. Models without temperature do not acquire a weather predictor.
- There are **336 issue-slot rows** across these 84 configurations. Each compares the original distribution to seven output adjustments. Four independently updated local launch times give 16:30, 22:30, 04:30 and 10:30. Daily reports use the first, 12-hour reports add 04:30, and six-hour reports include all four. An offset is measured in half-hours from 16:30. All forecasts are newly issued. The interval between issues and the 336 half-hourly lead times are distinct.
- In the matrix, `basic` covers the raw distribution and four rolling adjustments. `learned` covers the three conditional models. Only rows with both marked true are complete. The smaller [first queue](progress.csv) covers the original 53 configurations. File updates are asynchronous. A cadence enters the aggregate tables only when all its required issue slots are present. The scheduled input reruns wait for an available guarded GPU lane.
- The [main split](../README.md) holds out targets from 1 April 2025 to 8 May 2026. Visits have 31 sites, a different estimation sample and 61 daily issues in November–December 2024. The studies are separate. These analyses cover the held-out benchmark. Earlier descriptive frozen-model runs overlap training and are excluded.

## How calibration works

We preserve all 103 forecast probabilities for Chronos-3 and the fitted benchmarks, and the 21 available probabilities for Chronos-2. The forecast quantile function is linear between its reported values and constant outside the two outer levels. The original CRPS is checked against every cached score. The conventional forecasts already use the error distributions from the benchmark or a kernel density estimate. We test the incremental value of updates during deployment.

For an issue at time b, a lead day d of a previous issue a can train a correction only when a + 24d hours is at or before b. A full day of forecast errors has to mature. We use observed readings only, retain the original eligibility and clock-change masks, and exclude observations after the end of testing. We do not calibrate on the complete held-out period and apply that fit to earlier dates. The first forecasts go out unchanged. The results describe online learning, where past test readings become available, alongside a fixed original forecast.

| Output method | Information and fit |
|---|---|
| `original` | Unchanged native forecast |
| `pooled` | At each lead day pool the probability integral transform (PIT) of previous readings across sites in the same cohort |
| `site` | Estimate the PIT distribution separately at each site and lead day |
| `clock` | Also condition the site correction on the six-hour local block containing the target half-hour |
| `affine` | Learn a shift relative to the 80% width and a scale about the median, minimising empirical CRPS over a regularised 5 × 7 grid. Floor issued values at zero. This preserves the original shape except at zero |
| `qrf_pit` | A quantile regression forest uses the observation-weighted distributions within its leaves to estimate the PIT quantiles |
| `drn_pit` | A distributional regression network estimates the centre and scale of normal-transformed PIT values by likelihood over the native probability bins |
| `bqn_pit` | A Bernstein quantile network learns ordered PIT quantiles from positive coefficient increments, with integrated quantile loss |

For the first three corrections, the previous 56 days of completed errors contribute to a histogram on the native probability grid. Randomised ties at point masses use a fixed seed. We shrink the empirical CDF towards a uniform distribution with the weight of 14 days. The inverse of that CDF supplies the corrected probability at which to read the original quantile function. For example, when 90% of observations fall below the original 95th percentile, the revised 90th percentile can move towards that original 95th percentile.

The three conditional learners use the same PIT response. They share data within a cohort and configuration, conditional on lead day, target time and past PIT moments and tail frequencies at several levels of pooling. A row pairs a summary of the preceding 56 completed days with a histogram over the next 14 issue days. A row is eligible for training only once the final seven-day forecast in that row has ended. The fit updates every 28 days, with identity corrections for the first 28 days. Calendar time enters the recalibration of a history-only forecast. No new weather, site classification or other external data enter those corrections. The methods adapt [PIT recalibration](https://pmc.ncbi.nlm.nih.gov/articles/PMC9799311/) and [distributional postprocessing](https://arxiv.org/abs/2106.09512) to native demand quantiles.

[Demand scores](demand.csv) report days 1–7 separately and the week, with weekly breakdowns by service type and recorded CHP status. Unknown CHP is a separate group. Average within site first, then weight sites equally. The units of CRPS, MAE, median bias, interval width and upper-tail CRPS are percent of mean estimation demand. Positive bias indicates overprediction. Coverage, event rates and exceedance probabilities are percentages. Brier scores are dimensionless. The threshold is each site's 95th percentile of estimation demand. Threshold-weighted CRPS concerns high half-hours. It does not evaluate the distribution of a daily maximum. The [reliability table](reliability.csv) reports observed frequencies at every probability, pooling forecast instances.

The 95% intervals use 3,999 shared exponential weights on 14-day blocks of issue dates. Each replicate recalculates the site means and paired score changes, preserving common weather across hospitals and dependence within blocks. These intervals describe variation in dates for the fixed sites and realised sequence of fits. They do not cover uncertainty about new hospitals, model selection or alternative refits. With only five blocks, the footfall estimates have no interval.

## Weather inputs and paths

We matched the nearest 0.25° ECMWF IFS grid point by coordinate and kept all 51 members at that point. The 77 hospitals map to 35 cells at a median distance of 6.68 km and a maximum of 14.47 km. The 31 visit sites map to 20 cells. Members describe scenarios at the same location. The reference temperature is a local NOAA GHCNh blend of up to three stations. Station temperatures can differ from conditions at the hospital itself.

For the full replay we fit Gaussian EMOS to the ensemble mean and variance with diurnal and, once a year of training is available, annual harmonics. Fits are specific to site and lead band. We update on 91-day boundaries during estimation, impose a 30-day observation lag, and freeze before validation. We use the raw ensemble mean and standard deviation during initial warm-up. [Temperature scores by lead](site_weather.csv) compare the raw Gaussian approximation with EMOS at the original six-hour knots through 228 h. The input contrast table `input_contrasts.csv` appears once paired forecasts exist. Holding the output method fixed identifies the effect on the scores of changing the input. Comparing with the original output instead gives the total change from both steps.

A separate [path experiment](weather_paths.csv) uses the next local calendar day. We interpolate 3-hourly forecasts from the prior 00 UTC run to the hour. Every control value at shared six-hour knots matched the study cache. Fit EMOS and QRF at each site using only estimation-period station records. At issue, use 51 equal-probability samples and reorder them by [ECC](https://arxiv.org/abs/1302.7149) or [SimSchaake](https://arxiv.org/abs/1507.02079). ECC retains member ranks. SimSchaake uses observed temperature ranks on the 51 estimation dates with the nearest hourly forecast means and spreads. Both reproduce exactly the same hourly distributions within each calibration method.

There were **26,236 complete site-days** with all hourly weather observations and all half-hourly demand readings. [Hourly temperature](temperature_hourly.csv) CRPS fell from 0.727 °C to 0.610 with EMOS and 0.633 with QRF. A fixed site-specific ridge regression maps temperature paths and known inputs to demand. Each path is crossed with every complete validation-day residual profile at its site. Median support is 55 validation days and the minimum is five. The sensitivity table drops sites with fewer than 28. We assume these residual profiles are exchangeable across weather paths and seasons.

The peak is the maximum half-hour average kW over the next calendar date. Afternoon energy sums kWh from noon to 18:00 local time. Raw weather gave mean peak CRPS of 22.89 kW and afternoon CRPS of 96.78 kWh. EMOS with ECC gave 23.01 kW and 97.27 kWh. SimSchaake made a very small difference to these scores. The [paired contrasts](weather_contrasts.csv) include both physical units and scores normalised to each site's mean peak or afternoon consumption during estimation. The latter put less emphasis on larger sites. The ridge experiment isolates the effect of temperature paths. Its results cannot be attributed to Chronos, which supplies marginal quantiles without member identities.

## Reproduction and privacy

See the [local run guide](../../../../../../code/scripts/hospital_rolling/README.md). Source measurements, station observations, fitted parameters, site-level tables, calibration histories and residuals stay on the host. The scripts use the existing private forecast archive for readback only if a verified local Chronos working copy was evicted. No calibration job uploads data. The manuscript and figure files are unchanged.
