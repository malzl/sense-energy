# Does site type improve pooled day-ahead forecasts?

**Adding the three class indicators did not improve average accuracy.** The 37-feature baseline had a mean absolute error of 7.361 kWh per half hour and CRPS of 5.698 kWh. With the indicators, these were 7.463 and 5.703 kWh. The nominal 80% interval narrowed from 20.16 to 19.96 kWh while coverage fell from 77.56% to 77.40%. Across the seven fitted quantiles, the indicators accounted for an average of 0.38% of training split gain.

The table gives changes from adding class indicators in percentage points. MAE and CRPS are scaled by each site's pre-test mean. Ranges are joint 95% bootstrap intervals over trusts and 14-day calendar blocks. Lower losses favour adding class.

| Group | Change in MAE | Change in CRPS | Sites with lower CRPS | Change in 80% coverage |
|---|---:|---:|---:|---:|
| All | +0.063 [0.011, 0.152] | +0.016 [−0.010, 0.066] | 41/77 | −0.16 |
| Acute | +0.295 [0.037, 0.618] | +0.031 [−0.043, 0.106] | 4/11 | +0.34 |
| Other inpatient | −0.003 [−0.047, 0.087] | −0.011 [−0.027, 0.018] | 19/26 | +0.80 |
| Other clinical | +0.043 [−0.008, 0.131] | +0.029 [−0.011, 0.122] | 18/40 | −0.92 |

The average CRPS change was small relative to uncertainty across trusts. It was positive after each single-trust omission, but only nine of 18 trusts recorded higher CRPS. Resampling dates alone gave a narrower interval of +0.008 to +0.025 points. Allowing the mix of trusts to vary includes both modest improvement and deterioration. Results were similar for 28-day blocks and when scoring only the seven fitted quantiles.

Coverage moved in opposite directions by site type. Other inpatient sites gained 0.80 points (joint interval +0.22 to +1.10) as interval width rose from 5.57 to 5.63 kWh. Other clinical sites lost 0.92 points (−2.03 to −0.43) as width fell from 3.63 to 3.55 kWh. These shifts warrant reporting calibration by group even though class labels had little predictive value in this fit.

## Test design

The static LightGBM model predicts 48 half-hourly grid import readings for the next local day from a 16:30 issue. Its 37 inputs include the latest observed level and profile, weekday and holiday information, up to 52 weeks of seasonal features and eight features derived from temperature forecasts. We reuse the archived baseline and fit the same seven quantile models with three additional binary indicators. Each row has one active indicator. The classes in the existing SENSE roster are acute (11 sites), other inpatient (26) and other clinical (40). The comparison assumes the recorded site type is known by the forecast date. It does not test a change of site use.

The v2 calendar and row filters give 2,434,498 training and 203,933 validation readings. The training period runs from 1 June 2023 to 30 March 2025 and validation from 1 April to 30 May 2025. The baseline validation optima fix the number of boosting rounds at each quantile for both methods. We use 63 leaves, learning rate 0.05, minimum 100 samples per leaf, 255 bins and seed 413. Neither model is updated during testing. The archived 90% feature subsampling remains active. Adding columns can therefore alter which original variables are available to each tree. This tests the net value of adding indicators under that training procedure. A small difference may also reflect different sampled feature sets.

At issue, the site needs at least 269 original readings over the last 336 half hours and at least one over the latest 48. Both windows include the interval ending at 16:30. Test dates span 1 June 2025 to 8 May 2026. We evaluate both arms on the same 1,199,016 original readings across 25,206 site-days, 340 dates, 77 sites and 18 trusts. We exclude clock-change dates and include every observed slot on partially observed dates. The target unit is kWh per half hour.

## Reading the results

* [Scores](scores.csv) first average over the observed half hours at each site and then give each site equal weight. Scaled scores divide each site's result by its fixed pre-test mean import before averaging percentages. Coverage is the share inside a central interval including its endpoints. Bias is the median forecast minus the reading.
* [Paired comparisons](paired.csv) subtract baseline losses from the losses with class indicators. A negative difference favours the class model for MAE, CRPS and WIS. The relative gain percentage has the opposite sign. Coverage and width need to be read together. A narrower interval with poorer coverage may not be an improvement.
* [Quantile verification](quantiles.csv) gives pinball losses and observed fractions below and at or below each forecast quantile. The models estimate seven quantiles at probabilities 0.05, 0.10, 0.25, 0.50, 0.75, 0.90 and 0.95. Following the v2 code, we sort estimates, rescale to kWh, linearly interpolate to 13 levels and then floor at zero. CRPS integrates twice the pinball loss over a piecewise-linear quantile function with constant tails. The seven-level sensitivity, CRPS7, can differ because zero clipping follows interpolation. WIS equals twice the mean pinball loss over the seven fitted levels.
* [Quantile fits](fits.csv) records the fixed rounds, validation pinball loss in training units and the percentage of total training split gain assigned to the three class indicators. These training statistics do not measure gains in test accuracy.

## Dependence and uncertainty

The paired table uses 3,999 paired bootstrap draws, with 14-day target-date blocks and a 28-day sensitivity. All sites share the same sampled calendar blocks. Each block contains consecutive calendar dates, with a shorter final block. A second calculation resamples whole trusts with replacement. A third independently resamples trusts and calendar blocks together. We recompute each site's score before averaging in each draw. We drop time draws that omit every reading for any site. The 95% ranges are percentile intervals. The table also gives the change under equal trust weighting and the range from omitting one trust or one block at a time.

The class-specific samples involve only 7, 9 and 12 trusts respectively. Interpret the intervals as sensitivity checks. The trust omissions change the scoring sample only. They do not measure transfer to unseen trusts. Results are conditional on these two fitted models, with no adjustment for multiple subgroup and metric comparisons.

## Reproduction

The [configuration](checks.json) records the features, LightGBM version, archived parameters and scored sample. The separate [baseline replay](baseline_replay.json) checks the highest fitted quantile against archived validation loss and all 37 feature gains. The raw replay can lie below the saved upper forecast because the archive sorts the seven estimates.

Run from the repository root using the existing v2 panel, case files, weather features, fit logs and baseline predictions. Scratch data contain individual forecasts and features and must stay outside the repository. The fitting command launches seven CPU workers with 20 LightGBM threads in total.

```bash
scratch=$(mktemp -d)
script=code/scripts/hospital_profiles/type_lgb.py
.venv/bin/python "$script" fit "$scratch"
.venv/bin/python "$script" replay "$scratch"
.venv/bin/python "$script" score "$scratch"
```
