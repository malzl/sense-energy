# Weekly demand forecasts for Portuguese electricity meters

## Results

The fixed mixture reduced CRPS for the largest absolute change in demand between consecutive hours by 7.89% on the original meters and 5.74% on additional meters. The hourly forecast distributions and the distribution of weekly peaks were unchanged. The additional meters came from the same country and test year. This comparison measures transfer across customers within that setting.

Table 1 shows the 2014 scores with protection at 20% of the context mean. CRPS is expressed in percentage points of the mean demand over the preceding 672 hours. Each interval is a paired 95% interval for the difference from the original forecast. Lower values favour the new forecast.

| Cohort | Method | Original CRPS | New CRPS | Difference | Meters improved |
|---|---|---:|---:|---:|---:|
| Original | Fixed weights | 9.886 | 9.106 | −0.780 [−1.569, −0.265] | 54/64 |
| Original | Network | 9.886 | 8.533 | −1.353 [−2.722, −0.533] | 58/64 |
| Additional | Fixed weights | 12.119 | 11.423 | −0.696 [−1.306, −0.290] | 203/258 |
| Additional | Network | 12.119 | 11.102 | −1.017 [−2.011, −0.385] | 224/258 |

On the additional meters, the network lowered ramp CRPS by a further 0.321 points [0.023, 0.726] relative to fixed weights. The multivariate energy score was 0.14% higher for the network. The fixed mixture reduced CRPS for weekly average demand by 0.51% and the energy score by 0.67% relative to the original forecast. Its variogram score was 0.03% higher, with an interval for the score difference that includes zero. A claim of general improvement in all aspects of the forecast would be unwarranted.

### Sensitivity to the protection threshold

Table 2 reports the relative reduction in ramp CRPS with fixed weights. The last column compares the strongest protection with protection of the peak alone. The comparison refits the probabilities on the same 2013 meters for each threshold. Both intervals include zero.

| Cohort | Peak alone | 5% | 20% | CRPS at 20% minus CRPS at zero |
|---|---:|---:|---:|---:|
| Original | 7.76% | 7.84% | 7.89% | −0.013 [−0.065, 0.032] |
| Additional | 5.81% | 5.79% | 5.74% | 0.009 [−0.018, 0.031] |

In the additional cohort, omitting one meter at a time left a reduction of 4.37% to 7.01% at the 20% threshold. Omitting one test week at a time gave 5.18% to 6.97%. With 28-day blocks, the 95% interval for the original score difference on additional meters was −1.392 to −0.267 points. These checks retain the original fitted model.

### Two hours of energy at maximum power

We repeated the fit with the [shared energy constraint](../preserved/budgeted.py). Each hour permits a reduction of up to 20% of the context mean. The total energy across the week equals two hours at that power. Table 3 gives changes in ramp CRPS from the original forecast under this constraint. The distribution of the weekly peak remained identical for every test week.

| Cohort | Method | CRPS reduction | Paired score difference |
|---|---|---:|---:|
| Original | Fixed weights | 7.82% | −0.773 [−1.561, −0.264] |
| Original | Network | 13.74% | −1.358 [−2.740, −0.522] |
| Additional | Fixed weights | 5.75% | −0.696 [−1.298, −0.297] |
| Additional | Network | 8.15% | −0.988 [−1.983, −0.340] |

The energy constraint reduced the fraction of protected readings from 20.10% to 5.61% on additional meters. The difference in ramp CRPS between the fixed mixtures with and without this constraint was −0.0004 [−0.0151, 0.0156]. None of the four paired comparisons between the two constraints excluded zero.

## Design

We use the [ElectricityLoadDiagrams20112014 data](https://doi.org/10.24432/C58C86) from Trindade (2015, CC BY 4.0). The [public panel](../../icml_public/sources.md) orders eligible identifiers by a hash. We keep the original first 64 as the fitting cohort. The remaining 259 supply a separate test across meters in the same year and country. We verify the source digest, reproduce the first 64 outputs and check for overlap. The original data do not identify customer type.

Each origin is a Monday at midnight, with 672 preceding hours of context and 168 target hours. We average adjacent half-hour readings in kW. Where a clock change removed a day from the half-hour panel, the input repeats the last observed hourly value. No target or donor week contains a missing or clock-change day. Fitting uses complete weeks within 2013, evaluation uses complete weeks within 2014, and 2012 supplies earlier forecasts and observations. A complete week across a year boundary can serve as a donor after it ends.

We call the [existing offline Chronos-2 implementation](../neural_load/chronos_control.py) with cross learning disabled. The model forecasts 28 midpoint quantiles at each hour. For the most recent 28 eligible non-overlapping weeks we subtract the forecast median from actual load and divide by the distance between forecast quantiles 4 and 25, with a floor at 1% of the historical mean. When only 20 to 27 are available, midpoint sampling repeats earlier members to form 28. We use ranks of the historical errors at each hour to order the new forecast quantiles. Forecasts and observations use the same mean over the 672 input hours as the unit of load. A zero context mean makes that normalisation undefined and excludes the origin.

Each year contained 51 complete Monday to Sunday weeks, of which two included a clock change. The original meters supplied 3,136 observations each for fitting and testing. Among 259 additional meters, 61 eligible weeks had zero mean in the preceding four weeks. This excluded all test dates for one meter and left 12,630 observations on 258 meters. We kept six all-zero target weeks with a positive context mean. All retained observations had 28 eligible donor weeks.

## Estimation and checks

We import the candidate generation, score matrices, fitting routines and paired intervals from [repair.py](../preserved/repair.py). In the main comparison, the values within 20% of the context mean below each member peak remain fixed. Other values can change positions among members within the same hour. We also evaluate thresholds of 5% and zero. Zero still protects every peak. Each variant preserves the 28 marginal values at every hour and the peak after any fixed nonnegative schedule bounded by its threshold.

The primary forecast uses one vector of nine mixture probabilities. We fit it jointly to the weekly average and largest absolute hourly change, with each CRPS divided by its training reference score. The weekly average and sum have the same relative score because every week has 168 hours. The secondary network uses only forecast features at prediction time. We average probabilities across seeds 413, 103 and 1709. All training scores, fitted parameters and feature normalisation use 2013 data from the original cohort only. Both cohorts receive the same fitted models, with local histories for the forecast prior and error ranks.

The reference in the tables is the Chronos-2 forecast with historical error ranks. We weight meters equally. A positive skill means a lower mean score. Paired intervals apply to differences in score, with negative differences favourable. The 3,999 paired replicates weight meters and shared 14-day calendar blocks. These exploratory intervals condition on fitted parameters and omit uncertainty due to model choice and possible exposure to public series during foundation model training.

## Reproduction

Use the project environment and existing Chronos-2 cache. The checkpoint hash, revision and batch settings are verified by the shared loader and forecast script. Provide the original UCI ZIP via UCI_ZIP. Run from this directory in a fresh copy without output CSV files. The temporary directory contains forecasts, histories and case scores for checks. Only aggregate outputs belong in this directory.

~~~sh
export RUN_CACHE="$(mktemp -d)"
export V=python
"$V" -Bu forecast.py
bash score_all.sh
"$V" -Bu weekly_budget.py
~~~

The chronology files describe the two cohorts. The numbers 20, 05 and 00 identify the protection threshold in the scores and weights files. The separate comparison across thresholds holds the test cases fixed. Additional checks repeat the uncertainty calculation with 28-day blocks, omit each meter or week in turn and compare the fitting implementation with a direct call to repair.fit on three meters.
