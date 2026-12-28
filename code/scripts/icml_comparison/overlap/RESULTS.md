# Random crop exposure and model rankings

**Unequal access to a series can reverse the ranking of two forecast models. The evidence that exposure to the target period alone reverses the ranking is weak.** In SENSE, the smaller model overtook the larger model when only the smaller model saw the series and the evaluation period during continued training. Once the larger model saw the earlier history of the same series, the two forecasts had almost identical mean scores. In Portugal, earlier history alone was enough to reverse the point estimates against a disjoint comparator. These results support a distinction between access to a customer history and access to future observations.

## Comparison

We evaluated the same 23,467 complete site days at 77 SENSE sites in 18 trusts and the same 29,040 customer days at 80 Portuguese customers for each method within a dataset. Forecasts were issued at 16:30 for the following 48 half hours from midnight. We ran 48 matched fits across two sizes of Chronos-Bolt, two datasets, two site folds, two calendar periods and three random seeds. Each fit used one fold and forecast both folds. We scored the unchanged model and retained the scores after one and four nominal passes. All reported intervals use paired 95% Bayesian bootstrap intervals with common 14-day calendar blocks and trust or customer weights. They condition on the fitted models and the fixed fold allocation.

Table 1 gives the CRPS after four nominal passes for each continued model. Scores are in percentage points of the historical mean for each series, with equal weights across series. Lower scores indicate greater accuracy. Tiny has 8.65 million parameters and Mini has 21.24 million.

| Table 1. Data used in continued training | SENSE Tiny | SENSE Mini | Portugal Tiny | Portugal Mini |
|---|---:|---:|---:|---:|
| Unchanged checkpoint | 14.081 | 13.870 | 8.970 | 8.973 |
| Earlier observations at other sites | 10.813 | 10.587 | 8.254 | 8.049 |
| Earlier observations of the target series | 10.562 | 10.341 | 7.595 | 7.393 |
| Other sites including the evaluation period | 10.699 | 10.480 | 8.199 | 7.996 |
| Target series including the evaluation period | 10.334 | 10.090 | 7.471 | 7.280 |

Mini had lower CRPS in all 16 comparisons at equal exposure across two datasets, two training budgets and four conditions. LightGBM had the lowest mean CRPS of the two statistical comparators in both datasets (9.923 in SENSE and 7.087 in Portugal). All continued models scored better than LEAR (11.804 and 8.800) and worse than LightGBM on average. Neither ordering reversed when we changed exposure. The difference between Mini with full exposure and LightGBM included zero in both datasets. In SENSE the unchanged univariate Chronos-3 Large forecast with a longer context scored 8.734. This last result is an application reference, since the model and context differ.

## When the ranking changed

Table 2 reports Tiny minus Mini CRPS at four nominal passes. Negative values favour Tiny. Each line uses the same cases. The disjoint condition uses only earlier observations of other sites. The prefix condition uses only earlier observations of the target series.

| Table 2. Access for Tiny and Mini | SENSE difference [95% interval] | Portugal difference [95% interval] |
|---|---:|---:|
| Both disjoint | +0.226 [0.182, 0.295] | +0.205 [0.151, 0.288] |
| Tiny prefix, Mini disjoint | −0.025 [−0.143, 0.061] | −0.454 [−1.234, −0.071] |
| Tiny full, Mini disjoint | −0.253 [−0.404, −0.154] | −0.578 [−1.401, −0.163] |
| Tiny full, Mini prefix | −0.007 [−0.091, 0.056] | +0.078 [0.017, 0.127] |
| Both full | +0.244 [0.187, 0.334] | +0.191 [0.151, 0.248] |

The SENSE shift from both disjoint to Tiny full and Mini disjoint reversed the ranking at 58 of 77 sites and on 34.3% of site days. The reversal held in all three seeds, after omission of each trust or time block in turn, with 28-day blocks, and at the 71 sites with same-trust siblings in the opposite fold. It was the only reversal for which the simultaneous 95% bands excluded zero in opposite directions. Those bands account for the endpoint comparisons within each dataset and budget. No point estimate reversed in SENSE after one nominal pass.

In Portugal, Tiny full against Mini disjoint reversed the ranking at 34 of 80 customers. The mean reversal also occurred at one pass and when Tiny received the prefix alone. The individual 95% intervals supported these changes but the simultaneous bands did not. The Portuguese series appear in the [original Chronos study](https://arxiv.org/html/2403.07815v2). Disjoint means disjoint during this controlled continuation only.

## Contribution of the target period

Table 3 separates the gain from the calendar shift on the target series from the corresponding shift at other sites. All windows span 672 days, so the latest window replaces earlier dates with later ones. The interaction equals the full minus prefix CRPS difference less the contemporary minus disjoint difference. Negative values indicate a larger gain on the same series than at other sites.

| Table 3. Dataset and size | Relative reduction from disjoint to full | Relative reduction from prefix to full [95% interval] | Interaction in points [95% interval] |
|---|---:|---:|---:|
| SENSE Tiny | 4.43% | 2.16% [1.59, 3.00] | −0.115 [−0.202, −0.062] |
| SENSE Mini | 4.70% | 2.43% [1.73, 3.52] | −0.144 [−0.233, −0.083] |
| Portugal Tiny | 9.49% | 1.64% [1.12, 2.30] | −0.070 [−0.204, 0.040] |
| Portugal Mini | 9.56% | 1.53% [0.97, 2.21] | −0.059 [−0.203, 0.069] |

Both SENSE interactions stayed below zero when we varied the weights of the training seeds jointly with the groups and time blocks. In Portugal both interaction intervals included zero. The interaction assumes a comparable effect of a calendar shift across site folds. It does not separate memorisation from adaptation to a recent operating regime. Among the 71 SENSE sites with a same-trust sibling, contemporaneous training included at least one sibling label at 97.8% of scored half hours. The training fold also contained unrelated sites, which prevents attribution of the effect to siblings alone.

## Actual exposure

Table 4 shows that random half-hour origins often labelled parts of a target day even when the evaluation issue time was absent from training. Crops contained 336 context steps followed by 64 complete labels. The last column requires a crop to begin its supervised interval at the forecast issue time. Supervised counts refer to the 48 scored half hours and exclude the intervening 15 steps.

| Table 4. Dataset and nominal passes | Crops per fit | Mean presentations per scored reading | Readings ever labelled | Days covered by one or more labels at every step | Exact issue present |
|---|---:|---:|---:|---:|---:|
| SENSE, one | 19,456 | 1.14 | 66.3% | 40.2% | 1.8% |
| SENSE, four | 77,824 | 4.54 | 98.1% | 92.8% | 6.9% |
| Portugal, one | 20,224 | 1.01 | 63.1% | 36.7% | 1.6% |
| Portugal, four | 80,896 | 4.04 | 97.9% | 92.1% | 6.1% |

## Interpretation and records

A claim that target period overlap alone generally changes the winning model would exceed these results. The stronger use of the experiment is to show why benchmark comparisons must distinguish exposure to earlier history from exposure to evaluation labels. Any larger claim needs evidence beyond two sizes of one model, two electricity datasets and a single fold assignment. The initial weights do not identify their individual pretraining examples.

The [reproduction notes](README.md) describe all controls, data selection, verified model revisions and checks. The final three-seed records are [scores](../../../../results/experiments/icml_comparison/overlap/means.csv), [paired differences](../../../../results/experiments/icml_comparison/overlap/deltas.csv), [rank comparisons](../../../../results/experiments/icml_comparison/overlap/flips.csv), [individual seeds](../../../../results/experiments/icml_comparison/overlap/seeds.csv) and [exposure counts](../../../../results/experiments/icml_comparison/overlap/exposures.csv). Files prefixed with interim or portugal record earlier progress. All case arrays stay private.
