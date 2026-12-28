# Can forecast accuracy change without new observations?

The central comparison keeps the physical forecast target and the observed information fixed. The question is whether a change in the time interval represented by one model step changes the forecast. We use a third forecast with genuinely finer observations to estimate how much the model gains from their additional detail.

## Three forecasts of the same quantity

Let a series consist of fine readings. Average every three consecutive readings. Our target is the mean in each future group of three, with no change in issue time or target times between forecasts. Let \(C\), \(R\) and \(F\) be the mean CRPS of three forecasts on these same targets.

1. For \(C\), supply one value per observed group and request one prediction per future group.
2. For \(R\), repeat each group mean three times, triple the number of steps in the horizon and in any forecast gap, then average the three predicted values at each quantile rank within a group.
3. For \(F\), supply the original fine history. Use the same horizon and averaging procedure as in the second forecast.

The change in score obeys \(C-F=(C-R)+(R-F)\). We divide both terms by \(C\) and multiply by 100. The first term measures the difference between two procedures that have exactly the same observations. The second measures the incremental benefit of giving the model the original detail at the same step count. The last column of Table 1 adds the two parts. Negative values mean the specified change increased error.

Repeating an observed value is reversible. Each original mean can be recovered by taking the first of its three copies. Thus the conditional distribution of the target given the repeated history is the same as the distribution given the initial means. A forecast that returned this distribution would have zero expected advantage from repetition. The actual forecasts can differ because the number of positions, the number of patches, the time scale of seasonal patterns and the output calculation all change. The comparison identifies sensitivity of the forecasting procedure as a whole. It cannot attribute the difference to one of these mechanisms.

Averaging equal quantile ranks imposes perfect positive rank dependence within a group. It defines a distribution for the group mean. Its quantiles need not equal those of the true group mean. We therefore also assess absolute error of the average of three marginal medians. An improvement on this measure cannot be explained solely by a change in forecast interval width.

## Empirical comparison

Table 1 includes six public tasks with released models and two panels with controlled continued training. All three columns use the coarse forecast as denominator. The first two panels have 30-minute targets on KDD and three-hour targets for electricity. The final two rows use 90-minute targets and Chronos-Bolt Tiny after four nominal passes on earlier records of other series. We use 19,964 complete SENSE histories at 77 sites and 27,760 Portuguese histories at 80 customers. The [full table](../../../results/experiments/icml_comparison/decomposition.csv) includes scores, both error measures, all access conditions and reductions relative to the repeated forecast.

| Table 1. Data | Model | Same information (%) | Additional detail (percentage points) | Total reduction (%) |
|---|---|---:|---:|---:|
| KDD wind | TimesFM 2.5 | 84.43 | 0.54 | 84.97 |
| KDD wind | TimesFM 3 | −11.22 | 9.89 | −1.33 |
| ProEnFo 2012 | TimesFM 2.5 | 13.29 | 30.45 | 43.74 |
| ProEnFo 2014 | TimesFM 2.5 | 33.21 | 21.63 | 54.84 |
| ProEnFo 2017 | TimesFM 2.5 | 19.86 | 20.62 | 40.49 |
| ENTSO-E | TimesFM 2.5 | 32.54 | −50.49 | −17.95 |
| ERCOT | TimesFM 2.5 | −0.15 | −21.99 | −22.14 |
| ProEnFo 2012 | TimesFM 3 | −1.54 | 0.15 | −1.38 |
| ProEnFo 2014 | TimesFM 3 | 26.02 | 0.36 | 26.38 |
| ProEnFo 2017 | TimesFM 3 | 17.17 | 2.17 | 19.34 |
| ENTSO-E | TimesFM 3 | 31.09 | 0.42 | 31.51 |
| ERCOT | TimesFM 3 | 7.20 | −1.06 | 6.14 |
| SENSE | Bolt Tiny | 48.82 | 0.84 | 49.66 |
| Portugal | Bolt Tiny | 36.41 | 0.39 | 36.80 |

TimesFM 2.5 is particularly sensitive on KDD, where the direct forecast has CRPS 203.11 and the repeated forecast has CRPS 31.62. The full history gives 30.52. The 84.43% reduction describes a comparison with the direct coarse forecast. The best of these three forecasts is the one with the original 10-minute observations. The [released-model audit](observed/OBSERVED.md) reports paired comparisons over 134 turbines and ten forecast periods. On the 16-turbine sample available at four factors, the threefold repetition reduced CRPS by 84.3% against the geometric mean error for factors two and four. The corresponding change in TimesFM 3 was −1.7%. Each of the two models also improves with threefold repetition in ENTSO-E, where neither reports overlap at this frequency.

A retrospective check asks whether the choice can be made from earlier observations. In each of the five hourly electricity datasets and the 16-turbine KDD sample, we selected one factor from 1, 2, 3 and 4 by cumulative CRPS on the first half of the nonoverlapping periods for each model. We evaluated it on the remaining periods. On KDD the first five periods selected three for TimesFM 2.5 and one for TimesFM 3. In the last five periods TimesFM 2.5 had 15.3% higher error with direct inputs and 79.6% lower error with the selected inputs. In the five electricity datasets every selection was three. This reduced CRPS in eight of the ten comparisons. The two losses were on ERCOT with TimesFM 2.5 and ProEnFo 2012 with TimesFM 3. These periods had already entered the full analysis and provide a sensitivity check. They cannot establish performance on a new benchmark.

## What changes under known training exposure?

We reran all 24 Chronos-Bolt Tiny fits from the [random window experiment](overlap/RESULTS.md). We verified equality of every original daily score after one and four passes before we computed additional forecasts. To compute exact group means we required a complete input. A history of 336 half hours became 112 groups, the 15-step gap became five, and the 48 target readings became 16 means. Predictions of each 90-minute mean use the same nine deciles and scales as the original daily comparison. All entries use the same cases within a panel. We average across three seeds and then equally across series. The 95% intervals in Table 2 use 3,999 paired positive weights over trusts or customers and 14-day periods. They describe the sampled cases conditional on the fitted models.

| Table 2. Additional training available to Bolt Tiny | SENSE reduction (%) | Portugal reduction (%) |
|---|---:|---:|
| Unchanged checkpoint | 25.55 [21.99, 29.31] | 29.81 [25.88, 33.50] |
| Earlier dates at other sites | 48.82 [42.54, 54.78] | 36.41 [30.12, 42.48] |
| Earlier dates on the target series | 49.80 [43.50, 55.60] | 42.27 [37.37, 47.22] |
| Other sites through the evaluation period | 47.27 [41.20, 52.99] | 36.34 [30.45, 42.30] |
| Target series through the evaluation period | 49.17 [43.03, 54.83] | 42.32 [37.15, 47.28] |

In SENSE, the score for the model trained on earlier observations at other sites fell from 18.85 to 9.65 when the time scale changed. Supplying the actual half-hourly readings reduced it further to 9.49. The absolute error of the point forecast fell by 49.2% with repetition. Portugal gave a 38.1% reduction in absolute error. These results concern a model fitted to half-hourly data and then given 90-minute averages. A direct application at 90 minutes changes the step relative to that used during training. A model fitted specifically for 90 minutes is a separate comparator.

The direct comparison between full access and earlier observations of the same series gives changes in the repetition gain of −0.64 percentage points in SENSE and +0.05 in Portugal. To account for the simultaneous shift in calendar dates, subtract the corresponding change at other sites. This gives +0.91 points [0.37, 1.52] in SENSE and +0.12 [−1.38, 1.32] in Portugal. Using the raw score difference instead gives +0.25 [0.11, 0.46] and −0.04 [−0.27, 0.14] points of historical mean demand. The modest interaction in SENSE coexists with a large response under every continued training condition. A large response by itself cannot diagnose exposure to evaluation targets. The original Portuguese training history of the released checkpoint remains uncertain at the level of individual windows.

The direction can reverse if the original input is already at a useful time scale. Repeating half-hourly inputs to represent ten-minute steps increased CRPS on the smaller SENSE and Portuguese panels for both released TimesFM versions. We therefore distinguish a sensitivity test from a prescription to increase the number of steps. A genuine gain from additional measurement also depends on the forecasting method. A negative second term in Table 1 describes that method and does not imply that a forecaster with perfect knowledge would be harmed by access to more information.

## Reproduction

First complete the [released-model analysis](observed/OBSERVED.md) and [random window experiment](overlap/README.md). From the repository root, the following commands reproduce the additional analyses. The last script creates one row per model, source and outcome. All individual forecasts and scores remain private.

```bash
P=code/scripts/icml_comparison
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -B "$P/observed/frequency_check.py"
.venv/bin/python -B "$P/observed/prior_windows.py"
.venv/bin/python -B "$P/overlap/controlled_frequency.py"
.venv/bin/python -B "$P/overlap/unit_effect.py"
.venv/bin/python -B "$P/decompose.py"
.venv/bin/python -B -m pytest -q -p no:cacheprovider "$P/overlap/test_units.py"
```
