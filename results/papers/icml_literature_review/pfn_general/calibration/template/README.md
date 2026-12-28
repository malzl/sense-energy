# Assignment with classical forecast paths

[Matched differences](comparisons.csv) · [Public results](Public_classical_transfer.csv) · [SENSE results](SENSE_classical_transfer.csv) · [Issued temperature](SENSE_weather_transfer.csv) · [Code](evaluate.py) · [Checks](checks.py)

A change to the path generator affects the advantage of penalised assignment. With the full Chronos-3 Base forecast, all three classical inputs show a reduction in CRPS for the largest change between consecutive times. The comparison becomes less conclusive when we cap the tails. In particular, the estimated advantage on public data for paths based on a seasonal forecast changes sign.

The table reports the percentage reduction in CRPS for the largest change relative to ordinary rank matching. Within each cell, both methods use the same paths and the same set of values at each time. The 95% intervals use 3,999 paired sets of weights, as in the [original experiment](../../methods.md). A positive number favours penalised assignment.

| Input to the assignment | Public, Base | Public, Base with capped tails | SENSE, Base | SENSE, Base with capped tails | SENSE, Large with calendar and issued temperature |
|---|---:|---:|---:|---:|---:|
| Seasonal forecast errors | 5.16 [0.69, 10.97] | −3.46 [−9.97, 1.71] | 25.00 [21.30, 29.81] | 2.89 [−1.46, 7.03] | 2.95 [−1.07, 6.41] |
| Ridge forecast errors | 8.49 [4.15, 13.70] | 0.85 [−3.05, 4.42] | 24.92 [21.44, 29.40] | 2.84 [−1.29, 7.28] | 1.60 [−2.13, 4.83] |
| Earlier observations | 8.34 [3.56, 15.17] | 1.18 [−2.17, 4.39] | 21.79 [18.58, 25.87] | 3.44 [0.06, 6.54] | 7.08 [3.89, 9.53] |
| PathFM | 18.34 [11.55, 25.25] | 6.72 [3.56, 10.39] | 28.27 [25.28, 32.43] | 4.06 [1.66, 7.94] | 2.34 [−0.19, 4.72] |

The forecasts based on ridge errors illustrate the importance of the reference method. On SENSE, ordinary rank matching with the full Base forecast was inaccurate enough that a 24.92% reduction left CRPS 14.47% higher than that of the original PathFM draws [8.88, 25.12]. After we capped the tails, the difference relative to PathFM fell to 1.01% higher [−3.58, 6.64]. These comparisons concern one function of the path. CRPS for individual times remained identical across assignment methods for each set of marginals.

## How we generated the forecasts

We used 2,222 targets from 24 public tasks and 1,540 SENSE site-days at 77 sites. The PathFM scenarios serve as a comparison. We constructed the classical forecasts independently from the observed series. There were 16 scenarios per public target and 28 per hospital day, as in the original comparison.

1. For each lead, the seasonal forecast averages the last four observations at the same phase of the cycle that were already available at the time of issue. The public tasks use the period in the benchmark specification. SENSE uses a weekly period of 336 half-hours.
2. The ridge forecast adjusts this seasonal mean. Predictors are the latest observation minus the seasonal mean, the most recent available seasonal value minus that mean and the change in mean level since the previous cycle. The level comparison uses the most recent block of length equal to the shorter of the season and the forecast horizon. We pool all leads. The three coefficients shrink towards 0.15, 0.20 and 0.10. The penalty equals one tenth of the mean diagonal of the Gram matrix plus a numerical tolerance of 10⁻¹². These settings are illustrative. No optimisation over evaluation losses was used to fit them.
3. For each issue we reconstruct earlier forecasts from completed, nonoverlapping blocks within the available context. Each ridge fit uses only blocks complete before that historical issue. For SENSE, we consider the previous 180 calendar days and reserve additional history for seasonal inputs. The immediately preceding day is incomplete at 16:30 and is excluded. We draw each whole forecast error vector once and add it to the current forecast. As a separate comparator we use the corresponding observed trajectories unchanged.
4. We apply ordinary rank matching and the same [penalised assignment](../../combine_paths.py) with six sweeps and penalty 4. We also evaluate a dual coupling adjustment for ridge and seasonal forecasts. We estimate the correlation matrix across leads from the same completed error vectors. We multiply each correction by the symmetric square root of that matrix and rank the adjusted paths to assign the target quantiles. The method is an adaptation of [dual ensemble copula coupling](https://arxiv.org/abs/1511.05877).
5. We cap the Base forecast at the 5th and 95th percentiles in the sensitivity analysis. The separate Large archive uses 13 quantiles and includes calendar and issued temperature inputs. Hospital imports below zero are set to zero before scoring. The comparisons between archives change several inputs and do not estimate a weather effect.

Against the dual adjustment on ridge errors, penalised assignment improved CRPS for the largest change with the full Base forecast by 6.93% [2.47, 11.70] on public data and by 8.40% [4.09, 12.52] on SENSE. With capped tails those estimates fell to 6.28% [1.07, 11.27] and 2.23% [−1.75, 5.72]. The dual method can itself lose to ordinary rank matching, particularly on the capped public forecast.

## Verification

We checked the public contexts against the official task cutoffs with the [existing verification script](../../fresh.py). The SENSE code verifies every selected day against the case table and original outcomes, and checks all 28 earlier observed days against available complete dates. It also checks for clock changes and for the 15 missing half-hours between the last observed value and the start of the target day. Each PathFM reference contrast in the table reproduces the earlier results. Every reassignment preserves the supplied values exactly. Synthetic tests verify that removing data at and after each issue leaves all corresponding earlier forecasts unchanged.

From the project root, run the following commands with the project environment and existing local archives. The files named `*_transfer.csv` contain pairwise reductions in CRPS for the method indicated relative to the reference indicated. Positive values favour the method. The term `exact` in the tables refers to fixed marginal values. The permutation algorithm does not establish optimality over all assignments. No hospital trajectories or identifiers are written.

~~~bash
folder=results/papers/icml_literature_review/pfn_general/calibration/template
.venv/bin/python -B "$folder/evaluate.py"
.venv/bin/python -B "$folder/checks.py"
~~~
