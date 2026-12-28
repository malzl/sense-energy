# Forecast values within probability intervals

[Theory](theory.md) · [Related literature](sources.md) · [Public results](public_scores.csv) · [SENSE Base](sense_scores.csv) · [SENSE Large with issued temperature](sense_weather_scores.csv)

The [proofs](theory.md) extend the original example in four ways. First, any rank assignment faces a score lower bound when the maximum drift at a fixed quantile is smaller than the minimum jump between distinct ranks. The result gives a relative excess CRPS of at least 241% in the limit for a smooth Gaussian process with standard normal marginals and a nondegenerate rate distribution. Second, we give necessary and sufficient conditions for consistency with a fixed or a partially relaxed grid under motion at constant speed. Third, a construction for smooth time-varying quantiles has marginal excess of order \(1/m^2\) and rate excess of order \(1/m\), uniformly over sampling frequency. This construction assumes a specific joint law. Finally, we can minimise the maximum change in a correction exactly for fixed interval labels.

## Empirical check

For each forecast we took the assignments from three procedures. We used the original ranks, the ranks after paired exchanges and the ranks after interval relaxation. Equal values receive a stable order. For each assignment we minimised the maximum absolute difference between the revised and original increments on each path. The solution with the smallest absolute corrections at every time has suffix "zero" in the tables. The solution halfway between the two extremal feasible envelopes has suffix "mid". The [implementation](experiment.py) computes the sharp bound over pairs of times with a [C++ loop](envelope.cpp), then sweeps forward and backward to obtain both envelopes. This costs \(O(mN^2)\) time and \(O(mN)\) memory for \(m\) paths and \(N\) intervals. The guarantee applies to the minimisation inside the supplied bins before any clipping of electricity imports at zero.

Table 1 reports the percentage reduction in CRPS for the largest change from the smallest correction solution with labels from interval relaxation. Each comparison uses the [same cases and score definitions](../README.md) as the previous experiment. The 95% intervals are paired. The SENSE columns use the same 1,540 site-days with different marginal forecasts. For the public tasks we use 32 paths and for SENSE we use 28.

| Reference | 31 public tasks | SENSE Base | SENSE Large with issued temperature |
|---|---:|---:|---:|
| Original PathFM | 1.19 [0.04, 1.99] | 3.46 [1.15, 5.63] | 6.33 [2.96, 10.85] |
| Rank matching | 23.05 [14.38, 31.43] | 32.37 [28.23, 38.46] | 2.02 [−0.88, 5.22] |
| Paired exchanges | 0.96 [−1.04, 3.48] | 0.37 [−1.17, 2.50] | −0.38 [−0.87, 0.17] |
| Interval relaxation after paired exchanges | 0.03 [−0.19, 0.24] | 0.15 [−0.10, 0.45] | 0.18 [−0.07, 0.42] |
| Interval relaxation from ranks | −0.06 [−0.58, 0.73] | 0.22 [−0.27, 1.18] | −0.03 [−0.43, 0.45] |
| Gaussian filter on rank corrections | 0.19 [−1.06, 1.34] | 1.75 [−0.16, 3.65] | 2.80 [0.91, 5.53] |

The minimax update reduced mean maximum distortion of an individual path by another [9.71% publicly](public_distortion.csv) and [8.86% on SENSE Base](sense_distortion.csv) relative to interval relaxation. For this diagnostic the mean is taken over arithmetic relative reductions per task or site. The predictive improvements over interval relaxation were small and their intervals all included zero. These results support the value of interval relaxation but provide little reason to add the minimax algorithm solely for forecasting accuracy.

## Reproduction

Run in this directory with the cached inputs described in the [main research note](../README.md), a C++17 compiler and the project environment. Outputs contain public task means and aggregate SENSE summaries. The checks include 120 linear programmes, 690 phase grids and 108 previously evaluated comparisons.

~~~bash
export V="$PWD/../../../../../../.venv/bin/python"
export PYTHONPATH="$PWD/..:$PWD/../.." CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$V" -B experiment.py
"$V" -B check.py
"$V" -B gaussian.py
~~~
