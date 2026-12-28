# Matched comparisons with other ways to update forecast paths

[Assessment](../README.md) · [Public results](public_ctrl_scores.csv) · [SENSE results](nhs_ctrl_scores.csv) · [Public splines](public_spline_scores.csv) · [SENSE splines](nhs_spline_scores.csv)

We repeated the public and hospital comparisons with alternative probability levels, distributional transformations and smoothing procedures. We used the same original paths, quantile forecasts and origins as the [interval experiment](../resolution.md). These are additional exploratory comparisons. All intervals are conditional on the models and data that entered the experiment.

## Results

Table 1 reports the percentage reduction in CRPS for **the largest absolute change between consecutive observations** when we replace each reference method by interval assignment. Positive numbers favour interval assignment. We used Chronos-3 Base for 1,984 cases from 31 public tasks with 32 paths and for 1,540 SENSE site-days at 77 sites with 28 paths. Both panels use the original 25 quantile levels. The paired 95% intervals follow the [main analysis](../README.md).

| Reference | Public tasks | SENSE |
|---|---:|---:|
| PathFM | 1.17 [0.12, 1.91] | 3.31 [1.08, 5.40] |
| Rank matching at the bin midpoints | 23.03 [14.52, 31.25] | 32.27 [28.15, 38.41] |
| Rank matching at \(k/(m+1)\), ECC-Q | 9.04 [4.57, 14.52] | 7.04 [3.55, 12.45] |
| Dual coupling with correlation from the paths | 10.75 [6.61, 15.14] | 15.83 [12.54, 20.56] |
| Regularised linear splines at \(k/(m+1)\) | 5.41 [2.87, 8.21] | 4.77 [1.86, 9.21] |
| Cubic trajectory smoothing at \(k/(m+1)\) | 10.27 [6.53, 14.17] | 22.94 [17.53, 29.29] |
| Average of PathFM and midpoint rank matching | 4.04 [0.65, 8.52] | 7.94 [4.70, 12.51] |
| Gaussian filter on the correction | 0.17 [−0.95, 1.15] | 1.60 [−0.23, 3.42] |
| Same filter, then project into the bins | 0.73 [−0.72, 2.42] | 0.63 [−0.72, 2.82] |
| First difference penalty on the correction | −0.14 [−1.13, 0.59] | 1.72 [−0.12, 3.48] |
| Same penalty, then project into the bins | 0.86 [−0.71, 2.53] | 0.94 [−0.59, 3.10] |

The choice of sampling levels is consequential. Schefzik et al. define ECC-Q using \(k/(m+1)\) for \(k=1,\ldots,m\) and discuss \((k-1/2)/m\) as an alternative in [section 4.3, footnote 7](https://arxiv.org/pdf/1302.7149). Both put one point in each interval. For 32 members the maximum probabilities are 96.97% and 98.44%, respectively. Using the first convention for the reference reduces the apparent gain of interval assignment. The new comparison still favours interval assignment for the largest change for all three public ensemble sizes, as shown in Table 2.

| Number of paths | Full range | Values capped at 5% and 95% |
|---|---:|---:|
| 16 | [9.58 (5.78, 15.18)](public_ctrl_16_scores.csv) | [7.64 (3.30, 13.57)](public_ctrl_cap_16_scores.csv) |
| 32 | [9.04 (4.57, 14.52)](public_ctrl_scores.csv) | [5.43 (2.37, 9.20)](public_ctrl_cap_32_scores.csv) |
| 64 | [12.36 (6.75, 18.26)](public_ctrl_64_scores.csv) | [4.10 (1.86, 6.55)](public_ctrl_cap_64_scores.csv) |

For the peak at full range, interval assignment reduced CRPS relative to ECC-Q by 6.82% [2.90, 12.68] on the 31 tasks and by 2.86% [1.03, 6.09] on SENSE. For individual times the corresponding differences were −0.01% [−0.24, 0.25] and −0.24% [−0.55, −0.06]. CRPS for absolute displacement between the first and last time also increased by 1.55% [0.73, 2.47] on SENSE relative to ECC-Q, and by 4.55% [2.71, 8.60] relative to PathFM.

The most competitive simple alternatives smooth the *correction* to each path. The unconstrained Gaussian filter places 68% of sorted coordinates outside their probability interval on [public tasks](public_ctrl_violations.csv) and 62% on [SENSE](nhs_ctrl_violations.csv). Projecting the result to one value per interval restores the constraint. Relative to this feasible control, interval assignment reduced peak CRPS by 4.48% [1.42, 9.88] on the 31 tasks and by 2.24% [1.13, 4.51] on SENSE. It also reduced CRPS for the largest absolute difference at a two-step lag by 2.07% [0.47, 3.94] and 1.95% [0.49, 4.84], respectively. The estimates for the largest one-step change are inconclusive. With [Chronos-3 Large and issued temperature](nhs_weather_ctrl_scores.csv) on SENSE, the difference relative to Gaussian smoothing with projection is small for both peak and largest change. With capped tails on the 31 tasks the unconstrained Gaussian filter improves both peak and largest change over interval assignment.

## Procedures and assumptions

[controls.py](controls.py) implements the comparisons. The original PathFM draws are \(X\), the rank matched midpoint values are \(Y\) and the difference is \(C=Y-X\). We keep interpolation linear in probability and use constant tails. On SENSE all methods receive the same truncation at zero after the update. Each row of the files ending in scores.csv reports percentage reductions for the method relative to the reference. The column names correspond to the [main comparison](../README.md). Two further scores measure the absolute difference between the first and last time and the maximum absolute difference across all pairs two steps apart. We also recompute CRPS omitting the diagonal from the pair term as a sensitivity analysis. This adjustment is unbiased for independent samples from a predictive law. Here deterministic stratification and dependence between members preclude that interpretation.

* **Rank methods.** The midpoint ranks, ECC-Q, ECC-R with independent draws at each time, ECC-R with a common set of probability levels for the whole horizon and randomised stratified draws all reuse the rank order of PathFM at each time. ECC-T uses the probability of each PathFM draw under a Gaussian law fitted by maximum likelihood at its time and evaluates the new quantile function at that probability. Constant ensembles receive the median. See [Schefzik et al. (2013)](https://arxiv.org/abs/1302.7149). Random baselines use one reproducible set of draws per experiment.
* **Dual coupling.** We adapted [Ben Bouallègue et al.](https://arxiv.org/abs/1511.05877) by replacing each correction by \(C R^{1/2}\), adding the result to \(X\), and assigning the midpoint values according to the new ranks. We use the symmetric square root. In the absence of an archive of PathFM forecast errors, the correlation \(R\) comes from the current PathFM paths. On SENSE we also use the historical correlation of the Chronos quantile forecast errors on their probability scale over 28 previous completed days. Neither estimate replicates the original archive of ensemble mean errors. A further control directly uses the ranks of those historical errors.
* **Moment and averaging controls.** We adjust the mean of \(X\) to match \(Y\), adjust both its mean and standard deviation to match \(Y\) and average the two sets of paths pointwise with weights of one half. No parameter is fitted on forecast outcomes.
* **Smoothing controls.** One procedure adds the correction \(C\) after convolution with a Gaussian filter of standard deviation 1.5 time steps and reflected endpoints. A variant uses the correction from ECC-Q. A second procedure adds \(C(I+4D^\top D)^{-1}\), where \(D\) computes successive differences. This is the least squares solution with a penalty on consecutive changes in the correction. Each control also has a version that projects the sorted forecasts into their respective probability intervals at every time. We check that every assigned value satisfies the constraint. The files ending in violations.csv give the fraction of sorted values outside their respective interval, the fraction of times with any such violation and the fraction of forecast cases with any such violation. We average each measure within each site or task first.

[splines.py](splines.py) adapts two published procedures to a setting with only the issued trajectories and marginal forecasts. For both, we use midpoint levels and the ECC-Q probabilities in separate runs. Each forecast has a further version with projection into the probability intervals.

1. **Regularised linear splines.** We adapted the modified quantile mapping in [Scheuerer and Hamill (2018), equations 4 and 5](https://repository.library.noaa.gov/view/noaa/21826/noaa_21826_DS1.pdf). At each time, standardise the original draws and regress the ordered marginal values on the sorted standardised draws \(z_1,\ldots,z_m\), with an intercept, a slope and a positive part term for each interior knot. Penalise the squared coefficients of the positive part terms by \(0.5\max(z_k,1)\). The fitted values supply the updated forecast in the original order of the draws. Standardisation makes the original penalty comparable across measurement units. The precipitation-specific treatment of dry cells is omitted. This variant acts across ranks at a given time.
2. **Cubic trajectory smoothing.** Following [Bellier et al. (2018), section 4.4](https://doi.org/10.1029/2018WR022601), we smooth the rank matched trajectories with natural cubic splines. We minimise the sum of squared residuals plus a penalty on integrated squared curvature. For each origin, the penalty is zero or one of \(10^{-3},10^{-2},\ldots,10^3\). We minimise the mean absolute deviation of the ensemble mean autocorrelation function from that of the original PathFM paths for lags one to the smaller of ten and the horizon minus one. Each autocorrelation is the sum of centred cross products at that lag divided by the total centred sum of squares. We replace the historical fit in the original paper with a choice based solely on the issued trajectories. This procedure smooths the updated trajectory itself, whereas our filtering controls smooth its correction.

## Reproduction

The following commands run from this directory. The raw archives and previous forecasts must be available as described in the [main study](../README.md). The verification script checks the algorithms on simulated arrays and recalculates the public comparisons and intervals from task losses. The SENSE checks compare the counts and aggregate estimates with the preceding tables. No hospital identifiers or individual hospital outcomes enter the result files.

~~~bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
V="$PWD/../../../../../../.venv/bin/python"
"$V" -B controls.py
"$V" -B splines.py
"$V" -B checks.py
~~~
