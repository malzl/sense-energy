# Learning how to reconcile several totals at once

[Panel means](aggregate.csv) · [Paired uncertainty](paired.csv) · [Results by data source](scores.csv) · [Transfer across datasets](selection.csv) · [Synthetic checks](oracle.csv)

**Result.** Across six public datasets, the learned projection reduced the continuous ranked probability score (CRPS) by 1.51% relative to bottom-up forecasts and by 0.755% relative to MinT with shrinkage. Against a simpler projection with a fixed penalty the advantage was 0.49% and the paired interval included zero. The same model increased CRPS by 0.40% relative to bottom-up forecasts at 12 NHS trusts in England. These comparisons give limited evidence that learning the projection improves on a simple regularised estimate.

## Main comparisons

Table 1 shows geometric means of CRPS ratios with bottom-up equal to 100. Lower scores indicate better forecasts. We first averaged losses over dates, then averaged log ratios over available history lengths within each dataset. Every public dataset has equal weight. For SENSE we gave each trust equal weight. The last two columns repeat the exercise after we removed the forecast of the grand total and every other intermediate total from both the inputs and the error history. We continued to evaluate every node.

| Method | Public, all inputs | SENSE, all inputs | Public, missing totals | SENSE, missing totals |
|---|---:|---:|---:|---:|
| Bottom-up | 100.00 | 100.00 | 100.00 | 100.00 |
| Ordinary least squares | 99.74 | 101.58 | 99.78 | 100.65 |
| Variance scaling | 99.14 | 100.31 | 99.54 | 100.14 |
| MinT with shrinkage | 99.24 | 100.51 | 99.24 | 100.25 |
| Equal combination of MinT and bottom-up | 99.28 | 100.14 | 99.49 | 100.07 |
| Fixed penalty equivalent to 32 histories | 98.98 | 100.22 | 99.40 | 100.09 |
| Empirical Bayes with a Student distribution | 102.54 | 100.79 | 100.72 | 99.68 |
| Learned projection | 98.49 | 100.40 | 98.89 | 100.38 |

When we scored only the withheld totals, the learned projection reduced CRPS by 1.20% against bottom-up on public data. It increased CRPS by 0.45% for SENSE. When we fixed the predictive spread at the bottom-up estimate and provided all inputs, the model reduced CRPS by 1.32% against bottom-up on public data and increased it by 0.63% on SENSE. The three individual training seeds scored between 98.46 and 98.58 on public data with all inputs.

The public reduction against bottom-up was 1.51% [0.60, 2.33], against MinT with shrinkage 0.755% [0.01, 1.74] and against the fixed penalty of 32 histories 0.49% [−0.05, 1.39]. With missing totals, the reduction against MinT fell to 0.35% [−0.15, 0.92]. We also selected a single statistical rule on five public datasets and evaluated it on the sixth. The learned projection improved on this procedure in five of six cases, with a mean relative reduction of 1.39%. The individual changes ranged from a 0.43% increase for hospital admissions to a 5.11% decrease for tourism. The latter dataset has only 16 forecast origins.

For NHS trusts with eight earlier errors, the relative change in CRPS was a 0.10% increase [−0.91, 1.37] against bottom-up and a 0.29% reduction [−0.97, 1.31] against MinT. The learned projection covered 76.9% of SENSE outcomes with nominal 80% intervals, averaged over nodes and trusts. The corresponding figures were 78.5% for bottom-up and 77.9% for MinT. With 32 earlier errors, the empirical Bayes comparison scored 98.88 against 100.11 for the learned projection. This is a material limitation of an interpretation based on the public mean alone.

The 95% intervals are paired percentile intervals from 3,999 draws of exponential weights. The overall public intervals reweight the six datasets and condition on their dates. Within public datasets we use blocks of 14 days or four forecasting periods for weekly and quarterly data. For SENSE, we reweight trusts and common blocks of 14 calendar days. There are only six independent public datasets at most. The intervals are exploratory and do not adjust for multiple comparisons or comparator selection.

## Forecasts and data

Table 2 reports the number of evaluation dates and independent equations in the full problem. The [public source data](https://huggingface.co/datasets/autogluon/fev_datasets) come from the local cache at revision `d3e7e720f4158eab03ebcb021f1cce779cd92acc`. These custom tasks use different horizons and origins from the official fev-bench evaluation. We created no additional public or hospital data archives.

| Data | Forecast unit | Nodes | Constraints | Cases |
|---|---|---:|---:|---:|
| ERCOT | Seven days at eight zones plus totals by day, zone and week | 72 | 16 | 80 |
| Hospital admissions | Seven days at eight hospitals plus totals by day, hospital and week | 72 | 16 | 80 |
| Favorita | Stores, states and total daily transactions | 67 | 16 | 280 |
| Hierarchical sales | Products, four brands and total weekly sales | 123 | 5 | 90 |
| M5 | Daily store and department cells, totals by store, state and department, grand total | 91 | 21 | 280 |
| Australian tourism | Quarterly regional and purpose groups, purpose totals and grand total | 89 | 33 | 16 |
| SENSE | Six four-hour periods by site, daily site totals, trust period totals and daily trust total | 21–119 | 9–23 | 1,875 |

We used 826 public forecast origins. At each public node, a separate autoregression with a ridge penalty forecasts the next period from the previous two values and the value in the same season. We used up to 256 training outcomes. The seasonal lag is seven for daily data, 52 for weekly data and four for quarterly data. For ERCOT and hospital admissions, we partitioned the common date range into non-overlapping seven-day blocks aligned to the end of each panel. Each day position in the block has its own forecast one block ahead. For M5, we counted pre-launch dates as zero sales and checked that every product series ends on the same day. We checked all published Australian tourism totals against their constituents.

At each NHS trust we used the archived SENSE Chronos-3 Base forecasts of energy for six four-hour periods and the full day. We obtained point forecasts by integrating the 25 quantiles for each period, with linear interpolation and constant tails. Both the individual sites and the sum of simultaneous imports had separate model forecasts. We retained only complete days without clock changes at all sites in the measured roster. The history includes only earlier errors whose final half-hour was available at 16:30 local time on the previous day. The SENSE archive spans 1 June 2025 to 8 May 2026.

We evaluate 4, 8 and 32 previous forecast origins on identical target dates. Australian tourism has 36 quarters and supports 4 and 8 only. All histories are rolling. Earlier evaluated observations may enter a later error history only after the outcome is known. Availability in this experiment assumes no extra publication delay.

## Statistical framework

Write the actual vector as y = S b, with b the vector of component values, and S the stack of the identity and an aggregation matrix G. If A is the horizontal concatenation of −G and the identity, then A y = 0. Each method uses a matrix P whose output lies in this coherent subspace and which preserves all vectors already in the subspace. Given an error covariance estimate W, MinT uses

**P = I − W Aᵀ (A W Aᵀ)⁻¹ A.**

We solve the linear equations directly. Ordinary least squares uses W = I, and the variance baseline uses the diagonal of the historical second moment. MinT with shrinkage estimates a common shrinkage intensity for off-diagonal correlations from centred forecast errors. Let E denote the matrix of the n earlier errors. We also evaluate ridge estimates with W proportional to EᵀE + kD, with k of 0.25, 4 or 32. Here D equals the diagonal of EᵀE/n with a small numerical floor after normalisation. The penalty therefore behaves like k additional observations with zero correlations. For the relation to optimal linear combinations, see [Li et al.](https://arxiv.org/abs/2608.13886).

The empirical Bayes comparator adopts a covariance prior in the spirit of [Carrara et al.](https://doi.org/10.1016/j.ijforecast.2026.07.003). We use our own implementation with a data-dependent diagonal. This differs from a direct reproduction of the published method. Conditional on D, we take a zero-mean Gaussian error model and an inverse-Wishart prior with p + k + 1 degrees of freedom and scale kD, where p is the number of observed forecast nodes and k = 4. We set Ψ = EᵀE + kD. For the q equations applied to the available forecasts f, we observe d = A f. Conditioning on A times the forecast error equalling d yields a Student distribution with centre P f, ν = n + k + 2 + q degrees of freedom and scale matrix

**P Ψ Pᵀ (1 + dᵀ(A Ψ Aᵀ)⁻¹d) / ν.**

We use W = Ψ for this P. Estimating D on the same history limits the Bayesian interpretation. With eight earlier errors, coverage at the nominal 80% was only 62.9% for SENSE. This undercoverage limits the comparator.

For the other methods, each predictive distribution is Gaussian with centre P f and covariance P EᵀE Pᵀ / n. We estimate the projection and spread with the same errors, which can underestimate predictive uncertainty. For missing totals we reconstruct every quantity from the reconciled leaves. We calculate marginal CRPS for each node and sum within each complete level, then average the level totals. A complete level includes each component once. This measure preserves magnitude differences across series. It cannot assess dependence beyond the included aggregates. The experiment evaluates linear constraints only and allows negative support.

## Synthetic training and verification

An attention network receives node summaries of forecast errors and their association with each violated equation. It learns how much to penalise each diagonal relative to its empirical squared error and how much to shrink each component correction towards bottom-up. We then recalculate every aggregate from the adjusted components. The same model applies to all hierarchies. This is a restricted prior-trained estimator. It does not learn a general posterior distribution.

Each seed used 102,400 synthetic problems with 4–24 components, 3–11 simultaneous constraints and 4, 8, 16 or 32 prior errors. The synthetic process combines heterogeneous individual scales, two common factors, shared errors at the aggregate level and optional serial correlation in the history. Given the simulated covariance, the training loss integrates CRPS over an independent future draw from the stationary marginal law. For true projected standard deviation s and estimated spread t the expected Gaussian score is (√(2(s² + t²)) − t)/√π. We average the three fitted projections. No public or hospital outcomes were used in training.

[Independent synthetic checks](oracle.csv) include two changes to the prior. Against the optimal projection with known covariance and true spread, excess expected CRPS for the network averaged 15.44% on new draws from the synthetic family, versus 20.66% for MinT with shrinkage. When errors were independent, diagonal scaling achieved 7.31% excess versus 9.48% for the learned model. When the total already shared the sum of component errors plus independent noise, bottom-up achieved 1.75% excess versus 2.71% for the model. The preferred rule depends on the distribution of errors.

We checked the two equivalent matrix forms of MinT, preservation of coherent forecasts, invariance to changes in units and node order, optimality under known covariance and direct numerical integration of Student CRPS. Two runs reproduced the complete score table. The `history=0` rows in [paired.csv](paired.csv) average all available histories within each public dataset. Positive reductions favour the learned projection.

## Reproduction

Run from the repository root with the cached archives and the project environment. The first command trains the included synthetic weights. The evaluation uses the public ridge forecaster and hospital data readers in [the earlier study](../../pfn/README.md).

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
folder=results/papers/icml_literature_review/pfn_general/linear
.venv/bin/python -B "$folder/learn.py"
.venv/bin/python -B "$folder/check.py"
.venv/bin/python -B "$folder/pilot.py"
.venv/bin/python -B "$folder/summary.py"
```
