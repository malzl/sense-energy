# Learning to reconcile forecasts across domains

[One-page comparison](reconciliation.pdf) · 17 December 2026 · Exploratory study

**Recommendation.** Keep a simple statistical rule as the default for one total and its components. A model trained on synthetic errors can learn to allocate the difference without domain-specific training. The best neural variants improved the continuous ranked probability score (CRPS) by 0.12–0.15% against the best single statistical rule in this pilot. The improvement is too small to justify a claim of general superiority. The more promising question is how to reconcile several overlapping totals and peaks when forecasts share errors and there are few observations of how reliable each forecast is.

## One rule across domains

We compared the same rules in four settings, each with 4, 8, 16 and 32 previous forecast errors. Table 1 gives every setting and history length equal weight. Lower scores are better. The best single statistical rule shrinks an estimated regression towards a correction proportional to earlier squared errors, then limits the allocation shares to the interval from zero to one. We identified this comparator in hindsight. The test asks how much a practitioner could gain from choosing a more complex procedure.

| Rule | Relative CRPS, bottom-up = 100 |
|---|---:|
| Historical top-down | 122.844 |
| Equal correction by ordinary least squares | 103.231 |
| MinT with shrinkage | 100.921 |
| Bottom-up | 100.000 |
| Best single statistical rule | 99.968 |
| Model trained to recover squared-error weights | 105.303 |
| Same model after we restricted the weights | 99.814 |
| Model trained directly on CRPS | 99.851 |
| Best statistical rule selected separately for every setting and history length, in hindsight | 99.392 |

If a practitioner could choose the best statistical rule for each of the 16 settings after seeing the results, the gain over the best single rule would be 0.58%. Even a separate choice for each public task, hospital site or trust at each history length gives 1.85% across the four panels. This quantifies how much is available from method selection in this particular comparison. New estimators and decisions that change from day to day could achieve different results.

The first version, which permits negative weights, reduced the excess squared error in new synthetic examples from the same prior. For example, with eight errors the mean excess loss was 0.050 against 0.105 for MinT with shrinkage, in units of the base error variance. The same estimator extrapolated poorly on two public tasks from the REDSET family. With eight errors the CRPS across 28 temporal tasks was 22.26% above bottom-up. Restricting its shares lowered the difference to 0.57%. The restricted model and the model trained directly on CRPS had similar average performance. We added the restrictions and the second model after observing the failure.

The second model improved on the best single statistical rule by 0.12%. The three individual training seeds gave reductions of 0.08–0.15%. When all methods used the same distribution of residuals the advantage over the best single rule for that comparison fell to 0.02%. Against bottom-up, the model improved the score for totals by 0.56% and worsened it for components by 0.07%. These comparisons do not support a reliable gain for both levels.

## What changes with the benchmark?

Table 2 shows the reduction in CRPS for the model trained directly on CRPS relative to two common methods. We use eight earlier errors to illustrate a short history. The [full results](results.csv) include all four history lengths. Positive reductions favour the model.

| Setting | Cases | Against bottom-up [95% interval] | Against MinT with shrinkage [95% interval] |
|---|---:|---:|---:|
| 28 temporal tasks from public data | 3,431 | −0.72% [−3.00, 1.13] | 4.26% [2.51, 5.98] |
| Six groups of public series | 70 | 1.50% [0.87, 1.79] | 1.02% [0.64, 1.15] |
| Six periods per day at 77 SENSE sites | 20,930 | 0.08% [0.02, 0.26] | 0.07% [0.03, 0.18] |
| Daily site imports in 12 NHS trusts | 1,875 | −0.21% [−0.61, 0.15] | 0.08% [−0.14, 0.27] |

The model beat MinT with shrinkage in 24 of the 28 public temporal tasks. It beat bottom-up in 12. On the same public targets with four non-overlapping past blocks, the reduction against bottom-up was 0.46% [−1.78, 2.01]. For the six groups of public series, a simple allocation in proportion to forecasts of the components gave a lower average score than the model with eight earlier errors. There were few observations in this comparison.

The SENSE forecasts already agreed closely before reconciliation. The mean absolute discrepancy was 0.18% of the earlier mean daily import at sites and 1.03% at trusts. For the 12 trusts with eight earlier errors, choosing the best statistical method for each trust after seeing its outcomes would have gained only 0.32% over bottom-up.

## When the two levels use different models

We deliberately created two versions of the same hospital problem. Table 3 gives the reduction in CRPS with eight earlier errors. Each row uses the same dates at the same 12 trusts.

| Trust forecast | Site forecast | Against bottom-up | Against MinT with shrinkage | Against the best statistical rule for that comparison |
|---|---|---:|---:|---:|
| Chronos-3 Base | Recent matching weekday | 34.36% | 1.28% | −2.33% |
| Recent matching weekday | Chronos-3 Base | −6.32% | 5.49% | −6.32% |
| Equal weight for both configurations | | 20.75% | 3.30% | 0.08% [−0.90, 0.94] |

The large gain against bottom-up occurs when the forecast of the total contains information that each site forecast lacks. When we reverse the forecasts, the model places too much weight on the less accurate total. A bounded regression with shrinkage towards bottom-up captured almost the same gain across the two configurations. These are sensitivity tests that alter forecast quality by design. They do not measure an improvement to the current NHS forecasts.

## Computational cost

For 100 nodes and 32 past errors, the direct regression took 0.0085 ms, MinT with shrinkage took 0.174 ms and the model trained on CRPS took 2.057 ms for three seeds. These are median times for estimating weights and reconciling one point forecast on a single CPU thread. The [timings](timings.csv) exclude imports, weight loading, the generation of base forecasts and the calculation of scores. We tested 100 nodes for speed and numerical checks only. The largest real group had 52 nodes.

## What an optimal reconciliation can mean

[Li, Chen, Taylor and Mao](https://arxiv.org/abs/2608.13886) derive the link between optimal forecast combinations and MinT. For one total, the calculation is particularly simple. Suppose the vector of point forecasts is f, the vector of observations is y, and the constraint vector c has a +1 for the total and −1 for each component. Actual values satisfy cᵀy = 0. The forecast discrepancy d = cᵀf equals cᵀe, where e = f − y is the vector of forecast errors. A coherent linear correction is f − kd, with cᵀk = 1.

For a fixed distribution of errors and E[d²] > 0, each coordinate minimises E[(eᵢ − kᵢd)²] at

**k = E[ed] / E[d²].**

Multiplication by cᵀ confirms coherence. With unbiased forecasts and known covariance W this gives Wc / (cᵀWc), the one-constraint MinT correction. With n earlier errors at p nodes, the empirical second moments in this expression cost O(np). There is no need to estimate or invert a dense p by p matrix to evaluate that rule. With several independent constraints, the corresponding calculation includes a system of equations in the number of constraints. An estimator that works for one sum has yet to demonstrate that generalisation.

There is no universally optimal allocation given only the disagreement. For example, take forecasts of 105 for a total and 60 and 40 for its components. If the observations are 100, 60 and 40, all the error is in the total. If the observations are 105, 65 and 40, all the error is in the first component. Both cases have the same discrepancy of five. Evidence about the relative reliability of the forecasters or a prior over that reliability can distinguish the cases.

[Wickramasuriya](https://arxiv.org/abs/2103.11128) gives a Gaussian optimality result for the logarithmic score. A claim of general CRPS optimality would require different assumptions. A strong comparison for a future probabilistic study is the closed-form Bayesian model of [Carrara et al.](https://doi.org/10.1016/j.ijforecast.2026.07.003), which accounts for covariance uncertainty through a multivariate Student distribution. This pilot does not implement that model.

## How we tested the idea

### Synthetic training

The design borrows the idea of training on a specified family of tasks from [Ma et al., CausalFM](https://proceedings.iclr.cc/paper_files/paper/2026/hash/7f8cabaf2de70e1a9d3eb187f02bd58c-Abstract-Conference.html). These are small estimators inspired by prior-data fitted networks. They use summary statistics of the context and a restricted family of output distributions. They do not learn an unrestricted posterior predictive distribution.

* Each synthetic hierarchy has one total and 2–48 components. Child errors have heterogeneous scales and load on two common factors. The error of the total equals a random multiple of the sum of child errors plus independent noise. We varied the common component, the relative magnitude of the noise and dependence between successive errors. We included direct forecasts that share all or none of the error of the sum. Gaussian draws have a known covariance and hence a known population correction.
* The first model receives a summary per node of the last 4, 8, 16 or 32 realised errors, including the scale, the sample correlation with the discrepancy and the dependence at lag one. One attention layer shares information across nodes. The loss is the increase in squared error over the population rule, scaled by the error variance at each node and averaged equally across the two levels. The model can produce negative weights. It has 7,970 parameters.
* The second model also sees the discrepancy at the current forecast origin. It uses a softmax to give non-negative shares of the discrepancy and learns by minimising empirical CRPS for an additional synthetic observation. It has 8,001 parameters. We added this model after we saw the first results. We also clipped negative shares to zero and rescaled the other shares for several competing estimators as a sensitivity check. Non-negative shares do not guarantee that imports are non-negative.
* Each model used 204,800 synthetic tasks per seed (1,600 updates of 128 tasks). We averaged the weights from three seeds. Neither model trained on the public or hospital observations. We used the same real evaluation periods during development, so the comparisons are exploratory.

### Real forecasts

Each case has 32 previous forecast origins with complete outcomes. We retain the same evaluation cases when we shorten the history. This restricts how many forecast errors a method sees. The underlying forecast models still have their full time series histories.

* **Hospital sites and NHS trusts.** We used the SENSE electricity panel in England and the archived Chronos-3 Base forecasts for 1 June 2025 to 8 May 2026. We integrated the 25 quantiles of energy for each period by linear interpolation with constant tails. At sites we reconciled six four-hour blocks to their daily sum. At trusts we reconciled daily imports at individual sites to a separate forecast of daily imports for the measured group. A prior day was available only after its last half-hour at the 16:30 local issue time. We excluded clock changes and incomplete target days.
* **Different forecasters by level.** In one comparison we replaced the direct trust forecast with the observed total on the latest complete matching weekday. In the other we replaced the individual site forecasts instead. We repeated the replacement in the error histories. The balanced comparison averages the two losses within each trust before comparing methods. Both use the same 1,875 trust-days. This is a deliberate stress test.
* **Public groups.** From the [fev datasets](https://huggingface.co/datasets/autogluon/fev_datasets) we used eight ERCOT zones, four product groups with 10–45 items and 51 Favorita stores. We constructed the sum separately for each group. We fitted an autoregression with a ridge penalty to each series and the sum using up to 256 training outcomes. We scored the first step of each evaluation window. The 70 cases cover six groups across three datasets. The four product groups share the same 10 evaluation dates.
* **Public time periods.** We constructed a second set of tasks from cached [fev-bench](https://github.com/autogluon/fev) contexts. We separately fitted ridge regressions to the next five or eight observations and to their sum, with lags at the corresponding resolution. Of 31 cached tasks, 28 had sufficient history. We sampled up to 128 eligible item and window pairs per task before scoring. The previous forecast blocks can overlap one another. A second comparison uses four non-overlapping past blocks for the same targets. Some datasets contain rates or stocks. Their temporal sum is an algebraic stress test with no interpretation as an energy total. These are custom comparisons on public windows, not official benchmark scores.

### Forecast distributions and scoring

Each method receives the same point forecasts and earlier errors. We transform each historical error vector by the current reconciliation rule. We add and subtract each transformed vector from the reconciled point forecast to obtain 2n coherent draws. This assumes symmetric errors. The use of the same observations to estimate weights and construct residuals can understate uncertainty. A sensitivity check uses a common distribution of residuals from the bottom-up method around each centre. The experiment evaluates these constructed distributions. It does not evaluate native multivariate Chronos distributions, peak forecasts or nonlinear constraints.

We evaluate empirical CRPS at every node. The combined score is the mean of the total score and the sum of the component scores, divided by an earlier mean magnitude of the total. Within each task we average over forecast origins. We then take the geometric mean of score ratios with equal weight per trust, site, public group or public task as appropriate. For the paired 95% intervals, we apply 3,999 sets of exponential weights to whole trusts or public dataset families. They measure variation across groups conditional on the observed dates. Three public families provide little information about uncertainty. The intervals do not account for method selection.

The fixed comparisons include bottom-up, historical top-down, forecast shares, ordinary least squares, variance scaling, MinT with correlation shrinkage, direct regression on the discrepancy and several combinations with bottom-up or variance scaling. The direct regression uses the sample second moment through the origin. The bounded version replaces negative shares with zero and renormalises. This simple modification is a heuristic. The results also include the original unreconciled forecasts. The task-specific hindsight calculation selects the lowest average CRPS for each unit from the fixed non-neural rules after observing the outcomes. It measures the scope for a selector restricted to those rules and a single choice per unit. It places no limit on a method that adapts at every origin.

## Implications for a research paper

A more demanding test would give one model several constraints at once. For the public data, use verified hierarchies such as Australian tourism, or reconcile 28 daily forecasts with four weekly totals and a monthly block total. In SENSE, give the model forecasts of imports at each site and trust over several time intervals, plus forecasts of daily peaks. Each generated path must satisfy the sums, and its peak must equal the maximum of the same path. A sum of site maxima is generally too large for the trust peak.

The scientific question is whether a prior over shared forecast errors can predict which sources of information to trust at an unseen hierarchy. To show that the learned prior adds something, hold out whole domains, aggregation structures and forecast model families. Compare against direct forecasts of the target, regularised regression, a closed-form Bayesian forecast and [nonlinear probabilistic reconciliation](https://arxiv.org/abs/2604.26668). Score quantities that the model did not receive as inputs, such as peak overlap, the time near the maximum or the largest ramp. The [earlier hierarchy results](../hierarchy/README.md) already show why direct historical forecasts of these quantities matter.

## Files and reproduction

[All paired comparisons](results.csv) · [Single-rule averages](single_rule.csv) · [Public results by task](public_scores.csv) · [Synthetic checks](synthetic.csv) · [CPU timings](timings.csv)

The columns named `reduction`, `lo`, `hi` and `wins` in the paired comparisons refer to the first, unrestricted model. The columns `crps_model_reduction`, `crps_lo`, `crps_hi` and `crps_wins` refer to the model trained directly on CRPS. The column `relative_to_BU` is the score for the listed comparator on the bottom-up scale. In the single-rule file a history length of zero means that we averaged over all four history lengths. There was no zero-history trial.

From the project root, run the following commands with the project environment and access to the existing public and licensed forecast archives. The first two commands reproduce the included small synthetic models. Skip them to use the saved weights. The reporting script can run from the aggregate comparison table alone.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
folder=results/papers/icml_literature_review/pfn
.venv/bin/python -B "$folder/prior.py"
.venv/bin/python -B "$folder/probabilistic.py"
.venv/bin/python -B "$folder/pilot.py"
.venv/bin/python -B "$folder/timings.py"
.venv/bin/python -B "$folder/report.py"
```
