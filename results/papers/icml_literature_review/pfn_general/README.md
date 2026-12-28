# Correcting probabilistic forecasts while preserving changes over time

**18 December follow-up** · [Five-page research brief](calibration/brief.pdf) · [Public results and SENSE temperature comparisons](calibration/README.md) · [Theory of forecast updates](calibration/theory.md) · [Limits for a finite set of paths](calibration/resolution.md)

[Two-page visual summary](evidence.pdf) · [Experimental details and reproduction](methods.md) · [Several totals](linear/README.md) · [Interval maxima](flow/README.md) · 17 December 2026

**I would investigate how to correct forecast paths when a better distribution is available at each time.** Forecasts of electricity imports can improve on average across individual half-hours and become much less accurate about the fastest change in demand. The public tasks include prices, generation and other time series. The distinctive opportunity in SENSE is that we can change the information used to forecast the same half-hours, from meter history alone to the calendar and issued weather, and measure what happens to the path.

The evidence supports a research problem and a working method. It does not yet establish a general advantage over a well chosen combination of forecasts. After the initial reconciliation experiment we used both the public and hospital results to develop and assess alternatives. These comparisons are exploratory.

## 1. Identify the problem

One forecaster supplies complete paths. Another supplies quantiles for individual times. The usual rank matching procedure preserves the order of the first set of paths at each time and replaces their values with the corresponding quantiles from the second forecast. If two neighbouring forecasts need different corrections, this procedure can introduce a jump that neither model predicted as a change.

We used [PathFM-125M](https://arxiv.org/abs/2610.22358) for paths and Chronos-3 Base for quantiles. The public comparison covers 2,222 targets from 24 tasks in 18 source families. The real application covers 1,540 site-days at 77 SENSE clinical sites in 18 NHS trusts in England. We use 16 paths for each public target and 28 for each hospital day. The public tasks use [fev-bench origins](https://github.com/autogluon/fev/blob/v0.10.0/benchmarks/fev_bench/tasks.yaml) with selected series and often shorter horizons. These are custom comparisons.

Table 1 shows the percentage **reduction** in continuous ranked probability score (CRPS) from the original PathFM forecasts. A negative value means higher error. We scored the largest absolute difference between consecutive observations within the horizon, which we call the largest change. In SENSE this is the largest change between two consecutive half-hours. The table shows how a good score for individual times can conceal a poor forecast of this change.

| Forecast | Public, individual times | Public, largest change | SENSE, individual times | SENSE, largest change |
|---|---:|---:|---:|---:|
| Exchange values within PathFM | 0.00% | −8.30% | 0.00% | −8.32% |
| Ordinary rank matching | 4.04% | −24.23% | 4.84% | −42.76% |
| Dual rank adjustment | 4.04% | −8.98% | 4.84% | −13.80% |
| Penalised assignment | 4.04% | −1.45% | 4.84% | −2.39% |
| Smooth correction with additional forecasts of sums and peaks | 3.33% | 2.70% | 4.67% | 2.67% |

The first row isolates the effect of how values connect through time. We randomly divided the PathFM draws into two groups, exchanged values at equal ranks at each time, pooled the two groups again and repeated this experiment six times. The combined set of values at each time remained identical. CRPS for the largest change increased by 8.30% on public tasks (95% interval 3.23 to 16.22%) and by 8.32% on SENSE (5.06 to 14.09%). This experiment changes the dependence between times. It does not isolate a unique cause of the loss under rank matching.

## 2. Test a method that keeps every supplied value

The constraint matters when the forecast at each time has already been calibrated, approved or supplied by another model. The user of those forecasts needs paths that preserve those values. Ordinary rank matching chooses the closest replacement values at each individual time. **Penalised assignment also accounts for the change in each correction between consecutive times.** It requires no past forecast errors, no additional model queries and no training.

Let \(X_{it}\) be the value of path \(i\) at time \(t\). Let \(Y_{it}\) be the value assigned to this path from the new forecast at time \(t\). Each column of \(Y\) must be a permutation of the supplied values. With correction \(C=Y-X\) and penalty \(\lambda>0\), minimise

\[
 \sum_{i,t} C_{it}^2 + \lambda\sum_{i,t>1}(C_{it}-C_{i,t-1})^2.
\]

Start with ordinary rank matching. Fix all odd times and update each even time. Then reverse the roles. At each update, let \(d_t\) denote the number of neighbours of time \(t\). Sort the paths by \(X_{it}+\lambda\sum_{s:\,|s-t|=1}C_{is}/(1+\lambda d_t)\) and assign the new values in that order. We used six sweeps and \(\lambda=4\). The [implementation](combine_paths.py) checks that the original values are preserved.

**What follows mathematically.** Completing the square gives the sorting rule above. Each update minimises the objective over that column. Updates of nonadjacent columns do not interact. Every sweep therefore preserves or reduces the objective. Ordinary rank matching already minimises the first term over all feasible assignments. Consequently the second term, the squared change to the original increments, can never exceed its initial value after any number of sweeps. One sweep for \(n\) paths and \(T\) times costs \(O(Tn\log n)\). This result concerns distortion relative to the original paths. Global optimality and improved forecast accuracy do not follow from it.

**What we observed.** Relative to ordinary rank matching, penalised assignment reduced CRPS for the largest change by **18.34%** on public tasks (11.55 to 25.25%, 21 of 24 tasks) and **28.27%** on SENSE (25.28 to 32.43%, 74 of 77 sites). Relative to our adaptation of dual ensemble copula coupling, the reductions were 6.91% (2.70 to 15.23%) and 10.03% (6.93 to 13.35%). Each method has identical CRPS for individual times. Page 1 of the [visual summary](evidence.pdf) shows the smaller improvements in peak size and timing. For the total, the changes relative to ordinary rank matching were 0.16% and −0.24%. The intervals for the total both include zero.

## 3. Try to explain the result with a simpler change

The largest gains depend on the tails of the marginal forecasts. In the first experiment Chronos-3 Base supplies 25 quantiles between 0.5% and 99.5%. The other archived forecasters supply 13 between 5% and 95%. We repeated the comparison after we capped the original values at their 5th and 95th percentiles. Table 2 reports the reduction in CRPS for the largest change relative to ordinary rank matching **with the same inputs in each row**. Page 2 of the visual summary shows these estimates and intervals for SENSE.

| Marginal forecast | Public tasks | SENSE sites |
|---|---:|---:|
| Chronos-3 Base, full range | 18.34% [11.55, 25.25] | 28.27% [25.28, 32.43] |
| Same model, capped tails | 6.72% [3.56, 10.39] | 4.06% [1.66, 7.94] |
| Same model, 13 quantiles | 7.02% [3.84, 10.70] | 4.22% [1.72, 8.15] |
| Chronos-2 | — | 3.38% [1.50, 5.66] |
| Chronos-3 Large, meter history | — | 4.38% [1.35, 9.55] |
| Chronos-3 Large, meter history and calendar | — | 5.04% [1.61, 9.88] |
| Chronos-3 Large, calendar and issued temperature | — | 2.34% [−0.19, 4.72] |
| LightGBM, calendar and issued temperature | — | 8.32% [5.00, 12.14] |

On SENSE, capping alone reduced the error of ordinary rank matching by 29.47%. This simple change slightly outperformed penalised assignment with the original uncapped values. The difference was uncertain. A claim of general improvement of 28% would therefore be misleading. In addition, the comparison across forecast models changes the inputs and sometimes the context length. It cannot identify a temperature effect.

To test unusually large changes we scored the excess above the 90th percentile of the largest changes in the preceding 16 completed horizons. We included all test cases. With capped values, penalised assignment improved this score over ordinary rank matching by 9.18% on public tasks and 15.83% on SENSE. Compared with original PathFM, the changes were 7.38% [−0.27, 16.56] and 0.64% [−9.21, 8.36]. The evidence for improvement on extremes therefore depends on which forecast the user would otherwise use.

## 4. Decide when the constraint is useful

**If the marginal values can change**, there is a stronger alternative. We used an iterative correction that reduces differences from the forecast quantiles of individual times, sums and peaks. A penalty on differences between adjacent corrections limits changes to the shape of the path. On the first matched sample this reduced largest-change CRPS relative to PathFM by 2.70% on public tasks [0.14, 4.32] and 2.67% on SENSE [1.08, 4.22]. A simple Gaussian filter on the marginal corrections alone recovered some of that gain. In the sample with 64 draws the gains from the iterative correction were −0.08% and 2.11%, with both intervals including zero.

**If separate distributions for different targets suffice**, a mixture is competitive. We fitted one set of weights per target on public tasks and applied the weights without hospital fitting. For public evaluation we excluded the entire source family of each target. Relative to PathFM, this approach reduced largest-change CRPS by 4.48% [2.42, 6.51] on public tasks and 4.29% [1.90, 6.01] on SENSE. The improvements over the smooth correction with capped tails were only 1.34% and 2.02%, with both intervals including zero. These mixtures use more draws and different weights for different quantities. They need not describe one common joint forecast. The set of candidate methods reflects previous work on SENSE.

**If only the peak matters**, the direct forecast remains difficult to improve. The public mixture improved the SENSE peak score by 0.89% relative to direct Chronos-3 Base [−0.38, 2.25]. Allowing a different mixture for each site after observing its 20 outcomes raised this to 5.20%. That hindsight result includes selection noise. It is an upper comparison for the specified class of constant site weights on those cases.

## 5. Select the next research question

1. **Correcting paths under fixed marginal forecasts.** This has the best evidence so far. The scientific question is when a better forecast at each time damages increments and how to prevent the damage. The first experiment for a paper should cross at least two independent path generators with several sources of quantiles, including calibrated forecasts with reliable tails. Vary ensemble size on identical origins. Test whether the method improves changes at more than one time scale, sustained high demand, and forecast calibration over entire paths. Compare with simple tail caps, dual coupling with actual historical errors and the best recent trajectory methods. A defensible contribution would characterise the effect of rank errors and provide an assignment algorithm with a measurable advantage under identical information.
2. **Learning the dependence between times from sparse forecasts of intervals.** A second possibility is to infer when a threshold will first be crossed, how often a crossing will occur and whether exceedances persist. A prefix maximum CDF gives the exact survival probability of the first crossing of a fixed limit. It does not give the time of the daily maximum. The [interval experiment](flow/README.md) shows that a simple Markov chain comes within 0.18% of the direct peak forecast on 21,240 SENSE site-days. More complex inference needs to improve harder targets such as persistence. Single-threshold consistency has precedents in [lifted multicuts](https://arxiv.org/abs/2202.08068). Joint constraints across thresholds merit further study.
3. **Choosing how much to correct at a new site.** Forecast range and the discrepancy between two forecasts are observable before demand occurs. They could inform a prior over correction strength. First test a rule based only on these two features against a fixed correction and the public mixture. A network trained on synthetic examples becomes useful only if it transfers across forecast models and source domains better than these alternatives. The [single-total study](../pfn/README.md) and [multiple-total study](linear/README.md) give little reason to develop a general replacement for MinT on accuracy grounds alone.

For a new ICML study, develop the method on public data. Use SENSE to evaluate where the method matters for electricity demand, with an explicit distinction between clinical sites, hospitals and trusts. A large half-hourly change is relevant to the rate at which a flexible resource would have to respond. These scores establish neither a reduction in electricity use nor a saving in operating costs. A separate simulation would need to specify a feasible resource, dispatch rule and loss.

## Position relative to existing work

[Ensemble copula coupling](https://arxiv.org/abs/1302.7149) already combines marginal forecasts and dependence templates. [Dual ensemble copula coupling](https://arxiv.org/abs/1511.05877) explicitly modifies ensemble corrections using temporal error correlations. [Neighbourhood coupling](https://journals.ametsoc.org/view/journals/hydr/25/8/JHM-D-23-0188.1.xml) addresses discontinuities in spatial ranks. Recent work on [fixed marginal forecasts](https://arxiv.org/abs/2609.25980), [AskTwice](https://arxiv.org/abs/2612.23306) and [conditional scenarios](https://arxiv.org/abs/2612.00100) makes the broad observation about dependence insufficient for novelty. The more specific opportunity concerns the distortion of increments when a calibrated set of values must be imposed on a separate path forecast. The literature search does not establish priority for the proposed objective. The present experiments do not replicate every published method.

[Details, caveats, scripts and score files](methods.md)
