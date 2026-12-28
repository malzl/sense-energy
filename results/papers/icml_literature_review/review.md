# Can aggregate forecasts recover the timing and duration of peaks?

Independent assessment of the [Chronos-3 draft](../icml_query_reconciliation/paper.md) and its archived experiments, 17 December 2026. All new comparisons are exploratory. The original paper, source code and model forecasts are unchanged.

**Recommendation.** Prioritise this direction over another extension of the weekly battery calibration paper. The central result should concern the path of demand within a day. A hospital may have similar daily maximum forecasts for a short spike and a sustained period of high demand. These profiles differ in how quickly demand changes, how long the battery must supply power and when it runs out. The new comparison below isolates how much the proposed method can learn about that difference.

## What survives a stronger comparison

I reproduced the historical rank shuffle using only target days that had ended by the time of the forecast. I then tested a simpler alternative. Start with 64 paths that follow the same half-hourly quantiles as the pilot, with Gaussian AR(1) dependence and a fixed correlation of 0.9. Rank the daily maxima across paths and replace them with draws from the direct forecast of the daily maximum. Repeat for minima. Rescale each path linearly between its new minimum and maximum. Cap an inverted minimum at the maximum. This rule uses one daily window, has no fitted parameters and requires no past errors. It can change the distribution at individual half-hours.

Table 1 compares the results on the 18,535 site-days at 77 sites that qualify after the timing correction. Each site has equal weight. Lower CRPS is better. The last column compares reconciliation with the simple rule that uses the daily extrema. Negative changes favour reconciliation.

| Target | Historical shuffle | Recalibrated shuffle | Daily extrema only | Full reconciliation | Relative change [95% interval] |
|---|---:|---:|---:|---:|---:|
| Daily peak | 17.260 | 16.476 | 14.741 | 14.856 | +0.78% [0.23, 1.24] |
| Minimum attainable peak with storage | 16.401 | 15.674 | 14.190 | 14.252 | +0.44% [−0.11, 0.93] |
| Daily range | 22.118 | 19.916 | 15.718 | 16.015 | +1.89% [1.03, 2.72] |
| Largest absolute half-hourly change | 17.114 | 15.091 | 12.177 | 11.639 | −4.42% [−7.45, −1.42] |
| Number of half-hours at or above 90% of the daily peak | 2.738 | 2.609 | 2.665 | 2.361 | −11.42% [−13.77, −9.36] |
| Time of first daily maximum | 3.432 | 3.399 | 3.534 | 3.318 | −6.14% [−7.84, −4.79] |
| Individual half-hours | 9.004 | 8.994 | 9.934 | 8.979 | −9.61% [−11.14, −8.51] |

The two timing scores use half-hour units. The others use percentage points of earlier mean imports. I used the exact empirical CRPS of 64 scenarios for all methods, including the peak. The draft uses numerical integration over 25 quantiles for the peak, so the levels differ slightly. The intervals use 3,999 paired sets of exponential weights shared within trusts and within common 14-day periods. They condition on the forecasts and the chosen comparisons. The earlier intervals in the draft resample dates only. The new baseline uses one draw of the initial random paths.

**The most informative result is the combination of scores.** The daily extrema alone account for nearly the entire advantage on the minimum attainable peak. Using only the daily maximum to shift each path gives a score of 14.290 for that target, also close to 14.252. These simple adjustments damage accuracy within the day. Reconciliation preserves the half-hourly forecasts and improves peak duration and timing. Against the corrected recalibrated shuffle, the respective gains for duration, timing and ramp are 9.50%, 2.39% and 22.87%. Against an AR(1) model whose parameter is chosen from the aggregate answers, the ramp advantage drops to 3.3% on the original comparison sample. The size of the gain depends on which information the comparator gets.

The battery decision is a separate outcome. On 4,628 comparable site-days, reconciliation captured 57.33% of the reduction attainable with perfect foresight. The daily extrema rule captured 56.04%, a difference of 1.30 percentage points [0.21, 2.48]. Reordering with unchanged marginal quantiles captured 57.02%. The remaining difference of 0.31 points [−0.60, 1.15] gives little evidence that revising the margins improves the decision. The calculation uses the ratio of summed reductions to summed attainable reductions, with imports first normalised within each site. No actual battery operation or financial savings were observed.

## A direct test of the scientific premise

Two consecutive readings X and Y and their minimum and maximum must satisfy the following identity at every threshold z. The number of readings at or below z stays the same when the pair is sorted. Taking expectations gives

$$
F_X(z)+F_Y(z)=F_{\min(X,Y)}(z)+F_{\max(X,Y)}(z).
$$

Reported quantiles constrain each cumulative probability to an interval. If a quantile may change by at most e, the lower bound is the greatest reported probability whose quantile is at most z − e, or zero. The upper bound is the smallest probability whose quantile exceeds z + e, or one. If the intervals for the sums on the two sides are disjoint at any z, no common forecast distribution can produce all four sets of quantiles within that tolerance. Passing the test is inconclusive. The calculation requires no interpolation and no realised demand.

Table 2 reports the proportion of incompatible forecasts among 1,106,239 adjacent pairs across 23,537 complete site-days. The tolerance applies separately to every quantile and is expressed relative to the earlier site mean.

| Model | Tolerance | Incompatible pairs | Days with at least one such pair |
|---|---:|---:|---:|
| Chronos-3 Base | 0.1% | 67.29% | 99.87% |
| Chronos-3 Base | 1% | 18.41% | 71.20% |
| Chronos-3 Large | 1% | 21.09% | 72.49% |

The evidence concerns the stored, nonnegative forecasts. The quantiles used in this test were ordered. Increasing the tolerance matters, so give the pair rate and tolerance together. A daily rate alone compounds 47 opportunities to fail. The Large check uses all cached forecasts, whereas its path score comparison covers every third eligible site-day. The contradiction does not show which forecast needs correction. In a separate within-site check, larger numbers of contradictions did not consistently predict larger ramp gains across the two model sizes.

This result is stronger evidence of incompatibility than the coverage table. Nominal coverage at one interval level is insufficient to establish calibration. A sum narrower than that obtained under independence can arise from negative covariance. Neither observation by itself contradicts a common distribution.

## What the public experiment demonstrates

The 31 selected tasks include 7,075 of 38,130 stored item-windows. I recomputed the ratios from the per-item scores with equal weight per evaluation window within a task. The local comparison uses an incomplete implementation of [Ask Twice](https://arxiv.org/abs/2612.23306). The paper reports a calibration of the dependence parameter that the local implementation omits.

* Peak CRPS improves on 25 of 31 tasks. The reduction in the geometric mean is 22.75%, while the median task improves by 5.93%. Seven tasks from LOOP Seattle, SZ Taxi and solar contribute 84.2% of the improvement in log peak scores. Omitting these three sources as a sensitivity leaves 5.14%. With equal weight per source across 17 sources the gain is 18.47% [5.69, 32.39].
* Peak, sum and first passage account for 89.8% of the gain in the log of the six-score mean. The full-horizon peak and sum were supplied to the optimiser. The probability of no crossing up to time t is the probability that the prefix maximum is below or equal to the threshold. Only some prefix lengths were queried for longer tasks. Compare against direct peak and total quantiles and a monotone forecast from prefix maxima.
* For the energy score, energy score of increments and variogram score together, the improvement is 1.42% against the difference-query approximation and 0.67% against an AR(1) parameter estimated from the aggregate answers. The public evidence for an improvement across general path scores is limited.
* [PathFM](https://arxiv.org/abs/2610.22358) needs a matched rerun before a ranking is defensible. Use the same items, sampling convention, context length, forecast dates and official scorer. The published scores in the draft come from a different evaluation. Earlier work by [Deshpande and Sarawagi](https://www.ijcai.org/proceedings/2022/404) already uses aggregate queries for a joint forecast. [Biswas et al.](https://arxiv.org/abs/2604.26668) study nonlinear reconciliation. The contribution needs to specify what the proposed method can achieve beyond these precedents.

## What is identified and what remains uncertain

A counterexample addresses the actual outcomes in the paper. Give each pair in each row probability one third. The two rows have identical marginal distributions at both steps and identical distributions of the sum, minimum and maximum.

| Law | Possible paths | Absolute changes | Expected minimum peak with a battery |
|---|---|---|---:|
| A | (0,4), (1,2), (2,3) | 4, 1, 1 | 2 |
| B | (0,3), (1,4), (2,2) | 3, 3, 0 | 13/6 |

For unit intervals the battery has power 1 and usable energy 1, with no recharge. In law B, equal demand of 2 in both periods leaves a minimum peak of 1.5. This example shows why empirical performance on ramps and storage matters even with exact aggregate forecasts. The signed increment example in the draft leaves the absolute increment unchanged.

There is also a positive result. For a fixed threshold, forecasts of the maximum over every subset give the probability that all readings in each subset are below or equal to that threshold. Inclusion and exclusion then recover the entire joint distribution of the binary exceedance indicators. That determines counts and consecutive runs above a fixed threshold. The complete family grows exponentially. The pilot uses a sparse family, and a threshold defined relative to the unknown daily peak is a different target.

**An implementable method to test.** On a common grid, adjust the cumulative distributions of individual steps and adjacent extrema by minimising weighted squared changes. Require monotone CDFs, the identity above and a maximum CDF no larger than either marginal CDF. For adjacent extrema alone these constraints have an exact interpretation. The existence result for a pair follows from [Ansari on prescribed maxima](https://arxiv.org/abs/2610.30642). The identity supplies the implied minimum law and ensures that the maximum measure is dominated by the sum of the marginal measures. Pair distributions with shared single-step marginals can be joined along a chain by their conditional distributions. This construction guarantees a compatible chain, though many full path laws can satisfy the same conditions.

Projection onto this closed convex set cannot increase the weighted sum of squared CDF errors on the grid for any realised path. The vector of observed threshold indicators belongs to the set, so the Euclidean projection inequality gives the result. It applies to the included grid scores with the projection weights. Extra constraints for sums, longer windows and cycles require further analysis. The current Adam algorithm minimises a different objective and does not inherit this guarantee. The proposed projection is a comparator and research direction. Its empirical advantage and novelty remain to be tested.

## Corrections before a larger run

1. **Forecast timing.** At 16:30 the last 15 readings of the issue day are unknown. The donor selection includes that entire target day for 18,206 of 18,609 forecasts. Requiring donor.first + 47 ≤ current.last removes 74 cases with fewer than 64 complete days and changes donor selection for the others affected. Table 1 implements this correction without additional publication delay. The original scripts remain unchanged. Apply the same rule to the trust and Large comparisons. The tuned correlation in the draft also normalises by full-sample losses. A separate check that uses only past losses gives ramp CRPS 12.84 against 11.65 for reconciliation on 18,609 cases.
2. **Scope of the theory.** Convex order relative to the equal-rank sum is necessary but insufficient. Two fair Bernoulli variables cannot sum to a continuous uniform random variable on [0,2], even though this distribution is dominated in convex order by the equal-rank sum. The pilot has 269 linearly independent singleton and sum measurements for 1,176 covariance entries. The complete interval result does not identify the covariance in this design. Tail dependence needs a common probability scale when the margins differ.
3. **Objective and feasible sets.** Matching sorted values at midpoint quantiles gives an exact squared Wasserstein distance to a discretised distribution. For a continuous interpolated distribution it is a quadrature approximation. The two local searches in section 5.8 impose different marginal constraints. The stored width for mean excess in the second search is 7.71 scaled points, contradicting the claim that both widths are zero. Replace the numerical identification claim with certified bounds or remove it.
4. **Next experiment.** Hold the base forecast, paths, computation and evaluation cases fixed. Compare the direct answers, the daily extrema rule, short adjacent windows alone, the full window set without the daily queries, and the full set. Measure time of peak, duration near peak, ramp and the effect of withholding entire query families. Include short histories and complete the matched public baselines before expanding to more tasks. Treat the hierarchy and storage replay as secondary applications.

## Reproduction

Run the following scripts from the repository root with the project Python and bytecode disabled. They print aggregate results and require access to the existing archives. None trains a model or creates a new cache.

* [check_controls.py](check_controls.py) reproduces the corrected history and daily extrema comparisons, including the ceiling decision. [check_tuned.py](check_tuned.py) uses only previously completed outcomes to select the correlation.
* [check_pair.py](check_pair.py) checks quantile compatibility. Use the arguments `--tolerance 0 .001 .01` for the Base sensitivity. [check_pair_scores.py](check_pair_scores.py) checks both sizes at 1% and compares scores by the number of failed pairs.
* [check_public.py](check_public.py) recomputes the public contrasts from the stored item scores. The family interval resamples 17 sources with replacement in 10,000 draws.
* [Weather check](weather.md) reports a separate weekly PathFM experiment. It does not evaluate Chronos-3 reconciliation.
