# Forecasts for an event absent from local history

Private research note, 18 December 2026. This exploratory study is separate from the [forecast revision paper](../../../paper/main.pdf) and the clinical application.

## Question and design

A new site has a week of half-hourly readings, none from a public holiday. Other sites have recorded earlier holidays. Can those completed observations help a model forecast the first holiday at the new site? The experiments simulate a short history at existing meters. They do not measure performance at newly commissioned facilities.

At midnight we predict all 48 readings of a weekday holiday. Each donor contributes seven days before an earlier holiday and the 48 observed readings of that holiday. We supply the donor histories as separate series to a frozen [Chronos-3 Base](https://huggingface.co/amazon/chronos-3-base). We enter the completed donor holiday in the positions for known future covariates. These values were already known before the current forecast. We never supply a future reading from the target date. Donors exclude all sites from the same NHS trust, or the target customer in Portugal.

The comparison separates two choices. To select donors, we compare average weekdays, Saturdays and Sundays at two-hour resolution after division by the local weekly mean. We choose the closest examples from four distinct sites, or sample four without using distance. To align their histories, we rotate the seven completed days so that Monday is paired with Monday and each other day with the same weekday at the target. For example, a week before a Friday event ends on Thursday. For a Monday target, we rearrange those seven days to start on Monday and end on Sunday. The recorded holiday itself stays intact. The model sees the rearranged days as examples. This transformation does not assert that they occurred in that order.

The primary data are the [existing clinical panel](../hospital_forecast_v2/build_panel.py) and the [UCI electricity panel](https://doi.org/10.24432/C58C86). In Portugal the script selects the first 64 customers in a fixed hash order from 323 active early in 2012. The public holiday calendar uses holidays 0.104. SENSE uses the English holiday calendar in the existing panel. The window for evaluating forecasts starts after 365 calendar days. Sites need at least 90% observed readings in the previous week, at least 65% each day, a positive weekly mean and a fully observed outcome. We exclude clock changes and fill gaps within the observed week using the mean for that half-hour, with the weekly mean as fallback. The longer histories use missing value masks. A year describes the length of the input window, which can include gaps.

We calculate CRPS for each half-hour from the weighted distribution on the 103 native quantiles. Each score is multiplied by 100 and divided by the mean reading in the prior week. We average first within each site and then across sites. The 95% intervals use 2,000 paired draws of exponential weights shared within trusts or customers and within common dates. They condition on the donor pools, the chosen variants and the forecasts. They do not account for model selection. For the regression baseline we estimate a linear relation from the 36 profile features to the normalised event readings, with ridge penalty 0.01 times the number of donor examples. We use 64 quantiles of its residuals to represent uncertainty.

The experiment is retrospective. The SENSE roster and cleaning thresholds use records through May 2025, which follow some evaluation dates. A sensitivity analysis uses dates from June 2025 on SENSE and 2014 on UCI. With just three later SENSE dates, that comparison has limited precision. Most of the variation in sample size comes from the number of meters that share a holiday. Neither these results nor the availability of restricted records establishes the training history of a foundation model.

## Main comparisons

The first comparison used seven days of local history and four earlier holidays from other sites. We then evaluated calendar encodings, the order of the seven donor days, and longer local histories. All estimates below refer to the same 815 site-days at 77 sites in 18 trusts on 12 holidays and 640 customer-days at 64 customers on 10 holidays.

| Input | SENSE CRPS | Portugal CRPS |
|---|---:|---:|
| Seven days, readings alone | 14.82 | 12.06 |
| Seven days, Sunday and holiday share a label | 13.58 | 10.91 |
| Seven days, weekend and holiday share a label | 9.21 | 10.38 |
| Seven days, four random completed holidays, no flag | 11.03 | 10.75 |
| Seven days, four profile matches, no flag | 11.14 | 10.23 |
| Seven days, same matches aligned by weekday, no flag | 8.34 | 9.61 |
| Pooled ridge regression | 11.09 | 13.63 |
| 14 days of local history | 9.09 | 10.20 |
| 30 days of local history | 9.56 | 10.30 |
| 90 days of local history | 8.89 | 10.84 |
| 365 days of local history with holiday labels | 6.84 | 7.65 |

At 14, 30 and 90 days we use a holiday label where the context contains a holiday, and the weekend label otherwise. The 7-day holiday indicator alone has no positive examples and gives scores of 43.35 and 39.98. This weak comparator exaggerates the advantage of every alternative. The [calendar literature](https://link.springer.com/article/10.1007/s40565-018-0385-5) and [recent comparison of calendar features](https://arxiv.org/abs/2610.13676) motivate the stronger calendar controls.

Relative to the unlabelled week, the weekday-aligned examples reduce CRPS by 43.7% [33.0, 54.7] on SENSE and 20.3% [11.3, 29.3] in Portugal. Relative to the local weekend indicator, those gains are 9.5% [2.1, 16.7] and 7.5% [−2.8, 16.8]. Relative to the same donors without alignment, the gains are 25.2% [11.9, 41.1] and 6.2% [−3.8, 17.5]. In the later subsamples, the gains over the weekend indicator are 3.0% [−10.2, 11.6] and 7.5% [−4.4, 17.3]. The scores do not establish that one week of local readings replaces a year. Comparisons among history lengths also change the number of labelled events available.

## What transfers across domains

We repeated the comparison on [Seattle traffic speeds](https://github.com/zhiyongc/Seattle-Loop-Data) from the [public fev data](https://huggingface.co/datasets/autogluon/fev_datasets/tree/d3e7e720f4158eab03ebcb021f1cce779cd92acc/LOOP_SEATTLE/5T). The series cover 2015. We averaged six successive five-minute readings and used the [US federal holiday calendar](https://www.opm.gov/policy-data-oversight/pay-leave/federal-holidays/). The first 90 days supply potential donors. The test covers 2,261 forecasts at 323 sensors on seven later dates. We excluded the target sensor from its donor pool. Connected sensors can share traffic conditions. This analysis uses a public dataset with a new task and scoring protocol. It produces no official leaderboard score.

We changed one aspect of each example to determine how much of the gain depends on observed responses to past holidays. The following table compares the resulting CRPS with the same seven days of local history throughout.

| Example supplied to Chronos-3 Base | SENSE | Portugal | Seattle |
|---|---:|---:|---:|
| Local weekend label only | 9.21 | 10.38 | 5.08 |
| Aligned donor weeks, holiday outcomes hidden | 14.97 | 10.98 | 8.42 |
| Aligned donor weeks, earlier Sunday substituted for holiday | 9.50 | 9.19 | 5.58 |
| Aligned donor weeks, actual past holidays | 8.34 | 9.61 | 5.79 |
| Aligned random donors, actual past holidays | 8.33 | 10.18 | 5.94 |
| Same matches, history displaced by one day | 11.14 | 10.69 | 5.52 |
| Same matches, rotation chosen by prior week similarity | 8.37 | 9.63 | 5.78 |

To choose a rotation without weekday labels, we minimised the mean square difference between each donor week and the local week across all seven rotations. This still assumes a weekly cycle and a known event. Each comparison uses one random draw of four donors when applicable. Matching lowered CRPS relative to random aligned donors by −0.07% [−7.53, 5.55], 5.68% [−3.49, 15.34] and 2.46% [−6.49, 11.08]. The data do not establish an advantage for this rule. Revealing the holiday trajectory relative to hiding it helped in all three panels. Substituting a donor Sunday gave a lower mean score in Portugal and Seattle than using an actual holiday. The local weekend rule was better than the transferred forecast in Seattle by point estimate. The estimated gain from transfer against the weekend rule was −14.2% [−38.3, 3.7].

## Combining calendar and donor forecasts

For each case, let A and B be the local weekend and aligned donor forecasts. Let a and b denote their CRPS and let D denote the integral of the squared difference between their cumulative distribution functions. For a fraction w of probability assigned to B, the CRPS of the mixture is

    (1 − w)a + wb − w(1 − w)D.

We verified the calculation against the pairwise definition of CRPS. Averaging this expression over earlier cases yields a quadratic in w. We minimise it over [0, 1], with equal weight per series. The earlier cases must precede the target date and exclude the target group both as a forecast recipient and among the four selected donors. We use 0.5 in the absence of earlier cases. Donors were selected before this exclusion, so the set of available earlier cases can depend on historical profile similarity to the target group. The hindsight estimate minimises the same objective over the evaluation sample, separately by panel. It only measures how well one constant weight could have worked on these forecasts.

| Forecast | SENSE | Portugal | Seattle |
|---|---:|---:|---:|
| Calendar only | 9.214 | 10.383 | 5.076 |
| Aligned donors only | 8.337 | 9.606 | 5.794 |
| Equal probability mixture | 8.289 | 9.589 | 5.045 |
| Weight estimated from earlier events | 8.236 | 9.645 | 5.152 |
| Best constant weight in hindsight | 8.190 | 9.496 | 4.962 |

The weight estimated from earlier events reduced CRPS relative to the local weekend rule by 10.6% [4.9, 16.6] on SENSE and 7.1% [1.1, 12.4] in Portugal. In Seattle the reduction was −1.5% [−9.6, 3.5]. Relative to equal weights the gains on SENSE and Portugal were 0.64% [−2.37, 3.02] and −0.58% [−2.79, 1.06]. Even the best constant weights in hindsight, 0.73, 0.74 and 0.27 respectively, left little benefit over the equal mixture. A more complex method needs to explain differences between events or forecast units.

## Research decision

Of the new suggestions, pursue the first as a study of forecasts for an event absent from local history. The scientific question is whether variation in a response across units is predictable from observations made before any event at the target. An observation that two sites have similar ordinary weeks cannot by itself establish that their responses will agree.

For example, consider two possible data generating processes with the same earlier readings at the target and the same complete donor histories. Let the response of the target to a first event be +d in one process and −d in the other, for d greater than zero. No estimator based on those inputs can distinguish the processes. A model that predicts a common conditional response needs an assumption that comparable units share that response distribution, as well as examples that cover the target characteristics. At zero prior exposure a ridge coefficient has no within-series variation from which to recover the effect. Dividing by a shrinkage factor of zero is undefined. [Bai](https://arxiv.org/abs/2610.31869) and [Won](https://arxiv.org/abs/2610.08118) study particular response models and tests. Neither result establishes a universal correction for Chronos-3.

A decisive follow-up would vary the relation between the observed pre-event profile and the response in controlled panels. Hold event frequencies, marginal responses and noise fixed. Compare fully shared, predictable heterogeneous and unpredictable heterogeneous responses. Test a method that estimates a distribution over responses and retains uncertainty across comparable donors against a pooled regression, the equal mixture, random aligned donors, and [event signature transfer](https://arxiv.org/abs/2609.23074). Include the case in which two otherwise comparable units respond in opposite directions. A claim about causal effects requires identified counterfactuals in that experiment. The SENSE result can establish forecast accuracy for observed outcomes only. Training a large synthetic model before this comparison would provide little information about which assumptions matter.

### Public comparisons

* [WhatIf-Bench](https://github.com/ashok-arjun/whatif-bench#coming-soon) lists the evaluation code and task files as forthcoming on 18 December 2026. Its [paper](https://arxiv.org/abs/2610.26582) compares new and repeated covariate settings after prior events. A first occurrence with no local example is a separate task.
* [CovNovBench, Appendix F](https://arxiv.org/html/2611.33732v1#A6) reports that the submission includes no benchmark artifacts and uses no reference series. A version with donors must be identified as a separate experiment. In [Tables 2 and 3](https://arxiv.org/html/2611.33732v1#A1), the pooled onset RMSSE of 7.77–9.85 combines values of 23.05–30.83 in one simulated dataset with 0.82–1.42 on real intensive care records. Five of six pooled directional accuracies exceed 0.5. CausalRivers tests numerical extrapolation rather than the onset case.
* [EpiCF-Bench](https://github.com/complex-ai-lab/epi-cf-benchmark) provides scoring and baseline code. Its factual and simulated alternative trajectories concern the same counties. This gives a different prediction problem from transfer to a new unit. No score from any of these three benchmarks is claimed here.

### Alternatives

* **Synthetic control.** The [project register analysis](../drivers/estate/h1_heat_pumps.py) uses the end of the last funding year in place of commissioning dates. The [CHP detector](../drivers/plant/h2_chp_steps.py) infers changes from imports before and after the date. Those dates cannot independently establish a treatment. The [prior panel study using Chronos-2](https://lalten.org/pages/fm_panel.html) already describes conditioning on control series. A contribution would need independent intervention records and a distinct inferential result.
* **Peak duration and timing.** This is the second choice if the transfer study cannot establish when examples help. In the [timing-corrected analysis](../../../results/papers/icml_literature_review/review.md), reconciliation reduced CRPS for duration near the peak by 11.42% against a simple model given daily extremes. Peak CRPS increased by 0.78%. The earlier comparisons against a history shuffle measure a different advantage. The data cover 77 sites in 18 trusts.
* **Abrupt changes.** The [earlier comparison](../../../results/experiments/forecast_extensions/correction_errors.csv) on 576 selected site-days measured normalised absolute error. Reissuing the forecast gave 15.97% versus 18.38% for correction and 36.14% for the day-ahead forecast. The jump indicator requires hindsight. The quoted 32 points for plant stops concern signed underforecast, a different metric from CRPS.
* **Weather uncertainty.** The [capacity comparison](../../../results/papers/icml_literature_review/weather.md) found CRPS of 18.130 with demand spread and 18.127 after including temperature spread. This does not resolve the question for extreme weather or direct inputs to a foundation model.

## Reproduction

The [pilot script](event_transfer.py) uses the existing clinical panel, the UCI ZIP, cached Chronos-3 Base weights and the cached Seattle parquet file. It writes [aggregate CSVs](../../../results/experiments/icml_scout/transfer/) only. The first run stopped at the Sunday comparison due to a shape error. The corrected run produced the full tables. The ordinary weekdays in the first run are a diagnostic on a subset of eligible dates two weeks before holidays. Their donors come from earlier ordinary dates on the same weekday. They do not form controls for every holiday. Day weights in the intervals refer to dates, even when sites share the same holiday.

```bash
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for mode in "" --checks --align --traffic --mix
do
    "$HOME/fm-envs/chronos3/bin/python" -B code/scripts/icml_scout/event_transfer.py ${mode:+"$mode"}
done
```
