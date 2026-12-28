# Which changes in forecast uncertainty deserve to be believed?

**ICML research decision · 25 December 2026**
[Replay instructions](../../code/scripts/icml_routes/README.md#do-forecasts-know-which-cases-will-be-hard) · [Aggregate results on this host](../experiments/icml_routes/uncertainty_summary.txt) · [Earlier weather screen](icml_weather_routes.md) · [Initial portfolio](icml_routes.md)

**Decision after the ceiling check · Stop this proposal.** The [follow-up analysis](icml_decision.md) reproduces the independent screen and checks continuous factors fitted separately by lead. The experiments below record why the idea initially looked promising.

The distances from the median to the 10th and 90th percentiles captured much of the improvement available to a particular local learner under a nine-decile score. Applying its correction to the original forecast lost on most benchmark tasks. This comparison does not establish that three quantiles are sufficient for other scores or targets.

I would keep the [small-archive result](icml_ensemble_identification.md) as a theory project. It gave a clean example for two particular transformations under random retention. Correcting the score did not improve selection overall in the PathFM test. That is weak evidence for a widespread practical problem.

## The most informative comparison

For each model, keep its median at every lead. Fit a small quantile regression tree ensemble to earlier errors, using the same model capacity and outcomes each time. Give it successively more of the forecast.

1. **Median** uses the median at the target lead, the mean and standard deviation of the median path, adjacent changes, lead and unit if available.
2. **Width** adds the distance between the 10th and 90th percentiles at that lead and its average across leads.
3. **Two sides** adds the separate distances from the median to those two percentiles.
4. **Full** also supplies the remaining six deciles as signed distances from the median.

The first three results below measure the value of extra inputs to that learner. The last two measure whether we can improve the forecast people already have. **Update** gives the learner the full inputs and trains it to adjust each original quantile directly. All variants keep quantiles ordered and the median unchanged.

| Later data and model | Two sides vs median | Full vs two sides | Full vs median | Full vs original | Update vs original |
|---|---:|---:|---:|---:|---:|
| 30 fev-bench tasks · PathFM | +2.03% | +0.29% | +2.33% | −3.49% | −1.94% |
| Same tasks · Chronos-3 | +1.13% | +0.29% | +1.42% | −6.39% | −4.71% |
| 5 weekly electricity panels · PathFM | +1.52% | +0.12% | +1.64% | −1.26% | −1.21% |
| Same panels · Chronos-2 | +1.46% | +0.02% | +1.47% | −1.58% | −0.83% |
| SENSE · PathFM | +2.69% | +0.09% | +2.78% | +0.48% | +0.85% |
| SENSE · Chronos-2 | +2.75% | +0.10% | +2.85% | +0.62% | +1.23% |
| Station temperature · IFS | +0.53% | −0.01% | +0.52% | +13.93% | +14.11% |
| Station temperature · AIFS using the IFS fit | +0.84% | +0.01% | +0.85% | +8.03% | +7.79% |

Positive means a reduction in mean twice-pinball loss averaged over nine deciles, leads and cases. Each comparison uses its own denominator. Multi-task rows average within-task percentage reductions equally. They cannot be subtracted to reconstruct another column.

* Two sides beat median on **22/30** PathFM and **23/30** Chronos-3 tasks and all ten weekly public electricity comparisons. Adding the other six deciles helped on 18/30 and 19/30 tasks. Excluding one influential UK cumulative COVID task reduced their mean incremental gains from 0.29% each to 0.11% and 0.15%. That sensitivity was chosen after inspection. All tasks remain in the table.
* Full beat width on **22/30** PathFM and **24/30** Chronos-3 tasks. Equal weighting of the 17 dataset families gave +0.62% and +0.79% beyond width.
* On SENSE the corresponding gains over width had 95% block intervals of [0.56, 0.81]% and [0.49, 0.99]%. On IFS and AIFS they were [0.03, 0.14]% and [0.01, 0.21]%. Most of the large weather improvement was available to the median learner alone. The extra shape information was small.
* This measures what a specific learner could extract. Extra inputs include asymmetry, concentration near the median and other ways of measuring spread. We have yet to isolate which matters or how much survives stronger context, calendar and weather predictors. A median of an ensemble still uses the ensemble.

## Two tempting solutions that fall short

**Take a smaller step.** For each later task, move from the original quantiles towards Update by a common fraction between zero and one. For PathFM a sufficiently small move reduced loss on 22 tasks, yet the full move helped only six. Chronos-3 had 20 and four. In each model **16 of 30** improved initially and ended worse. Even choosing the best fraction after seeing the answers, the median gain on those 16 was only 0.13% and 0.21% respectively. On SENSE the best fractions were 0.87 and 0.93. On both weather samples they were 1. This rules out a large typical gain by tuning one step along this particular direction.

The [step calculation](../../code/scripts/icml_routes/spread_step.py) is exact for these samples. For twice-pinball loss, a movement initially earns its one-sided linear gain. Whenever it passes the observation, subtract twice the distance travelled past it. At a tie, moving away costs loss immediately. Sum over forecasts and evaluate the first point where the total gain stops increasing. This uses the standard [quantile loss identity](https://warwick.ac.uk/fac/sci/statistics/apts/students/resources/flexible_regression_notes.pdf#page=66). It requires no simulated failure, ensemble thinning or distributional assumption. It gives a hindsight diagnostic only.

**Blend with earlier errors.** Hold the median fixed and estimate lead-wise error quantiles from completed forecasts, pooling sparse units towards the overall estimate. Choose one of 21 weights by blocked validation inside the earlier period. The historical share was 90% on IFS, applied unchanged to AIFS, and 15–20% on SENSE. This improved IFS by 14.11% and AIFS by 9.15%, yet using only earlier errors already gave 13.93% and 9.07%. Intervals for the difference included zero. On SENSE the blend gained 0.26% and 0.34%. On fev-bench the median improvement was zero for both models. Even choosing the weight in hindsight gave less than 1% on 20/30 and 23/30 tasks. Separate weights for widening and narrowing gave no consistent advantage.

## Original proposal and decision rule

**Learn which parts of a distribution to correct across tasks.** On some issues the model gets the overall scale wrong but predicts an unusually long upper tail correctly. A single weight forces both changes to travel together. Test whether the evidence for correcting each can be learned separately.

1. Begin with two numbers per lead. Predict positive factors for the lower and upper distances from the median. Apply each factor to every quantile on its side. A site with repeated upper misses can widen that side without disturbing the lower half or the relative spacing of the upper quantiles. Factors of one exactly recover the forecast. This operation preserves order and ties, so a separate fallback is needed to open an interval collapsed to a single value.
2. On source datasets create short histories of completed forecasts followed by a fresh forecast. Give the learner relative width, shape, lead, recent frequencies below each quantile, and how consistent those frequencies were across issue dates. Learn the two adjustments by scoring only the subsequent outcomes. Share parameters across models and datasets. Let either correction shrink to zero when history is uninformative. At a new site the rule sees only what would have been known at issue time.
3. **Test the premise before scaling up.** Compare one common factor, separate sides, freely adjusted interior quantiles, and the same learners trained only locally. Include past observations, calendar, seasonal variability and available covariates in matched controls. Test whether gains come from transferring experience or merely regularising a small fit. The input comparison above cannot establish which output correction will win.

Calibration audits and corrections already exist for [forecasting foundation models](https://arxiv.org/abs/2611.03592). [Conditional score decompositions](https://doi.org/10.1002/qj.4478), [feature-based model averaging](https://robjhyndman.com/papers/fforma.pdf), [CRPS learning](https://arxiv.org/abs/2102.00968) and [weather ensemble postprocessing](https://journals.ametsoc.org/view/journals/mwre/133/5/mwr2904.1.xml) set a high bar. The possible contribution is evidence that **how to preserve and repair distribution shape transfers to unseen models and domains with little local data**. The parameterisation alone would be a weak claim.

**Decision rule.** Use whole unseen dataset families and hold out a forecaster. Freeze the method before testing later SENSE weeks and matched IFS/AIFS runs across additional seasons and stations. Vary local history from zero to a full year where available. Require an improvement in proper scores over the original and strong feasible alternatives, including local quantile regression, validation-based averaging, PIT recalibration and weather EMOS. Report typical task, family averages, losses on the worst tasks and uncertainty across dates. If gains depend on a single source, vanish against simpler controls or come entirely from station calibration, stop. The present results do not meet that bar.

## Scope of the evidence

* **Public** · The [full benchmark](https://arxiv.org/abs/2509.26468) has 100 tasks. We checked 1,984 cached cases across 31 univariate tasks against raw targets and timestamps. A date-only split kept 941 earlier and 963 later cases before scale filtering. Solar weekly had one window and 16 other cases crossed a boundary. We used positive seasonal error scales, 64 PathFM paths or cached Chronos-3 Base quantiles. The five additional weekly panels include ERCOT overlap and 570 later weeks. This is a feasibility study with reused data, outside official leaderboard scoring.
* **SENSE** · [Weekly clinical electricity](../experiments/icml_discovery/clinical_weekly/README.md) includes 3,173 earlier and 2,841 later complete site-weeks from 76 contributing sites over 46 test weeks. Training spans June 2024 to May 2025, testing June 2025 to April 2026. Weekly demand uses the previous 672-hour mean as scale, 168 hourly leads, 112 PathFM paths or 28 Chronos-2 quantile paths constructed using historical ranks. Only aggregate outputs are reported.
* **Weather** · Contains [ECMWF open data](https://www.ecmwf.int/en/forecasts/datasets/open-data) verified against [NOAA GHCNh](https://registry.opendata.aws/noaa-ghcnh/). We used all 50 perturbed members, 18 stations, 00 and 12 UTC runs and seven six-hourly leads from 12 to 48 hours. Fit on 15,378 IFS station-runs through June 2025. Evaluate on 9,969 later IFS station-runs and 563 of 2,340 eligible AIFS station-runs in autumn 2026 with complete observations. Seasons, model and completeness differ. This cannot rank AIFS against IFS.
* **Estimation** · [Matched trees](../../code/scripts/icml_routes/spread_matched.py) use 30 rounds, eight leaves and learning rate 0.1 per quantile, with separate sorting on each side of the fixed median. Weather unit includes station and cycle. Public benchmark fits pool within task. Validation uses up to five contiguous groups, excluding overlapping outcomes and allowing either side within the earlier sample. We also checked the final development block alone. Intervals use 1,999 exponential reweightings of shared calendar blocks, 14 days for SENSE and seven for weather, conditional on fits and locations. This is an exploratory analysis of [previously seen data](../../TEST_LOCK.md). Pretraining overlap, selection and repeated comparisons remain possible.
