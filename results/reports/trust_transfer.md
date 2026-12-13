# Day-ahead electricity forecasts for a held-out NHS trust

**Six weeks of history captured most of the measurable benefit for frozen Chronos-2.** Across 121 sites at 23 held-out trusts, site demand error fell from 13.47% at two weeks to 12.92% at six. Battery capture rose from 44.64% to 47.44% of the peak reduction attainable with perfect forecasts. Extending the history to twelve weeks changed those scores to 12.88% and 47.58%. The four trusts absent from the previous benchmark had higher site error, larger peak-timing errors and lower battery capture than the full cohort at six weeks.

Chronos-2 is the primary forecaster. T0-gamma and Timestral test whether the same amount of local history suffices with a different frozen model. The historical weekday ceiling is the operational baseline for the battery decision.

## Results on the same sites and dates

| Method | Local weeks | Site nMAE | Trust peak size nMAE | Trust peak timing MAE | Attainable battery cut captured |
|---|---:|---:|---:|---:|---:|
| Frozen Chronos-2 | 2 | 13.47% | 12.69% | 2.11 h | 44.64% |
| | 6 | 12.92% | 11.99% | 2.10 h | 47.44% |
| | 12 | 12.88% | 11.66% | 2.02 h | 47.58% |
| Pooled LightGBM | 2 | 14.76% | 12.91% | 2.30 h | 42.92% |
| | 6 | 14.95% | 13.19% | 2.32 h | 41.33% |
| | 12 | 15.39% | 13.26% | 2.34 h | 41.59% |
| Local weekday profile | 2 | 18.52% | 15.47% | 2.47 h | 37.25% |
| | 6 | 19.07% | 16.45% | 2.38 h | 37.13% |
| | 12 | 21.61% | 18.08% | 2.42 h | 33.49% |
| Direct trust peak | 2 | — | 16.31% | 2.06 h | — |
| | 6 | — | 15.99% | 2.05 h | — |
| | 12 | — | 16.18% | 2.07 h | — |

{{figure: heldout_trust_history | caption=Estimates on matched observations. Whiskers are marginal 95% intervals from resampling trusts.}}

**Demand and battery decisions.** For Chronos-2, moving from two to six weeks reduced site error by 0.55 percentage points (paired 95% interval 0.35–0.70) and raised battery capture by 2.80 points (1.96–3.83). From six to twelve weeks, the change in error was −0.04 points (−0.22 to +0.19) and the change in battery capture was +0.14 points (−0.23 to +0.60). At six weeks, Chronos-2 beat pooled LightGBM by 2.03 points of site error (1.52–2.71) and by 6.11 points of battery capture (1.62–9.60). The 47.44% captured at six weeks equated to a 4.18% reduction in uncontrolled site peaks, weighted by kW.

**Peak size and timing favour different conclusions.** At six weeks, extracting the peak from summed Chronos-2 site forecasts gave 11.99% size error. Forecasting peak size directly gave 15.99%, a paired difference of 4.00 points (2.41–5.73). The direct model timed the peak 0.05 hours closer on average, with a paired interval from 0.23 hours closer to 0.13 hours farther away. Chronos-2 placed 56.46% of peaks within an hour, averaged across trusts. Restricting to the 18 trusts with multiple sites gave six-week timing errors of 2.03 h for Chronos-2 and 2.05 h for the direct model. Their corresponding size errors were 12.45% and 15.45%.

## Replication with Timestral and T0-gamma

On the same 537,889 observed site half-hours, Timestral site error fell from 14.51% at two weeks to 12.85% at six and 12.65% at twelve. T0-gamma scored 13.28%, 12.74% and 12.63%. The twelve-week difference between them was 0.02 percentage points (paired trust-bootstrap 95% interval for T0-gamma minus Timestral, −0.11 to +0.06).

Six weeks captured most of the battery benefit for Chronos-2 and T0-gamma. Timestral improved from 40.86% of the attainable cut at two weeks to 46.42% at six and 47.60% at twelve. Its final six weeks added 1.18 percentage points (0.22–1.88), compared with 0.05 points (−0.51 to +0.68) for T0-gamma. All three reached 47.58–47.63% at twelve weeks. The direct peak comparator gave 15.99% size error and 2.05 hours of timing error at six weeks. T0-gamma, the best six-week point estimate for peak size, gave 11.58% and 2.00 hours.

The uncertainty depends on which observations could vary in replication. The six-week T0-gamma minus Chronos-2 site-error difference was −0.18 points. Its paired interval was −0.37 to −0.07 when resampling trusts. Resampling both trusts and blocks of dates widened it to −0.51 to +0.02. Model choice therefore has weaker evidence of a repeatable advantage than the two-to-six-week history effect. Both new checkpoints postdate all evaluation issues.

## Tabular foundation model comparators

Causilo 1.5 Light and NVIDIA Kumo Tabular Small forecast the next day's 48 half-hours as separate regression queries. Both use the 13 inputs from the pooled LightGBM experiment, including local load profiles, lagged demand, recent level and calendar features. Each predicts demand relative to the site's mean import over the permitted history. For each trust and history window, both models receive the same random sample of 2,048 labelled half-hours from other trusts through June 2024. The recipient supplies only its issue-time features. We use one ensemble member per model, take the forecast median, restore kW and apply the existing battery controller. Both checkpoints postdate the study period. This comparison covers the stated model sizes, context budget and feature set. [Causilo inference documentation](https://github.com/nums-ai/causilo/blob/main/docs/inference.md) · [Kumo Tabular model](https://huggingface.co/nvidia/Kumo-Tabular)

Across the 23 held-out trusts, both tabular models had lower site error and captured more battery value than LightGBM trained on the same 2,048 examples. At six weeks Causilo reduced site error by 2.20 percentage points (paired 95% trust-bootstrap interval 1.60–2.92) and Kumo by 1.98 points (1.43–2.66). Against LightGBM trained on its full donor set, the site-error gains were smaller at 0.37 and 0.15 points. Both intervals for battery gain over full-data LightGBM included zero.

| Six weeks of local history | Site error | Trust peak size error | Trust peak timing error | Attainable battery cut captured |
|---|---:|---:|---:|---:|
| Chronos-2 | 12.92% | 11.99% | 2.10 h | 47.44% |
| T0-gamma | 12.74% | 11.58% | 2.00 h | 47.58% |
| Timestral | 12.85% | 12.00% | 2.02 h | 46.42% |
| Causilo 1.5 Light | 14.58% | 12.62% | 2.22 h | 41.74% |
| Kumo Tabular Small | 14.80% | 12.74% | 2.31 h | 41.46% |
| Pooled LightGBM, full donor set | 14.95% | 13.19% | 2.32 h | 41.33% |
| LightGBM, 2,048 donor examples | 16.79% | 14.44% | 2.32 h | 38.27% |

Chronos-2 captured 5.70 points more battery value than Causilo (1.67–8.86) and 5.98 more than Kumo (1.35–9.42) at six weeks. Additional local history had different effects. Chronos-2 site error fell from 13.47% at two weeks to 12.88% at twelve. Causilo site error rose from 14.36% to 15.01%, and Kumo from 14.54% to 15.21%. The tabular models receive summaries of each local window and a fixed number of donor examples. These history-length results apply to that representation. Across the four trusts wholly absent from the original benchmark, six-week battery capture was 41.47% for Chronos-2, 35.65% for Causilo and 35.02% for Kumo.

{{figure: tabular_transfer | caption=Paired differences across 121 sites and 23 trusts. Lower values favour the tabular comparator for error, and higher values favour it for battery capture.}}

## How far the results travel

| Six-week result | Sites | Trusts | Site nMAE, Chronos-2 | Site nMAE, pooled LightGBM | Site nMAE, local profile |
|---|---:|---:|---:|---:|---:|
| Re-enrolled from the original benchmark | 86 | 19 | 13.05% | 14.85% | 18.64% |
| Additional sites | 35 | 11 | 12.60% | 15.21% | 20.13% |
| Of the additional sites, those at wholly additional trusts | 23 | 4 | 14.37% | 17.77% | 24.05% |
| All enrolled sites | 121 | 23 | 12.92% | 14.95% | 19.07% |

The 35 additional sites contributed 152,162 observed half-hours and 3,087 complete site-days. Their six-week Chronos-2 site error had a trust-bootstrap interval of 9.55–15.08%. The four wholly additional trusts are a narrower test. Across their 23 sites and 272 complete trust-days, six-week Chronos-2 peak timing error was **2.49 h**, peak size error **14.18%**, and battery capture **41.47%**. Their site-error interval was wide at 11.33–23.49%. The ordering of the three site models held in this group, while the operational performance level shifted.

Site mix mattered. At six weeks, Chronos-2 site error was 16.88% at the 20 sites reporting combined heat and power (CHP), 11.44% at the 74 reporting none and 14.03% at the 27 with unknown status. Community hospitals or clinics scored 8.96% across 23 sites. Acute hospitals scored 15.56% across 20 sites. The 21 mental-health sites represented only four trusts. Detailed subgroup counts and intervals are in the aggregate results.

**Forecast availability.** Two weeks alone supported 11,481 site-day forecasts, including 178 outside the matched comparison. Six weeks supported 11,476 and twelve weeks supported 11,478. Evaluating Chronos-2 on each window's own observed half-hours gave 13.34%, 12.78% and 12.87% site error respectively. The fraction observed can rise or fall with a longer window, so each arm has its own eligible population.

**Uncertainty on a new trust.** For each held-out trust, we calibrated symmetric prediction intervals using only the other trusts' errors on 17 dates in October–December 2024. The radius was the empirical 80th percentile of absolute error relative to each site's context mean. On each history's own eligible cases, equal-site coverage for Chronos-2 was 77.14%, 77.96% and 79.41% against an 80% target. At six weeks LightGBM reached 78.43% with mean width equivalent to 37.15% of demand, compared with 30.23% for Chronos-2. These are marginal half-hour results. Coverage for individual trusts and daily maxima requires separate evaluation.

**Cost of withholding old trust observations.** As a separate control, we trained pooled LightGBM with the recipient's old data included, keeping its donor-selected tree count. With six weeks of current context and that arm's own eligible cases, the familiar-trust model scored 14.65% and the held-out model 14.79%. The paired penalty for exclusion was 0.14 points (0.08–0.20). This control measures the value of past recipient data in pooled training under this model.

This is a retrospective simulation of onboarding. Each enrolled site's first recorded actual preceded the first test issue by at least 234 days. We restricted the information visible to each model anew on each sampled date. Earlier work on this estate informed the model families. A prospective check on a newly participating trust with timestamped meter delivery would test both external validity and the assumption that readings arrive by issue.

## Study population

The sampling frame contained 134 metered sites at 24 English NHS trusts. At 16:30 on 31 December 2024 we froze the roster using the preceding fortnight. A meter needed positive original electricity readings in at least 10% of its half-hours. A site needed a simultaneous reading at every active meter in at least 85% of its half-hours. This enrolled 121 sites at 23 trusts. Eight enrolled sites had other registered meters outside the active roster. Every trust peak in this study therefore refers to the sum of the enrolled supplies.

Of the 91 sites in the earlier forecasting benchmark, 86 qualified. The 35 additional sites represented 11 trusts, and the expanded sample spanned all seven English regions. Representation remained uneven. All 14 sites in the North East and Yorkshire belonged to one trust. The East of England accounted for 39.7% of enrolled sites and 9.7% of the 2,869 sites in the 2023/24 English Estates Returns Information Collection (ERIC). Of the 121 enrolled sites, 103 linked to that return.

## Forecasts and information at issue

We replayed the 16:30 local decision on the afternoon before each target day. The last available half-hour began at 16:00 and ended at issue. Each model received 2, 6 or 12 calendar weeks of local readings. Each history length qualified independently at 80% observed half-hours. Forecasts span the following midnight to midnight. We evaluated every fifth day from 1 January 2025 to 6 May 2026, giving 99 ordinary 48-period days and rotating through all weekdays. Historic clock changes were retained in each input window. Consumption came from positive type-1 electricity readings. A missing constituent meter left a gap. The extract records the consumption period and final readings. Unknown delivery delays and revisions limit how closely this replays a live feed.

| Forecast | Information used | How the test trust was held out |
|---|---|---|
| Local profile | Median at the same weekday and half-hour, falling back to the same half-hour across weekdays and then the local median | Calculated solely from the permitted local window |
| Frozen Chronos-2 | Local demand and its missing-value mask, with a separate forecast for each site | Fixed checkpoint and median prediction. Each site was processed independently |
| Pooled LightGBM | Calendar including English bank holidays, local profiles, recent levels, variability and demand lags, scaled by the site's available history | For each trust and history length, fit on the other 22 trusts from April 2023 through June 2024. Select 40 or 100 trees on those donors in July–September 2024 |
| Direct trust peak | Historical coincident peaks and variability, weekday/weekend, seasonal patterns and local timing of previous peaks | Fit magnitude and time-to-peak models on the other trusts' outcomes through September 2024, with fixed model settings |

The direct comparator adapts Gilbert, Browell and Stephen's peak-level model and discrete time-to-event model. The magnitude forecast uses the peak and spread of D−2, the latest complete day at issue, together with the D−7 peak and local history. A logistic model estimates the probability of the peak occurring in each half-hour given that it has yet to occur. Its median gives the predicted time. The study uses the two point forecasts. The paper also develops full distributions and forecast fusion. The procedures use different development periods because LightGBM reserves the summer for model selection. [Published paper](https://doi.org/10.1016/j.segan.2023.100998) · [Open manuscript](https://arxiv.org/abs/2206.11745)

## Scoring

| Outcome | Definition and weighting | Matched observations |
|---|---|---|
| Half-hourly site error | Sum of absolute errors divided by observed demand at each site, then averaged equally across sites (nMAE) | 537,889 half-hours at 121 sites |
| Coincident peak size | Sum all enrolled sites in each half-hour before taking the day's maximum. Divide absolute peak errors by total observed peaks within each trust, then average across trusts | 1,363 complete trust-days at 23 trusts |
| Coincident peak timing | Absolute hours between forecast time and the nearest tied observed maximum. A flat day contributes to magnitude alone. Average within each trust, then equally across trusts | 983 of the complete trust-days came from the 18 trusts with multiple enrolled sites |
| Battery value | Simulate a battery at each site. Divide total realised peak cut in kW by total attainable cut under perfect forecasts, using the same controller and hardware for both | 10,724 fully observed site-days |

For the site models we sum the half-hourly forecasts across the fixed trust roster before extracting peak size and time. The direct model issues those two quantities itself. Only the site models produce a trajectory from which a battery can plan. Each battery's rated power was fixed at 20% of its site's enrolment-fortnight mean, with two hours of storage and 85% round-trip efficiency. Each sampled day starts fully charged. The forecast chooses an import threshold the previous afternoon. The controller then responds to metered load during the day. This measures physical peak reduction under that controller. A tariff, charging history and billing-period peak would be needed to estimate cash savings.

All methods and history lengths are scored on the same observations in the main comparison. The 99 dates gave 11,979 possible site-days. Of these, 11,303 met all three history requirements. Missing target half-hours still allow a partial site-error score. A battery simulation requires a whole site-day, and a trust peak requires every enrolled site to be complete. Only 983 of 1,782 scheduled multi-site trust-days met that last condition (55.2%). Every multi-site trust contributed, with completion as low as 9.1% for one trust. Confidence intervals use 2,000 paired resamples of entire trusts and retain the stated site or kW weighting. They describe variation across trusts conditional on these dates.

## Reproduction

From the repository root, use the project environment, local NHS raw and processed electricity extracts, ERIC tables, original forecast-panel membership and cached Chronos-2 weights. The driver writes into `results/experiments/trust_transfer/`. Per-trust fold audits, per-site outcomes and forecast traces stay in the local CSV and Parquet outputs. The aggregate tables are also saved in `summary.json`.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m sense_energy.experiments.trust_transfer --stage all --workers 4 --threads 3
.venv/bin/python code/scripts/trust_transfer/plot_results.py
.venv/bin/python -m pytest -q code/tests/test_trust_transfer*.py
```

The separate stages are `pooled`, `chronos`, `peaks` and `score`. The pinned Chronos-2 revision is `29ec3766d36d6f73f0696f85560a422f50e8498c`. Cached forecasts include an input digest, model revision, numeric backend and package versions.


For the tabular comparators, prepare and score with the project interpreter. Run the two model workers in a separate Python environment with `causilo==1.5.1`, `structured-data-models==0.3.0` and `torch==2.13.0`. Both use their published regression checkpoints. For Kumo the pinned revision is `3c3e10bbdb590ace29e7026847f92db3c603096d`. For Causilo it is `4ca2275bae85014a19422e8c18fcf8f24c5c14e1`. With `TABULAR_PYTHON` set to the separate environment's interpreter, run the following from the repository root.

```bash
.venv/bin/python code/scripts/research_scope/tabular_transfer.py prepare
"$TABULAR_PYTHON" code/scripts/research_scope/tabular_transfer_worker.py causilo
"$TABULAR_PYTHON" code/scripts/research_scope/tabular_transfer_worker.py kumo
.venv/bin/python code/scripts/research_scope/tabular_transfer.py score
.venv/bin/python code/scripts/research_scope/plot_tabular_transfer.py
```
