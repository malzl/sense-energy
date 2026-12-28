# Weekly electricity load forecasts

The experiment compares methods for forecasting the largest absolute hourly change in a week. It uses 570 official fev-bench windows across 34 series, with 10 weekly origins in GEFCom12 and 20 each in GEFCom14, GEFCom17, ERCOT and ENTSO-E. Every 168-hour target and cutoff matches the fev 0.10.0 splitter. The source is the [pinned fev-bench snapshot](https://huggingface.co/datasets/autogluon/fev_datasets/tree/d3e7e720f4158eab03ebcb021f1cce779cd92acc). The evaluation uses CRPS for derived quantities. It does not report an official leaderboard score.

## What the controls show

With Chronos-2 quantiles, the static mixture reduced ramp CRPS on all five tasks relative to the single joint forecast selected on validation data. The median reduction was 21.9%, and 32 of 34 series improved. Once the comparison included methods that recalibrate the ramp directly, the static mixture improved three of five tasks. Its CRPS increased by 26.8% on ERCOT. Only this increase had a paired interval that excluded zero. With locally fitted quantiles, the static mixture improved one of five tasks against this wider comparison.

The [paired comparisons by task](ramp_results.md) support a limited conclusion. A fixed mixture can improve the distribution of ramps while preserving all hourly quantiles. The results do not establish that conditional weights improve on fixed weights, that the three-target objective improves on the ramp objective, or that a joint forecast is preferable when the ramp is the only target. These controls followed inspection of the original scores. An independent test period would address this limitation.

## Inputs and dates

Chronos-2 produces 28 marginal quantiles from the previous 672 hours. Forecasts are univariate with cross-learning off. The largest relative change between individual and batched predictions on the first case per task was 1.41 × 10⁻⁶. The [Chronos-2 report, Table 3](https://arxiv.org/pdf/2510.15821) reports zero leakage on fev-bench. We have no independent audit of pretraining.

The alternative model learns 28 quantiles by pinball loss on earlier data. It uses two hidden layers of 48 SiLU units, the four preceding weeks, the latest observed day and calendar inputs. Its fit ends before the first archived forecast. The separate dependence model learns from a subsequent period. It has 28–52 non-overlapping weekly origins per series with Chronos-2 and overlapping seven-day targets issued daily with the local model. We compare objectives within each prior. The local model reduced marginal CRPS versus the corresponding four earlier weeks on three of five weekly tasks. Chronos-2 reduced it by 22–33% on all five. The local model performed poorly in a separate half-hourly Portuguese check (marginal CRPS 32.07 vs 8.72 for the standard historical forecast). The weekly summary excludes this daily task.

No future weather, target values or test-based loss scales enter the forecasts. Earlier test observations enter later histories only after the entire relevant window has ended. Missing history slots use the corresponding observation a week earlier. Incomplete labels are omitted from fitting and donor pools. The original eight-panel alternative history check independently matched every one of 108,491 rows to permitted prior records. Date columns record the first slot of each 24-hour block.

## Comparisons

The forecast law starts from historical ranks of standardised forecast errors. All rearrangements keep exactly the same 28 values per hour. The restricted library contains these ranks, level ranks, common ranks, a Gaussian common factor added to historical scores and smoothed scores. Each forecast has one vector of probabilities across the five alternatives, constant across cases or conditional on inputs. The composite averages CRPS for peak, mean and largest hourly change. Each term is divided by training reference CRPS. The [parent comparison](../dependence/README.md) gives the other objectives and the exact score formula.

For a separate ramp comparison we fit static and adaptive weights to ramp CRPS alone. Conventional controls include nine single proposals, five Gaussian copulas and two analogue shuffles. The Gaussian controls estimate correlations from past marginal probability ranks and shrink them towards pooled correlations. The analogue controls use the ranks of previous levels or forecast errors on dates with similar forecast profiles, uncertainty and weekdays. Each of these seven controls pools nine sets of 28 paths with identical hourly marginals.

Scalar controls recalibrate the original ramp ensemble by isotonic CDF calibration, neural rank probabilities or a neural location and scale model. These may change ramp distributions without providing hourly trajectories. The last fifth of prior forecast origins determines the selected control by ramp CRPS. All fitting targets finish before validation starts. The selected model is refitted on eligible pre-test dates. Score columns in `ramp_scores.csv` give 100 times the mean CRPS after division of each trajectory by the mean load over the previous four weeks. Each series has equal weight.

See `ramp_scores.csv` for point scores, `ramp_paired.csv` for intervals and `ramp_robust.csv` for equal-task summaries. Positive skill and negative paired differences favour the named method. `across_priors.csv` compares the three proposal sets. Ratios compare mean scores within a task. They are aggregated over five tasks, with no weighting by series count. A median skill of 20% corresponds to a median score ratio of 0.80.

The 570 forecasts share only 90 weekly origins across tasks. Paired 95% intervals use 3,999 exponential reweightings of series and shared blocks of two weeks, conditional on model fits. Each task contributes only five or ten time blocks. Common shocks, overlapping training labels, short validation periods and multiple comparisons limit claims of superiority.

## Reproduction

Run in this directory with the study environment, original authorised arrays and cached fev data and Chronos-2 weights. Only aggregate outputs are written.

```sh
python -B run.py
python -B ablations.py
python -B chronos_control.py
python -B prior_quality.py
python -B audit_alt.py
python -B summary.py
python -B weekly_controls.py local
python -B weekly_controls.py chronos
python -B ramp_summary.py
```
