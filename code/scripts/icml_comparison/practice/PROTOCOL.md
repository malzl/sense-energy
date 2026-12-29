# Protocol: how the in-sample gap behaves in a realistic training regime

Written on 22 December 2026 before any fit of this study was run. Changes after the first result are
listed at the end with their date and reason. The results of the earlier studies were known when this
was written, so this is a planned follow-up, not a blind confirmation. The blind confirmation on a
dataset and a model that had not been used has its own protocol (CONFIRM.md).

## Why

The paper trains on 1,190 (SENSE) and 1,440 (Portugal) non-overlapping windows for many passes. A
forecasting team would use every day. A review asked whether the gap survives there, how it scales with
the number of dates, passes and model size, and whether it exists in pipelines that train at one origin
by design.

## Data and cross-fitting (A to D)

- Every day of the fine-tuning year with 399 complete readings: 21,966 site-days in SENSE and 27,120
  customer-days in Portugal, histories overlapping. Same later periods as in the paper.
- Calendar blocks of 28 days, the same for all series, assigned at random to five groups. Each fit holds
  out one group and trains on the other four. Training targets within 8 days of a held-out day are
  dropped, so no training window shares a reading with a held-out window. Four repetitions with new
  groups, subsets and seeds.
- Evaluation always uses the same random sixteenth of the days of each series, which belongs to every
  training subset. Loss in-sample is the mean over the fits that trained on a day, loss held out comes
  from the fit that held it out.
- Scores, scaling and intervals as in the paper: CRPS of nine deciles, 3,999 draws that weight trusts or
  customers and 14-day periods and resample the four repetitions.

## A. Default budget on all days (Chronos-Bolt Tiny)

AutoGluon defaults: batch 32, 1,000 updates, learning rate 1e-5 falling linearly to zero, no early
stopping. Arms: origin fixed at 16:30; origin fixed at midnight; random origin among the 17 half hours
from 16:00 to midnight; sampled windows of 63 steps.

- A1. With the origin fixed at 16:30 the gap (held-out minus in-sample benefit of the midnight update) is
  positive with a 95% interval above zero in both datasets.
- A2. With the origin fixed at midnight it is negative with an interval below zero in both datasets.
- A3. With sampled windows and with random origins it is below 1 point in absolute value.

## B. Passes against dates (Chronos-Bolt Tiny)

Origin fixed at 16:30, batch 128, constant rate 1e-5 as in the eight-dataset study. All days, a quarter
and a sixteenth of the days, scored after 1, 2, 4, 8 and 16 passes.

- B1. At a fixed number of passes, using 16 times as many dates changes the gap by less than a factor of
  two for up to 4 passes.
- B2. At a fixed number of updates, the gap falls as the number of dates grows.
- Report the whole grid whatever it shows.

## C. Model size

Chronos-Bolt Tiny, Mini, Small and Base (9, 21, 48 and 205 million parameters), a sixteenth of the days,
up to 16 passes, settings of B. No direction is predicted beyond the review's remark that the smallest
model had the smallest gaps.

## D. A second axis: context length

Models of B are trained with 336 readings of context. A further arm trains with the last 96 readings only.
Both are scored at 16:30 with 48, 96, 192 and 336 readings.

- D1. After training with 336 readings the in-sample backtest overstates the benefit of 336 over 96
  readings; after training with 96 it understates it.

## E. Chronos-2 with its default recipe on all days

Batch 256, 1,000 updates, 1e-6 falling linearly to zero, origin fixed at 16:30, one repetition of five
folds because of its cost. Same quantity as A1. Run last.

## F. Gradient-boosted trees (CPU)

LightGBM for the median, one global model per dataset, trained at 16:30 on all days, 48 rows per day.
Features: half hour, weekday, month, series; the most recent available reading at the same half hour;
readings at the same half hour 2 to 7 days before the target day; last reading; means of the last 4, 12
and 48 readings; the same means one week earlier. All readings are divided by the mean of the last 336
readings available at 16:30. The update recomputes the features at midnight and keeps the model.
Two settings fixed in advance: the library defaults (100 trees, 31 leaves, rate 0.1), and a larger model
(255 leaves, rate 0.05) whose number of trees is chosen by early stopping at 16:30 on a validation group.
Score: absolute error.

- F1. The gap is positive with an interval above zero for the larger model in both datasets. No
  prediction for the defaults.

## Changes

- 22 December, 16:35 UTC, before the first fit of F. Details of F that were left open: groups and the
  distance rule as in A to D. The larger model trains on three groups, with a fourth as validation, and
  training days keep the same distance from both. All days are scored, not a sixteenth, because scoring
  is cheap. At most 1,500 trees, stopping after 50 without improvement. Two further arms for the larger
  model, reported without a prediction: trained at midnight, and trained at both origins with one row each.
- Same time, before the first fit of A to E: E uses the Chronos-2 batch of one series window per row.
- 22 December, 17:13 UTC. Study G added, before any fit of it and before B to E had started. The results of A
  in SENSE were known: after sampled windows the gap between origins was 0.1 points, while the in-sample
  backtest overstated the benefit of 336 over 96 readings by 0.8 points. The review also asks about
  contamination in pretraining. G trains the architecture of Chronos-Bolt Tiny from random weights on
  sampled windows of all days (16 passes, batch 128, learning rate rising to 1e-3 over 100 updates and
  falling linearly to zero, two repetitions of five folds, each dataset separately), with the folds and
  scores of A to D. One arm always sees the full context. The other draws a context of 48, 96, 192 or all
  readings for each presentation.
  - G1. The gap between 16:30 and midnight is below 1 point in absolute value in both arms.
  - G2. With full contexts, the in-sample benefit of 336 over 96 readings exceeds the held-out one, with an
    interval that excludes zero in both datasets.
  - G3. With mixed contexts this bias is less than half as large.
- Same time: gradients.py and similarity.py measure how well gradients predict optimism.
  They were written after A to F had been fixed and have no pass criterion. All 24 cases are reported.
- 22 December, 17:54 UTC. The processors are shared with other work, so the two further arms of F start with
  one repetition on SENSE. The paper states the number of repetitions for each arm. No result of these arms was
  known at this time.
- 22 December, 20:45 UTC, after the gradient estimates for Chronos-Bolt Tiny (eight of the 24 cases) had been
  seen. The estimate had used one mean clipping factor for all targets and overstated the gap by a median factor
  of 9 to 47, depending on the number of passes. Targets with large gradients sit in batches that are clipped
  harder, so clipping.py now stores the factor of each target's own batch. Both versions are reported.
  steps.py compares the first-order contribution of single targets with a direct measurement. Fits, targets and
  gradient products are unchanged.
- 22 December, 21:39 UTC. The factor of the own batch did not change the picture: for Chronos-Bolt Tiny the
  estimate still overstated the gap by a median factor of 9 to 52. steps.py gave a reason. Right after an update the
  first-order effect was twice the measured one in SENSE and 50 times in Portugal, where a few targets dominate, and
  later updates undid most of what an update had achieved for its own target. The first three cases of TimesFM 3.0
  (temperature, traffic speed, cloud workload) came within a factor of 1.2 to 2.6. The job had been stopped after
  those three because the estimate looked useless. It is completed for all 24 cases as planned.
- Same time. All remaining fits run on one card, because the other is needed for a different study. The order is
  the confirmation, then E, C, G and the gradient cases.
- 22 December, 23:52 UTC. The remaining fits run in turns of about 12 minutes, because another study shares the card.
  Every fit starts from its own seed and is saved when it ends, so an interruption changes nothing in the results. The
  first run of E stopped for lack of memory before its first fit was saved. Its memory limit was raised, not its settings.

**23 December, 04:25 UTC.** `clipping.py` will not run for TimesFM 3.0 and T0 gamma. For Chronos-Bolt Tiny, the exact
clipping factor of each target changed the estimated gap by 2% in the median over 40 values (between -18 and +68%),
whereas the estimates miss the measured gap by a factor of 2 to 230. The two jobs would have taken over an hour of a
shared card and could not change a conclusion. The paper uses the mean factor for all three models. Decided with the
estimates for Chronos-Bolt Tiny and for three of the eight TimesFM 3.0 cases in view.

**23 December, 09:00 UTC. Study H added: a worked example in an unmodified library.** Asked for by a third review. Written
before any fit of it. Known at this time: all results of A to G, and that `predict_insample` and
`cross_validation(use_fitted=True)` of NeuralForecast 3.4.1 return identical forecasts on synthetic series.

- Library: NeuralForecast 3.4.1 from PyPI, unchanged, on the processor. `library_example.py` only calls its public functions.
- Data: the hourly load of the confirmation study, first year (365 days) for training and days 374 to 729 as later dates.
  Eight zones: 1, 2, 4, 5, 8, 9, 10 and 11. Zones 3 and 7 equal zone 2 up to scale, and zone 6 follows it closely.
- Model: `AutoNHITS(h=24)` with every default (ten configurations, mean absolute error), fitted on the first year with the
  last 28 days for validation. The default search draws its configurations with seed 1. Seeds 2 to 10 give nine more
  searches. One of the two window spacings it tries is 1 hour, the other 24 hours, which leaves midnight as the only origin.
- Comparison: the forecast of the hours from noon to midnight, issued at midnight (leads 13 to 24) or updated at noon
  (leads 1 to 12), scored by the absolute error as a percentage of the mean load of the zone.
- Cross-fitting: the configuration that each search chose is fitted with both spacings on four fifths of the 28-day blocks,
  with new blocks for every search. Training days keep at least six days from held-out ones, so that no window (at most
  120 hours of history) shares a reading with a held-out window. In-sample forecasts come from `predict_insample`, held-out
  and later ones from `cross_validation(use_fitted=True)`, all at a spacing of 12 hours. Intervals as in the other studies,
  over zones, 14-day periods and the ten searches.
  - H1. With daily spacing the gap of the noon update is positive, with an interval above zero.
  - H2. With hourly spacing the gap is less than half as large in absolute value.
  - No prediction for how often the search chooses daily spacing. It is reported.
- The result goes into Appendix K whatever it is. If the interface does not allow the comparison, one sentence says so.
- 09:11 UTC, before the first fit. One hour of zone 4 (day 329) has a load of zero and stays in the data. The searches need
  PyTorch 2.9.1, the lowest version the library accepts, because the newest one rejects a fractional number of steps that
  the default search passes on.

**23 December, 10:25 UTC. Results of study H.** All ten searches and their cross-fits are finished. Aggregates are in
`tables/library.csv` and `tables/library_searches.csv`.

- The search chose daily spacing in ten of ten runs, although it drew daily spacing in only three to seven of its ten
  configurations. It validates every configuration at its own spacing.
- H1 held. With daily spacing the gap is 94.7 points [44.0, 183.0], positive in every run (14.7 to 1,042). In-sample, the noon
  update raises the error from 6.1 to 12.0% of the mean load. Held out it is 11.6 and 12.0%.
- H2 held. With hourly spacing the gap is 0.6 points [-0.4, 1.9].
- Not planned: hourly instead of daily spacing lowers the held-out error at noon by 38% [27, 47] and at midnight by 6% [0.9, 10.6].
- Not planned: a check on synthetic series that `predict_insample(step_size=12)` equals `predict` on the readings up to the
  same hour (largest difference 2e-6).

**23 December, 10:31 UTC. All 24 gradient cases are finished** (the last one, T0 gamma on admissions, at 10:29). No criterion had
been set for the size of the estimate. The estimated gap was positive in every case and after every number of passes. It was
0.6 to 3.8 times the measured gap for TimesFM 3.0, 1.0 to 6.2 times for T0 gamma and 2 to 231 times for Chronos-Bolt Tiny.
The appendix reports all of them.

**23 December, 11:29 UTC. Further analyses, asked for by a fourth round of reviews.** Written before the final version of any
of them. No model is trained for them. What was known at this time: all results of A to H and exploratory passes over the
saved losses, without intervals. These had shown that (i) the bias is close to a straight line in the share of dates trained
at each origin, (ii) the optimism at the training origin follows the number of passes times the learning rate for rates from
1e-6 to 1e-4, and (iii) under balanced training the optimism in CRPS stays larger at the earlier origin in 20 of the 24 cases,
clearly so only for COVID-19 cases. Nothing was known about the gradients of the balanced fits.

- **The measure.** A reviewer noted that the gap in percentage points has no upper bound, because it divides by an in-sample
  loss that falls toward zero. The paper now reports the *bias*, 100 [R(s) - R(t)] / L_out(s), with R the optimism, s the
  earlier and t the later forecast. It equals the optimism at s relative to the held-out loss times the share of it that is
  lost at t. The gap in points stays in the tables that had it.
- **I. Shares of dates** (`shares.py`). Seven configurations on two electricity datasets, trained with 0, 10, 30, 50, 70, 90
  and 100% of the dates at 16:30 and the others at midnight. Proposition 1 gives a straight line for a linear model whose
  fitted weights do not depend on the share: the distance term is proportional to 2w - 1 and the size term is constant. All
  seven shares use one learning rate and one number of passes, chosen in each fold by the validation loss at both origins,
  averaged over the shares. Reported: the deviation of the five inner shares from the line through the two outer ones,
  with intervals, for this budget and for every fixed combination of rate and passes, and the ridge regression at the
  same shares (closed form and cross-fitting). There is no threshold for the deviation. It is reported in points and
  relative to the distance between the endpoints. An early draft had found a rule proportional to 2w - 1 close (mean
  error 1.4 points over 70 comparisons), so this is not a blind test. Dates trained at 16:30 and dates trained at midnight are
  also shown separately, because the proposition gives each date the distance term of its own origin at every share.
- **J. Learning rate times passes** (`dose.py`). Optimism at the training origin and the share lost at the other one, against
  the sum of the learning rates over the passes, for all saved studies.
- **K. Reversals** (`reversals.py`). Every comparison in the paper where the in-sample and the held-out benefit have opposite
  signs and both 95% intervals exclude zero, together with the number of comparisons searched.
- **L. The size term for networks** (`size_term.py`, GPU). The 24 fits that alternated the origin (repetition 0, fold 0) and
  the two fits of TimesFM 2.5 with random origins are replayed. For 64 training targets the gradient of the score at each
  origin is multiplied with the training gradient at each trained origin. The distance term cancels in such a fit, so the
  estimate gives the size term alone. It is compared with the measured share of optimism that is left at the update and with
  the measured bias. The attribution of the remaining bias to the size term counts as supported if the estimated share
  lost is larger for the cases with a clear remaining bias (COVID-19 cases for T0 gamma and TimesFM 3.0, load for TimesFM 2.5)
  than for the median case, and the rank correlation over all 26 fits is positive. All 26 are reported whatever they show.
- **M. Why the library search chose daily windows** (`library_example.py validate`, added at 11:50 UTC, before any run of it). The
  search of study H validates each configuration at its own window spacing: daily configurations at midnight only, hourly ones at
  every hour. For each of the ten chosen configurations, both spacings are fitted as in the search (first year, last 28 days for
  validation). Reported: the validation loss that the library compares, and the losses of both fits at common origins on the same
  28 days, at midnight and at every hour. The explanation counts as supported if hourly windows have the lower loss at common
  origins in more than half of the searches in which the library would prefer the daily ones.

**23 December, 12:41 UTC. Results of studies I, J, K and M, and changes to the plan above.**

- **The measure.** The tables of the paper now show the bias in place of the gap, next to both benefits. Every bias was computed
  from the same losses and draws as the published gap, which the scripts reproduce first (`factors.py` with `check_factors.py`,
  19,542 values, and `bias_parts.py` for the comparisons that the first script does not cover). The outcome of a hypothesis
  differs between the two measures once: B1, a change below a factor of two between a sixteenth and all of the days, fails for the
  gap and holds for the bias (largest ratios 1.97 and 1.93, after one and two passes in SENSE).
- **I.** For the five pretrained configurations with a constant rate, the bias at the five inner shares deviates from the line by
  0.52 points on average and 1.31 at most, and 2 of 50 intervals exclude zero. With a falling rate it is 0.56 and 2.09 points and
  1 of 50. The two small models trained from random weights lie below the line at every share, by 1.7 points on average at a
  constant rate and by up to 3.5, and 6 of 20 intervals exclude zero. At 70% the pretrained models keep a median of 54% of the bias
  at 100%, against 51% on the line and 40% for the distance term alone.
  Correction, 13:36 UTC: the plan above says that the size term does not depend on the share. That is true for a fixed G only. In
  the ridge regressions (`ridge_shares.py`) both terms change with the share, and the bias of a group of dates grows as the group
  shrinks, to 1.2 to 1.5 times its value at a single origin for a group of 10% (lambda = 1). The same holds for the networks (medians
  of the pretrained models from 5.3 to 8.1% for dates at 16:30 and from -3.4 to -6.8% for dates at midnight). Over all dates the two
  changes nearly cancel, so the line describes the pretrained models well, but the 40% are no prediction of the proposition. The
  paper now calls the size term the norm term.
  Correction, 14:13 UTC: the line applies to the difference in optimism, R(16:30) - R(midnight). The bias divides it by the
  held-out loss at 16:30, which depends on the share itself. Without any date trained at 16:30 this loss is at most 8% higher than
  with all dates for the four Chronos configurations, 24 to 80% for TinyTimeMixer and 61 to 87% for the two small models (4.2 and
  7.3 times as high in the ridge regressions). `shares.py` therefore also reports the difference with one divisor for all shares,
  the held-out loss at 16:30 after training there only (`fixed_*`). In all seven configurations it deviates from the line by 2 to
  11% of the distance between the two single origins, and 8 of 140 intervals exclude zero. The sag of the two small models below
  the line comes from the divisor and says nothing against the proposition. In the ridge regressions (lambda = 1) the measured
  difference deviates from the line by up to 7.2% (SENSE) and 19.8% (Portugal) of its value at a share of 100%.
- **J.** There is no script `dose.py`. The sums are columns of `factors.csv` and the figure is `factors` in the plotting script. The
  sum describes changes of the schedule closely (0.94 to 1.13 times the optimism of a constant rate) and tenfold changes of the rate
  only roughly (0.88 to 1.61 times at 1e-6, 0.21 to 1.04 times at 1e-4). It leaves out the batch size.
- **K.** There is no script `reversals.py`. The table comes from `factors.csv` through `tables.py`. In 872 comparisons of two
  origins, 19 have opposite signs with both intervals away from zero. All 19 reject a helpful update after training at the earlier
  origin.
- **M.** The library prefers daily windows for all ten configurations (loss of hourly windows 1.10 to 1.28 times as high). Scored at
  every hour of the same 28 days, hourly windows have the lower loss in ten of ten (0.52 to 0.74). Scored at midnight only they win
  in one of ten (0.98 to 1.18). The explanation therefore holds for origins at every hour and fails at midnight alone. The criterion
  did not say which of the two decides, so the paper reports both.
- Not planned: `bias_parts.py contrasts` (differences between training sets, model sizes and numbers of passes, and the zones of the
  confirmation) and `weighting` (reduction by alternating the origin, and one weight for all series in a period).

**23 December, 15:40 UTC. Results of study L.** The last fit was replayed at 15:24 UTC. Aggregates are in `tables/size_terms.csv`.

- The criterion is met. The estimated share of optimism lost is 58.3% for COVID-19 cases with T0 gamma, 70.8% for COVID-19 cases
  with TimesFM 3.0 and 30.1% for load with TimesFM 2.5, against a median of 26.2% over all 26 fits. The rank correlation of the
  estimated with the measured share is 0.33.
- In these three cases the estimated bias is 13.7, 9.1 and 13.3%, against 14.2, 12.0 and 13.2% measured. They kept the largest bias
  of all 26.
- The other 23 cases add little support. Without the three the rank correlation is 0.20. By model it is 0.90 (T0 gamma), 0.43
  (TimesFM 3.0) and 0.02 (Chronos-Bolt Tiny). The estimated and the measured bias have the same sign in 16 of the 26 cases.
- With random origins the distance term cancels only approximately. With the two compared origins as the only training origins, the
  estimated share left would be 65.9 in place of 69.9% for load and 135.3 in place of 134.6% for traffic.
- Not planned: intervals of the estimates from a bootstrap over the 64 targets, and the part that the three largest targets supply.
  Added at 14:45 UTC with 23 of the 26 cases in view. The intervals of the estimated and the measured share overlap in all 26 cases.
  For Chronos-Bolt Tiny, three targets supply 38 to 94% of the estimated optimism at the earlier origin.
- Not planned: replays of the two fits of TimesFM 2.5 trained at 16:00 only. After one to eight passes the estimated bias is 0.7 to
  1.0 times the measured one for load and 1.8 to 2.3 times for traffic.
- Not planned: `bias_parts.py level`, written at 13:40 UTC, after the measured shares were known. After 16 alternating passes, the rank
  correlation over the 24 cases between the share of optimism left at the update and the ratio of the two held-out losses is 0.72
  (Chronos-Bolt Tiny 0.76, T0 gamma 0.60, TimesFM 3.0 0.81). It is 0.63 [0.41, 0.85] if the two quantities come from separate halves
  of the dates and 0.72 if they come from the same half.

**23 December, 18:15 UTC. After the review of the third version.** No model was trained.

- **B1.** The unrounded factors between all days and a sixteenth, after one, two and four passes, are 2.20, 2.19 and 1.53 in SENSE
  and 2.02, 1.37 and 1.13 in Portugal for the gap, and 1.98, 1.93 and 1.28 and 1.80, 1.20 and 1.03 for the bias. The paper now says
  that the prediction failed by the planned measure and is borderline by the bias, which was adopted after the results. The 1.97 in
  the entry of 12:41 UTC was cut off and not rounded.
- **K.** The count of 872 held the seven-zone subset of the confirmation, which repeats the fits for all 11 zones (12 rows, three of
  them among the 19), and 35 exact repeats in the study of eight datasets, where several rules had chosen the same number of passes
  in every fold. Each comparison now counts once (`distinct` in `tables.py`). This leaves 825 comparisons and 16 reversals. In 363 of
  the 825 the model had been trained at the earlier origin, and in 189 of these the held-out interval lies above zero.
- **I.** The paper no longer presents the straight line as a result. Over all dates the bias is an average of two groups weighted by
  their shares, so a nearly straight line is likely whatever the model does. The paper reports the bias of the two groups.
- **M.** Not planned: hourly against daily windows by cross-fitting, split into the 28 validation days of the search and all other
  days (`library_report.py`, rows `early_out_validation_days` and `early_out_other_days` of `library.csv`). At midnight, hourly
  windows are 1.0% better on the validation days (-12.2 to 12.5 over the ten searches) and 6.9% better on the others (-0.8 to 13.2).
  We looked at this split because the two earlier results at midnight disagreed. The fits of the search also end before the
  validation days, whereas cross-fitting trains on days before and after a held-out block.

**23 December, 18:45 UTC. Accuracy by forecast origin.** No model was trained.

- Not planned: `skill_curves.py`, written after all other results were known. It takes the models of the main experiment that were
  trained at 16:30 only and at midnight only, and compares their CRPS at each of the 17 origins with that of the same model trained
  at random origins. Those models had the same dates, number of steps and validation rule. The losses had been stored for the curves
  of optimism.
- On later dates, one of the eight models is clearly better than the reference at its own training origin (Chronos-Bolt Tiny in
  Portugal after training at midnight) and one clearly worse (Chronos-2 in SENSE after training at 16:30). The excess error grows
  toward the other end of the evening in all eight, with an interval above zero in seven. For Chronos-2 it is largest between 20:00
  and 21:30 and falls again toward the end.
- Over the 17 origins, the excess error and the share of optimism left have a correlation of -0.83 to -0.98. The intervals resample
  repetitions, series and periods and not the origins, which are not independent of each other. The worst origin of a curve is picked
  from the data.
- The paper now presents the loss of accuracy before the in-sample bias. This changed the order of the results and none of the
  earlier estimates.

**23 December, 20:26 UTC. Study N, two more networks and a second dataset for the library example** (`library_example.py` with
`--network` and `--data`, `library_queue.py`). Written before any fit of the new combinations. The library example (H and M) rests
on one network and one dataset. N repeats it elsewhere to see how general the behaviour is.

- Networks: NHITS as before, and one well-known example each of a linear model (DLinear) and a transformer (PatchTST), from the 30
  networks whose default search varies the window spacing. Datasets: hourly load in eight zones as before, and hourly traffic in
  Madrid (30 sensors, all kept). These are the two hourly datasets of the confirmation. There are five new combinations next to
  NHITS on load.
- Everything else as in H and M: NeuralForecast 3.4.1 with its default searches of ten configurations, search seeds 1 to 10, the
  first year for training with its last 28 days for validation, the hours from noon to midnight as target, forecasts at midnight
  and at noon, days 374 to 729 as later dates, cross-fits with both spacings, and both spacings scored at common origins for all
  ten choices. The cross-fits cover all ten choices of DLinear and NHITS. For PatchTST they cover the choices of searches 1 to 5,
  because one fit can take hours. The errors are percentages of the mean of each series in the first year.
- The runs use the processor only, four cores and one thread per fit.
- Predictions, for each of the five combinations separately:
  - N1. The search chooses daily windows in at least eight of the ten runs.
  - N2. Scored at every hour of the same 28 days, hourly windows have the lower loss for at least eight of the ten choices.
  - N3. On held-out days, hourly in place of daily windows lower the error of the noon forecast, with an interval above zero.
  - N4. With daily windows the bias against the noon update is positive, with an interval above zero, and with hourly windows it is
    less than half as large in absolute value.
  - No prediction for the midnight forecast or for the scores at midnight alone. Both are reported.
- What the paper may say: it calls the behaviour a pattern in this library only if N1, N3 and N4 each hold in at least four of the
  five combinations. Otherwise it names the combinations where they fail. All five are reported whatever they show. A fit that
  fails or diverges is reported and not replaced. If the runs have to stop early, the finished searches are reported in the order
  of their seeds.
- Known at this time: all results for NHITS on load. For the new combinations, only what needs no fit on the data: the
  configurations that the searches will draw, run times on made-up series, and that the traffic series have no missing hour and up
  to 220 hours of zero per sensor. On average 4.9 (DLinear), 4.9 (NHITS) and 5.3 (PatchTST) of the ten configurations are daily, so
  a choice at random would reach eight daily runs with a probability of 4 to 7%.
- The generalised script reproduces the stored losses of study H (search 1, fold 0, both spacings, 10,848 rows) to the last digit.
- Change, 20:30 UTC, while the first searches were running and before any of them had finished: the traffic series end at midnight after
  day 729, so the noon forecast of day 729 has no complete 24 hours. The later dates of traffic are therefore days 374 to 728. A test
  of the data lengths found this. The first year, the searches and the held-out days are not affected.
- **Results, 25 December, 11:05 UTC.** All 500 tasks finished between 23 December, 20:26 UTC, and 24 December, 21:23 UTC. None failed and no loss
  is missing. `library_report.py` ran unchanged (`tables/library_grid*.csv`).

  | Network, dataset | N1 daily windows | N2 every hour | N3 noon error saved | N4 bias, daily / hourly windows | Midnight error saved |
  |---|---|---|---|---|---|
  | DLinear, load | 10 of 10, held | 10 of 10, held | -8% (-28 to 7), failed | 4.8% (3.0 to 7.2) / 0.1%, held | -11% (-20 to -2) |
  | PatchTST, load | 10 of 10, held | 10 of 10, held | -66% (-203 to 21), failed | 16.4% (5.5 to 28.5) / -2.4%, held | -66% (-162 to -4) |
  | DLinear, traffic | 10 of 10, held | 10 of 10, held | 51% (44 to 56), held | 2.5% (-2.2 to 7.2) / 0.0%, failed | -15% (-21 to -9) |
  | NHITS, traffic | 7 of 10, failed | 10 of 10, held | 71% (67 to 75), held | 28.8% (12.1 to 43.1) / 2.9%, held | -8% (-11 to -5) |
  | PatchTST, traffic | 9 of 10, held | 10 of 10, held | 44% (32 to 52), held | 11.6% (-0.4 to 24.6) / 0.6%, failed | -60% (-94 to -31) |

  - N1 holds in four of the five, N2 in five, N3 in three and N4 in three. The rule asked for four each in N1, N3 and N4, so the paper does **not**
    call the behaviour a pattern in this library. Each of the five combinations fails exactly one of the three.
  - No prediction had been made for the midnight forecast. Daily windows have the lower held-out error at midnight in all five, unlike NHITS on
    load (6% higher). At midnight alone on the 28 validation days they also have the lower loss for all 50 choices.
  - One choice trains badly with hourly windows (PatchTST on load, search 4, learning rate 0.02: held-out errors at noon of 13 to 124% by group of days,
    against 10 to 12% with daily windows). It stays in the estimates, as planned. Not planned: without it N3 still fails (-2%, -39 to 30) and N4 still holds (20.1%, 7.8 to 32.1).
  - Added to `library_report.py` after these results (the other outputs stay identical): the held-out errors at noon of every search, and N3 and N4 with one
    search left out at a time (`tables/library_grid_omitted.csv`). N3 keeps its outcome in all cases. N4 keeps it in all but one: without search 3 of
    PatchTST on traffic the interval of the bias would lie above zero (15.2%, 4.7 to 27.3).

## O. All forecasts kept, and the bias under three scores (written 27 December, 19:47 UTC, before any fit; one trial of 40 small fits followed at 19:48)

**Why.** A review asked whether the bias depends on the score. The paper scores the CRPS of a nine-point distribution; twice the mean
pinball loss of the deciles is the more common choice. The fits had stored one CRPS per target and no forecasts, so nothing could be
scored again. The user approved GPU use for the night of 27 to 28 December and asked that all information be kept this time.

**What is run.** The 960 fits of the eight-dataset study (three models, eight datasets, two schedules, five folds, four repetitions)
and the 160 fits per dataset of the main experiment on electricity are repeated with the original scripts, seeds and data, on the same
kind of card. `keep/keep.py` leaves the scripts unchanged and records the nine deciles of every scored forecast: for the earlier targets
at every scored checkpoint and both origins, for the later targets at the chosen checkpoint. Outputs go to a new folder
(`results/experiments/icml_comparison/keep/`); the stored fits are not touched. Fitted weights are not kept (size).

**Scores.** (a) CRPS as in the paper. (b) Twice the mean pinball loss at the nine deciles as the model issued them, without sorting.
(c) Absolute error of the median. Same scaling, weights, cross-fitting and intervals as in the paper.

**Predictions.**
- O1. Every repeated fit reproduces the stored CRPS of each target to within 0.1% of its value, and chooses the same checkpoint. If
  not, the paper reports the repeated fits for all three scores and says how far their CRPS is from the stored one.
- O2. After training at the earlier origin, the bias is positive in all 24 cases under (b) and under (c), with at least 22 of 24
  intervals above zero under each.
- O3. The median bias over the 24 cases under (b) lies within one percentage point of the median under (a), and under (c) within three.
- O4. Alternating reduces the absolute bias in at least 22 of 24 cases under (b) and under (c).
- O5. Main experiment, Chronos-Bolt Tiny: under (b) and (c) the bias is positive after training at 16:30 and negative after training
  at midnight, in both datasets.

## P. The default search with one validation objective (written 27 December, 19:47 UTC, before any fit; one trial of 40 small fits followed at 19:48)

**Why.** Study N showed that the default search of NeuralForecast picks daily windows (56 of 60 runs) and that its validation compares
losses at different origins. It did not show what the search would pick with a common objective, because only the chosen
configurations had been fitted again. The same review asked for this comparison.

**What is run.** For each of the 60 stored searches, all ten candidates (stored in `search_*.json` with their settings and seeds) are
fitted again as in the search: first year, last 28 days for validation, the candidate's own spacing. Each fit is scored on the 28
validation days (i) as the library does, at the spacing of its windows, (ii) at every hour, (iii) at midnight and noon, the two origins
of use, with equal weight, and on the later days at midnight and at noon. The forecasts are kept. Selection is then repeated three
times over the same ten fits: by (i), (ii) and (iii).

**Predictions.**
- P1. Selection by (i) from the new fits picks the candidate of the stored search in at least 50 of 60 runs (the fits are repeated on
  other hardware, so equality is not exact) and daily windows in at least 50 of 60.
- P2. Selection by (ii) picks hourly windows in at least 50 of 60 runs, and in at least eight of ten runs in at least five of the six
  combinations of network and dataset.
- P3. Selection by (iii) picks hourly windows in at least 40 of 60 runs.
- P4. On later days, the choice by (ii) has a lower error at noon than the choice by (i) in at least four of the six combinations
  (interval above zero), and a higher error at midnight in at least three.

**Rule for the paper.** If P2 holds, the paper may say that the search prefers daily windows because of how it validates. If it does
not, the paper keeps the present wording (a mechanism that favours daily windows) and reports the counts.

**Fixed before the first fit of study P (27 December, 19:55 UTC; one trial candidate followed at 19:56).** Objective (iii) is the mean absolute error over the full 24 hours
of the forecasts issued at midnight and at noon on the 28 validation days, with equal weight for the two issue hours. The error over
the hours from noon to midnight alone, which is the task of the paper, is recorded as a secondary measure and decides nothing.
The fits run on the processor (four single-thread workers, NeuralForecast 3.4.1, torch 2.9.1, ray 2.61.0, as in studies M and N),
because the earlier refits reproduced the losses of the searches exactly there (60 of 60), which a graphics card would not.
Order: DLinear, NHITS, PatchTST. `library_matched.py`; outputs in `results/experiments/icml_comparison/practice/library/matched/`.

## Outcomes of O and P (28 December, 17:15 UTC)

The runs started at 02:00 UTC on 28 December and ended at 06:11 UTC (graphics cards) and 16:40 UTC (processor).

**O, incomplete: 19 of 24 cases and the main experiment.** `domains/bolt.py` stopped at its first SENSE fit. It reads the scores of an
earlier study to check its SENSE and Portugal fits, and `keep/keep.py` had redirected that folder together with the output folder. The
script had finished temperature, traffic speed and cloud workload, so Chronos-Bolt Tiny is missing for SENSE, Portugal, transactions,
COVID-19 cases and admissions (200 fits). The redirect is corrected (one line of `keep.py`); these fits have not been run yet.
Everything below refers to the 19 complete cases (`keep/three_scores.py`, tables in `results/experiments/icml_comparison/keep/tables`).

- O1 held. All 1,100 repeated fits (760 of the eight-dataset study with their 20 pretrained scorings, 320 of the main experiment) store
  the same scores as the first run to the last digit and chose the same checkpoint (`reproduction.csv`). The CRPS recomputed from the
  stored deciles agrees with the stored CRPS to 7e-8 of a mean. The CRPS rows of the new tables equal the published bias and intervals.
- O2 held in the 19 cases. Bias after training at the earlier origin, checkpoint as chosen by the fit: positive in 19 of 19 under each
  score, every interval above zero.
- O3 held in the 19 cases. Median bias 9.59% (CRPS), 9.40% (pinball loss), 10.27% (absolute error of the median). The published median
  of 9.3% refers to all 24 cases.
- O4 held in the 19 cases. Alternating reduced the absolute bias in 19 of 19 under each score (median absolute bias 1.23, 1.27, 1.55%).
- O5 held. Main experiment, bias in % under CRPS, pinball loss and median error. SENSE: 4.57, 4.49, 4.64 after training at 16:30 and
  -2.89, -2.82, -2.83 after training at midnight. Portugal: 6.00, 5.85, 5.71 and -4.81, -4.63, -4.27. All intervals exclude zero.
- Not planned, reported with the rest: with the checkpoint chosen by the score itself in place of the CRPS, the medians are 9.87%
  (pinball loss) and 11.08% (median error), again positive with every interval above zero and reduced by alternating in 19 of 19.

**P, complete: 600 candidates, none failed** (`library_matched_report.py`, `tables/library_matched*.csv`).

- Reproduction. For five of the six combinations the loss of every new fit equals the loss that the search had stored to seven digits (500 of 500).
  For NHITS on load, 34 of 100 differ, 27 by more than 0.1% (four of them candidates with very large losses). Those ten searches had
  run with two threads per candidate (study H), the others and all new fits with one.
- P1 held. Selection by the objective of the library picks the candidate of the stored search in 60 of 60 runs, daily windows in 56.
- P2 held. Scored at every hour, the choice has hourly windows in 59 of 60 runs, and in at least nine of ten in all six combinations.
- P3 held. Scored at midnight and noon with equal weight, the choice has hourly windows in 49 of 60 (load: 3, 9 and 7 of ten for
  DLinear, NHITS and PatchTST; traffic: ten of ten for each).
- P4 held. On later days the choice by (ii) had the lower error at noon in all six combinations, by 15 to 61% of the error of the
  choice by (i), every interval above zero. At midnight its error was higher on traffic (10, 12 and 19%, intervals below zero) and
  not clearly different on load (0.3 to 3.6% lower, intervals include zero).
- All ten candidates of every search include both spacings (298 of 600 candidates have hourly windows).

**Consequence under the rule for the paper.** P2 held, so the paper may say that the search prefers daily windows because of how it
validates. What stays open: the candidates and their numbers of steps are those of the library, in which a daily window is passed
about 24 times as often, and the selection was repeated over stored candidates, not the search itself with a new objective.


## O, the 200 missing fits without a GPU (written 28 December, 22:28 UTC, before any of these fits)

**Why.** The user asked for the missing Chronos-Bolt Tiny fits (SENSE, Portugal, transactions, COVID-19 cases, admissions) on the
processor only: eight cores, more at low priority.

**What is run.** `keep/bolt_cpu.py` through `keep/keep.py`, started by `keep/cpu_queue.sh`. Data, split, order of batches, seeds,
optimiser, training step and checkpoint rule are those of `domains/bolt.py`. Three things differ from the first run: dropout draws its
random numbers from the generator of the processor, forecasts are computed in 32-bit floats (the first run used bfloat16 on the card),
and no CUDA graph is recorded. These 200 fits are therefore new fits, not copies of the stored ones. The check of `domains/bolt.py`
against an earlier study (tolerance 2e-5) cannot hold and is left out; `keep.py` stores how far every fit is from the first run. The
score files carry `device = cpu`. The pretrained scores of SENSE that the card had written before the script stopped are moved to
`keep/domains_gpu_partial/` and computed again, so that the fits and the pretrained scores of a case come from one device.

**Pilot (22:23 UTC, scratch folder, a case that the card had finished: cloud workload, repetition 0, fold 0, both schedules).**
Pretrained model: mean CRPS within 0.03% of the first run. Two fits: mean CRPS of each checkpoint within 0.5%, later period within 0.2%,
same checkpoint. One fit took 104 s on one core, from which we expect about eight core hours for the 200 fits.

**Predictions.**
- O1 as written fails for these 200 fits by construction (other random numbers). Its rule applies: the paper reports these fits under
  all three scores and says how far their CRPS is from the stored one.
- O6. For at least 180 of the 200 fits, the mean CRPS of the chosen checkpoint over all earlier targets and both origins lies within 1%
  of the first run. At least 150 choose the same checkpoint. The five pretrained means lie within 0.1%.
- O7. In each of the five cases, the bias under CRPS after training at the earlier origin lies inside the published 95% interval of
  that case (admissions 0.66 to 2.19, COVID-19 cases 6.10 to 12.55, transactions 1.77 to 8.21, SENSE 3.17 to 6.37, Portugal 2.63 to 7.90).
- O2 to O4 stand as written and are now evaluated on all 24 cases, 19 from repeated fits and five from these fits.

**Rule for the paper.** The sentence on identical repetitions stays restricted to the 1,100 fits on the card. The table of three scores
marks the five cases whose fits are new. If O7 fails for a case, the paper says so and gives both values.

## Outcomes of the 200 fits without a GPU (28 December, 23:45 UTC)

The queue ran from 22:28 to 23:42 UTC on 16 processes with one thread each (eight of them at the lowest priority), none failed. One fit
took 9 to 12 minutes for SENSE and Portugal, about twice the pilot, because other jobs filled the machine from 22:34. All 24 cases are
now complete: 19 from fits repeated on the card, five from these new fits (`keep/three_scores.py`, `keep/tables/`).

- O1, in part. The 1,080 fits repeated on the cards equal the first run to the last digit (760 of the eight-dataset study, 320 of the
  main experiment, and 19 scorings of pretrained models). The 200 fits on the processor are new fits and equal it in no case, as expected.
- O6, in part. Same checkpoint as the first run in 173 of 200 (predicted at least 150: held). Mean CRPS of the chosen checkpoint within
  1% in 170 of 200 (predicted at least 180: failed). The median distance is 0.22% and the largest 9.6%; with the same checkpoint the
  largest is 2.5% (COVID-19 cases) and the median 0.16%, so the larger distances come from another choice of checkpoint. At equal
  checkpoints the mean difference over the 40 fits of a case is within 0.3% of zero for every checkpoint and origin, so there is no
  shift between the devices. The five pretrained means lie within 0.04% (predicted 0.1%: held).
- O7 held. Bias under CRPS after training at the earlier origin, new fits against published: admissions 1.51 against 1.36, COVID-19
  cases 9.66 against 9.39, transactions 4.26 against 4.28, SENSE 4.58 against 4.46, Portugal 4.65 against 4.78, each inside the
  published interval. The same holds after alternating (0.08, 3.60, -1.07, 1.45, 1.05 against 0.10, 3.57, -1.12, 1.55, 0.95).
- O2 held on all 24 cases: positive under each score, every interval above zero.
- O3 held: median bias 9.42% (CRPS), 9.35% (pinball loss), 9.60% (absolute error of the median). With the first fits of all 24 cases
  the median under CRPS is 9.3%; the difference comes from the five new fits.
- O4 held: alternating reduced the absolute bias in 24 of 24 under each score (median absolute bias 1.15, 1.21, 1.60%).
- Not planned: with the checkpoint chosen by the score itself, the medians are 9.44% (pinball loss) and 9.34% (median error).

**Consequence for the paper.** The table of three scores covers all 24 cases and marks the five whose fits are new. The sentence on
identical repetitions refers to the 1,080 fits on the cards. An exact repetition of the five cases on a card remains possible
(`keep.py domains/bolt.py sense uci favorita cases admissions` after moving the processor files aside).

## Q, what an update is worth in units that a reader can place (written 29 December, 11:26 UTC, before these numbers were computed)

**Why.** An author found that "2.5%" in the opening example says too little about what is at stake and asked for the size of such
error reductions to be shown. No model is fitted. Everything comes from the forecasts kept in study O (`keep/main`, model trained at
16:30, four repetitions, the pooling of the headline numbers) and from the public results of two leaderboards.

**Known when this was written, so not predicted.** The benefits of updating in the 24 cases (`tables/factors.csv`: held out from
-2.1 to 36.5%, in-sample from -15.7 to 19.2%). The leaderboard standings saved on 17 December
(`results/experiments/icml_scout/literature/01_tsfm_frontier_data`): an error 2.5% above the first entry is reached at rank 4 of
fev-bench and rank 9 of GIFT-Eval, and adjacent entries among the first ten differ by a median of 0.3%.

**Fixed quantities, reported whatever they show.**
- Q1, time of the target day. Benefit of the midnight update in four blocks of six hours (00:00 to 06:00 and so on), in-sample and
  held out on the earlier dates and on the later dates, SENSE and Portugal, with the intervals of the headline numbers.
- Q2, large misses. A half hour is a large miss if the median forecast is off by more than 20% of the mean load of the series (the
  scale of the paper). Share of half hours with a large miss on the later dates, early forecast and update, both datasets.
- Q3, energy. Absolute error of the median in kWh on the later dates, summed over the 77 sites and scaled to a year, early forecast and
  update, and the same as a share of the electricity used. For the authors; one sentence in the appendix at most.
- Q4, leaderboards. The standings computed again from the public results of today: entries within 2.5, 4.6 and 9.3% of the first,
  and the median distance between adjacent entries among the first ten. A check of the date, not a test.

**Predictions.**
- Q1a. Held out, the benefit in the first six hours of the target day is at least three times the benefit over the whole day, in both
  datasets.
- Q1b. In the first six hours the in-sample estimate lies below the held-out one in both datasets, with a bias whose interval is above zero.
- Q1c. Held out, the benefit in the last six hours is below 1% in both datasets.
- Q2. On the later dates the update removes a larger share of the large misses than of the mean absolute error of the median, in both
  datasets.

**Rule for the paper.** The opening may say where in the day the benefit lies only if Q1a holds in both datasets. Leaderboard distances
serve as a scale for the reader ("for scale") and never as a statement that those leaderboards are biased. Nothing here widens the
scope of the claims: the bias was measured after training at one origin and was close to zero with random origins, and the paper
keeps saying so.

## R, the training mix without bias (written 29 December, 11:37 UTC, before the stored ridge and tree tables were read for it)

**Why.** An author proposed a corollary of Proposition 1. Its first part gives Omega_i(s) - Omega_i(t) = 2 sigma^2 (x_i(s) - x_i(t))' G m_i.
With weight w on s and 1 - w on t for every date and G held fixed, this is linear in w: B(w) = w B_s + (1 - w) B_t, where B_s and B_t
are the biases after training at s only and at t only. If they differ in sign, the bias is zero at w* = |B_t| / (B_s + |B_t|). The
distance term is (B_s - B_t) / 2 and the norm term (B_s + B_t) / 2, which is what equal weights leave. G moves with w, so the line is
an approximation; a root exists by continuity. No network is fitted for this.

**Known when this was written.** The biases of the networks in the main experiment (4.6 and -2.9% in SENSE, 6.0 and -4.8% in Portugal,
medians of the divided design 5.8 and -4.3%), from which the line gives w* = 0.39, 0.44 and 0.43 and a remainder of 0.9, 0.6 and 0.8%
at equal weights; random origins left 1.3 and 1.4%, and alternating in the eight-dataset study, with another budget, 1.5 and 1.0%.
Nine of 24 intervals excluded zero after alternating, all toward the earlier origin. I had not looked at the late and equal-weight
rows of `ridge_terms_*.csv` or at the tree rows with both origins for this purpose.

**Predictions.**
- R1, ridge regressions as stored (`ridge_terms_*.csv`, lambda = 1, positions counted back from the origin): the expected difference
  in optimism is positive after training at 16:30 and negative after midnight, and with equal weights it has the sign of their half
  sum and lies closer to the half sum than to zero, in both datasets.
- R2, ridge regressions fitted again with weights w = 0, 0.05, ..., 1 on 16:30 (`ridge_root.py`): the expected difference changes
  sign once between 0 and 1 in both datasets, and the line through its two ends puts the root within 0.1 of the exact one.
- R3, LightGBM as stored (`factors.csv`, study trees): where features of both origins were trained at the same settings as each
  origin alone, the bias with both has the sign of the half sum and lies closer to it than to zero in most of these cases.

**Rule for the paper.** The corollary is stated for ridge regression only. Numbers of networks may be put through the line as an
illustration and are called that. If R2 fails, the paper gives the exact roots and says that the line is a poor guide.

## Outcomes of Q and R (29 December, 11:47 UTC)

**Q, what an update is worth** (`keep/worth.py`, tables `keep/tables/worth_*.csv`; the whole day reproduces the published 2.5, -2.3 and
4.6% in SENSE and 1.6, -4.9 and 6.0% in Portugal).
- Q1a held. Held out, the update lowered the CRPS of the first six hours by 24.5% (19.5 to 31.6) in SENSE and 10.3% (3.8 to 20.1) in
  Portugal, 9.9 and 6.5 times the benefit over the day. On later dates 26.1% (22.2 to 30.6) and 6.5% (3.5 to 10.2). In the first half
  hour 34% in SENSE. After 08:00 no half hour had a positive held-out estimate in SENSE.
- Q1b held. In-sample 20.1 and 5.1% in the first six hours, bias 5.9% (3.8 to 9.2) and 5.6% (2.7 to 11.2). The bias is about the same
  in every quarter of the day (4.2 to 5.9% in SENSE, 5.5 to 6.5% in Portugal, every interval above zero), so in the other three
  quarters the in-sample backtest shows losses (-3.8 to -9.5% and -4.8 to -8.6%, every interval below zero) where no held-out interval
  excludes zero.
- Q1c held: -3.9 and -0.8% in the last six hours.
- Q2 held for the estimates only. Large misses on later dates: 17.9% of half hours in SENSE and 12.1% in Portugal with the early
  forecast. The update removed 4.5% (2.2 to 6.2) and 2.0% (-0.1 to 4.3) of them, against 3.2% (1.6 to 4.8) and 1.3% (-0.2 to 3.1) of
  the absolute error of the median. The differences, 1.2 points (-0.4 to 2.4) and 0.7 (-0.5 to 2.1), include zero.
- Q3. The 77 sites drew 72 GWh a year in the later period. The absolute error of the median forecast of 16:30 sums to 10.3 GWh a year,
  that of the update to 9.2. Weighted by energy the update removes 9.6% (5.2 to 13.2), 1.0 GWh a year, against 3.2% with every target
  weighted alike. The four sites with the largest reductions account for 88% of it. In Portugal the energy-weighted change is 0.0%
  (-1.8 to 2.1).
- Q4. Standings computed again from the public results on 29 December (fev at commit 31b2c14 of 28 December, 73 entries; GIFT-Eval space
  at commit 0e12872 of 29 December, 211 entries): the tenth entry is 5.1 and 4.7% above the first, neighbours among the first ten differ
  by a median of 0.3 and 0.2%, entries within 2.5% of the first: 3 and 4, within 4.6%: 8 and 9, within 9.3%: 23 and 28.
- Not planned, from `factors.csv`: in the eleven of 24 cases whose held-out benefit has an interval above zero (2.8 to 36.5%), the
  in-sample estimate is a median of 52% of the held-out one and negative in four.

**R, the training mix without bias** (`practice/ridge_root.py`, table `ridge_root.csv`).
- R1 failed as written. In the stored ridge regressions the expected difference in optimism is 0.1431 after 16:30 and -0.1435 after
  midnight in SENSE (0.1142 and -0.1145 in Portugal, units of the noise variance). The half sum is -0.0002 in both and the value at
  equal weights 0.0007 and 0.0001: both are zero to the third decimal, and their signs differ. The two ends are equal and opposite here.
- R2 held. Over w = 0, 0.05, ..., 1 the expected difference changes sign once, at w = 0.497 in SENSE and 0.500 in Portugal; the line
  through the ends gives 0.5005 and 0.5007. Measured by cross-fitting the bias crosses zero at 0.499 and 0.516. Not predicted: the line
  fails for the bias in per cent (0.18 and 0.12), because the held-out loss at 16:30 of a regression trained at midnight alone is four to
  seven times that of one trained at 16:30, so the two ends are in different units. The split of the two ends into a distance part
  (half their difference) and a norm part (half their sum) holds for a fixed G only: in the fits the distance term is 0.251 after 16:30
  and -0.241 after midnight, and the norm term -0.108 and 0.098, because G follows the training inputs.
- R3 held in both cases. LightGBM with large trees: 15.0 and -8.4% at the single origins in SENSE, half sum 3.3, with both origins
  4.3% (3.3 to 6.1); Portugal 16.3 and -13.1%, half sum 1.6, with both 2.1% (1.4 to 2.9).
- Not planned. In all 21 pairs of stored fits that differ only in the training origin (five of the main experiment, two with the
  default budget, twelve of the confirmation, two of LightGBM) the signs are opposite and the bias after the earlier origin is the
  larger one; the line puts the root at 0.25 to 0.47 (median 0.41). In the divided design with a constant rate, the bias over all dates
  crosses zero at a share of 0.22 to 0.49 of the dates at 16:30 for the ten pretrained combinations (median 0.39; line 0.38, at most
  0.14 apart), and at equal shares it is positive in all ten (median 1.3%, half sum 1.1%).

**Consequence for the paper.** Opening, abstract, Figure 1c and a new appendix section carry Q. The corollary is stated for ridge with
its root at one half on these data; for networks the paper reports the asymmetry of the two ends and what the line would leave at
equal weights, as an illustration.

## S, the mix without bias when dates are removed (written 29 December, 12:54 UTC, before `ridge_mix.py` was run)

**Why.** An outside review of the paper proposed a removal version of Proposition 1 with weights. For a date trained at s with weight w
and at t with weight 1 - w, the errors e of the fit without the date follow exactly from its in-sample residuals, and to first order
in the leverages h the difference in optimism is 2 w h_ss e_s^2 - 2 (1 - w) h_tt e_t^2 + 2 (1 - 2w) h_st e_s e_t. At equal weights
this leaves h_ss e_s^2 - h_tt e_t^2, the difference between the held-out errors of the two forecasts weighted by their leverages, so
the mix without bias is one half only if these are equal. Proposition 1 itself, which draws the outcome afresh, gives the same mix
for every part of the day. No network is fitted.

**Known when this was written.** The review gave roots for the first six hours of 0.34 in SENSE and 0.56 in Portugal. I had computed
them again with lambda = 1 by cross-fitting (0.350 and 0.570; whole day 0.499 and 0.516; other 18 hours 0.519 and 0.509) and a
first-order version with leverages taken from the fit without the date (roots 0.393 and 0.546; it overstated the single-origin ends by
about a third, as leverages of a fit without the date must). Held-out gain of the update at equal weights: 32% and -9% in the first six
hours. The script of this study uses leverages of the fit with the date and the exact removal, which I have not run. Nothing is known
for other penalties.

**Predictions.**
- S1. With lambda = 0.1 and lambda = 10, the cross-fitted mix without bias for the first six hours lies below 0.45 in SENSE and above
  0.52 in Portugal.
- S2. Over the three penalties, two datasets and three parts of the day (18 combinations), the root of the exact removal of single
  dates lies within 0.03 of the cross-fitted root in at least 15.
- S3. In the first six hours and at equal weights, the cross-fitted bias has the sign of the first-order remainder
  h_ss e_s^2 - h_tt e_t^2 in all six combinations of penalty and dataset.

**Rule for the paper.** The removal version enters Appendix D.4 as a second proposition for ridge regression, with the exact single-date
form and the first-order expression. If S2 fails, the paper says how far the removal of single dates is from five-fold cross-fitting.
For networks nothing is claimed beyond what the paper already reports on the level of error.

## Outcomes of S (29 December, 13:01 UTC)

`ridge_mix.py` ran for lambda = 1, 0.1 and 10 on one core (tables `ridge_mix*.csv`).
- With lambda = 1 the cross-fitted mix without bias is 0.499 (SENSE) and 0.516 (Portugal) over the day, 0.350 and 0.570 for the first
  six hours, 0.519 and 0.509 for the other 18 hours. The removal of single dates gives 0.494 and 0.520, 0.357 and 0.558, 0.514 and 0.514
  (at most 0.012 away), its first-order form at most 0.021 away. At equal weights the update gains 32.1% and loses 9.0% in the first
  six hours and the bias is 3.6 and -1.5%.
- S1, in part. First six hours, cross-fitted: SENSE 0.241 (lambda = 0.1) and 0.461 (lambda = 10), predicted below 0.45, so the second
  fails by 0.011; Portugal 0.534 and 0.602, predicted above 0.52, both hold. The direction holds in all four.
- S2 held. The exact removal of single dates lies within 0.03 of the cross-fitted root in 18 of 18 combinations (largest distance
  0.019). The first-order form is up to 0.041 away.
- S3 held. In the first six hours the cross-fitted bias at equal weights has the sign of h_ss e_s^2 - h_tt e_t^2 in six of six
  combinations (in 17 of all 18; the exception is a bias of -0.06%).
- Not planned, from `factors.csv`: after alternating, the interval of the gap between the two percentage benefits excludes zero in
  two of 24 cases (COVID-19 cases with T0 gamma and TimesFM 3.0, 7.2 and 5.9 points), where that of the bias excludes zero in nine;
  median gap 0.2 points against 9.0 after training at the earlier origin; in the 19 cases with a clear held-out benefit the in-sample
  benefit is a median of 96% of it (78 to 115%), against 52% in the eleven clear cases before. In the nine cases the product of optimism
  and benefit is 41 to 85% of the bias (median 55%).

**Consequence for the paper.** Proposition 2 and Table of the mix by part of the day in Appendix D.4; Section 4.2 says that the mix is
one half only at equal weighted held-out errors; "What is left" in Section 5 reports the gap beside the bias.
