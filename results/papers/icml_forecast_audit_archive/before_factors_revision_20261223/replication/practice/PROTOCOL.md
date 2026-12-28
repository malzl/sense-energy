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
