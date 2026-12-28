# Confirmation on a model and two datasets that had not been used

Written on 22 December 2026, 17:00 UTC, before TimesFM 2.5 had been trained or scored on any data in
this project and before any model had been fine-tuned on these two datasets for the paper. Earlier work
in this folder had scored a pretrained Chronos-Bolt model on M_DENSE and pretrained models on GFC12.
Known when this was written: all results of the paper, the ridge comparison, and the first of four
repetitions of study A in PROTOCOL.md. All outcomes below are reported whatever they show.

## Model and data

- TimesFM 2.5 (231 million parameters, revision 1d952420), patches of 32 steps, 128 output steps.
- M_DENSE: hourly traffic at 30 sensors in Madrid. Fine-tuning days 9 to 364 of 2018, later period 2019
  from day 374 on.
- GFC12: hourly electricity load in 11 zones. The first 365 days of the series for fine-tuning in the
  same way, the following 365 days as later period.
- Target: the 24 hours of a day. Earlier origin 16:00 on the previous day, update at midnight, 8 readings
  later. Every forecast reads the last 168 readings before its origin.
- Only days whose 168 + 24 + 48 surrounding readings are complete.

## Training

- Every eligible day. Calendar blocks of 28 days in five groups, one held out per fit. Training days are
  at least 11 days from every held-out day, so that no reading is shared, also at the earliest origin
  scored. Four repetitions with new groups and seeds.
- AdamW, batch 128, constant rate 1e-5, no weight decay, gradient norm clipped at 1, 8 passes, scored
  after 1, 2, 4 and 8. Loss: mean quantile loss of nine deciles over the target day, divided by the
  standard deviation of the history. No checkpoint selection.
- Arms: origin fixed at 16:00; fixed at midnight; drawn from the nine hours between 16:00 and midnight at
  each presentation.

## Outcomes

Scores, scaling and intervals as in the paper: CRPS of nine deciles, series and 14-day periods weighted
at random, repetitions resampled. Gap: held-out minus in-sample benefit of the midnight update, on the
same days. Primary, after 8 passes and in both datasets:

- C1. Trained at 16:00, the gap is positive with a 95% interval above zero.
- C2. Trained at midnight, it is negative with an interval below zero.
- C3. Trained at random origins, its absolute value is less than half of that in C1.

Secondary:

- C4. Trained at 16:00, the gap is larger after 8 passes than after 1.
- C5. Kink: with hourly origins from 15:00 to midnight, the in-sample loss of the model trained at 16:00
  has its largest second difference at 16:00. For random origins it does not stand out there.
- C6. Patches: for the model trained at 16:00, optimism at an origin 32 hours earlier exceeds the mean of
  the optimism 28 and 36 hours earlier. The daily cycle alone would make it fall smoothly between them.

## Changes


- 22 December, 17:13 UTC, before the first fit. The heading gives 17:00 UTC as the time of writing. The file
  was saved at 16:53:57 UTC (sha256 9b773490890be796f3417756d6b392d3f5f9f47261c19fa49beec4275f68cb91 without
  this section). Nothing else changed.
- 22 December, 17:34 UTC, still before the first fit. Zones 2, 3, 6 and 7 of GFC12 carry the same series up to
  scale (correlation above 0.999), so its 11 zones hold eight distinct series. The primary analysis stays as
  fixed above, with 11 zones. A sensitivity analysis gives the four zones a common weight in the intervals.
- 22 December, 19:27 UTC, still before the first fit on either dataset. The smoke test on synthetic series stopped
  because its 111 days left one of the five groups without a date. It now uses 281 days. The code, data and settings
  of the study are unchanged.
- 22 December, 21:39 UTC. The run moved to the other card of the same type after 33 of 120 fits, all on M_DENSE.
  Only the run log (sizes and times) had been read. No loss of any fit had been looked at.

## Results

Added on 22 December, 23:25 UTC, after all 120 fits. Gaps in percentage points, 95% intervals in brackets.

| | M_DENSE | GFC12 | Outcome |
| --- | --- | --- | --- |
| C1, trained at 16:00, 8 passes | 47.2 [36.4, 60.3] | 146.2 [89.4, 218.3] | held |
| C2, trained at midnight, 8 passes | -21.7 [-27.2, -16.7] | -51.4 [-59.0, -43.3] | held |
| C3, random origins, 8 passes | 1.1 [-0.9, 3.2] | 8.3 [5.4, 11.2] | held |
| C4, growth from 1 to 8 passes | 37.3 [28.8, 47.1] | 131.3 [79.2, 197.1] | held |
| C5, largest second difference at 16:00, trained there | 35.5% | 54.0% | held |
| C5, does not stand out for random origins | 4.6%, the largest | 4.2%, the largest | failed |
| C6, optimism 32 hours earlier above its neighbours | 0.41 [0.22, 0.65] | 0.42 [0.25, 0.63] | held |

- C5. The first version of `confirm_report.py` checked only the first sentence. With random origins the second
  difference at 16:00 was 13% and 8% of the one after training at 16:00, but still the largest. The origin at 15:00
  lies outside of the range used in training, which had not been considered when the outcome was written.
- With one common weight for the four equal zones, C1 is 146.2 [83.0, 232.2], C2 -51.4 [-59.9, -41.9] and the gap
  for random origins 8.3 [5.0, 11.5].
- Not planned: zones 2, 3, 6 and 7 of GFC12 carry the same series up to scale, so every pass shows the model their
  targets four times. Trained at 16:00, their gap was 32.1 after one pass and 331.6 after eight. In the other seven
  zones it was 9.5 [6.1, 13.2] and 112.6 [65.7, 165.2], after training at midnight -46.6 [-53.9, -38.5] and with
  random origins 7.1 [3.9, 10.0]. The three primary outcomes hold there as well.
- Eight passes were fixed in advance and are more than validation would have chosen. Trained at 16:00, the held-out
  CRPS at 16:00 was lowest after 4 passes in M_DENSE and after 1 in GFC12. The gap was then 25.8 [19.0, 33.7] and
  14.9 [9.6, 22.0].

- Correction, 23 December, 09:00 UTC. Only zones 2, 3 and 7 are the same series up to scale (equal to within 0.001%). Zone 6
  follows them closely, with a correlation of 0.9995 and a median difference of 0.6% (at most 4.5%), and is not a copy. No
  estimate changes, because the split above sets all four zones aside.

## Follow-up: model or data?

Written on 22 December, 23:25 UTC, after the results above and before any of its fits. Not part of the plan.

After one pass the gaps were 10.0 and 14.9 points. In the eight-dataset study the medians after one pass were 0.4
(Chronos-Bolt Tiny), 1.1 (TimesFM 3.0) and 1.3 (T0 gamma), and those two models are larger than TimesFM 2.5. Either
the model or the data must differ, so `crossed.py` exchanges them.

- Chronos-Bolt Tiny on M_DENSE and GFC12 with the data, folds, seeds, batches and passes of this file, trained at
  16:00 only, four repetitions.
- TimesFM 2.5 on SENSE and Portugal with the windows of the main text (336 half hours, update 15 readings later),
  trained at 16:30 only on a quarter and a sixteenth of the days, one repetition of five folds, 1 to 8 passes. Days,
  folds and scored days are those of study B in PROTOCOL.md.

If the model is responsible, TimesFM 2.5 has gaps far above 1 point after one pass on the electricity data, and
Chronos-Bolt Tiny does not on the new data. If the data are responsible, the opposite holds. No direction is predicted.

### Results (23 December, 04:20 UTC)

In-sample gap after 1, 2, 4 and 8 passes, 95% intervals after one and eight:

| Data | Chronos-Bolt Tiny | TimesFM 2.5 |
| --- | --- | --- |
| Madrid traffic | 2.4 [1.5, 3.6], 4.3, 6.6, 9.8 [6.8, 13.5] | 10.0 [6.8, 13.9], 15.8, 25.8, 47.2 [36.4, 60.3] |
| Load in 11 zones | 2.2 [1.5, 3.1], 3.6, 5.7, 10.6 [7.1, 14.2] | 14.9 [9.6, 22.0], 32.0, 68.6, 146.2 [89.4, 218.3] |
| SENSE, a quarter of the days | 0.6 [0.2, 1.1], 1.2, 2.3, 4.3 [2.9, 6.7] | 3.8 [2.5, 5.5], 8.2, 21.2, 59.9 [47.2, 77.9] |
| Portugal, a quarter of the days | 0.8 [0.4, 1.2], 1.4, 2.3, 4.2 [2.7, 7.5] | 4.7 [2.9, 7.6], 10.1, 22.4, 51.8 [39.2, 71.1] |

Both matter, the model more. On the same data TimesFM 2.5 has a gap four to seven times that of Chronos-Bolt Tiny
after one pass and five to fourteen times after eight. After one pass both models have a gap two to four times as wide
on the new data as on the electricity data. TimesFM 2.5 learns more per pass: after the first, optimism at the training
origin is 13, 19, 5 and 6% of the held-out loss, against 4, 3, 1 and 2%. Its number of parameters (231 million) does
not explain this, because TimesFM 3.0 (331) and T0 gamma (256) had gaps of 1.5 to 2.7 points after one pass on SENSE
and Portugal. With a sixteenth of the days its gaps were 3.8 and 5.4 points after one pass and 42.1 and 42.6 after
eight. The values were recomputed from the saved losses with a separate script and agree.

`confirm_report.py` also writes, since 23 December, optimism at the early origin as a share of the held-out loss
(`share_early`) and the share of it left at the late origin (`kept_late`). All earlier rows are unchanged.

Note, 23 December, 14:13 UTC. The remark above that validation would have chosen fewer than eight passes used the held-out loss at
16:00 alone (four passes for M_DENSE and one for GFC12). The other studies choose by the mean loss over both origins. By that rule
one pass is best among 1, 2, 4 and 8 in both datasets, with a bias of 7.6% [5.3, 10.3] and 15.3% [10.2, 21.3]. The paper now quotes
these in the main text. Both rules are read off the held-out days themselves, and neither was part of the plan.
