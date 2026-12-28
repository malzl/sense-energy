# Which forecasting errors should share a correction?

We froze Chronos-Bolt Tiny and compared two ways to correct its forecasts of next-day electricity demand at 16:30, 17:00, 20:00 and midnight. Suppose the model underpredicts the 08:00 peak. A correction indexed by forecast lead pools errors the same number of half hours ahead. A correction indexed by time of day pools the 08:00 errors at every issue time. We gave the two regressions the same decoder features and observations.

## Results

The following table compares the gain from including a date in the regression at the assigned issue time with the mean gain at the other three times. For each cell, gain is CRPS after removing the training date minus CRPS with that date included. We scale scores by the mean for the series and multiply by 100. The column headed Later reports mean CRPS on 2,048 later cases in each panel. The assignment used all four times equally.

| Panel | Correction indexed by | Assigned | Other times | Difference | Later |
| --- | --- | ---: | ---: | ---: | ---: |
| SENSE | Lead | 0.626 | 0.145 | 0.480 | 12.046 |
| SENSE | Time of day | 0.562 | 0.250 | 0.312 | 11.481 |
| Portugal | Lead | 0.491 | 0.119 | 0.372 | 8.638 |
| Portugal | Time of day | 0.444 | 0.191 | 0.254 | 8.626 |

The gap fell by 35% in SENSE and 32% in Portugal. Part of this change is mechanical. Every training date contributes a residual for each clock time, whereas some dates cannot supply the shortest and longest leads. [The comparison on common leads](../theory/COMPARATORS.md) reduces the SENSE gain in later CRPS from 4.69% to 1.67%. The [linear experiment](../theory/README.md) instead varies the positions of input observations. These are separate comparisons.

The frozen model scored 12.608 and 8.172. Corrections by time of day improved SENSE forecasts and worsened Portuguese forecasts. In SENSE, weekday and issue time indicators alone achieved 10.846. With the decoder features they achieved 10.525. In Portugal, the respective scores were 8.296 and 8.721. Neither an advantage of internal features alone nor an improvement across both panels follows.

## Design

We used the four-date blocks of the [earlier experiment](../theory/README.md). Each block holds the series and weekday fixed. We randomly permuted the times within each block. This gave 1,612 training days across sites in SENSE and 1,920 across customers in Portugal. In Portugal these examples covered only 24 dates and four weekdays. [A calendar sensitivity analysis](../theory/COMPARATORS.md) spreads the examples across all weekdays. It reduced the deterioration in Portugal without reversing the main result for decoder features.

Each forecast uses the 336 half hours available at 16:30 and any observations since then. We retain the 48 forecasts for the target day at each issue time. From the 256 decoder features, normalised to unit Euclidean norm, we fit ridge regression with penalty one to the error at the nominal median, divided by the standard deviation of the initial 336 readings with a floor of 0.0001. We add the same correction to each decile. We compute CRPS of a discrete forecast after sorting the deciles, with probability 0.15 on the two outer deciles and 0.10 on each remaining decile.

A rank-one inverse update removes one date at a time exactly, conditional on the frozen model and penalty. Explicit refits check the calculation. The results average 12 assignments on training dates and the first four on the same random sample of later dates. We repeated the first four with penalties 0.1 and 10. We also assigned every date to 16:30 in a random 60% of blocks, which gives about 70% early training overall. The [full scores](scores.csv), [cells](cells.csv) and [summary](summary.csv) are exploratory and conditional on these dates.

[Calibration code](../../../../../code/scripts/icml_comparison/followup/alignment/calibration.py) and [summary code](../../../../../code/scripts/icml_comparison/followup/alignment/summarize.py) require the existing local Chronos-Bolt Tiny checkpoint, the project environment and authorised access to the clinical records. Run both with CUDA_VISIBLE_DEVICES empty, using nice -n 15. No individual forecasts or meter readings are included here.
