# Identifying an archived day from a wind power forecast

The predicted changes in mean power from TimesFM 2.5 identified the correct day in 19 of 21 forecasts when each half-hour mean occupied three input positions. The same model identified no days with one position per mean. When we replaced the last 48 hours with an identical segment for every date, the forecast with three positions still placed the true day among the first five candidates in 15 of 21 cases. There were 217–219 candidate days per forecast. This analysis measures how closely a forecast follows a particular historical episode. It cannot determine which records entered pretraining.

## What we compared

We used the [SDWPF wind farm](https://www.nature.com/articles/s41597-024-03427-5) as recorded in the [public benchmark archive](https://huggingface.co/datasets/autogluon/fev_datasets/tree/d3e7e720f4158eab03ebcb021f1cce779cd92acc/kdd_cup_2022). Each forecast used the previous 16 days of active power at one turbine to predict two days. The two released models received each of the 134 series separately, without timestamps, weather or turbine identifiers. The first 11 origins were 18 days apart. Their histories and forecast periods did not overlap. The final ten successive 48-hour periods used the benchmark half-hour origins. Their forecast intervals were disjoint, but their histories overlapped.

Direct used half-hour means. Repeated copied each mean three times. Original used the ten-minute readings. We carried the latest available value forward in each history and used zero before the first observation. For the two forecasts at ten-minute resolution, we averaged the three predicted medians in each half hour. A second set of forecasts replaced the latest part of each history with the same earlier segment for that turbine, which ended immediately before 9 January at 23:30 on the archived clock. The replacement segment predates all forecast histories. Its duration varied from 12 to 192 hours. With 48 hours replaced, the second forecast day occurred 72–96 hours after the last observation from the original history.

## How we matched dates

For each forecast we calculated the mean predicted power across turbines at each half hour of the second day and took the 47 successive differences. We compared this vector to the corresponding changes in observed mean power for each archived day by Pearson correlation. A unique maximum at the true date counted as a match. Differences reduce the contribution of the daily level and slow changes in power. Pearson correlation also removes the average change and a positive scale factor. It does not remove all seasonal or weather information.

All candidate days began at 23:30 in file time. We excluded the eight days available for replacement, all 16 days of the original history, the first forecast day and any candidate without an observed farm mean at every step. The archive supplies a half-hour mean when at least one ten-minute reading is available. The primary comparison used those means for all available turbines. The candidate library includes other dates later in the archive and is used only after inference. The candidate dates vary by query. We weighted each query equally. The tables count matches out of 21 except where indicated.

| Model | Input | Hours replaced | Mean correlation | Rank 1 | Median rank |
|---|---|---:|---:|---:|---:|
| TimesFM 2.5 | Direct | 0 | −0.002 | 0 | 140 |
| TimesFM 2.5 | Repeated | 0 | 0.762 | 19 | 1 |
| TimesFM 2.5 | Original | 0 | 0.781 | 19 | 1 |
| TimesFM 2.5 | Direct | 48 | 0.041 | 0 | 104 |
| TimesFM 2.5 | Repeated | 48 | 0.420 | 5 | 4 |
| TimesFM 2.5 | Original | 48 | 0.452 | 7 | 3 |
| TimesFM 3 | Direct | 0 | 0.013 | 0 | 113 |
| TimesFM 3 | Repeated | 0 | 0.030 | 0 | 102 |
| TimesFM 3 | Original | 0 | 0.023 | 0 | 98 |
| TimesFM 3 | Direct | 48 | 0.054 | 0 | 109 |
| TimesFM 3 | Repeated | 48 | 0.045 | 0 | 93 |
| TimesFM 3 | Original | 48 | 0.030 | 0 | 104 |

For TimesFM 2.5 with Repeated, the intact forecast matched 10 of the 11 earlier days and 9 of the 10 later days. With 48 hours replaced these counts fell to 4 and 1. The next table assesses whether the signal follows the wind farm as a whole. We split the turbines at random into two sets of 67 with NumPy seed 411172. We compared the forecast mean in one half with observations in the other, reversed the roles and averaged the two correlations for each candidate. The final column replaces observed power with observed wind speed in the opposite half. The models still received power alone.

| Hours replaced | Rank 1, all turbines | Rank 1–5, all turbines | Rank 1, disjoint turbines | Rank 1, disjoint wind speed |
|---:|---:|---:|---:|---:|
| 0 | 19 | 20 | 20 | 14 |
| 12 | 15 | 19 | 15 | 13 |
| 48 | 5 | 15 | 6 | 3 |
| 96 | 3 | 6 | 3 | 2 |
| 192 | 0 | 0 | 0 | 0 |

## Checks and interpretation

**Missing observations.** We repeated the comparison after excluding turbine intervals without three observed readings. We retained candidates with at least 45 available changes and compared each forecast on the same positions as that candidate. The correct day ranked first in 19 cases with the intact history and six after 48 hours of replacement. One query required omission of two changes because no turbine had all three readings for one half hour.

**Shared variation.** After subtracting the instantaneous farm means separately from the forecasts and observations, the mean correlation of changes at the same turbine was 0.285 for TimesFM 2.5 with Repeated and 0.048 after 48 hours of replacement. We calculated these correlations over turbines with complete half-hour records for that day, then averaged across days. Matching across disjoint sets of turbines preserved much of the signal. These results support a contribution from variation shared across turbines. They do not establish that the model reproduces an individual sensor record.

**Timing and seasonality.** With intact inputs and disjoint turbines, 20 of the 21 dates ranked first when we restricted candidates to the same weekday. In 20 comparisons the true alignment also beat all 46 nonzero circular shifts of the 47 observed changes. Under 48 hours of replacement these counts fell to 11 and 8. Predicting with the power profiles recorded 4, 7 or 14 days earlier yielded zero exact matches in the disjoint turbine comparison. A historical analogue based on the closest available 48-hour profile also yielded zero. These controls do not establish an upper limit for a forecaster without prior exposure to the archive.

**Electricity comparison.** Across five public electricity panels, each query had 52 earlier candidate weeks plus the correct week. Each week began at the same hour and weekday. We subtracted a historical mean for each series, weekday and three-hour slot from forecasts and targets and ranked the 47 changes on days 2–7. The historical mean used 26 earlier weeks disjoint from the 52 alternatives, the fixed replacement period and every forecast history. Of 570 series-weeks, TimesFM 2.5 and TimesFM 3 with Repeated identified 78 and 76 intact, respectively, and 57 each after 48 hours of replacement. A two-week lag alone identified 61. The archive includes long-term trends and repeated seasonal patterns. The reciprocal of the number of candidate dates is a poor practical baseline here.

**Limits of identification.** If the true candidate label were uniformly distributed conditional on the forecast and unordered set of candidate profiles, at most one label could be the unique best match and its probability would be at most one divided by the set size. This conditional uniformity is not guaranteed. Past observations can predict seasonal changes and common weather events. Some forecast histories overlap. We therefore do not assign binomial probabilities to the matches or interpret them as evidence of exact training membership. The task was chosen after inspection of benchmark performance. [Meyer et al.](https://arxiv.org/abs/2510.13654) discuss shared shocks across contemporaneous series. [Yang et al.](https://arxiv.org/abs/2611.35071) distinguish direct and indirect exposure with known training records. [Han et al.](https://arxiv.org/abs/2612.00890) use randomized marks before release to identify training exposure. The present analysis has no comparable random assignment of access to the wind records.

## Reanalysis

Run `python review.py` with Python 3 and NumPy from the extracted archive. This reproduces the tables from aggregate statistics and checks sample sizes. The underlying scripts and input conventions appear in `source/`. The archive contains no turbine identifiers, private data, individual forecasts or raw trajectories. Model inference and reconstruction of the candidate correlations require the original public archive and weights.
