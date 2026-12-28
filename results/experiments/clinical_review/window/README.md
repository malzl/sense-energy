# Choosing four hours to monitor the next daily peak

At 16:30 local time a hospital selects one continuous four-hour period for the following calendar day. The objective is to include the half hour of the largest electricity import. This retrospective comparison assigns equal value to every correctly selected peak, regardless of magnitude. It assesses timing only. It cannot determine whether any intervention would reduce demand, costs or the maximum import.

## Results across 11 acute hospitals in seven NHS trusts

The table gives the percentage of daily peaks within the selected period, averaged equally across hospitals. Each method uses the same dates at each hospital. The earlier forecasts cover 3,288 daily records on 333 dates from 30 June 2024 to 30 May 2025. The test forecasts cover 3,043 records on 311 dates from 30 June 2025 to 8 May 2026.

| Choice of four hours | Earlier (%) | Test (%) | Test gain from issued temperature forecast, percentage points (95% interval) |
|---|---:|---:|---:|
| 08:00 to noon | 65.42 | 63.41 | 12.35 (4.88 to 19.48) |
| Fixed for each hospital | 72.83 | 68.84 | 6.92 (1.14 to 15.58) |
| Fixed for each hospital and day of week | 74.37 | 68.80 | 6.96 (1.47 to 15.04) |
| Previous four matching weekdays | 68.86 | 65.87 | 9.90 (6.49 to 13.30) |
| Previous 28 complete forecast dates | 73.39 | 70.45 | 5.32 (1.68 to 10.23) |
| Chronos-3 Large with calendar | 74.71 | 72.93 | 2.83 (1.11 to 4.65) |
| Calendar and typical temperatures | 75.51 | 73.73 | 2.04 (0.40 to 3.97) |
| Calendar and issued temperature forecasts | 77.06 | 75.76 | — |

The gain over a fixed hospital schedule was 4.23 points (0.62 to 10.03) in the earlier year and 6.92 points (1.14 to 15.58) in test. The forecast improved on the fixed schedule at nine and seven of the 11 hospitals, respectively. Relative to the same model with the calendar, the gains were 2.35 points (0.60 to 4.50) and 2.83 points (1.11 to 4.65).

### Weather and high imports

| Four-hour choice | Earlier hot afternoons | Test hot afternoons | Earlier high peaks | Test high peaks |
|---|---:|---:|---:|---:|
| Daily records / distinct dates | 225 / 41 | 297 / 53 | 462 / 203 | 206 / 127 |
| Hospitals / 14-day blocks | 11 / 9 | 11 / 6 | 11 / 24 | 10 / 23 |
| Fixed hospital schedule (%) | 43.42 | 40.18 | 82.39 | 79.72 |
| Calendar (%) | 51.14 | 53.22 | 81.05 | 77.47 |
| Calendar and issued forecasts (%) | 62.77 | 64.34 | 81.58 | 79.57 |
| Gain over fixed schedule, points | 19.35 | 24.16 | −0.81 | −0.14 |
| 95% interval | 5.62 to 35.29 | 7.94 to 41.40 | −9.44 to 7.53 | −10.97 to 15.22 |

On days with a forecast hot afternoon, issued temperature improved on the calendar by 11.63 points (3.31 to 19.90) and 11.12 points (3.33 to 21.20). Each rule could select any time of day. The samples share few distinct weather episodes. On cold mornings in test, 81.33% of peaks fell within the selected period, compared with 82.27% for the calendar alone (difference −0.94 points, −5.88 to 2.17).

The highest imports provide no clear evidence of an advantage over a fixed schedule. Among test days above the historical 90th percentile of each hospital, one hospital contributed no records and the other ten contributed between 1 and 64 records each. Weighting individual records equally changes the gain to 10.66 points (−8.11 to 31.40) in test and 2.20 points (−5.04 to 10.52) in the earlier period. The size of a realised peak becomes known only after the day ends. It serves solely to assess the decisions already made.

## Method and checks

1. Reconstruct the time distribution from each of the 28 profiles in the archived peak analysis. Each profile receives equal probability and splits this probability equally between tied maxima. Error ranks and recent peak histories require complete dates that ended before 16:30 on the preceding day. The latest possible donor is two calendar days before the target.
2. Fit the fixed schedule to every complete day from 7 December 2022 through 31 May before each June forecast period, excluding clock changes. The earlier period has 405 to 539 such days per hospital and the test period has 641 to 901. Select the hospital window with the highest historical share of peaks. The weekly schedule repeats this separately by day of week. Additional comparisons fit separate windows by month or one fixed window to earlier high days only.
3. Sum predicted probabilities over each of 41 possible windows of eight consecutive half hours within the target day. Select one maximiser. If several starts tie within numerical tolerance, the reported success is the expected value for a uniform choice among them. For the fixed schedule this averages over possible tie choices made once at estimation. An observed tie contributes the fraction of tied half hours in the chosen window. Earliest and latest choices provide deterministic checks.
4. Calculate each difference on the same records, average within hospital and then across hospitals. For each of 3,999 paired draws, apply independent exponential weights to 14-day calendar blocks shared across hospitals and to whole trusts. Renormalise dates within hospital and then the weights across hospitals. Report the 2.5th and 97.5th percentiles. These exploratory intervals condition on the fitted schedules, forecasts and thresholds.
5. The threshold for high peaks is the empirical 90th percentile of observed daily maxima in the same complete historical days as the fixed schedule. For a hot afternoon the forecast mean from noon to 18:00 exceeds the local 90th percentile. For a cold morning the forecast mean from 08:00 to noon falls below the local 10th percentile. Weather thresholds use June 2023 to May before each period, as in the time CRPS analysis.

The issued forecast had multiple optimal windows on 1,943 of the 3,043 test records. Earliest and latest choices gave gains over the fixed schedule of 7.11 and 6.33 points in test and 4.35 and 3.61 points earlier. The earlier interval for the latest choice included zero. Restricting the choice to two hours gave gains of 4.50 points (0.27 to 9.35) and 8.49 points (1.01 to 19.36) for the earlier and test periods. For six hours these gains were 3.77 points (0.46 to 9.01) and 4.47 points (−0.60 to 13.01).

## Reproduction

Run `.venv/bin/python -B results/experiments/clinical_review/window/decision.py` from the repository root. The program writes only aggregated outputs. The historical hospital and threshold comparisons use the existing retrospective study cohort and cleaned meter archive. The earlier year overlaps site selection.

- `capture.csv` gives success rates, support, pointwise intervals, pooled rates and tie counts.
- `pairs.csv` gives the issued forecast minus each comparison in percentage points, paired intervals, and exclusions of each calendar block and trust. A block can be omitted only if each included hospital retains at least one observation.
- `checks.csv` verifies the reconstructed time distributions against the archived CRPS means to within 1e-12 hours. The code also checks every four-hour choice against a separate enumeration of the 41 starts.
- `start_times.csv` describes the distribution of selected start times across all dates. In the two- and six-hour checks, the common clock window remains centred on 10:00.
