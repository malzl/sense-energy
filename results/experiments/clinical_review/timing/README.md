# When do the largest imports occur at acute hospitals?

At 11 acute hospitals, the usual weekday peak often occurs before noon. The same description applies less consistently to the days with the highest imports. The timing of these peaks varies with the temperature forecast and with the hospital.

| Share of observed peaks from 08:00 to before noon | June 2023 to May 2025 | June 2025 to 8 May 2026 |
|---|---:|---:|
| Ordinary weekdays | 68.0% | 66.1% |
| All days | 64.1% | 62.0% |
| Highest 10% at each hospital | 71.5% | 70.8% |
| Highest 5% | 70.7% | 68.8% |
| Highest 1% | 67.5% | 55.4% |
| Cold days | 75.2% | 73.1% |
| Hot days | 37.2% | 37.4% |

In the two complete June to May years, the largest observed peak occurred in the morning at 7 and 8 hospitals, respectively. Across the shorter test period it did so at 5. All acute hospital days in the highest 1% were ordinary weekdays. Even so, the difference between acute and other inpatient sites in the share of morning peaks was 11.2 percentage points (95% interval −9.6 to 30.1) in the historical upper 1% and −9.8 points (−32.1 to 7.9) in the test period.

The cold to hot difference in the share of morning peaks was 38.0 points (22.9 to 54.7) and 35.7 points (28.5 to 43.7). Restricting the temperature classification to the relevant hours gives a similar picture. On cold mornings, 74.8% and 74.3% of daily maxima occurred in the morning. On hot afternoons, 52.0% and 47.4% occurred from noon to before 18:00. These comparisons include all complete days.

Cold or hot days accounted for 20.2% of observed acute hospital days in the historical period and 23.0% in the test period. Among the highest 1% of daily peaks the shares rose to 64.7% and 72.8%. Of these selected cold days, 96.6% and 84.9% had a morning maximum. Of the selected hot days, 66.1% and 63.3% had an afternoon maximum. The test period contains only 15 selected cold hospital days across 9 dates and 12 hot hospital days across 7 dates. Season, activity and local generation may also differ between these dates.

## Does the afternoon pattern persist on comparable dates?

We compared each cold morning and hot afternoon with all moderate periods at the same hospital in the same year, month and day of the week. We excluded bank holidays and dates without a match. A moderate period lies between the historical 10th and 90th percentiles for the same hours. Within each hospital, we weighted the comparisons by the number of dates with an extreme forecast. This allows each hospital to serve as its own comparison at a similar time of year.

| Share of daily peaks within the indicated hours | Moderate | Extreme | Difference in percentage points (95% interval) | Hospitals with an increase |
|---|---:|---:|---:|---:|
| Cold morning, history | 72.5% | 75.6% | 3.1 (−3.4 to 10.0) | 7/11 |
| Cold morning, test | 72.7% | 77.9% | 5.2 (−6.2 to 20.9) | 5/11 |
| Hot afternoon, history | 25.6% | 52.0% | 26.4 (19.2 to 36.6) | 11/11 |
| Hot afternoon, test | 23.6% | 46.8% | 23.2 (7.5 to 39.5) | 10/11 |

An afternoon maximum was about twice as common on hot afternoons as on comparable moderate afternoons. The historical comparison covers 715 of 724 eligible hot afternoons and the test comparison covers 373 of 433. The intervals combine trust resampling with 3,998 draws of shared 14-day block weights and recompute each comparison. Classification by daily mean temperature gives differences of 23.7 (14.2 to 34.7) and 26.1 (12.1 to 41.6) points. These exploratory estimates cannot separate temperature from unmeasured changes in activity or local generation on the same dates.

## How stable is the weekday comparison?

On ordinary weekdays, the historical difference between 11 acute hospitals and 26 other inpatient sites was 21.6 points (95% interval 6.9 to 33.0 across trusts, 5.1 to 36.4 across sites). It ranged from 18.8 to 27.1 after exclusion of each acute hospital and from 16.2 to 24.4 after exclusion of each trust. The corresponding test period estimate was 22.6 points (4.8 to 33.9 across trusts). A further check which accounts for variation across dates and trusts gave intervals of 6.3 to 33.4 and 4.1 to 34.9 points.

The 2023/24 Estates Returns Information Collection (ERIC) lists combined heat and power (CHP) units at eight acute hospitals. Their morning share in the highest 1% was 55.3%, compared with 100% among the remaining three. In the test period the shares were 46.1% and 80.4%. Annual returns cannot establish which units ran at the time of a peak. The separate financial year analysis uses positive reported output from CHP or from CHP and solar combined. A zero CHP count does not establish that the site has no local generation.

## Coverage, definitions and uncertainty

The inputs are the existing half-hourly import panel, NHS ERIC site returns and archived ECMWF temperature forecasts. Each eligible day has 48 observed readings after meter quality checks. We omit days when the clocks change. The analysis includes 7,482 of 7,997 possible acute hospital days historically and 3,371 of 3,740 in the test period. It does not impose the additional history requirement for forecast evaluation. Ordinary weekdays exclude weekends and bank holidays. A cold or hot day has a forecast mean temperature below or above the local historical 10th or 90th percentile. We apply the same procedure to means for 08:00 to 12:00 and 12:00 to 18:00.

We rank days by the maximum half-hourly import at each site in each period. We retain the exact fraction of eligible days, assign fractional weight at the cutoff and divide equal maxima within a day equally among the tied half-hours. We then average site percentages with equal weight. Conditional shares among selected cold or hot days use equal site weights before the restriction. In the highest 1%, 81 and 40 acute hospital days receive positive weight, equivalent to 74.82 and 33.71 days, respectively.

The intervals are pointwise percentiles from 19,999 draws of the 15 inpatient trusts with replacement. Seven trusts have acute hospitals and nine have other inpatient sites. One trust contributes to both groups and remains intact. We omit a draw if a required group is absent. Separate draws sample sites within the two groups. A further 3,999 draws apply random exponential weights to 14-day calendar blocks shared across sites and repeat the rankings. Each interval describes variation within a small sample of trusts.

If every omitted hospital day could peak at any time and reach any magnitude, the ordinary weekday difference still lies between 15.3 and 27.3 points historically and 12.1 and 30.8 points in the test period. The corresponding outer bounds on the **acute share** in the highest 1% span 21.0% to 97.5% and 24.1% to 86.6%. At least the required number of days minus the number missing must come from the largest observed days. We allow all remaining places to fall inside or outside the morning. These are conservative limits. With a 90% completeness requirement the acute share in the highest 1% rises to 80.8% and 64.0% among nine and eight hospitals. Assigning full weight to the last selected day gives 68.3% and 57.6% across all eleven hospitals.

## Files and reproduction

Run the following commands from the repository root with the project environment and local data.

```sh
.venv/bin/python results/experiments/clinical_review/timing/peak_timing.py
.venv/bin/python results/experiments/clinical_review/timing/plot.py
```

In `timing.pdf`, panels a and b use the same anonymous hospital order. Panel a compares weekday morning shares, panel b shows the historical cold and hot day shares and panel c shows mean shares across hospitals with trust intervals. The maximum in panel c refers to the largest observation across each entire period.

- `acute_profiles.csv` lists the 11 hospitals by historical weekday morning share, without hospital names, geographic codes or import volumes.
- `peak_timing.csv` includes the annual analyses, all site types, peak size groups, calendar subsets, temperature subsets and counts.
- `acute_weather_within_tail.csv` gives the timing conditional on weather within each selected group of peaks.
- `weather_matched.csv` includes the calendar comparisons. In `weather_matched.pdf`, panel a shows the two percentages and panel b the paired difference with intervals across trusts and calendar blocks.
- `reported_generation.csv` aligns the two annual returns with the corresponding financial years and suppresses groups smaller than two.
- `uncertainty.csv`, `block_checks.csv` and `leave_one_out.csv` report uncertainty across trusts, sites and dates and exclusions in turn.
- `sensitivity.csv` varies the treatment of ties, zeros, isolated peaks, cutoff rounding and completeness. `missing_bounds.csv` allows unrestricted missing peaks.
