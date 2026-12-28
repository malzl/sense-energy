# Updating hospital import forecasts

These are retrospective simulations for a statistical model of half-hourly electricity imports at the 77 sites in the v2 panel. They assume that the most recent complete reading is available at the time of issue. Reporting delays and the cost of refreshing a forecast are unknown. The results describe this model and these sites.

## What changed when forecasts were updated?

At each half-hour decision we took the latest forecast from each schedule for exactly the same site and future half-hour. For decisions covering the next 24 hours, half-hourly refresh reduced CRPS by 7.09% relative to daily refresh. Hourly refresh yielded a 6.61% reduction. The next interval showed the largest gain. Over the first six hours, the relative reduction for half-hourly refresh was 19.67%. It fell to 1.87% on day two and 0.50% on day three. From day four the pointwise intervals for this comparison included zero.

| Refresh interval | First-day CRPS | First-day MAE | 80% coverage | Mean issue-to-target time |
|---|---:|---:|---:|---:|
| 30 minutes | 12.50 | 15.45 | 81.02% | 12.23 h |
| 1 hour | 12.56 | 15.53 | 81.04% | 12.48 h |
| 3 hours | 12.75 | 15.75 | 81.05% | 13.48 h |
| 6 hours | 12.93 | 15.95 | 81.05% | 14.98 h |
| 12 hours | 13.16 | 16.17 | 81.07% | 17.98 h |
| 24 hours | 13.45 | 16.51 | 80.77% | 23.96 h |

CRPS and MAE are percentages of each site's fixed mean import, averaged over sites. First day means target intervals ending 0.5 to 24 h after the decision. There were 56,918,610 overlapping site–decision–target combinations per schedule for this comparison. The reduction in normalized CRPS from daily to half-hourly refresh was 0.954 percentage points with a 95% paired calendar-block interval of 0.875 to 1.041.

## Two time scales

- **Forecast age** measures the time from the actual issue to the end of the target interval. A new forecast at 16:30 uses data up to and including the 16:00–16:30 reading. It covers the interval 16:30–17:00 at 0.5 h and ends at 16:30 seven days later at 168 h. The 16:30 tables show skill against this time scale. There is no bridge to midnight. The time of day changes with lead, which can create a daily cycle in error and coverage.
- **Decision lead** measures the time from a decision to the end of its target interval. The requested forecast may already be hours old. The six schedules repeat every 1, 2, 6, 12, 24 or 48 half-hour slots and coincide at 16:30 Europe/London. For a decision at slot d, the latest scheduled issue is d minus the remainder of (d − 33) divided by the refresh interval in slots. Slot zero is midnight. We require sufficient history at all six scheduled issues and score only pairs available to all six. If the scheduled forecast is unavailable, the pair is dropped for every policy.
- All 48 decision times have support from the forecast horizon through **144.5 h**. At 145 h only 47 can be used, dropping to a single time at 168 h. Then only a 16:30 decision can use the daily forecast, so all schedules necessarily have equal scores. Day seven changes the mix of target times. Use the fresh 16:30 series to describe performance at long elapsed leads and the matched series to compare schedules within a given decision lead.

For fresh 16:30 issues, normalized CRPS was 12.67 in the first 24 h, 14.01 on day two and 14.65 on day seven. Overall coverage on the first day was 80.05%, but fell to 72.94% for the first 16:30–17:00 interval. Calibration pooled over issue times can miss local variation.

## Model, sample and timing

1. The input is the fixed v2 panel. A target needs original, non-estimated, screened readings at all constituent meters. The existing model histories fill gaps using up to two prior half-hours, then the corresponding reading a week earlier, then forward fill, then zero before the first observation. All issues require at least 269 original readings in the previous 336 and at least one in the previous 48. A forecast path touching a clock-change date is excluded so elapsed and local half-hours agree. The earlier history continues to use the panel's local weekly convention.
2. The reference profile at the target is the median of the four preceding values at that weekday and time. Even at 168 h the most recent of those intervals ends by the issue. For each site and elapsed lead, a regression through the origin predicts the deviation from that profile from the latest completed interval's own deviation. The slope is constrained to [0, 1] and fitted on 1 June 2023 to 31 December 2024. The slopes vary by lead and may rise at daily intervals.
3. Each site and elapsed lead has a separate empirical distribution of forecast errors from 1 January to 31 May 2025, pooling times of day. Issues and targets stay inside the corresponding fitting or calibration window. The minimum archive has 1,393 errors. At test time we add **every** archived error to the revised forecast and floor each member at zero. Coefficients and calibration stay fixed across all schedules. No weather or other covariates enter.
4. Both issue and target must fall between 1 June 2025 and 8 May 2026 inclusive. An issue may read the earlier history. This start makes all v2 panel screens available before forecasting. Among 1,222,696 original site half-hours and 336 decision leads, the matched experiment retains 361,192,004 combinations per policy. The same observations recur across nearby decisions. They are dependent. Fresh 16:30 forecasts have their own eligibility and cover 8,115,685 site–issue–target combinations.

## Scoring and files

- CRPS is the mean absolute deviation of the empirical members from the observation minus half the mean pairwise absolute difference, including self-pairs. The implementation uses sorted prefix sums for exact evaluation. MAE and signed bias use the empirical median. Positive bias indicates overprediction. Coverage includes both endpoints of the central 80% interval. Quantiles use the inverse empirical CDF.
- The normalized columns use each site's mean loss divided by its fixed v2 training mean import, then average the 77 percentages. Coverage, mean age and raw kWh columns pool eligible pairs. Positive gains are daily-refresh loss minus the comparator's loss. The 95% intervals are 2.5th and 97.5th percentiles from 3,999 paired draws of non-overlapping 14-day target-date blocks, including the final short block. The same blocks apply to every site and policy. Draws omitting an entire site are excluded. Intervals describe time variation conditional on the fitted models and fixed cohort, with no adjustment for multiple comparisons.
- `baseline_refresh_leads.csv` and `baseline_refresh_bands.csv` report matched scores by decision lead and bands. `baseline_fresh_1630_leads.csv` and `baseline_fresh_1630_bands.csv` report elapsed leads from newly issued daily forecasts. `full_phase_support` uses steps 1–289. Bands overlap and must not be added.
- `baseline_support.csv` counts exclusions in order of application, starting with original observations at every lead. These are the daily forecast horizon limit, the start of the issue window, clock-change dates and insufficient issue history. The file also summarizes the fit and calibration sample sizes and the slopes by elapsed lead.

Run from the repository root with the v2 panel, roster and day-one eligibility table present.

```bash
NUMBA_THREADING_LAYER=omp NUMBA_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B code/scripts/hospital_profiles/cadence_baseline.py
```

The script checks its numerical scores against direct pairwise calculations, verifies issue eligibility against the v2 day-one table and rebuilds sample forecasts on a separate schedule grid with explicit ensemble members. The 168 h matched scores must equal the corresponding fresh scores at every site and in every block.
