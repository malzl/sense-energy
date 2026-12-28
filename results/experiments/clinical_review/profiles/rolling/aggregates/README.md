# Can we forecast a hospital’s peak, minimum and energy use directly?

[Filterable workbook](experiment_matrix.xlsx) · [Experiment rows](matrix.csv) · [Targets](targets.csv) · [Time windows](windows.csv) · [Eligible cases](support.csv) · [Cases by issue time](by_issue.csv)

**Study plan for individual sites and meters.** Begin with the next complete day at 16:30. Ask which method best predicts each quantity, whether the same method works for all three and whether weather improves the forecast beyond the usual seasonal pattern. Evaluate the exact seven days from issue separately. The [existing queue](../fresh_progress.csv) supplies some inputs to this study. Its progress columns refer to half-hour forecasts. The tables here describe the design and available observations.

The [earlier pilot](../../native/README.md) motivates a specific comparison. On 2,924 complete site-days, next-day peak CRPS was 12.96% for direct Chronos-3 Large and 14.30% when it forecast a daily series of maxima. The gap almost disappeared by day seven. That pilot sampled 42 issues and gave the direct model more recent readings. Repeat on the full schedule and add an equal-cutoff comparison before drawing a conclusion.

## What to forecast

The [Chronos-3 API](https://amazon-science.github.io/chronos-forecasting/latest/chronos-3/api-pipeline/) can forecast distributions for a sum, maximum or minimum over specified future indices. The [model guide](https://amazon-science.github.io/chronos-forecasting/latest/chronos-3/quickstart/) explains why combining the individual half-hour quantiles gives an unreliable distribution for a total. Use the three direct outputs. For a window of `n` half-hours, each reading `E` is grid electricity in kWh. Define `m` as that unit's mean half-hour energy in estimation.

| Target | Observed value and conversion of model output | Scale for comparisons | Tail to verify |
|---|---|---|---|
| Grid energy | Sum in kWh | n × m | Above the 95th percentile |
| Peak demand | Twice the largest reading, in kW | 2 × m | Above the 95th percentile |
| Minimum demand | Twice the smallest reading, in kW | 2 × m | Below the 5th percentile |

These extremes are half-hour mean powers. They do not measure instantaneous load or tell us when the extreme occurs. Divide energy quantiles by `n/2` hours to report mean power. It contains the same information as the total. Forecast each site from its own combined meter history and each physical meter from its own history. No other site's readings enter a forecast.

## Run order

Each of the 290 rows covers all three targets, the indicated windows and nested schedules. A single forward pass can serve several rows. Work through 24, 12 and 6 hours at each stage. Prioritise the test set.

| Stage | Rows | Analysis |
|---|---:|---|
| 1 | 20 | Score direct calendar-day forecasts for the 77 sites, then 84 meters. Start with Large history only. Compare six Large and four Base input sets on each panel. |
| 2 | 48 | Benchmark calendar forecasts against weekly references, local models, daily-series models, the equal-cutoff control and summaries of half-hour medians. |
| 3 | 9 | Evaluate released and delayed footfall at 31 sites in 2024 against the same temperature model without visits. Include direct Large, its profile medians and local LightGBM. |
| 4 | 144 | Use new masks for seven elapsed days and two cumulative windows on all three panels. Compare the same applicable methods. |
| 5 | 69 | Describe direct Chronos-3 forecasts on all eligible historical issues for every panel and window family. Reuse shared test outputs. Keep these results outside fitted-model comparisons. |

**Reuse.** We verified identical outcomes, histories and scales for 72 single-meter sites and their meters. Check issue masks and weather inputs for equality before aliasing predictions. The other five sites have 12 meters between them. These need separate forecasts. Report those 12 as a subset so that agreement on the 72 shared histories cannot hide differences. Never add site and meter sample counts or use the 12 twice.

**Inputs.** Supply the maximum available context, up to 32,768 half-hours for Large and Base. Start with local readings. Add the bank holiday flag, then compare the flag plus smoothed previous-year temperature with the flag plus issued temperature. Add solar radiation to issued temperature, then humidity, wind and precipitation together. Base covers history, holiday, issued temperature and solar. Each weather model retains the holiday flag. Use the [current issue-time rules](../README.md) for archived weather and the 08:00 UTC release assumption. During the first year of the descriptive series the previous-year control falls back to the flag. Mark those rows.

The visit panel uses Large with the flag and issued temperature, then the same inputs plus past footfall released at 16:30 the following day, then a further seven-day delay. No future footfall enters. Apply the same three input sets to direct LightGBM. The 2024 comparison has its own cohort and dates.

## What counts as a day?

| Local issue | Start of next date | End of first complete day | End of seventh complete day |
|---|---:|---:|---:|
| 16:30 | +7.5 h | +31.5 h | +175.5 h |
| 22:30 | +1.5 h | +25.5 h | +169.5 h |
| 04:30 | +19.5 h | +43.5 h | +187.5 h |
| 10:30 | +13.5 h | +37.5 h | +181.5 h |

- **Calendar** starts at the next local midnight for each actual issue. Day seven is an extension beyond 168 hours. Morning issues forecast a later calendar date than the preceding evening. Use actual target dates when comparing refreshes.
- **Elapsed** covers successive 24-hour blocks starting at issue. Use these results for claims about the first 168 hours.
- **Cumulative** covers the whole first 72 or 168 hours. The first 24 hours already appear as elapsed day one. A weekly maximum is the largest half-hour mean over all 336 readings.

The 24-hour schedule uses 16:30. Add 04:30 for 12 hours and both remaining times for six hours. The main test has 399, 798 and 1,596 scheduled issues respectively. The visit test has 61, 122 and 244. Keep each clock time identifiable. No date sampling or carried-forward forecasts.

| Target dates, inclusive | Estimation | Validation | Test |
|---|---|---|---|
| Main sites and meters | 1 Jun 2023 – 30 Jan 2025 | 1 Feb – 30 Mar 2025 | 1 Apr 2025 – 8 May 2026 |
| Visit sites | 1 Apr – 29 Sep 2024 | 1–30 Oct 2024 | 1 Nov – 31 Dec 2024 |

Keep a window entirely inside its target period. Apply the existing local-clock exclusions and verify elapsed time in UTC through the final target. Require at least 269 original readings in the previous 336 and one in the last 48. Require every original target reading. Check each window independently so an incomplete seventh day preserves usable earlier days.

**Available test windows at six-hour refresh**, counted from local observations before model-specific exclusions. One case is one unit, issue and window, shared by all three targets.

| Population | Seven calendar days | Seven elapsed days | Two cumulative windows |
|---|---:|---:|---:|
| 77 sites | 742,412 | 741,175 | 194,323 |
| 84 meters | 818,069 | 816,777 | 215,464 |
| Of which 12 additional meters | 119,406 | 119,127 | 31,846 |
| 31 visit sites | 47,124 | 47,050 | 12,467 |

## Reference forecasts and controls

1. **Weekly references.** Use the most recent fully observed, weekday- and clock-aligned window that closed by issue. For calendar day seven, the previous week's matching day is still open, so look back at least two weeks. Also use an eight-week weighted mean with a two-week half-life and an equally weighted empirical distribution of 19 preceding complete weekly matches. Report support loss where those histories are unavailable. Only the empirical distribution receives probabilistic scores among these three.
2. **Local fitted models.** Fit a weekly seasonal autoregression and direct LightGBM separately within each unit and target. For LightGBM, share training examples across leads within window family and duration. Include issue clock, lead and lagged summaries available at issue, then the specified input bundle. Fit on estimation only. Convert point forecasts into distributions using 103 residual quantiles from validation for that unit, target, family and duration. Pool leads and clocks within that group, report calibration sample size and flag thin tails. Keep point scores if validation residuals are unavailable.
3. **Daily series.** Feed each statistic's own history to Large, Base and Chronos-2 using the full available daily context. For calendar days, forecast eight steps from the last closed date, discard the still-open issue day and score steps 2–8. Leave incomplete historical days missing. For elapsed days, build complete 24-hour bins backwards from the issue and forecast seven steps. Retain all 103 Chronos-3 or 21 Chronos-2 probabilities.
4. **Equal cutoff.** Rerun history-only Large on half-hours through the start of the issue date. Decode slots 48–383 for the next seven dates. Compare with the calendar daily-series model at the same information cutoff. Separately compare the two half-hour models to measure the value of readings since midnight. Keep these three forecasts on common cases.
5. **Profile check.** Sum or take extrema of the half-hour medians. Report point error only. A median of a total can differ from a sum of medians. Do not construct probability bands or CRPS from this rule.

## Verification and release checks

- Preserve all 103 levels, including 0.001, 0.005, 0.995 and 0.999. Score the linear quantile function with constant tails using CRPS. Score the empirical reference as a discrete distribution. Report MAE and signed bias of the median, positive for overprediction. Give physical units and scores divided by the target scale and multiplied by 100. Report central 50%, 80% and 90% coverage and width, and calibration at each available probability.
- Estimate thresholds from complete estimation windows for each unit, length and start clock. Report event frequency, Brier score and threshold-weighted CRPS. Reflect the minimum distribution as `−Q(1−p)` and negate the observation and threshold for the lower-tail score. A high overnight load is a separate question. These thresholds do not estimate equipment capacity.
- Show each unit first. Average within unit and then weight units equally, separately by panel, target, window, lead and refresh. Report counts and missing cases per method. Compare models on common unit, issue and target windows. Use 3,999 shared draws of exponential weights on 14-day issue blocks for pointwise 95% intervals on mean CRPS and differences. Recompute the means each draw. Suppress intervals with fewer than eight blocks, including the five-block visit test. Site minima on the test set are descriptive.
- At each probability, check `minimum kW ≤ energy kWh / hours ≤ maximum kW`. Record raw violation counts, largest gaps and counts exceeding `10⁻⁵ × 2m` kW. Also check finite values and monotonicity within each target. Preserve the predictions. Passing these checks cannot establish a joint distribution.
- The [current decoder](../../../../../../code/scripts/hospital_rolling/frozen.py) saves `daily[unit,7,3,103]` in sum, maximum, minimum order. Twenty local files spanning the ten main configurations passed shape and level checks. For archived files use the local receipt and [restore routine](../../../../../../code/scripts/hospital_rolling/forecast_store.py). A completed half-hour score is no guarantee of a completed aggregate score.
- Before a new run, check the batched decoder against the public single-window API for all three targets, all clocks, history-only and weather inputs. Check index bounds and a one-slot mask. The existing profile test checks marginal predictions only. Use the [64 index specifications](windows.csv) with 384 output slots. For new histories decode all 16 masks from a shared encoding where possible. Existing calendar outputs lack the nine elapsed and cumulative masks. Those need fresh inference.
- Keep observations, mappings, residuals, score files and meter outputs local. Save the original quantile arrays, unit, issue, target boundaries, model, input set, observation, median residual and eligibility reason in local records. The plan exports only design information and aggregate counts.

Rebuild the workbook and CSVs from the repository root with `.venv/bin/python code/scripts/hospital_rolling/aggregate_plan.py` using the local research cache. The [builder](../../../../../../code/scripts/hospital_rolling/aggregate_plan.py) does no inference or cloud I/O.

**Reserved for Part 3.** Reconciliation across meters and sites, geographic and temporal dependence, cross-site learning, clustering, aggregate peak timing and joint paths.

