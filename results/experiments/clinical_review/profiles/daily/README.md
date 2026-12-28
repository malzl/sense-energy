# Daily imports over the next seven days

## What changed with the target

The direct daily forecasts beat weekly persistence on MAE by 18.4–39.6% and the 19-weekday distribution on CRPS by 15.9–43.4% across the 21 lead–target comparisons, measured in physical units. Both results hold on the common sample of 23,358 site-days and the strict-weekly sample. The 80% intervals tend to be conservative, with coverage rising to about 84% for all three targets a week ahead.

| Target | Lead | Site-days | Daily MAE | Daily CRPS | 80% coverage | Weekly MAE | Profile median rule MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Maximum (kW) | 1 | 23,467 | 28.69 | 20.57 | 82.93% | 38.12 | 25.63 |
| Maximum (kW) | 7 | 23,411 | 31.94 | 22.44 | 84.40% | 39.62 | 34.84 |
| Minimum (kW) | 1 | 23,467 | 10.60 | 8.21 | 80.58% | 17.56 | 9.18 |
| Minimum (kW) | 7 | 23,411 | 14.89 | 12.07 | 84.38% | 18.95 | 14.83 |
| Total (kWh) | 1 | 23,467 | 330.76 | 251.78 | 82.62% | 546.28 | 228.62 |
| Total (kWh) | 7 | 23,411 | 436.53 | 336.29 | 84.46% | 587.76 | 425.17 |

The ranking depends on the decision unit. For day-one peaks, the median profile rule has lower average error in kW, yet it underpredicts peaks by 21.78 kW on average, compared with 6.79 kW for direct daily forecasts. When expressed relative to each site's usual import, direct forecasts improve peak MAE by 4.95 percentage points (95% block interval 4.11–5.63) and reduce error at 55 of 77 sites. For daily energy the profile rule has lower site-scaled MAE by 1.52 points at day one (1.21–1.91). Its advantage shrinks to 0.10 points at day seven (−0.11 to 0.30).

Separate forecasts can also disagree in the tails. On day one the minimum, average and maximum fail their physical ordering at the median on 135 of 23,467 site-days (0.58%). The fraction with a violation at any level from 0.05 through 0.95 is 4.75%. Across all 103 levels it rises to 70.22%, with 48.11% at the 0.001 level alone. These counts describe the compatibility of the [forecast distributions](ordering.csv). They do not measure how often a physical constraint was violated in the data.

## What is forecast

At 16:30 local time, forecast the next seven local calendar days. The three targets are the maximum and minimum half-hour average grid import power (kW) and total daily imported energy (kWh). The first two equal twice the highest or lowest half-hour reading in kWh. They measure average power over half an hour. They cannot resolve instantaneous extremes.

The existing test period covers 1 June 2025 to 8 May 2026. A target requires all 48 original, screened half-hour readings and an ordinary-length day. At the issue, at least 269 of the latest 336 half hours and at least one of the latest 48 must be observed. Both windows include the interval ending at 16:30. This reproduces the archived eligibility and ordering at leads 1, 2 and 7. We apply the same rule to the intervening leads. No forecast scores use filled target readings.

## Four ways to predict a day

* **Daily Chronos 3 Large.** Three independent univariate series per site use the entire daily record available from 7 December 2022 up to the end of the day before issue. Incomplete and clock-change days are missing values at their original calendar positions. Even the longest history fits within the 32,768-step model limit. The open day is forecast as step one and discarded. Steps two through eight are leads one through seven. This frozen model uses bfloat16 with cross-learning, trend differencing, symmetric averaging and context upsampling disabled, as in the v2 benchmark.
* **Weekly persistence.** Use the most recent complete closed day with the target weekday at that site. At lead seven, the date a week before the target is still open, so the first usable lag is 14 days. Earlier matches can be needed if readings are missing.
* **Weekday distribution.** Assign equal probability to each of the 19 most recent eligible historical values for the same site and weekday, using the same closed-day rule. The median is the tenth order statistic. Interval endpoints are ranks 5–15, 2–18 and 1–19. With 19 draws, these cover 50%, 80% and 90% respectively under continuous exchangeability. Weather, trends and dependence may invalidate that approximation, so we measure realised coverage.
* **Profile medians.** The stored half-hourly history-only Chronos 3 Large forecasts use at most 32,768 half hours, including the issue day's observations through 16:30. We take the maximum, minimum and sum of the 48 median predictions. These are point rules. Marginal medians cannot determine an aggregate distribution, or even its median. This comparison combines the effects of time resolution, length of history and access to a partial issue day. It does not isolate a single change in model design.

## How to read the tables

[Support](support.csv) reports observed context, calendar length and persistence lags. The lead-specific sample pairs methods on identical observed site-days at each lead. The all-leads sample uses the intersection of those site-days at all seven leads. The strict-weekly sample keeps only exact seven-day matches for leads 1–6, or 14 days at lead 7.

The three univariate forecasts are separate marginal distributions. On a 24-hour day the minimum must be no larger than total energy divided by 24, which must be no larger than the maximum. Corresponding marginal quantiles must also satisfy this order for a physically consistent joint forecast. We count site-days with violations at the median or at any native level and leave the predictions unchanged across variables.

[Scores](scores.csv) first average over eligible dates within site, then weight the 77 sites equally. MAE, forecast-minus-observation bias, CRPS and interval widths are in the target unit. Scaled scores divide each site's result by its fixed v2 pre-test mean half-hour import multiplied by 2 for power or 48 for energy, then average the percentages. This gives maximum and minimum errors the same power denominator. Coverage includes observations on either interval boundary. Empty fields denote point-only rules.

Chronos scores use all 103 native levels from 0.001 to 0.999. The quantile function is linear between levels and constant at the two ends. We integrate twice the pinball loss over probability for its CRPS. The empirical reference uses its exact discrete CRPS. The verifier compares these calculations against fine-grid integration and direct pairwise ensemble distances. [Quantiles](quantiles.csv) gives pinball loss and the fractions below and at or below each forecast quantile on lead-specific cases.

[Paired differences](paired.csv) subtract reference losses from daily Chronos losses. Negative differences favour daily Chronos. The scaled differences have units of percentage points. Approximate 95% intervals resample 14-day calendar blocks jointly across sites with replacement, including a shorter final block. We recompute site means in each draw and omit draws missing any site. The bands describe test-date variability for these sites. They exclude uncertainty from selecting sites and do not adjust for multiple comparisons.

## Reproduction

Run from the repository root with the archived v2 panel, forecasts, local model snapshot and Chronos 3.0.0 environment. Scratch arrays contain individual site forecasts and must stay outside the repository. The forecast command resumes a matching partial run. The [checks](checks.json) include the pinned revision, native levels and output counts.

```bash
scratch=$(mktemp -d)
script=code/scripts/hospital_profiles/daily_c3.py
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 /home/malzn/fm-envs/chronos3/bin/python "$script" forecast "$scratch/forecasts.npz" --batch 64
OPENBLAS_NUM_THREADS=1 .venv/bin/python "$script" score "$scratch/forecasts.npz"
```
