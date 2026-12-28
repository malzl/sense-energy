# Extreme temperature scenarios | Independent checks, 28 December 2026

The paper can ask how the same weather episode changes a site's grid demand and the combined demand of the 77 sites. The answers can differ. The measurements cover grid imports. They cannot separate a change in electricity use inside the hospital from a change in its own generation.

These are exploratory checks of existing forecasts. The live paper, figures, protocol and original results are unchanged. The event names refer to weather replayed against test-period histories. Meter observations stop in May 2026.

## 1. Count target dates before counting forecasts

The original [site check](../outside_sites.csv) excludes acute hospitals with combined heat and power (CHP). It compares 24-hour windows from 16:30 with other windows of the same season and day type at the same site. The limit is the site's highest or lowest forecast temperature in the estimation period. The test temperature comes from ERA5 adjusted to the day-ahead forecast scale. This is a threshold for this study. It does not define the range of a pretrained model's training data.

In [outside_range.py](../../../../../../code/scripts/hospital_extremes/outside_range.py#L58), the three-day rule counts forecast rows. The same complete 24-hour window can appear at seven leads. The following counts are specific to this check.

| Test | Forecast rows | Unique site-days | Dates | Runs of consecutive dates | Sites in table | Sites with at least three dates |
|---|---:|---:|---:|---:|---:|---:|
| Heat | 595 | 85 | 6 | 4 | 54 | 8 |
| Cold | 126 | 18 | 1 | 1 | 18 | 0 |

I reproduced the published-table calculation locally. The original median measured summer contrast is 10.56% of the estimation-period mean and the extra forecast error is −6.40 percentage points for Chronos-3 Large. With three distinct dates required, the median measured contrast is 6.96% and the extra error is −3.73 points. The sensitivity retains only 32 site-days at eight sites. Both exploratory intervals then include zero. The change in sample matters. This check cannot establish a general correction factor for extreme heat.

The [validation table](validation.csv) counts each observed site-window once for the revised contrast. It retains all lead times for the revised error among eligible sites. Resampling weights attach to fortnights of target dates in the revised analysis. Four short runs of heat give little evidence about repeated weather events. Keep each lead in forecast scoring, count distinct dates for eligibility, and report sensitivity to omitting each whole episode. Use the earlier seasonal checks as additional context.

## 2. Compare the same dates at every site

In [common_dates.csv](common_dates.csv), I selected the five most extreme 24-hour windows by the mean scenario temperature across sites. I selected dates separately in each replay and used the same dates for every hospital and model. I averaged available common leads within date, then weighted dates equally. The original [scenario table](../rich_changes.csv) selects a separate 5% tail at each site and pools forecast rows. It answers a different question.

Each entry below is the change in the average of the 48 half-hourly medians relative to the forecast with issued weather. The percentage uses mean grid demand in the estimation period as denominator. The weighted column divides the sum of changes in kW by the sum of those historical site means. This is a summary of point forecasts. A probability distribution for the total would require joint draws.

| Weather replay, Chronos-3 Large | Equal site weights | Demand weights | Demand weights without the 8 acute CHP sites | Sum of changes in average power, all 77 |
|---|---:|---:|---:|---:|
| Summer 2026 | +6.0% | +13.8% | +7.5% | +1.11 MW |
| Summer 2022 | +4.3% | +10.3% | +4.5% | +0.83 MW |
| Winter 2010–11 | +14.1% | +7.8% | +12.1% | +0.63 MW |
| February–March 2018 | +17.4% | +8.0% | +13.0% | +0.65 MW |

All six models put winter 2010–11 above summer 2026 with equal site weights. Five put summer above winter with demand weights. TimeXer is the exception. For Chronos-3 Large the weighted ordering holds when dropping any single trust, when using three or ten dates, when excluding holidays and the turn of the year, and when restricting to sites with sufficient recent history for all selected issues in each event. Removing all eight acute CHP sites reverses this ordering. The eight account for 43.4% of baseline demand. The ten strongly cold-sensitive other clinical sites account for [0.83%](../clinical_heating.csv).

The five summer 2026 windows fall in two runs of consecutive dates, the five winter windows in three. The two replays differ in temperature change, dates and background weather. This comparison cannot establish that an equally severe heatwave and cold spell would yield the same ordering. It provides no national estimate or evidence of connection overload.

### Can the readings support the distinction?

[Observed contrasts](observed_contrasts.csv) use the five hottest and coldest non-holiday windows in the actual test summer and winter by mean realised temperature. Each comparison uses other dates in the same year, month and day-type group at that site, with at least two complete reference windows. I retained sites with all ten comparisons and used the first 24-hour lead. These controls differ from the issued-weather baseline in the replay.

Among the 48 qualifying sites, heat and cold give +10.8% and +12.6% with equal weights, and +16.2% and −2.0% with demand weights. Removing the three qualifying acute CHP sites gives weighted changes of +7.3% for each. The 48 sites cover only 57% of baseline demand. This is a check on sensitivity to composition. It cannot verify the magnitudes of the historic replays or identify the mechanism at CHP sites. The three- and ten-date checks also change the eligible sample.

## 3. Check what could be known at issue

The [upper-tail check](tail_check.csv) uses the archived Chronos-3 Large half-hour forecasts with all five weather inputs. It matches the [original](../distribution_tails.csv) summer coverage calculation outside acute hospitals with CHP. A window with some missing observations can contribute here. The first check requires complete windows. The percentage is the mean within-window fraction above the 99th percentile. These are repeated forecast evaluations.

| How a window exceeds the local temperature limit | Lead days 1–2 | Lead days 3–7 | All leads | Distinct dates |
|---|---:|---:|---:|---:|
| Realised temperature | 2.53% | 4.57% | 4.00% | 6 |
| Temperature forecast available at issue | 1.80% | 1.88% | 1.86% | 19 |

The second row is the operational check. The groups differ in membership. Their gap cannot be attributed entirely to weather forecast error. The original daily-peak result concerns Chronos-3 Base and calendar days. Neither result validates a recommended reserve. The [record exceedance check](../new_highs_check.csv) gives a separate reason for caution.

## Priorities before drafting

1. Establish eligibility on distinct target dates. Put all forecasts for each spell together when checking uncertainty. Report the local response and the change in total grid demand on shared dates separately. Also check the aggregate on a common set of leads and with the distribution of daily energy.
2. Compare the five-variable forecasts on the same issues with issued weather, adjusted realised weather and event weather. Separate the weather forecast error from the event change. Complete the missing Chronos-3 Large realised-weather comparison. Evaluate upper quantile loss, threshold-weighted CRPS and Brier scores on the same thresholds using only information available at issue.
3. Use a single issue before each spell to follow onset, warm nights, subsequent days and recovery. Compare heat with and without high irradiance at comparable temperatures. Check whether the sign depends on CHP and floor area. Keep scenarios within combinations of weather found in the records where possible.
4. Describe each replay as a forecast conditional on actual meter history and unchanged equipment. A sequence of fresh issues resets that history. It cannot simulate how an entire season would evolve under different weather. Separate the frequency of crossing a fixed local threshold from intensity on the hottest 5% of each future climate.

## Reproduction

Run `.venv/bin/python results/experiments/clinical_review/profiles/scenarios/audit_20261228/check.py` from the repository root. It needs the local private panel and the in-memory scenario and hierarchy archives under `/dev/shm/sense-extremes-1018`. The latter are temporary. Only aggregate outputs are saved here. No new forecasts are required while those caches are present.
