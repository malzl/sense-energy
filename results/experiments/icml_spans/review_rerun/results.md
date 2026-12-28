# Day-ahead forecasts for peak reduction

**Choosing when to act each day accounts for most of the gain at SENSE sites.** A fixed schedule, optimised separately for each site on earlier data, used 40.70% of nominal capacity. A daily choice based on historical trajectories used 46.58%. When the forecast included nested spans, capacity use reached 47.38%. Separate spans gave almost the same result.

Capacity use measures how much of a scheduled reduction lowers the daily maximum. If a substantial peak remains outside the chosen window, only part of the scheduled reduction lowers that maximum. The simulations average nine combinations of duration and capacity over 21,240 profiles at 77 sites in 18 trusts. Each site has equal weight.

## What changes the decision at SENSE sites

| Forecast or rule | Capacity used | Nested spans minus this rule, percentage points (95% interval) |
|---|---:|---:|
| Fixed schedule for each site | 40.70% | 6.68 (5.24 to 8.05) |
| Historical error ranks | 46.58% | 0.80 (0.47 to 1.27) |
| Historical rank mixture selected on validation dates | 46.96% | 0.41 (0.13 to 0.73) |
| Direct prediction of the reduction | 47.12% | 0.25 (0.06 to 0.46) |
| Separate spans | 47.40% | −0.03 (−0.15 to 0.10) |
| Nested spans | 47.38% | Reference |

**The choice of forecast objective matters even with identical paths.** When we chose the window most likely to contain the peak, capacity use was 45.55%. Using the expected reduction to resolve ties raised this to 46.29%. When we compared the expected reduction at every start, capacity use reached 46.58%. This final comparison accounts for the height of the highest reading outside the window.

**The acute hospitals illustrate the difference between a fixed and a daily schedule.** At 11 acute hospitals, a four-hour window at 10% of historical mean demand used 41.18% of capacity with an 08:00 start. A fixed start chosen for each hospital used 46.40%. Daily forecasts raised this to 51.56% with history and 53.44% with nested spans. The paired difference between nested spans and the site schedule was 7.04 percentage points (2.56 to 14.43). This subgroup covers 3,043 profiles in seven trusts.

## When the available actions change

The same fitted forecasts supported a choice between two hours at 20% of historical mean demand, four hours at 10%, and no action. The two schedules have the same nominal energy budget. Without an activation cost, the daily maximum fell by 4.55% of historical mean demand with the fixed site schedule and 5.48% with nested spans. Averaged over a common activation cost between 0 and 20 points of historical mean demand, nested spans gained 0.020 points over direct prediction (0.005 to 0.034) and −0.001 points relative to separate spans (−0.012 to 0.012).

With the entire day known in advance, the best of the two schedules reduced the peak by 9.98% of historical mean demand. Any one uniform block at the same energy and power limits reached 11.23%. Flexible dispatch reached 16.43%. These are upper bounds under perfect information without losses or recharge requirements. They describe the cost of the scheduling restriction and do not establish achievable savings at a hospital.

## What nesting adds

The separate span forecasts assigned incompatible probabilities to adjacent bands on 3.24% of SENSE profiles under the 1% tolerance, averaged over sites and fits. Nested spans eliminated these violations. The estimates provide little evidence that imposing this constraint alone improved the choice of start. In the fixed-design sensitivity, every interval for the comparison with separate spans included zero at 10%, 30% and 100% of the labels on each half-hourly panel.

On the full SENSE sample, nesting with history reduced duration CRPS from 0.887 to 0.858 hours and gap CRPS from 1.101 to 1.074 points of historical mean demand. The two models trained specifically for those forecasts scored 0.855 and 1.079, respectively. A duration forecast alone does not specify a start.

## Dependence and public benchmarks

On ENTSO-E, intact trajectories used 28.59% of capacity and shuffled trajectories used 23.28%. Their marginal quantiles were identical, with scaled quantile loss of 1.3245 in both cases. The difference was 5.31 percentage points (1.85 to 11.70). It was positive on 19 of 20 dates and remained positive after removing any one country. With only two 14-day blocks, the interval is sensitive to the time sample. On hourly Redset, shuffling increased use by 0.04 points. The size and direction of the difference depend on the task.

On the 1,540 SENSE profiles with PathFM forecasts, nested spans and the mixture of PathFM ranks and history used 46.34% and 46.33% of capacity. The paired difference was 0.01 points (−1.08 to 1.13). The matched dates provide no clear advantage for either forecast.

On the full Portuguese panel, capacity use was 48.13% with direct prediction and 48.40% with nested spans. The paired difference was 0.27 percentage points (0.14 to 0.40). On the half-hourly Redset panel, the corresponding difference was 0.45 points (−0.40 to 1.31). On the matched samples, PathFM with history scored better than nested spans on both CRPS measures and on average net benefit in both public panels. The difference in capacity use in favour of PathFM was 0.81 points in Portugal (−0.07 to 1.68) and 2.11 points on Redset (0.81 to 3.93).

## Scope and uncertainty

The eight main datasets retain all 49,138 original test cases. Cases at different resolutions can share underlying observations, so the results are reported by dataset. We repeated selection on the last fifth of training dates, then refitted on all eligible training labels. On the two half-hourly public datasets, 127 labels were incomplete at the first forecast origin and were excluded. The paired 95% intervals condition on these fits and the original evaluation samples. The study is retrospective.

We used the archived Chronos-3 and PathFM forecasts. Access to SENSE records requires a special licence, which supports the assumption that these records were absent from pretraining. With 7,028 training profiles on either side of the Chronos-3 cutoff matched by site and day of week, the difference in capacity use was 0.014 percentage points (−0.190 to 0.184). This comparison tests sensitivity to the training dates. The two periods also differ in season.

The Shenzhen experiment remains separate. Where a zero immediately preceded the forecast and a later positive speed was available within the forecast day, all 388 published values matched interpolation across the forecast origin. The [workbook](results.xlsx) summarises the main comparisons. The [experiment notes](README.md) define the metrics and explain how to reproduce the analyses.
