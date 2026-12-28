# Internal comparison of daily forecast targets

Chronos-3 Large can forecast a distribution for each day's maximum, minimum and energy directly from half-hourly history. On the first day these distributions scored better than fitting the same model to three separate daily series. At seven days the advantage had largely disappeared for the extremes.

## Day one on identical cases

| Target | Native CRPS | Daily series CRPS | Native MAE | Daily series MAE | Native 80% coverage | Sites with lower native CRPS |
|---|---:|---:|---:|---:|---:|---:|
| Maximum half-hour power | 12.96% | 14.30% | 17.97 kW | 24.53 kW | 81.47% | 65/77 |
| Minimum half-hour power | 5.01% | 5.77% | 7.72 kW | 9.76 kW | 78.05% | 57/77 |
| Daily imported energy | 5.34% | 6.41% | 218.37 kWh | 306.46 kWh | 81.84% | 71/77 |

Each site receives equal weight. For CRPS, the denominator is historical mean power for the two extremes and historical mean half-hour energy multiplied by 48 for the total. Absolute scores, biases and interval widths are in the [full table](daily_targets.csv). The native day-one maximum still underpredicts by 9.38 kW on average. Day-seven CRPS differences, native minus daily, were +0.023, +0.042 and −0.106 percentage points for maximum, minimum and total. See [paired differences and trust deletions](paired.csv).

## Design

We selected one 16:30 local issue every eight days, rotating through weekdays and requiring room for all seven targets in the archive. This gave 42 issues and 3,124 eligible site forecasts. The two approaches use exactly the same 2,924 complete site-days at day one and 2,908 at day seven. Exclude clock changes and incomplete days when scoring daily targets. Results in the [full daily study](../daily/README.md) include more dates and should be compared only after matching.

* **Native aggregates.** The frozen univariate [Chronos-3 Large](https://huggingface.co/amazon/chronos-3-large) encoder uses up to 32,768 half-hours ending at issue. After 15 half-hours to midnight each successive mask selects one local day of 48 readings. One mask is decoded at a time. A first-batch check matched the library's single-mask inference for sum, maximum and minimum. Daily power is twice half-hour energy. We score each target's 103 quantiles directly.
* **Daily series.** Independent forecasts use the full daily histories through the last closed day. The native method has access to part of the issue day, so this comparison combines recent information, temporal resolution and model design.
* **Profile medians.** Taking extrema or a sum of the 48 marginal medians gives point estimates only. For the day-one maximum this rule has mean bias −18.63 kW and MAE 21.77 kW. The [half-hourly scores](profile_leads.csv) cover 336 slots from the following midnight. Lead to interval end runs from 8 to 175.5 hours on the model's local clock. The separate [refresh experiment](../cadence/baseline.md) starts at 0.5 hours.

## Can the three distributions describe the same physical day?

At each quantile level, minimum power should be at most total energy divided by 24, which should be at most maximum power. The [ordering check](ordering.csv) finds a violation on **one of 2,924** day-one cases across the 103 native levels, versus 2,034 for independent daily forecasts. From 0.05 through 0.95 there were zero and 130 cases respectively. At the median there were zero and 15. Most violations for daily forecasts occur in the extreme tails. This is a necessary check of marginal compatibility. It cannot verify joint coherence or reconstruct a path.

## Reproduction

Use the [daily instructions](../daily/README.md) to create the daily forecast archive. Run [native_aggregates.py](../../../../../code/scripts/hospital_profiles/native_aggregates.py) in the same Chronos environment with the local Large checkpoint, stride 8 and batch size 8. Then run [native_scores.py](../../../../../code/scripts/hospital_profiles/native_scores.py) with the repository Python and the daily forecasts.npz as its argument. Keep the private forecast cache local. All analyses here are exploratory.
