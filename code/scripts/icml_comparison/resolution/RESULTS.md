# Direct forecasts and the time between observations

Changing the sampling interval changes the relative accuracy of direct forecasts of the largest change in a day. Across six public sources, the Chronos-3 query went from 3.8% higher CRPS than PathFM at hourly intervals to 8.3% lower CRPS at the finest available intervals. The change in relative accuracy was more consistent than the final advantage. The data do not establish that the previously proposed bound for fixed marginal quantiles explains this pattern.

## What changes with the sampling interval?

We kept the same 24-hour forecast period, issue time, series and length of history in calendar days across sampling intervals. The [input audit](INPUTS.md) describes the 880 public cases and 847 clinical site days. The designs yield 4,534 combinations of case and sampling interval. All use history alone. A ramp is the largest absolute difference between consecutive observations within the day. A ramp measured between two hourly observations can differ from a ramp between two five-minute observations. This distinction matters even when one converts both to rates.

Table 1 shows percentage reductions in ramp CRPS relative to 32 original PathFM-300M trajectories. Positive values favour the direct forecast. Each source contributes equally to the geometric mean of score ratios. The finest interval is five minutes in two sources, 15 minutes in three and 30 minutes in one. We resampled the same six sources jointly at all intervals. The brackets give the central 95% of the resulting distribution over all 46,656 ordered samples. The interval for the change uses paired differences in percentage points.

| Table 1. Direct forecast | Hourly | Finest interval [95% interval] | Change [95% interval] | Wins at finest | Improves at every step |
|---|---:|---:|---:|---:|---:|
| Chronos-3 Base, maximum absolute change | −3.8 | 8.3 [−1.5, 15.4] | 12.1 [5.1, 21.3] | 5/6 | 4/6 |
| Same query with the original level series | −6.0 | 8.1 [−0.5, 14.2] | 14.1 [4.2, 25.6] | 5/6 | 4/6 |
| Chronos-3 Base, past daily ramps | −7.7 | 6.4 [−7.7, 17.6] | 14.1 [5.9, 20.8] | 4/6 | 3/6 |
| Timestral 209M, past daily ramps | −6.1 | 5.4 [−9.4, 16.9] | 11.5 [4.3, 17.3] | 4/6 | 2/6 |
| TimesFM 3, past daily ramps | −9.8 | 5.5 [−9.1, 17.1] | 15.3 [6.1, 23.6] | 4/6 | 3/6 |

For the Chronos-3 query, Table 2 reports every interval separately. Each comparison with the hourly result uses the same cases within a row. At 30 minutes, where all six sources contribute, the difference from PathFM was −0.16%. At 15 minutes it was +5.84% on five sources. At five minutes it was +14.51% on two sources. Removing the source with the largest benefit still gives a 6.07% reduction when all remaining sources contribute at their finest interval.

| Table 2. Source | 60 minutes | 30 minutes | 15 minutes | 5 minutes |
|---|---:|---:|---:|---:|
| LOOP Seattle | −17.5 | −5.1 | −3.6 | 16.6 |
| redset | 4.8 | 3.1 | −1.7 | 12.4 |
| ETT | 6.9 | 10.7 | 18.7 | |
| Solar | 3.0 | 8.7 | 9.4 | |
| ENTSO-E | −8.0 | −4.9 | 4.7 | |
| KDD wind | −14.6 | −15.9 | | |
| SENSE, separate comparison | 3.7 | 4.5 | | |

Providing both levels and absolute changes reduced the 30-minute deficit on ENTSO-E from 4.9% to 2.7%. The overall change from grouping was −0.23% [−2.24, 1.92] at the finest interval. Among the three models that forecast past daily summaries, only Timestral had a positive interval for the gain from the other daily summaries on ramps (2.54% [0.75, 4.25], four wins in six sources). The interval describes variation across these six sources. All comparisons are exploratory.

## How much does the comparator matter?

The choice of reference forecast changes the conclusion. At the finest interval the Chronos-3 query reduced ramp CRPS by 31.7% [15.6, 46.2] relative to the history copula of Baron et al. and by 19.8% [11.0, 28.4] relative to calibrated Ask Twice. The direct query won on all six sources against each of these two procedures. Both procedures use the same Chronos-3 level forecast. PathFM produces its own trajectories and is the stronger comparator. At 8, 16 and 32 members the advantage over PathFM was 12.9%, 8.0% and 8.3%. The 8 and 16 paths are subsets of the original 32 draws.

A separate check holds the hourly forecast target fixed. We issued PathFM at the finest available interval and retained the last reading of each hour on every path. Compared with asking PathFM for hourly forecasts directly, this reduced hourly ramp CRPS by 1.37% [−2.59, 5.23]. The direct hourly query then had 5.25% higher CRPS than the subsampled paths. The gain on a five-minute target does not imply a gain for an hourly target.

## Which outcomes benefit?

Table 3 compares forecasts with PathFM on the finest public grids. Duration measures time above a threshold estimated from earlier observations. First passage measures time until the first exceedance and assigns a separate value to a day with no exceedance. The [method details](REPRODUCE.md) specify the threshold and censoring convention.

| Table 3. Reduction in CRPS (%) | Peak | Ramp | Duration | First passage |
|---|---:|---:|---:|---:|
| Chronos-3 Base, direct queries | 4.1 | 8.3 | 14.9 | 11.6 |
| Chronos-3 Base, direct queries with levels | 4.1 | 8.1 | 20.0 | 11.6 |
| Chronos-3 Base, daily summaries | −5.8 | 6.4 | −5.3 | −29.8 |
| Chronos-3 Base, grouped daily summaries | −5.9 | 5.9 | −5.8 | −28.0 |
| Timestral 209M, daily summaries | −4.5 | 5.4 | −5.1 | −30.9 |
| Timestral 209M, grouped daily summaries | −0.9 | 7.8 | 1.7 | −15.6 |
| TimesFM 3, daily summaries | −8.0 | 5.5 | −11.1 | −43.0 |
| TimesFM 3, grouped daily summaries | −8.7 | 3.8 | −8.6 | −31.8 |

Chronos-3 uses the same peak and first passage query in both rows. Duration and first passage varied across sources. The 20.0% reduction for grouped duration had a 95% interval from −2.1% to 45.3%. The corresponding interval for first passage was −4.2% to 27.8%. The daily summaries discard the intraday timing of individual observations.

## Clinical application

At 77 SENSE sites in 18 trusts we used 11 target days per site and an issue time of 16:00 on the preceding day. This timing aligns the hourly and half-hourly grids. The last complete day precedes the issue day, so the daily model must forecast two days ahead. We corrected a preliminary one-day query and reran both clinical grids for all three models. Only the corrected runs appear in Table 4. Intervals use common weights for trusts and 14-day periods.

| Table 4. Half-hourly reduction in CRPS (%) | Peak | Ramp [95% interval] | Duration | First passage |
|---|---:|---:|---:|---:|
| Chronos-3 Base, direct queries | 7.7 | 4.5 [−2.9, 11.3] | −4.2 | 5.4 |
| Chronos-3 Base, direct queries with levels | 7.7 | 6.2 [−1.2, 12.6] | −0.8 | 5.4 |
| Chronos-3 Base, grouped daily summaries | 1.0 | 6.0 [−1.5, 12.4] | −11.5 | −9.1 |
| Timestral 209M, grouped daily summaries | 0.2 | 7.1 [−0.2, 14.2] | −8.7 | −2.6 |
| TimesFM 3, grouped daily summaries | −3.2 | 1.9 [−7.1, 9.2] | −20.9 | −22.3 |

The direct peak query improved CRPS by 7.7% [1.3, 15.2]. For first passage the reduction was 5.4% [−0.4, 12.5]. Replacing the values on PathFM trajectories with Chronos-3 marginal quantiles improved mean CRPS at individual times by 3.2% but worsened ramp CRPS by 25.3%. A forecast can therefore improve at individual times and lose accuracy on changes between them.

## Does the theorem explain the difference?

The proposed bound applies to paths that must use a given set of quantile values at every step. PathFM is free to generate other values. For the Chronos-3 midpoint grids, the sufficient spacing condition for a forbidden range of changes held in 6 of 4,534 forecasts at eight members, one at 16 and zero at 32. No observed ramp fell inside such a range. This result leaves the theorem intact and limits its explanatory value on these data.

We also computed a lower bound for each ordered maximum absolute change under every permutation of the fixed marginal values. At 32 members this identified at least one incompatible direct quantile in 192 of 4,534 forecasts. Only 820 of 145,088 ordered values violated the bound. Conflicts occurred in 83 of 1,727 hourly forecasts and 48 of the same 1,727 cases at their finest sampling interval. These are sufficient tests of incompatibility. Passing all tests does not establish feasibility. The frequency of detected conflicts offers little support for the proposed explanation of the empirical gain.

All estimates, including the unrounded scores, the comparisons with rank variants and the effect of deleting each public source, are in the [aggregate outputs](../../../../results/experiments/icml_comparison/resolution/summary/). This experiment covers selected cases from six sources and a separate clinical sample. It cannot establish an overall result for the full public benchmark.
