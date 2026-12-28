# Peak forecasts for intervals that the model did not receive

[Main scores](scores.csv) · [Grid sensitivity](check_grid.csv) · [Forecasts](forecast.py) · [Numerical checks](checks.py)

A first-order Markov chain for threshold exceedances recovered almost all the predictive value of a direct daily peak forecast. On 21,240 complete days at 77 SENSE sites, the chain used forecasts of maxima over two and four hours. Its daily peak CRPS exceeded that of the direct forecast by 0.18%. Adding eight-hour forecasts and a constrained fit reduced CRPS by 0.17% relative to the chain (95% interval −0.04 to 0.39%). The specific comparison with the chain gives little reason to develop a learned model for these targets alone.

The table reports CRPS relative to the direct Chronos-3 Base forecast of each target. Lower scores indicate more accurate forecasts.

| Forecast | 12 h peak | Daily peak |
|---|---:|---:|
| Direct | 100.00 | 100.00 |
| Independent two-hour blocks | 113.08 | 128.04 |
| Perfect dependence | 106.59 | 111.68 |
| Historical error ranks | 102.08 | 104.45 |
| Markov chain | 99.92 | 100.18 |
| Overlapping intervals | 100.02 | 100.16 |
| Flow projection | 99.90 | 100.01 |

We divided each day into twelve blocks of two hours. The target for each interval was the maximum of the original half-hour readings in that interval. Three 12-hour intervals began at midnight, 06:00 and noon. The flow projection used all windows of two, four and eight hours that began on a block boundary. For the 12-hour target it also used the daily peak forecast. Without that daily forecast the score was 99.92. Both targets remained withheld from the daily fit. The direct forecasts remained available for scoring. Masking here concerns the estimation step after inference. The archive contains forecasts for all windows from one model.

## How to combine forecasts

At a fixed threshold, let a node represent a block whose maximum exceeds the threshold. Include nodes 0 and 13 as the start and end. Each sequence of exceedances follows one path with increasing indices. Write \(f_{ij}\) for the probability that nodes \(i,j\) occur consecutively. An interval from block \(a+1\) through \(b\) has no exceedance exactly when an edge crosses that entire interval. Its probability is

\[
F_{a,b}=\sum_{i\le a,\ j>b} f_{ij}.
\]

Every path has unit flow and conserves mass at the intermediate nodes. Conversely, split each incoming mass among the outgoing edges in proportion to their flow. This produces a distribution over paths with the specified edge probabilities. Hence a nonnegative unit flow suffices for internal consistency at a **single threshold**. It need not identify the distribution of entire paths.

For each threshold we clipped the two-block probabilities to the Fréchet bounds given the single-block probabilities. These pairs determine a first-order Markov chain for the exceedance indicators. We used its edge probabilities as a reference. The flow projection minimised the sum of squared errors in the available interval probabilities plus 0.1 times the sum of squared deviations from the reference edge probabilities. We approximated this solution with 48 iterations of the alternating direction method of multipliers, then renormalised the outgoing mass at each node. A second comparator combined overlapping eight-hour intervals under conditional independence across their shared four hours. The historical comparator applied the ranks of forecast errors on the probability scale from the last 28 complete, available days to the predicted two-hour maxima.

## Scoring and interpretation

We converted 25 forecast quantiles into probabilities by linear interpolation with constant quantile tails. We placed 41 support points on a common grid for each day, from the smallest lower endpoint of the two-hour forecasts to the largest upper endpoint plus 10% of that range. We evaluated probabilities at the midpoints and sorted the probabilities of each output across thresholds before we calculated exact CRPS for each discrete forecast. This step gives valid marginal distributions. It does not impose a common joint distribution across thresholds. With 21 support points the gain over the Markov chain was 0.08% for 12 hours and 0.18% for the day. The differences depend slightly on the grid.

We averaged over intervals and days within site, then used geometric means of site score ratios. The intervals use 1,999 paired sets of exponential weights shared within trusts and common 14-day periods. Dates with a clock change were excluded. We required 28 earlier completed days for every method to match the historical comparison. No hospital observations were used to fit model parameters. These are exploratory results on an existing assessment period. The small differences do not establish formal equivalence.

Run from this directory with the project Python. The scripts use the existing private forecast archive. Only aggregate outputs are saved.

~~~sh
../../../../../.venv/bin/python -B checks.py
../../../../../.venv/bin/python -B forecast.py 40
../../../../../.venv/bin/python -B forecast.py 20
~~~

The checks verify the interval identity for all 4,096 binary sequences, recovery of a Markov example, agreement of discrete CRPS with its pairwise form and invariance to changes in the withheld forecasts.
