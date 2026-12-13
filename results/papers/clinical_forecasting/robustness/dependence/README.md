# Supplementary sensitivity of daily peak forecasts to temporal dependence

We held the 28 forecast values at every half-hour fixed and changed only which values occurred together in a daily path. For Chronos-3 Large with the holiday calendar and issued temperature, historical error ranks gave a lower mean peak CRPS than either a common rank or independent half-hour permutations. Preserving the match within each six-hour period recovered 3.61 points [95% interval 3.25, 3.98] of the 4.07-point improvement over independent permutations. Preserving the match across the four periods improved CRPS by a further 0.46 points [0.34, 0.57].

| Construction of daily paths | Peak CRPS | Median bias | 80% coverage | CRPS reduction using historical ranks [95% interval] | Sites improved |
|---|---:|---:|---:|---:|---:|
| Common rank, 28 paths | 17.84 | −21.77 | 72.0% | 4.50 [4.22, 4.80] | 77/77 |
| Independent half-hour permutations | 17.40 | +9.67 | 42.1% | 4.07 [3.60, 4.54] | 69/77 |
| Independent six-hour permutations | 13.79 | +0.40 | 63.1% | 0.46 [0.34, 0.57] | 57/77 |
| Historical ranks across all 48 half-hours | 13.33 | −3.01 | 69.9% | Reference | — |

The common rank underestimated the peak and independent permutations overestimated it. The historical construction still fell short of 80% coverage. These comparisons concern the distribution of the daily maximum. They cannot establish the best joint forecast for every function of a daily profile.

## Calculation

Use the [site peak analysis](../../analysis/peaks.py) sample of 21,240 complete site-days at 77 sites on 311 dates. Evaluate each half-hour's quantile function at the 28 probabilities (k + 0.5)/28, k = 0,…,27. For each site and slot, rank the standardised median errors on the last 28 complete test dates that ended before issue. Align the 48 sets of ranks by historical date. The common-rank control instead pairs the same quantile across all slots. It uses the same discrete grid as the other three arms, hence its score differs slightly from the common-rank calculation directly at the 13 reported probabilities.

For each site-day, independently permute the 28 historical path indices at each half-hour. In the block control apply one permutation throughout each of 00:00–06:00, 06:00–12:00, 12:00–18:00 and 18:00–24:00 local time, independently across periods. Equivalently, permute the 28 maxima for each period before taking the daily maximum. Each control uses eight repetitions. Average the eight scores per site-day so that each forecast still has 28 paths. Order the 28 daily maxima, interpolate at the study's 13 probabilities and compute exact CRPS for piecewise linear quantiles with constant tails. Scale CRPS and median bias by each site's estimation-period mean half-hour import in percent and average sites equally. Bias is forecast median minus observation.

The 95% intervals resample 14-day calendar blocks jointly across sites and methods, with 3,999 draws conditional on the permutations. The three historical contrasts retain their direction with 7- and 28-day blocks. The simulation standard errors of the mean scores were 0.0055 and 0.0049 points for half-hour and six-hour permutations, respectively.

Run [peak_dependence.py](peak_dependence.py) with the repository Python environment. The script checks historical and common-grid estimates against the archived site analysis and writes only [aggregate scores](scores.csv) and [paired changes](pairs.csv). In the latter, change equals the first method minus the reference.
