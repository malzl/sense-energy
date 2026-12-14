# Dependence across sites and the daily peak of a trust

This exploratory comparison uses the 1,924 trust-days in the main hierarchy analysis, with 71 sites in 12 trusts over 311 dates. We held the 28 daily paths at every site fixed and changed only which paths coincided across sites. The site forecasts, all 48 marginal distributions and all within-site paths therefore remain identical across comparisons. Each path for a trust sums simultaneous site imports. Its maximum gives one realisation of the coincident peak.

## Results

With Chronos-3 Large, the calendar and issued temperature, the original pairing had the lowest mean CRPS for coincident peaks (11.570%). The table gives changes from that reference in percentage points, with paired 95% intervals. Positive values indicate a higher CRPS.

| Pairing across sites | Change in mean peak CRPS | 95% interval |
|---|---:|---:|
| Covariance shrinkage | +0.0004 | [−0.0060, 0.0061] |
| Peak weights | +0.0015 | [−0.0053, 0.0086] |
| Calendar | +0.0018 | [−0.0061, 0.0087] |
| Similar profiles | +0.0054 | [−0.0112, 0.0226] |
| Gaussian | +0.0385 | [0.0111, 0.0720] |
| Random pairing | +0.0502 | [0.0176, 0.0870] |

Central 80% intervals covered 73.3% of peaks under the original pairing, 71.6% under Gaussian pairing and 70.2% under random pairing. Results for changes in peak CRPS with temperature were consistent across block lengths. With the calendar alone, shrinkage reduced peak CRPS by 0.0060 points. Only the interval with seven-day blocks excluded zero. The primary 14-day interval for the change was [−0.0128, 0.0004]. These are individual intervals across several exploratory comparisons.

## Method

The reference matches ranks of standardised errors on the 28 most recent complete dates. At the 16:30 local issue for target day D, the latest complete date is D−2. For each alternative, we use up to 112 such dates. Within a history of length n, we convert each half-hourly rank r, starting at one, to a standard normal quantile at (r − 0.5)/n. We average these values within each six-hour period and standardise each period at each site. A linear assignment at each site matches the 28 original paths to 28 target vectors. It minimises the sum of squared distances over the four periods, with one permutation for the entire day.

- **Shrinkage.** For each period, we estimate correlations across sites from n complete dates. We multiply off-diagonal entries by n/(n + 28) to reduce sampling variation. Gaussian optimal transport maps the 28 original vectors to this target covariance before assignment. The permutation approximates the target covariance.
- **Peak weights.** The same assignment gives more weight to periods with higher forecast imports. We sum site medians at each half-hour, divide by 10% of the maximum sum, apply a softmax over the day and add the resulting weights within each period.
- **Calendar.** The estimate uses ordinary weekdays or weekends and bank holidays according to the target date. It uses all dates if fewer than 28 of the same type are available.
- **Similar profiles.** We match paths to the 28 earlier dates with the smallest mean squared difference from the current median forecasts across all sites and half-hours. Each site has its own fixed scale from the estimation period.
- **Gaussian.** We estimate the joint covariance across sites and all four periods, shrink only the entries across sites by the same factor, and draw 28 multivariate normal target vectors. We average scores over eight repetitions, as in the random pairing control.

The last two comparisons probe larger changes to the pairing after the first three moved few paths. We show all variants. These estimates are exploratory. They test the pairing of daily paths, which differs from spatial interpolation of a meter reading at a site.

## Verification

Run the following command at the repository root with access to the v2 inputs.

~~~sh
.venv/bin/python -B results/papers/clinical_forecasting/proximity/trust_paths/compare.py
~~~

The script uses one CPU thread and the existing hierarchy functions. It verifies both original controls against all scores and confidence limits in the hierarchy tables. The CSVs contain anonymous aggregates. The temperature forecasts include the calendar. The flag forecasts use the calendar alone. Scores use 13 quantiles and the original fixed scales with equal weight across trusts. Each paired contrast subtracts the reference from the alternative. Negative differences favour the alternative for CRPS. We use 3,999 paired resamples of 14-day calendar blocks shared across trusts and report 7- and 28-day blocks as checks. For the 28-day check, 3,957 draws included every trust. Intervals condition on the forecasts and fixed simulations. Diagnostics report the fraction of site paths assigned to another index, averaged across trust-days.
