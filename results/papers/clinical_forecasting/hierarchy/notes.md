# Coincident daily peaks across participating sites

## Results for the manuscript

The coincident peak was on average **6.17% [5.87, 6.57] below the sum of the individual site peaks**. The gaps averaged 2.11%, 5.40% and 10.19% in trusts with two, three to six and seven to sixteen participating sites, respectively. These groups differ in composition as well as size. The totals cover participating supplies only. The sites may occupy separate electrical networks.

| Forecast using matched dates | Half-hour CRPS | Peak CRPS | 80% coverage, half-hour / peak |
|---|---:|---:|---:|
| Chronos-3 Large, calendar | 6.816 | 11.995 | 84.9% / 77.4% |
| Chronos-3 Large, temperature climatology | 6.761 | 12.042 | 80.7% / 74.2% |
| Chronos-3 Large, issued temperature | 6.232 | 11.570 | 79.6% / 73.3% |
| Same temperature forecast, common rank | 6.443 | 13.709 | 91.9% / 87.7% |
| Static long-history LightGBM, calendar | 8.070 | 13.314 | 76.7% / 71.3% |
| Static long-history LightGBM, issued temperature | 7.916 | 13.404 | 75.4% / 68.8% |
| Ridge, issued temperature, summed site paths | 9.572 | 15.367 | 76.9% / 71.7% |
| Ridge, issued temperature, direct totals and peak | 9.322 | 13.901 | 77.1% / 76.6% |

With historical ranks, adding issued temperature to the Chronos-3 calendar forecast changed CRPS by −0.584 [−0.714, −0.461] points for half-hours and −0.425 [−0.778, −0.080] for peaks. The corresponding changes against climatology were −0.530 [−0.665, −0.400] and −0.472 [−0.751, −0.211]. The 80% peak interval narrowed from 47.2% to 39.8% of estimation mean import compared with the calendar, and its coverage fell 4.03 points [−6.54, −0.92]. The static tree showed no clear peak gain from temperature, +0.089 [−0.328, +0.517].

With issued temperature, historical error ranks changed peak CRPS by **−2.140 [−2.773, −1.521] points** against a common rank and −0.050 [−0.087, −0.018] against shuffled site paths. Most of the gain survives breaking the match across sites while preserving dependence within each site. A common-rank control using the same 28-point grid gives −2.115 [−2.746, −1.504].

For the temperature ridge model, summing site paths scored 0.250 [0.162, 0.338] points worse for half-hours and 1.465 [0.819, 2.183] worse for daily peaks than fitting each target directly. Of this peak difference, 0.942 points separate the site and aggregate path forecasts, and 0.523 points separate the maximum of aggregate paths from a regression of the peak itself. Summed Chronos-3 forecasts scored 2.332 points below direct ridge for peaks, but both the model and the aggregation strategy change. The direct comparison within ridge is the test of aggregation.

On the [1,587 trust-days supporting all three donor windows](windows.csv), 14, 28 and 56 earlier joint dates yielded temperature-minus-climatology peak CRPS changes of −0.384, −0.400 and −0.360 points, respectively. All three intervals excluded zero. The change against calendar alone depended more on case selection. At 28 donors it was −0.254 [−0.632, +0.125] on this smaller panel. Of the 3,999 bootstrap draws, 3,949 contained every trust and were retained for this sensitivity.

## Figure and sample

Use [coincidence](coincidence.pdf) across the page, then [changes](changes.pdf) and [coverage](coverage.pdf) side by side. The exported sizes are 7.24 × 2.64 in and 3.54 × 2.84 in. Each file has an accompanying table of the plotted values. All panels concern the same 1,924 scored trust-days, 92,352 half-hours on 311 dates at 71 sites in 12 trusts. The denominator for a trust is the sum of its sites’ mean half-hourly imports during estimation.

**Panel A** shows the percentage of scored days when the gap exceeds each threshold, averaged over trusts of each size. The gap is 100 × (1 − coincident peak / sum of site peaks). Three trusts with two sites contribute 490 days, five with three to six sites contribute 942 and four with seven to sixteen sites contribute 492.

**Panel B** shows the first forecast minus the second in scaled CRPS points, with negative values favouring the first. The first four comparisons use Chronos-3 Large. The first two use past error ranks. The next two use issued temperature. The final row compares site and direct ridge forecasts with issued temperature. **Panel C** shows the achieved coverage of central 80% intervals. The first three rows use Chronos-3 Large. Both ridge forecasts use issued temperature. All temperature forecasts retain the calendar.

## Reproducible definitions for Methods

We forecast the sum of participating sites within each multi-site trust at each half-hour and the maximum of these 48 sums. Only 2,269 of 4,104 candidate trust-days had every member eligible and all original half-hours on a date without a clock change. A further 345 days lacked 28 earlier joint error vectors. At 16:30 on D−1, the newest possible completed date is D−2. The oldest of 28 donors was typically 31 calendar days back and could be 169 days back. Each trust contributed 64–289 scored days.

Each model uses its own last 28 complete test dates for that roster. To combine archived marginal forecasts, rank observed minus median errors separately by site and slot after dividing each error by its 80% interval width, floored at 1% of the site’s estimation mean. Tie-break by date. Assign the current quantile at (rank − 0.5)/28 to the corresponding historical date. Match all sites and slots by date, sum sites for each half-hour and then take each path’s daily maximum. The shuffled control independently permutes whole paths within each site and averages scores over eight repetitions. The common-rank control adds site quantiles at each of the 13 probabilities and then takes each probability’s maximum across slots.

The direct control fits separate ridge regressions of the trust total at each half-hour and of its observed coincident peak. The site control fits the same regressions to each member’s half-hours and then sums paths. Both train on identical jointly complete days beginning June 2023, expanding every 28 days using only dates closed before the first issue of the block. Each fit uses 223–1,006 days, standardised predictors, an unpenalised intercept and penalty 10 on the sum of squared coefficients against the sum of squared errors. This is a fixed exploratory control. It does not tune the penalty on the test data.

Divide responses and demand features by the preceding week’s mean through issue. Include its logarithm, the means of three 11-slot bands on the issue day, the means of four six-hour bands on D−2, D−7, D−14, D−21 and D−28, annual sine and cosine, weekday indicators with holidays treated as Sundays, and target and issue holiday flags. Temperature adds four six-hour means and daily mean positive deviations below 14 and above 20 °C from the issued forecast. For a trust, weight site temperature forecasts by pre-issue weekly mean import before deriving features. Add the previous 28 completed days’ forecast error vectors in normalised units to the current fitted responses, restore the current scale and floor at zero. The direct peak regression gives a separate marginal distribution. A sensitivity takes maxima of the directly forecast half-hour paths.

For each target, interpolate sorted scenario values at midpoint probabilities to 0.05, 0.10, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.90 and 0.95. All arms use the exact CRPS of the piecewise-linear quantile function through those 13 points with constant tails. Average loss within trusts as a percentage of the fixed estimation denominator and weight trusts equally. Intervals use the 2.5th and 97.5th percentiles over 3,999 paired resamples of 14-day calendar blocks across all trusts. They condition on these trusts, observed dates, fitted models and donor paths.

## Rebuild

Run [compute.py](compute.py) and [verify.py](verify.py) in sequence using the repository virtual environment and the saved v2 arrays. Then run [coincidence.py](coincidence.py), [changes.py](changes.py) and [coverage.py](coverage.py). The plots read frozen aggregate tables. [The path functions](_paths.py) call the archive’s [crps13](../../../../code/scripts/hospital_forecast_v2/score.py). The checks independently integrate squared CDF errors in observation space and verify every paired point estimate against the corresponding score levels. [Scores](scores.csv), [paired contrasts](pairs.csv), [sample](sample.csv) and [peak gaps](diversity.csv) contain aggregate results only. For the main contrasts select metric crps and block_days 14. All changes are the first forecast minus the second.
