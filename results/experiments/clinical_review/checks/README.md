# Forecasts of peak time and high imports

## How much information does the temperature forecast add?

The daily paths contain both a peak magnitude and a peak time. We used the archived Chronos-3 Large half-hourly quantiles and the ranks of 28 earlier complete daily errors. We took the half-hour of maximum import in each path. The resulting distribution assigns probability to each of the 48 local half-hours. Each tied maximum receives an equal share. All predictors were available at the 16:30 forecast origin on the preceding day. We checked the weather classification against all 48 temperature forecasts for every target.

![Timing of observed and forecast peaks](peak_time.png)

**a** The complete-day comparisons use the [calendar matching analysis](../timing/README.md). History covers June 2023 to May 2025. Cold indicates the share of peaks from 08:00 to noon on cold mornings and matched moderate mornings. Hot indicates the share from noon to 18:00 on hot afternoons and matched moderate afternoons. **b** The earlier forecasts use a different sample because they require 28 earlier days with complete forecast errors. Both panels use the test period ending on 8 May 2026.

We scored the distribution of time with CRPS in hours. For every half-hour boundary before midnight, we took the squared difference between the forecast probability of a peak up to that boundary and the indicator that the observed peak had already occurred. We summed over boundaries and multiplied by 0.5 hours. For ties in the observations we averaged the scores over the tied times. This measure treats the day as an ordered interval from midnight and makes a large distinction between 00:00 and 23:30. It does not report the absolute difference between two point predictions.

| Sample of acute hospitals | Site days | Calendar | Seasonal temperature | Issued temperature | Change from calendar, 95% interval across dates and trusts |
|---|---:|---:|---:|---:|---:|
| Earlier forecasts, all | 3,288 | 1.330 | 1.308 | 1.224 | −0.106 [−0.176, −0.061] |
| Test forecasts, all | 3,043 | 1.455 | 1.408 | 1.343 | −0.112 [−0.169, −0.067] |
| Earlier forecasts, hot afternoons | 225 | 1.861 | 1.878 | 1.621 | −0.240 [−0.501, 0.033] |
| Test forecasts, hot afternoons | 297 | 1.949 | 1.934 | 1.631 | −0.318 [−0.544, 0.037] |

The temperature forecast reduced the average score at all 11 acute hospitals in each period, both relative to the calendar and relative to seasonal temperature. On hot afternoons the reduction relative to the calendar occurred at 8 and 10 hospitals. The earlier forecasts covered 41 dates with hot afternoons, compared with 53 test dates. On the test dates, the average forecast probability of an afternoon peak was 42.0% with calendar inputs, 41.1% with seasonal temperature and 47.9% with the issued forecast. The observed share was 47.8%. Agreement in this average does not establish calibration across events or sites. Over all test dates the same temperature model predicted a 29.9% share compared with 24.6% observed.

To separate the contribution of the marginal forecasts from that of the dependence estimates, we replaced the calendar quantiles with the temperature quantiles and retained the calendar error ranks. On hot afternoons this reduced the score from 1.861 to 1.661 hours in the earlier year and from 1.949 to 1.673 hours in the test year. Most of the difference arose when we changed the marginal forecasts. A simple forecast of timing based on the last 28 complete days scored 1.970 and 2.044 hours on these same subsets.

We used fixed local weather thresholds at the upper and lower deciles of the relevant issued temperatures. Thresholds for the earlier forecast archive use June 2023 to May 2024. Thresholds for the later archive use June 2023 to May 2025. Earlier scores run from 30 June 2024 to 30 May 2025. Test scores run from 30 June 2025 to 8 May 2026. Both are retrospective. Days when the clocks change and incomplete days are excluded.

The paired intervals use 3,999 sets of positive exponential weights on shared 14-day calendar blocks. The wider intervals in the table give each trust an additional independent exponential weight. We normalise within site across dates before we average over sites. The comparison on hot afternoons spans only nine earlier and six test blocks. Leaving out each block in turn gives reductions of 0.114–0.287 and 0.126–0.399 hours respectively. Leaving out each trust in turn gives reductions of 0.181–0.279 and 0.232–0.354 hours. The subsets overlap, and these comparisons are exploratory.

## Does better coverage also improve forecasts of high imports?

We calculated [threshold-weighted CRPS](https://cran.r-project.org/web/packages/scoringRules/vignettes/article_weighted_scores.pdf) above the historical 90th, 95th and 99th percentiles of daily maxima for each site. Each threshold uses complete days from June 2023 to 30 May 2025. Depending on the site, 240 to 726 days qualify. The score integrates the squared difference between the forecast and observation distribution functions above the threshold. We evaluated all 21,240 forecasts, including days when observed demand was below the threshold. This preserves a penalty for false alarms. We integrated the piecewise linear quantile function exactly and checked that a threshold of zero recovers ordinary CRPS.

There were 1,297 observations above the historical 95th percentile, including 77 at acute hospitals. In this part of the distribution, the capped historical rank forecast scored 1.400. The normal extension improved overall interval coverage but increased the score for high imports by 0.055 [0.036, 0.076]. The normal extension with calibration scored 1.381, a difference of −0.019 [−0.044, 0.005]. The better central coverage therefore does not establish a gain in predicting high imports. The alternative direct and Gaussian comparisons appear in [benchmark.csv](benchmark.csv). The intervals here use 3,999 paired resamples of 14-day blocks, conditional on the sites in the study.

## Reproduction

First run the [dependence](../dependence/README.md), [calibration](../calibration/README.md), [direct](../direct/README.md), [published model](../published/README.md), [timing](../timing/README.md) and [heat](../electrification/README.md) analyses. Then run the following commands at the repository root.

~~~sh
A=results/experiments/clinical_review
export MPLCONFIGDIR=/tmp/mplclinical
.venv/bin/python -B "$A/checks/forecast_timing.py"
.venv/bin/python -B "$A/checks/high_peaks.py"
.venv/bin/python -B "$A/checks/benchmark.py"
.venv/bin/python -B "$A/checks/plots.py"
bash "$A/checks/build.sh"
~~~

The full results include the [earlier](time_forecasts_earlier.csv) and [test](time_forecasts.csv) forecasts, the [earlier](time_pairs_earlier.csv) and [test](time_pairs.csv) differences and the [upper tail comparisons](high_peaks.csv). In the timing tables, the forecast with issued temperature is compared with the listed reference. The column for lower scores counts sites. The Monte Carlo comparisons in the upper tail tables average the scores of the replicates.
