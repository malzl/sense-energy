# Pretest electricity profiles

These four groups summarize two continuous scores. Use them to describe performance within the 77-site cohort. The labels describe electricity imports and carry no clinical interpretation.

| Cycle | Week-to-week variation | Sites | Trusts | Weekday rise | Weekend drop | Weekly change | Uncertain |
|---|---|---:|---:|---:|---:|---:|---:|
| Weaker | Lower | 20 | 12 | 39.1% | 11.2% | 5.5% | 1 |
| Weaker | Higher | 18 | 6 | 18.9% | 7.5% | 11.8% | 1 |
| Stronger | Lower | 19 | 10 | 107.9% | 38.8% | 5.0% | 2 |
| Stronger | Higher | 20 | 11 | 70.4% | 29.5% | 11.8% | 3 |

Values are site medians. A trust may contribute sites to more than one group.

## What entered the grouping

We used original half-hourly imports on 1 June 2023 through 30 March 2025 in the fixed v2 panel, excluding bank holidays and clock changes. Existing panel screens use pretest data through May 2025. No site attributes, load magnitude, weather, later imports or forecast scores entered the fit. Trust membership was used only for validation and counting.

For each site and month, take the median import at each of the 48 local half-hours separately for weekdays and weekends. Divide each of three contrasts by the mean of the 48 weekday medians.

- **Weekday rise** is mean import from 09:00 to 17:00 minus the mean from 00:00 to 06:00 on the weekday profile. It may exceed 100% because the denominator is the full weekday mean.
- **Weekend drop** is the weekday profile mean minus the weekend profile mean.
- **Weekly change** is the median absolute difference between observed half-hours exactly seven local days apart within the same month.

Each included month requires over half the weekday and weekend readings separately, over 40% of weekly pairs and finite contrasts. Each site contributed 17–22 months. We took the median across months for each contrast and ranked sites. The cycle score averages the weekday-rise and weekend-drop midranks, which correlate at 0.80. The variation score is the weekly-change midrank. Both range from 0 to 100. Standardizing the two scores gives equal weight to cycle and variation.

## How stable are the groups?

We compared k-means with 2–6 groups and 32 starts per fit. Four groups had the highest mean silhouette (0.448) and ranked first in 210 of 300 resamples of whole months shared across sites. In 40 of 199 shuffles of the variation score among sites, the best silhouette across 2–6 groups matched or exceeded the observed value. Comparable separation can arise from the geometry of the two axes. Evidence for four distinct site populations is weak.

With four groups fixed, month resampling gave 95.4% mean assignment recovery. Leaving one of the 18 trusts out at a time, refitting ranks, scaling and centers, then assigning the omitted sites to the nearest center recovered 74 of 77 assignments. Group names were matched by maximum overlap on retained sites. The first and last 11 months agreed on 66 sites. Replacing ranks with standardized ratios recovered 59 assignments. These checks measure reproducibility within the cohort.

Seven sites had under 80% month recovery, a changed assignment when their trust was omitted, or a negative silhouette. For later comparisons, retain all 77 sites as the main sample, then check the other 70 separately and show the two continuous scores.

Run `.venv/bin/python -B code/scripts/hospital_profiles/site_clusters.py` to recreate `profiles.csv`, `selection.csv` and `sensitivity.csv`. The latter two report adjusted Rand indices (ARI), where 1 is exact agreement. Use `load_clusters()` for an in-memory join on `j`, or `load_assignments()` for the same rows with stability measures and the `uncertain` flag. Only aggregate outputs are saved.

## Day-ahead scores after grouping

We kept the pretest groups and continuous scores fixed. Chronos-3 Large with the holiday flag and issued temperature was evaluated on 1,199,016 observed half-hours from 1 June 2025 to 8 May 2026. CRPS uses all 103 native quantiles. Each site contributes its own mean loss divided by its fixed training mean import, in percent. Sites count equally. Interval coverage is the site-average percentage inside the central 80% interval. Negative bias means underprediction.

| Cycle | Variation | Mean CRPS, 77 sites | Mean CRPS, 70 sites | Coverage, 77 sites | Width, 77 sites |
|---|---|---:|---:|---:|---:|
| Weaker | Lower | 4.20 | 4.17 | 81.29% | 19.11 |
| Weaker | Higher | 9.94 | 9.61 | 80.94% | 44.49 |
| Stronger | Lower | 7.59 | 6.29 | 81.40% | 32.81 |
| Stronger | Higher | 10.16 | 10.53 | 81.33% | 43.92 |

Omitting the seven uncertain assignments preserved the ordering of group means, although the stronger-cycle, lower-variation mean fell by 1.30 points. The two higher-variation groups reverse order by median. The clearer distinction is between levels of variation.

Across all 77 sites, pretest variation correlated with later CRPS (Spearman ρ = 0.625), interval width (0.639) and bias (−0.412). Its correlation with coverage was small (−0.035). For the 70 sites these correlations were 0.629, 0.644, −0.413 and −0.046, respectively.

We compared feature additions on matched slots using the common 13 quantiles for all arms. Gains are reductions in normalized CRPS. The cycle score correlated with gains from adding a bank-holiday flag to history alone (ρ = 0.735, or 0.805 after exclusions). The variation score correlated with gains from adding issued temperature to the flag model (0.448 and 0.419). These associations describe where additional information improved forecasts.

`score_groups.csv` reports both samples. `score_axes.csv` gives rank correlations, partial rank correlations controlling for the other axis, and linear slopes per ten score points with both axes included. Omission ranges drop one trust at a time. They measure sensitivity to trust composition. Reproduce with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -B code/scripts/hospital_profiles/cluster_scores.py`.
