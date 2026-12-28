# Does forecast difficulty persist at the same sites?

**66 of 77 sites remained in the same error third** across the two periods. Of 26 sites in the lower third, 24 stayed there. Of 26 sites in the higher third, 22 stayed there. The Spearman correlation between earlier and later site CRPS ranks was 0.899.

We grouped sites using only their earlier day-ahead forecast errors. The model was Chronos-3 Large with up to 32,768 half-hours of import history and the bank-holiday flag. Each site's mean continuous ranked probability score (CRPS) was divided by its fixed historical mean half-hour import and expressed as a percentage. Lower CRPS indicates better forecasts. Splitting the original 77 sites at the two empirical tertiles gave groups of 26, 25 and 26. The earlier forecasts cover 1 June 2024 to 30 May 2025, before the first held-out issue. The later forecasts cover 1 June 2025 to 8 May 2026. We kept the earlier labels for all comparisons. Weather, site type, estate characteristics and later errors played no role in assigning labels.

## Scores by earlier error group

| Earlier group | Earlier CRPS | Later CRPS | Later MAE | Weekly MAE | Bias | 95th percentile of absolute error | 80% interval width | 80% coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lower | 3.92 | 3.85 | 5.29 | 8.65 | −0.11 | 17.73 | 19.32 | 85.99% |
| Middle | 7.74 | 7.97 | 11.03 | 17.30 | −1.68 | 37.41 | 38.85 | 85.15% |
| Higher | 14.63 | 13.64 | 18.43 | 31.12 | −4.65 | 81.25 | 65.62 | 85.25% |

Only the earlier CRPS column uses the grouping period. Coverage measures the percentage of observations inside the stated interval. All other columns use percent of the site's historical mean import. Bias is the median forecast minus observed import. Each site contributes equally after computing its own statistics, including its 95th percentile. The weekly comparator uses the same slot one week earlier with the benchmark's history fill for gaps.

The higher-error group had more than three times the interval width of the lower group, with similar observed coverage. Both groups exceeded the nominal 80%. The higher group's negative bias indicates average underprediction. The difference in later CRPS was 10.96 percentage points on weekdays and 6.69 on weekends. These comparisons use a common historical denominator across day types.

## Checks and limitations

- The held-out higher-minus-lower difference was 9.79 percentage points. Removing one trust at a time while retaining labels gave differences of 9.20–10.20 points and correlations of 0.886–0.947. These ranges measure sensitivity to sample membership. They do not measure performance at a new trust.
- The rank correlation was 0.940 using each period's own observed mean for scaling and 0.952 among the 60 sites with at least 90% of all ordinary half-hours scored in each period. Using only complete days gave 0.899.
- All 77 sites had lower held-out MAE with Chronos-3 than with weekly persistence. Earlier CRPS correlated with later weekly MAE ranks at 0.888, suggesting that some sites are harder to forecast across methods.
- Scores include 1,301,154 earlier and 1,199,016 later observed half-hours on eligible cases, excluding clock-change dates. CRPS integrates all 13 archived forecast quantiles with linear interpolation and constant tails beyond the 5th and 95th percentiles. The benchmark denominator uses mean imports from 1 June 2023 to 30 March 2025. The same-site comparison cannot establish why errors persist or predict the error group of an unobserved facility.

Run `.venv/bin/python code/scripts/hospital_profiles/site_difficulty.py`. The output files give group scores, sensitivity checks and transitions. Only the transition table reassigns later thirds for comparison. The function `load_difficulty()` returns the earlier labels in memory for local joins.
