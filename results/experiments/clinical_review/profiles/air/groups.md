# Air-quality forecasts and electricity forecast errors

These analyses ask two questions. Do day-ahead forecast errors differ across sites with different earlier pollution forecasts? Within a site, are forecast errors different on days with unusually high predicted concentrations?

**Part II design only.** The following output names refer to a future run. No forecast results are reported here.

## What the comparison measures

The electricity forecasts are frozen Chronos 3 Large day-ahead predictions with a bank holiday indicator and issued temperature, using the existing 16:30 local issue and up to 32,768 half hours of history. Air quality enters only when grouping errors. Predictive value from adding a feature requires a separate forecast comparison.

The six daily concentrations are forecast PM₂.₅, PM₁₀, NO₂, O₃, SO₂ and CO in µg/m³. Each value is the mean over the target UK calendar day of hourly CAMS surface forecasts initialised at 00 UTC the previous day. The nearest grid cell to the site postcode is the spatial unit. The 77 clinical sites occupy 52 distinct cells. These are outdoor model forecasts. They cannot establish personal exposure, indoor air quality or a health effect.

Support (`group_support.csv`) reports common dates, with no interpolation. Every historical date must have all six species at every site. Historical summaries use 1 June 2024 to 30 May 2025 inclusive, regardless of meter coverage. Historical concentrations determine every threshold and site tier. The later electricity test period spans 1 June 2025 to 8 May 2026.

## Between sites

For each species separately, we calculate the earlier mean of daily forecasts at each site. Sites at or below the first tertile are in the lower tier. Values above the second tertile form the upper tier. Identical values stay together, including sites sharing a cell. Tier sizes can therefore differ.

Tier composition and scores (`groups.csv`) includes the three clinical service groups and four pre-test electricity profile clusters. The cluster columns combine a weaker or stronger weekday cycle with lower or higher variation. All 1,199,016 original, scored half-hours from 25,206 site-days enter, including observed slots on partially metered dates. No contemporaneous pollutant forecast is needed for this comparison. We average errors within each site before giving sites equal weight.

Tier contrasts (`group_contrasts.csv`) compares upper with lower tiers, repeats the comparison giving each occupied cell equal weight and shows the range after omitting one trust at a time. Spearman correlations use all sites' earlier mean concentrations and their later scores. Service mix, geography, shared cells and site scale can all contribute to differences between tiers.

## Within sites

Matched differences (`group_matched.csv`) use later dates with all 48 original readings, excluding clock changes. The matching pool requires every pollutant at every site on that date. A high day exceeds the site's own 90th percentile on the earlier common calendar. This is a relative threshold, with no clinical or regulatory interpretation. A lower day is any other eligible day at that site in the same year, month and weekday. Each matched high day is compared with the mean across all qualifying lower days. We average across high days within site, then across sites. A lower day can be used for more than one high day. The table counts both distinct comparison site-days and all pairs. High days without a match do not enter.

Four comparisons repeat the matching and threshold calculation.

* **local** uses the site's concentration forecast.
* **local_weather** uses that same threshold, removes bank holidays on both sides and requires a difference of at most 2 °C in the issued mean temperature. This changes the matched sample.
* **prior_1_3** averages the three preceding daily concentration forecasts and uses the site's earlier 90th percentile of this three-day average. **prior_1_3_weather** also matches forecast temperature and removes bank holidays.
* **area** uses the daily mean across all occupied cells, each counted once. This represents shared conditions across the study sites.
* **local_minus_area** uses the difference between the site's forecast and that equal-cell mean. A high day in this comparison has an unusually large local departure. It need not have a high absolute concentration.

The **high_minus_lower** column is positive when the metric is higher on high days. **temperature_difference_c** gives the corresponding mean temperature contrast. We also give the equal-cell and equal-trust contrasts, ranges omitting one trust or one year-month, and exploratory 95% percentile intervals from 1,999 draws resampling entire trusts with replacement. Each sampled trust carries its constituent sites. Month omissions drop sites with no remaining pair. These checks vary the scoring sample with all forecasts and thresholds held fixed.

## Units and limitations

CRPS integrates the full 103-level quantile function, linearly interpolated with constant tails. MAE uses the median forecast. Bias is the median forecast minus the observation. Positive bias indicates overprediction. CRPS, MAE, bias and central 80% interval width are percentages of each site's pre-test mean half-hour import. The columns ending in **_kwh** retain kWh per half hour. Coverage is the percentage inside the central 80% interval, including endpoints. Changes in scaled scores or coverage are in percentage points.

The same weather or pollution episode can affect many sites, including sites in different trusts. A trust bootstrap alone cannot capture that dependence. Some high days concentrate in a few months. Examine matched dates, month omissions, temperature differences and cell-weighted results alongside the point estimates. These exploratory comparisons do not adjust for multiple testing, establish causality or test generalisation to an unseen trust.

Run `.venv/bin/python -B code/scripts/hospital_profiles/air_groups.py` from the repository root with the complete CAMS archive. With the separate `--forecast-checks` option, the driver calls `run(d, r, fields, unique=unique)` after matching the grid. The four aggregate tables contain no site identifiers or individual predictions.
