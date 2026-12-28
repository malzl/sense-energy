# Daily imports, recorded visits and forecast air pollution

This retrospective analysis asks whether ordinary weekdays with different forecasts of local air pollution also had different imports or visit counts. The forecasts describe concentrations in the CAMS grid cell nearest each site. A hospital location cannot establish personal exposure, the reason for a visit or a causal pathway.

## Reading the estimates

Use the `single` rows for `all` imports and `linked` visits in [associations.csv](associations.csv). Each regression contains **one pollutant** measured in two windows, the target date and the mean of the three preceding calendar dates. The coefficient is the difference in the outcome as a percentage of the site's typical weekday total per one within-site standard deviation of that window, holding the other window and weather controls fixed. A positive estimate means a higher outcome. The concentration scale is linear.

The six species are PM₂.₅, PM₁₀, nitrogen dioxide, ozone, sulphur dioxide and carbon monoxide. For each UK calendar day, use the daily mean of the hourly points in the previous 00 UTC forecast. Earlier days use their own preceding runs. Standardize each window separately at each site over common pretest forecast dates with all four days available. The archive starts with the 24 May 2024 run. The first possible four-day window ends on 28 May 2024. The last permissible outcome is 31 May 2025.

## Design and checks

- Use non-holiday weekdays with all 48 original import readings. Recorded visits are available on uniquely linked site-days in 2024. The additional `linked` import rows use exactly those visit dates. Normalize each outcome to its site mean on retained days. Give each site equal total regression weight.
- Compare the same weekday at the same site within the same year and month. Remove these group means from every column. Fit separate weather adjustments at each site before estimating the common pollution coefficients. Controls include current mean temperature, its square, degrees above 18 °C, solar radiation, wind, relative humidity and log(1 + rain in mm), plus temperature and log rainfall at lags 1–3. These are retrospective weather controls.
- `acute` and `other` use the cohort's service categories. For each pollutant, `higher` contains sites above the cohort median of the pretest mean daily concentration. `lower` includes the median. Tied sites stay together. The `contrast` rows directly compare coefficients across the two disjoint groups, preserving common calendar shocks.
- `daily_lags` fits four separate coefficients jointly for days 0, 1, 2 and 3. `extended_weather` adds all current weather terms at each lag. `joint` includes both windows for all six pollutants. Their forecasts can be correlated, so interpret individual coefficients cautiously.
- The `adjust_shared` sensitivity includes the current and prior three-day mean across all 52 distinct sampled cells, giving each cell one vote. Separate site coefficients absorb this common time signal. The reported local coefficients retain the primary within-site units. They can be unstable when a pollutant tracks the common signal closely.
- An exploratory `away_holidays` check removes dates within three days either side of an English bank holiday, then repeats the calendar matching and refits the weather adjustments. This tests whether the pollution window overlaps a change in the week's working pattern.
- Require at least 30 common forecast dates, two observations per calendar group and 40 retained observations per site. Report estimates for at least five sites, three trusts and eight populated 14-day periods. Poorly conditioned fits are omitted.
- Approximate 95% intervals use scores summed over common 14-day calendar blocks and a Student reference with one fewer degree of freedom than blocks. The intervals are pointwise. `p_holm` adjusts the primary comparisons as one family of up to 24 and the subgroup contrasts as a separate family of up to 48. Other checks are descriptive. The omission bounds drop one trust at a time with the original grouping fixed.

The entry point is `air_observed.run(d, r, fields, unique=unique)` within the offline `air.py --analyse` workflow. The table records the actual dates and sample sizes for each fit. Only aggregate outputs are saved.

Contains modified Copernicus Atmosphere Monitoring Service information. [CAMS European air quality forecasts](https://doi.org/10.24381/a4005cee). Neither the European Commission nor ECMWF is responsible for use of this information. The output table carries the visit data attribution.
