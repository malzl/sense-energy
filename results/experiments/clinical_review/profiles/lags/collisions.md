# Rain, humidity and nearby injury collisions

We found **no clear increase in local collision counts one to three days after heavy rain**. Same-day counts were somewhat higher, with substantial uncertainty over the full period. Daily totals cannot tell us whether rain preceded an individual collision. The records contain no link to hospital destinations, emergency attendances or electricity use.

## Local counts, 1 June 2023 to 31 May 2025

The [Department for Transport STATS19 archive](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data) recorded 204,798 police-reported personal-injury collisions on public roads across Great Britain during this period. We checked occurrence dates against local event timestamps. All 731 dates had records. Eight collisions lacked grid coordinates. The 77 clinical sites occupied 73 distinct geocoded locations. We assigned each collision once to its nearest location within 5 km, measured in British National Grid metres. There were no distance ties. The resulting 29,416 collisions fell to 28,907 after excluding bank holidays and clock changes. The analysis covers 711 dates and 51,903 area-days, including zero counts. Eligibility depends on the calendar and source coverage, independently of meter availability.

The comparison uses ERA5 daily liquid rain (precipitation minus snowfall water equivalent, bounded below at zero) and daily mean relative humidity at each location. Locations shared 35 distinct rainfall series. Rain reached 10 mm on 3,405 area-days covering 174 dates. Relative humidity reached 90% on 9,099 area-days covering 306 dates. The reference for each threshold includes **all** lower values, including lighter rain for the rainfall comparison.

| Days between weather and collision date | Rain ≥10 mm, calendar match | Rain ≥10 mm, joint weather | Humidity ≥90%, joint weather |
| --- | ---: | ---: | ---: |
| 0 | 1.040 (0.972–1.112) | 1.069 (0.998–1.145) | 0.980 (0.938–1.024) |
| 1 | 1.022 (0.964–1.083) | 1.034 (0.980–1.092) | 0.993 (0.941–1.048) |
| 2 | 1.008 (0.965–1.054) | 1.028 (0.983–1.076) | 0.925 (0.882–0.971) |
| 3 | 0.971 (0.935–1.008) | 0.984 (0.941–1.028) | 1.006 (0.956–1.058) |

Entries are daily count ratios with approximate 95% intervals. Conditional Poisson regression compares the same area and weekday within the same year and month. The calendar model fits one threshold and lag at a time. The joint model includes both thresholds at all four lags, plus wind speed, snowfall ≥1 mm water equivalent and piecewise linear temperature (knots at 5, 15.5 and 20 °C) at each lag. Sandwich intervals cluster by calendar month across all locations and use a t reference with 23 degrees of freedom (11 for 2024 alone). They assume independence across months and omit adjustment for multiple comparisons.

## Sensitivity and interpretation

Within 2 km, 8,242 collisions gave a same-day rain ratio of 1.102 (0.987–1.231) after weather adjustment. For 2024 alone, the 14,278 collisions within 5 km gave 1.135 (1.038–1.241). Neither check showed a clear increase after one to three days. The lower count two days after high humidity was less precise within 2 km, at 0.922 (0.835–1.019). The unequal reporting of collisions, local traffic volumes, shared weather patterns and multiple comparisons limit interpretation. These ratios describe reported counts. Estimating risk per journey would require traffic exposure.

Reproduce with `.venv/bin/python code/scripts/hospital_profiles/lag_collisions.py`. The two aggregate CSV files give coverage and all estimates. Matched exposure counts include strata with both above-threshold and lower readings. Source files contain public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). See [DfT coverage guidance](https://www.gov.uk/government/publications/road-accidents-and-safety-statistics-notes-and-definitions/road-casualty-statistics-overview-and-coverage).
