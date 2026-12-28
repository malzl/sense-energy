# Does pollen add information about hospital imports?

Adding grass pollen to the weather adjustment made little difference to summer forecasts. The separate analysis of daily visits gives no clear support for an attendance explanation. Keep this as an exploratory check.

## Coverage and timing

We obtained 368 daily 00 UTC runs of the [CAMS European air quality forecasts](https://ads.atmosphere.copernicus.eu/datasets/cams-europe-air-quality-forecasts?tab=overview) for 1 March to 31 August in 2024 and 2025. Only a regional bounding box was requested. We matched the 77 sites locally to 52 distinct cells on the 0.1° grid. These are experimental surface forecasts from the ensemble product. The concentrations are measured in grains per cubic metre.

For each issue date, we selected the hourly values valid over the following UK calendar day from leads 23–47 hours. Both spring clock changes are accounted for. The extraction verified 8,830 valid hours per species per site across the two seasons. [Monthly coverage](coverage.csv) runs from 2 March to 1 September in each year. These dates differ by one day from the forecast run dates. The selected cycle is normally available before the 16:30 electricity issue. We have no archive of delivery delays.

The features are log₂(1 + mean concentration) on the target day and over days 1–3, 4–5 and 6–7 before it. Each earlier day uses the forecast from the preceding 00 UTC run. The separate 4–5 day window was motivated by a [London admissions study](https://pubmed.ncbi.nlm.nih.gov/28500390/). This choice supplies a hypothesis about timing. The hospital grid cell does not establish patient exposure or clinical activity.

## Retrospective associations

The [ordinary weekday analysis](associations.csv) covers 12,347 complete site-days before June 2025, with all eight grass and birch terms fitted jointly. It compares the same site, weekday, year and month with at least two observations per stratum. Each site has separate adjustments for nonlinear temperature, sunlight, wind, humidity, rain and recent temperature and rain. Sites have equal weight. Coefficients use percentage points of each site's mean on the analysis days, per doubling of one plus the window mean concentration.

For grass at 4–5 days the difference in imports was −1.55 points (approximate 95% interval −2.85 to −0.25). For visits it was +4.14 (−2.49 to +10.78) across 2,555 site-days at the 23 linked sites in 2024. The estimates change sign with the lag window. There are only 20 shared fortnight blocks for imports and 13 for visits. These pointwise intervals cover many related comparisons, with no adjustment for multiple tests. Neither the sign nor the timing identifies a mechanism.

## Internal Part II check · Paired summer forecast test

Fit the same [weather correction](../lags/README.md) with and without pollen using 6,912 site-days in June–August 2024. Test on 6,830 site-days in June–August 2025, with 323,780 observed half-hours over 92 dates. The table uses all 103 Chronos-3 Large quantiles, equal site weights and the fixed historical import denominator. CRPS and MAE are percentages of that denominator.

| Inputs | CRPS | MAE | 80% coverage |
|---|---:|---:|---:|
| Frozen model with calendar and temperature | 7.6935 | 10.5840 | 81.23% |
| Weather correction | 7.7075 | 10.5795 | 79.68% |
| Weather and target-day grass | 7.7080 | 10.5800 | 79.68% |
| Weather and all grass windows | 7.7075 | 10.5791 | 79.68% |
| Weather and only grass 4–5 days earlier | 7.7073 | 10.5790 | 79.68% |
| Weather and all grass and birch windows | 7.7126 | 10.5867 | 79.62% |

Relative to weather alone, grass at 4–5 days changed CRPS by −0.00029 points (paired block range −0.00073 to +0.00039). The corresponding change when adjusting both location and spread was −0.00021 (−0.00057 to +0.00044). The high-grass subset had only 27 distinct dates above the 2024 summer 90th percentile of 53.91. Birch concentrations were near zero in summer. This comparison cannot evaluate forecasting through the spring birch peak. See [location](forecast_location.csv) and [location and spread](forecast_location_scale.csv) for the actual reference of each contrast.

## Reproduction and credits

Use the repository Python with [cams.py](../../../../../code/scripts/hospital_profiles/cams.py) and the date pairs 2024-03-01 2024-08-31 and 2025-03-01 2025-08-31 for the two archive requests. Existing monthly files are reused. The offline steps are pollen.py then pollen_forecast.py with the local weather and v2 archives available.

Contains modified Copernicus Atmosphere Monitoring Service information (2024, 2025). [CAMS European air quality forecasts](https://doi.org/10.24381/a4005cee). Neither the European Commission nor ECMWF is responsible for use of this information.

This product contains data provided by The Oxford Partnership. Other than providing certain data sets, The Oxford Partnership has not been involved in the development of this product and accepts no responsibility whatsoever for the accuracy, completeness or reliability of this product, nor for any advice contained within it or for the use or reliance any reader may give to it.

## Does local grass pollen improve on a shared regional signal?

The [geographical check](geo.csv) compared every site postcode centroid with all 4,800 grid cell centres by great-circle distance. All 77 matches agreed with selecting the nearest latitude and longitude separately. The median distance was 3.74 km, the 95th percentile 6.13 km and the maximum 6.23 km. All 368 runs had the same grid. Of the 52 sampled cells, 36 served one site each and 16 served the remaining 41 sites, with up to seven sites in one cell.

For the shared predictor we averaged forecast grass concentrations across the 52 distinct cells, weighting each cell once each day regardless of import availability. This represents the study locations. We used the same four time windows and applied log₂(1 + concentration) after averaging. We then fitted the same weather correction with either the shared series or the local grid cell. Negative differences favour the local series.

| Correction | Local CRPS | Shared CRPS | Local minus shared, points (paired 95% block range) | Sites with lower local CRPS |
| --- | ---: | ---: | ---: | ---: |
| Location | 7.70752 | 7.70886 | −0.00134 (−0.00457 to +0.00145) | 34/77 |
| Location and spread | 7.71049 | 7.71203 | −0.00154 (−0.00547 to +0.00174) | 36/77 |

Local and shared grass forecasts gave nearly identical results overall. For the location correction, MAE was 10.5791 with local grass and 10.5810 with the shared series. Coverage was 79.68% and 79.67%, respectively. Among 11 acute sites, the location correction gave a difference of −0.01224 points (−0.02764 to −0.00038), with six sites improving. This small subgroup contrast is exploratory. The 92 test dates span only seven 14-day blocks, and the intervals omit adjustment for multiple comparisons. The high-grass subset had 27 distinct dates, below the 30-date threshold for a block range.

In both forecast tables, `grass_shared` compares the shared predictor with the weather correction alone. `local_vs_shared` reuses the fitted `grass_lags` predictions and pairs them with `grass_shared`. The [geographical helper](../../../../../code/scripts/hospital_profiles/cams_geo.py) runs during both offline steps.
