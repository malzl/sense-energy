# Local outdoor air quality at English clinical sites

**The clearest association was with recent nitrogen dioxide forecasts.** It weakened when we accounted for the pollution pattern common to the study area. The data do not establish an independent local pollution signal or an attendance mechanism.

## How local are the forecasts?

All [714 forecast runs](audit.csv) from 24 May 2024 to 7 May 2026 passed checks for time, location, units and missing values. They give 17,136 valid hours per pollutant at each of the 77 sites from 25 May 2024 to **8 May 2026**. Each run supplies one following local day. We use the full period to describe coverage. The import and visit associations below end in May 2025 and December 2024 respectively.

The table describes 364 complete calendar dates from 1 June 2024 to 30 May 2025. All 52 grid cells contribute on every date. Each row partitions the variance of daily forecast concentrations across cells and dates.

| Pollutant | Range of cell means, µg/m³ | Shared changes by date | Stable differences by cell | Remaining local variation over time |
|---|---:|---:|---:|---:|
| PM₂.₅ | 7.33–11.51 | 86.8% | 1.8% | 11.3% |
| PM₁₀ | 10.88–16.05 | 85.4% | 1.9% | 12.7% |
| NO₂ | 5.42–25.05 | 55.4% | 22.9% | 21.7% |
| O₃ | 47.70–64.94 | 84.0% | 3.6% | 12.4% |
| SO₂ | 0.61–3.36 | 50.6% | 22.5% | 26.9% |
| CO | 154.74–199.39 | 83.8% | 5.5% | 10.7% |

A common daily value would miss substantial spatial differences for NO₂ and SO₂. For the particulate forecasts, much of the variation was shared across locations. These are patterns in the forecasts. We have no independent site pollution measurements here. The later months differ in seasonal composition, and the forecast system can change over time. Do not interpret changes between periods as a trend.

## Associations with imports and visits

The [ordinary weekday comparison](observed.md) covers **18,111 complete site-days** on 252 dates at 77 sites in 18 trusts. The linked visit comparison covers **3,243 site-days** on 149 dates at 23 sites in 11 trusts. Each model compares the same site, weekday, year and month, adjusting for current and recent weather. It includes the current concentration forecast and the preceding three-day average together. A one-unit change is one within-site standard deviation of that concentration window. Outcome differences are percentage points of each site's typical weekday total. The intervals below use 27 shared fortnight blocks for imports and 16 for visits.

| Pollutant | Same-day imports | Imports after 1–3 days, 95% interval | Visits after 1–3 days, 95% interval |
|---|---:|---:|---:|
| PM₂.₅ | +0.28 | +0.53 (−0.16 to +1.22) | −1.61 (−7.10 to +3.88) |
| PM₁₀ | +0.29 | +0.49 (−0.21 to +1.19) | −1.28 (−7.18 to +4.61) |
| NO₂ | −0.09 | +1.01 (+0.44 to +1.58) | −3.25 (−8.53 to +2.02) |
| O₃ | −0.07 | −0.86 (−1.79 to +0.06) | +4.47 (−0.96 to +9.90) |
| SO₂ | −0.05 | +1.05 (+0.36 to +1.74) | −3.67 (−9.43 to +2.10) |
| CO | +0.66 | +0.97 (+0.07 to +1.88) | −1.85 (−7.67 to +3.97) |

Each interval concerns one contrast. Of the [24 comparisons](associations.csv) across six pollutants, two windows and two outcomes, only prior NO₂ with imports passed a Holm adjustment at 5% (adjusted p = 0.029). No visit association survived that adjustment. The selection of windows, outcomes and covariates is exploratory.

### How stable is the NO₂ estimate?

| Specification | Difference in import, points | Approximate 95% interval |
|---|---:|---:|
| Main model | +1.01 | +0.44 to +1.58 |
| More weather controls at each lag | +1.36 | +0.41 to +2.31 |
| Exclude dates within three days of a bank holiday | +0.75 | +0.16 to +1.35 |
| Also adjust for the mean across 52 cells | +0.44 | −0.50 to +1.38 |
| Fit all six pollutants jointly | +0.70 | −1.07 to +2.48 |
| Acute hospitals only | +0.17 | −3.15 to +3.50 |

Removing one trust at a time gave +0.76 to +1.12 in the main analysis. The separate daily lag intervals each contained zero. The adjusted acute versus other-site difference was −0.95 (−4.40 to +2.50). The estimate is imprecise at acute sites and does not identify a service difference. Adjustment for the regional series reduces the amount of independent local variation. These comparisons cannot distinguish traffic, working patterns, heating, atmospheric conditions or other shared factors. A prospective test of incremental electricity forecast value belongs in Part II.

## Sources and spatial matching

The [CAMS European air quality forecasts](https://ads.atmosphere.copernicus.eu/datasets/cams-europe-air-quality-forecasts?tab=overview) provide hourly outdoor concentrations at 0.1° resolution. We used the European surface ensemble forecasts for fine particulate matter (PM₂.₅), PM₁₀, nitrogen dioxide (NO₂), ozone (O₃), sulphur dioxide (SO₂) and carbon monoxide (CO). The product documentation distinguishes CO as experimental among these six. Units are µg per cubic metre. Grass and birch are separate experimental [pollen fields](../pollen/README.md) in grains per cubic metre.

Only the regional bounding box from 50° to 56° N and 6° W to 2° E was requested. We used the existing [postcode centroids](../../../../../code/src/sense_energy/data/geo.py). The [geographical audit](geo.csv) checked the nearest cell by great-circle distance against all 4,800 regional cell centres. The median distance was 3.74 km, the 95th percentile 6.13 km and the maximum 6.23 km. Thirty-six sites had their own cell. The remaining 41 shared 16 cells, with up to seven sites in one cell. These fields cannot resolve many roadside differences or represent indoor conditions, personal exposure or a hospital catchment.

## Timing

For each day we selected the hourly points in the preceding 00 UTC forecast that fell inside the following UK local calendar day. Leads 23–47 cover both GMT and BST. Each daily mean includes 23, 24 or 25 hourly points as appropriate. CAMS lists the first 48 hours as normally available by 08 UTC. We cannot verify historical delivery times. The archive consists of forecasts, so conclusions about actual pollutant exposure would need independent evidence.

The [daily archive](audit.csv) and [monthly coverage](coverage.csv) distinguish the issue dates from target dates. Equal-cell summaries use each of the 52 sampled cells once. A study-area average is not representative of the UK. The [variance decomposition](variability.csv) separates daily fluctuations shared across the 52 cells, stable differences in cell means, and the remaining local day-to-day variation. These three contributions add to total variance on the complete cell-by-day panel. No averaging across sites is used to assign their concentrations.

The [association analysis](observed.md) examines daily grid imports and linked visits on comparable ordinary weekdays. The two time windows are the target day and the mean of days one to three earlier. The supplementary comparisons include higher and lower historical concentrations, service group differences and adjustment for the shared time series. The [later verification plan](groups.md) is held for Part II.

## Reproduction and credits

The download script uses the locally configured Copernicus Atmosphere Data Store credentials, with no site information in the request. The rolling archive may eventually lose the earliest runs. Retain the original NetCDF archives locally. The two products have different date ranges.

```bash
src=code/scripts/hospital_profiles
.venv/bin/python "$src/cams.py" --air 2024-05-24 2026-05-07
.venv/bin/python "$src/cams.py" 2024-03-01 2024-08-31
.venv/bin/python "$src/cams.py" 2025-03-01 2025-08-31
.venv/bin/python "$src/air.py" --analyse
.venv/bin/python "$src/pollen.py"
```

Contains modified Copernicus Atmosphere Monitoring Service information (2024–2026). [CAMS European air quality forecasts](https://doi.org/10.24381/a4005cee). Neither the European Commission nor ECMWF is responsible for use of this information. Postcode geography contains OS data © Crown copyright and database right.

This product contains data provided by The Oxford Partnership. Other than providing certain data sets, The Oxford Partnership has not been involved in the development of this product and accepts no responsibility whatsoever for the accuracy, completeness or reliability of this product, nor for any advice contained within it or for the use or reliance any reader may give to it.
