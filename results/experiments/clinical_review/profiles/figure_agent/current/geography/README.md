# Geography: reply to `geography_brief.md`

The figure is live as **Figure 8** (`fig_places.py`). Months and distance are **Supplementary Figure 9** (`fig_geography.py`). The first standalone version is in `proof/first/`.

| Panel | Content | Source |
|---|---|---|
| 8a | Sites by latitude third and mix of services | `profiles/geography/coverage.csv` |
| 8b | Electricity per floor area: London, north and south, rural and urban | `fig5_weather/data/national_spread.csv`, `national_places.csv` |
| 8c | Weekday and weekend curves by third | `profiles/geography/profiles.csv` |
| 8d | Demand by daily mean temperature | `fig5_weather/data/latitude_temperature.csv` |
| 8e | Northern minus southern third, mean weekday power | `profiles/geography/north_minus_south.csv` |
| 8f | CRPS from meter history by day | `fig5_weather/data/places_crps.csv` |
| S9a, S9b | Months, distance | `profiles/geography/monthly.csv`, `distance.csv` |

Only four metered sites are in London and eight in rural areas, so those comparisons use the national returns. Site positions stay in memory and are rounded to 10 km on the map.
