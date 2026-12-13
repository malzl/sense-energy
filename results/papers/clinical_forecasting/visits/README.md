# Daily visits and grid import in 2024

[Week profile](visits_week.pdf) · [Month profile](visits_month.pdf) · [Week data](visits_week_data.csv) · [Month data](visits_month_data.csv) · [Sensitivity checks](visits_checks.csv)

**Caption suggestion.** Daily visits inferred from mobile phone data and grid electricity imports at 23 clinical sites in 11 NHS trusts. The weekly profile covers 7,691 site-days across 356 dates. The monthly profile covers the 5,568 weekday site-days across 254 dates. Both exclude bank holidays and clock changes. At each site we divide each period's average daily total by the corresponding mean on non-holiday weekdays in 2024. The dashed line marks 100%. Lines show medians and shaded bands the interquartile range across sites. March has 22 contributing sites. All other points have 23.

## Reading the figure

- On the 2,123 matched weekend site-days, the median site retained 55.4% of its weekday visits and 85.7% of weekday grid import. Visits fell proportionally more at 22 of 23 sites. These estimates pool Saturdays and Sundays within each site.
- December weekday visits reached 147.6% of the annual weekday mean at the median site. Grid import reached 106.4%. December weekday visits exceeded January–October averages at all 23 sites. One year cannot distinguish a recurring seasonal pattern from a change in activity or reporting.
- Requiring 10 matched ordinary weekdays in every month leaves 21 sites. All four headline medians agree to one decimal place. Using every available non-holiday, non-clock-change date without conditioning on electricity coverage gives weekend visits of 55.2%.
- The source records daily visits. It cannot resolve intraday profiles or identify patients, admissions, occupancy or staff. Repeat visits may count. The comparison is descriptive. Forecast-time availability of the daily counts remains unknown.

## Sample and provenance

The [linkage routine](../../../../code/scripts/research_scope/updated_mobility.py#L31-L65) reads the NHS daily table and 625 polygons in the governed `updated_mobility.zip`. It matches postcode points to April 2026 polygons, retaining one-to-one matches. Of 77 [clinical sites](../../../experiments/hospital_forecast_v2/ledger.json), 27 had a spatial match and 23 were unique. Those 23 are also the exact intersection with the separate 31-site visit forecasting sample. The profiles cover January–December 2024. This differs from the shorter transfer experiment.

All 23 sites had 366 visit counts. The [electricity panel](../../../../code/scripts/hospital_forecast_v2/build_panel.py#L1-L20) supplies original local half-hourly import in kWh. We drop 46 clock-change site-days, 516 further site-days missing at least one original half-hour and 165 complete bank-holiday site-days. Each site contributes the same dates to both measures. Sites count equally in each median.

## Reproduction and acknowledgement

Run from the repository root in the project environment. The first script needs the governed archive, geocodes and the two rosters. Both plotting scripts read only the aggregate tables.

```bash
.venv/bin/python results/papers/clinical_forecasting/visits/visits_data.py
.venv/bin/python results/papers/clinical_forecasting/visits/visits_week.py
.venv/bin/python results/papers/clinical_forecasting/visits/visits_month.py
```

The archive's ESC3888-3.0 agreement, sections 5 and 7 and schedules 1 and 3, covers research use and attributed outputs. The supplied Schedule 3 has no additional checked conditions. Keep the source archive and linkage private. Retain the following credit in the paper. It also appears in each export's metadata or attribution field.

This product contains data provided by The Oxford Partnership. Other than providing certain data sets, The Oxford Partnership has not been involved in the development of this product and accepts no responsibility whatsoever for the accuracy, completeness or reliability of this product, nor for any advice contained within it or for the use or reliance any reader may give to it.
