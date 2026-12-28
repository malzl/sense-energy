# Hospital electricity manuscript and analysis notes

**[Working manuscript](revision/main.pdf)** · [Supplement](revision/supplements.pdf) · [Overleaf](revision/nhs_hospital_forecasting_overleaf.zip) · [LaTeX](revision/main.tex) · [Build guide](revision/BUILD.md)

**22 December 2026** · [All eight figures with captions](revision/figures_1-8.pdf) follow the current article. The panel filenames retain their earlier numbering.

1. [Framework](revision/figure1.pdf), page 3. Two holidays illustrate why the same weekly routine can lead to errors in either direction.
2. [Hospital electricity demand and estate characteristics](revision/figure2.pdf), page 5. Daily profiles, mean power, floor area, connection capacity, seasonal variation and peak timing.
3. [Forecast accuracy](revision/figure3.pdf), page 9. CRPS and MAE by lead, reported CHP and day type. Tables 1 and 2 compare methods and calendar inputs.
4. [Site and peak errors](revision/figure4.pdf), page 10. Errors in kW by area, daily maxima, earlier variation and exceedances of the 99th percentile.
5. [Demand and local weather](revision/figure5.pdf), page 12. ERA5 profiles and comparisons within the same month and year.
6. [Weather forecasts](revision/figure6.pdf), page 14. The ensemble illustrates weather uncertainty. Panel d gives the quantile score of the 99th percentile. Table 3 compares forecasts with and without local temperature.
7. [Visits and grid demand](revision/figure7.pdf), page 16. Supplementary Table 14 covers the separate 2024 visits test and other inputs.
8. [Places](revision/figure8.pdf), page 18. London, north and south, and rural and urban sites in the national returns, then the metered sites and their forecasts by latitude. The [analysis](geography/README.md) and [Supplementary Data 4](revision/supplementary_data_4.csv) separate differences in weather and service mix.

**Timing and interpretation.** The daily issue is at 16:30 local time. Each half-hourly lead day starts at 16:30. The seven full dates for direct peak forecasts start at the following midnight and end 7.5 hours after the half-hourly horizon. The rank regressions described alongside Figure 4c describe the 77 study sites. Their percentages refer to variance in site ranks of peak CRPS. Eight of the eleven sites reporting CHP units are acute hospitals. Their annual returns do not establish when generators ran.

[Supplementary Data 2](revision/supplementary_data_2.csv) gives the meter-only benchmark. [Supplementary Data 3](revision/supplementary_data_3.csv) gives matched input comparisons for the 16:30 daily forecasts. Review identifiability of the site map before external circulation.

[Rolling design and checks](rolling/README.md) · [Progress](rolling/fresh_progress.csv) · [Forecast scores](rolling/cadence_scores/) · [Current figure notes](figure_agent/current/README.md)

The [previous working source](../editorial/archive/2026-12-21_before_figures_1_to_5.zip), [three-figure proof](figure_agent/integrated/main.pdf) and [15 December article](../editorial/archive/2026-12-15_editorial.zip) remain available for comparison. Page 2 draws on the [national ERIC checks](infrastructure/README.md) and [climate evidence](climate/README.md).

## Editorial sequence · Internal only

Always work from the full article in [revision](revision/). Retain its original layout, author block, artwork, references and supplement. Keep planning labels out of the manuscript and all figures. For every new figure or artwork change, the manuscript writer prepares a brief. The figure agent prepares the graphics and returns a suggested caption with each proof. The writer checks the proof and caption against the data, revises the wording and integrates both with the corresponding text. Use short outline bullets for new material awaiting analysis, leaving existing sections in place until their turn.

The [temperature proofs](figure_agent/current/temperature/CHECKS.md) for Figure 1d and Supplementary Figures 2d and 6b are integrated. Keep the seasonal temperature comparison in the supplementary sensitivity analysis only. The main weather comparison adds the issued forecast to meter history and the calendar.

### Historical notes · 21 December 2026

**Language.** Prefer “electricity demand from the grid”, shortened to “grid demand” after defining what the meter records. Explain once that electricity generated and used locally is excluded. Use kWh per half-hour for energy and kW for mean power. Carry “Buildings and energy systems”, “Calendar variables”, “Weather forecasts” and “Visitation data” into the inventory and prose. Explain that daily footfall is estimated from mobile phones, not a count of patients or people present at a particular time. Keep provider acronyms out of the short artwork labels and expand SENSE, ERIC and ECMWF in the relevant captions. The [existing source table](figure_agent/framework/inventory.tex) needs the broader source labels when the inventory is incorporated.

1. **Framework, still provisional.** Follow the [revised five-panel brief](figure_agent/framework/README.md). Show data and source coverage before the real seven-day forecast. Compare forecast families, then test additional information and spatial dependence. Explain probabilistic verification in 1d. Reserve 1e for a possible weather scenario. The single 6 October 2025 issue covers 336 half-hours on 7–13 October. The gap to midnight is 7.5 hours. Its 103 native quantiles and seven-day fan illustrate the model's output. The current benchmark uses 13 scoring levels at leads of 1, 2, 7 and 14 calendar days. Verify the final horizon protocol before revising Main, Methods or the benchmark tables. Peak timing is secondary.
2. **Clinical sites, ready to develop.** Introduce service types, then geography, daily routines, floor area and combined heat and power. New a/b/c/d correspond to old b/a/d/c. Keep the class colours and names explicit. Compare Saturday and Sunday separately with weekdays and bank holidays. Keep the original day-type definitions when quoting reductions. The additional capacity option covers 51 sites with positive agreed kVA in 2023/24. Avoid claims about spare capacity. Certificates represent buildings, with imperfect site linkage.
3. **Weather and visitation.** Introduce a single weather map and a local ensemble for the same issue, then daily visit estimates. Explain that the 13 sites sharing one weather grid point belong to three trusts. The 1 July 2025 example uses separate archives for the regional map and local curves. Distinguish forecast spread across weather members from predictive intervals for demand and variation across sites. The 2024 visitation example covers 15 sites with complete data for the illustrated fortnight, 23 in the matched descriptive study and 31 in the separate forecast comparison. No visitation overlaps the main test. Calendar effects appear with the profiles. Local air quality and spatial dependence are optional. Interpret the proposed spatial example as kriging of earlier errors, subject to confirmation.
4. **Later analyses.** Let the cross-site patterns motivate the forecast comparisons. Establish which variables were actually supplied at issue and which only describe sites. Include a finding for each returned results panel. Present site history, calendar, weather, earlier visits and other sites in that order. Distinguish other sites from other trusts. A scenario needs a credible forecast baseline and coherent heat and irradiance inputs. No future load projection, causal effect or resilience ranking is established.

The following notes contain updated analysis and use their own figure numbers. The [four numerical proofs](part1.pdf) are internal checks. Use the full manuscript for design and figure numbering.

[Site comparisons](context_groups.csv) · [Buildings](estate_patterns_area.csv) · [Weather lags](lags/README.md) · [Air quality](air/README.md) · [Pollen](pollen/README.md) · [GB demand](grid/README.md)

**What varies with hospital electricity imports?** Across sites, floor area tracked the level of grid imports. Within sites, the weekly schedule explained much of the apparent relationship with visits. Temperature had different associations in summer and winter and across hours of the day. In particular, all 11 acute hospitals had a positive summer afternoon association when the two summers were pooled. Eight showed it in both summers separately. These comparisons describe conditions at selected English clinical sites.

## 1   Which sites and dates enter the study?

[Selection](selection.csv) starts with 284 sites in the extract. The count of 146 covers electricity **or** gas. Half-hourly electricity is available at 134 sites with 170 meters. Of these, 117 sites have a clinical use. The existing screen retained **77 sites, 84 meters and 18 trusts across six English regions**. Eleven sites are acute hospitals, 26 are other inpatient sites and 40 are other clinical sites. These are selected clinical sites. An average across them is not a national NHS estimate.

The meter readings measure grid imports. On-site generation can change those readings even if consumption inside the buildings is unchanged. For the main series all retained meters at a site must have an original reading. Estimated, interpolated, zero and flagged outlier readings are excluded. The cohort requires at least 85% training coverage and a positive median. The monthly [coverage table](monthly.csv) uses the 77 sites as the denominator, even before all sites are reporting. The area plot uses available half hours on ordinary-length dates in June 2023–May 2025.

The [source and panel audit](cohort.json) found 4,434,289 valid half-hourly site totals from **7 December 2022 to 8 May 2026**. Excluding seven clock-change days leaves 4,415,282 readings and 87,497 complete site-days. A complete day has all 48 original readings. The source and rebuilt series both end before summer 2026. **Summer 2025** is the only June–August period in the existing test window.

| Existing split | Target window | Eligible day-one site-days | With all 48 readings |
|---|---|---:|---:|
| Training | 1 Jun 2023 – 30 Mar 2025 | 50,690 | 48,736 |
| Validation | 1 Apr – 30 May 2025 | 4,312 | 3,877 |
| Test | 1 Jun 2025 – 8 May 2026 | 25,206 | 23,467 |
| Summer 2025 within test | 1 Jun – 31 Aug 2025 | 6,830 | 6,156 |

At 16:30 local time a case needs at least 269 original readings among the preceding 336 slots and one among the preceding 48. A day with any scorable slot can enter a forecast comparison. A complete day can still lack enough prior readings. For example, 23,553 test site-days are complete before the history check. The [case counts](support.csv) include the existing lead-specific cutoffs, which prevent training and validation targets from crossing into the next period’s forecast issues. Rebuilding the panel reproduced the archived roster, arrays and day 1, 2, 7 and 14 case files. No dates were reassigned.

### Buildings and generation

The [2023/24 ERIC return](https://digital.nhs.uk/data-and-information/publications/statistical/estates-returns-information-collection/summary-page-and-dataset-for-eric-2023-24) provides gross internal area for 62 sites. Eleven reported fossil-fuel-led combined heat and power (CHP) units, including eight of the 11 acute hospitals. Forty-six reported zero units and five had no usable status. A further 15 sites lack a matching return. Keep these **20 unknowns** separate from the reported zeros in future comparisons. The older binary roster flag combines them. [Estate coverage](estate_coverage.csv) includes heat pumps, solar installations and lighting.

There is no site efficiency grade in the ERIC returns inspected. On 30 May 2025, 50 sites had a valid Display Energy Certificate at their postcode. Only 33 had a unique site postcode and one rated building, of which 25 had a healthcare description. Assigning a whole hospital the rating of a nearby building could mislead. Keep these as a sensitivity sample. See the [certificate audit](estate_certificates.csv) and [sources](estate_summary.json).

In the [62 matched sites](estate_patterns_area.csv), the rank correlation between floor area and mean grid imports was 0.901. Omitting each trust gave 0.889–0.918. Within the 11 acute hospitals it was 0.291. The relationship across all sites partly reflects how size and service mix vary together.

| ERIC gross internal area | Sites | Median of site mean imports | CHP units reported | Zero | Unknown |
|---|---:|---:|---:|---:|---:|
| 409–1,385 m² | 21 | 9.36 kW | 1 | 18 | 2 |
| 1,452–4,874 m² | 20 | 24.36 kW | 0 | 18 | 2 |
| 5,086–147,930 m² | 21 | 217.84 kW | 10 | 10 | 1 |

The [largest area group](estate_patterns_groups.csv) is heterogeneous. On the [168 ordinary weekdays](estate_patterns_chp.csv) with complete data for all 20 sites with known CHP status in this group, the median coefficient of variation of daily grid imports was 29.7% at the ten reporting units and 7.7% at the ten reporting zero. Even within this group their median floor areas were 90,348 and 16,619 m² respectively. Meter boundaries and on-site generation schedules are unknown. This comparison cannot isolate an effect of CHP.

Of the 33 [single-building certificate matches](estate_patterns_dec.csv), 28 also had an ERIC floor area and 17 of those areas agreed within 20%. The grid power per ERIC square metre rose across the three certificate bands, but each band had only 5–14 candidate matches. The certificate periods can also overlap the electricity measurements. Use this as a check of linkage quality only.

## 2   What changes when activity falls?

For [Figure 1](figure1.pdf) each site contributes its own average complete profile for each type of day between June 2023 and May 2025. Sites receive equal weight. The denominator for the curves is that site’s mean half-hourly reading on non-holiday weekdays. The [daytime comparison](calendar_summary.csv) instead uses the same hours, 08:00–18:00 local, for each type of day.

| Median reduction from ordinary weekday daytime imports | Weekend | Bank holiday |
|---|---:|---:|
| Acute | 22.9% | 28.8% |
| Other inpatient | 15.0% | 14.6% |
| Other clinical | 43.6% | 37.5% |

[Figure 2](figure2.pdf) aligns the same 15 sites for the fortnight around the spring bank holiday on 27 May 2024. The wider [2024 comparison](activity.csv) links visits unambiguously to 23 of the 77 sites in 11 trusts. It covers 7,856 complete matched site-days and 7,691 after excluding holidays. Median daily visits fell 44.6% at weekends and daily imports fell 14.3%. Visits fell more at 22 of 23 sites. The records give daily visit estimates, with no breakdown by hour or type of activity. The contrast alone cannot identify a fixed load.

The [paired site differences](activity_contrasts.csv) answer a slightly different question. At the median site the weekend reduction in visits exceeded the reduction in imports by **27.5 percentage points** (middle half of sites 15.2–37.9). This is the median of 23 differences. Subtracting the two separate group medians gives a different number. Scaling electricity in direct proportion to footfall would understate weekend imports at most sites.

On 5,568 ordinary weekday site-days, December reached 147.6% of the annual weekday mean for visits and 106.4% for imports. Relative to November, the [median changes](activity_december.csv) were +75.3% and −0.2%. Of 602 other visit areas, 500 reported on every day in 2024. The median change in this fixed set was +81.1%. Expressing each linked site's daily visits relative to the daily total in these 500 areas gave a median change of −1.0%. This check removes a common movement of unknown origin. One year of phone counts cannot distinguish seasonal activity from measurement changes.

### Do visits and electricity move together on otherwise comparable days?

We retained the same [7,666 matched site-days](activity_matched.csv) for each comparison. There are 23 sites in 11 trusts. We excluded 25 non-holiday observations with no second observation of that weekday in the same site and month. We correlated daily visit estimates and daily imports separately at each site and then averaged the correlations.

| Comparison | Mean site correlation | 95% month resampling interval | Positive sites |
|---|---:|---:|---:|
| Unadjusted | 0.284 | 0.219 to 0.344 | 22 |
| Same day of week | 0.096 | −0.034 to 0.174 | 15 |
| Same day of week within month | −0.020 | −0.054 to 0.024 | 10 |
| Also adjust for local daily weather | −0.029 | −0.061 to 0.013 | 8 |

The association was mostly accounted for by calendar patterns. After adjustment there was little evidence of a consistent additional same-day relationship. Weather controls use nonlinear temperature, sunlight, relative humidity, wind and log rainfall from ERA5. The intervals resample whole months together across sites 3,999 times and refit the adjustments. They describe only 12 months. The daily visit estimates do not distinguish reasons for visiting or resolve activity within the day.

A direct [comparison of high and low visit days](activity_extremes.csv) selects the dates with the most and fewest visits within each site, month and day of week. One group of two dates had identical counts, leaving 1,873 comparisons drawn from 7,664 site-days. Average any ties, divide each series by its site mean across eligible days and give each comparison equal weight within a site. The median high-minus-low gap was 46.6 percentage points of mean visits. For imports the gap was −0.02 points of mean daily imports (site quartiles −1.33 to +1.58). Eleven sites had higher imports. Selecting on visits relative to the 500-area comparator gave +0.05 points in imports, with 12 sites higher. These are descriptive contrasts. The gap in visits is large by construction.

**Visits have no overlap with the main test dates.** Only a comparison within the available 2024 dates can measure the extra information in these observations. Separate a retrospective same-day comparison from any operationally available lagged or forecast visits.

The new [KH03 archive](beds.md) duplicates the previous occupied-bed tables through June 2024. The separate NHS returns allow a release-aware total overnight occupancy ratio at 15 trusts covering 60 sites, including all acute hospitals. This supplies values on [19,599 test site-days](beds_asof.csv), drawn from three reference quarters. At issue the reference quarter was 51–234 days old. These returns describe slowly changing conditions across a trust. They cannot resolve daily activity at individual sites.

## 3   What does the weather comparison show?

In [Figure 3](figure3.pdf) the median site’s ordinary weekday imports were 111.5% of its two-year weekday mean in January and 91.1% in June. All 77 sites enter every [calendar month](seasonality.csv). For the weather comparison we kept 36,961 complete, non-holiday weekdays across sites from June 2023 to May 2025. Within each site we compared like weekdays within a given month and year, dropping cells with fewer than two observations. To adjust for temperature we also removed linear and squared daily temperature terms from both variables after calendar adjustment. Each [correlation](weather_associations.csv) compares one field with imports, then takes the median across sites.

| Day-ahead forecast | Unadjusted | Calendar | Calendar and temperature |
|---|---:|---:|---:|
| Mean air temperature | −0.475 | −0.199 | — |
| Net solar energy | −0.460 | −0.071 | −0.099 |
| Relative humidity | +0.302 | +0.004 | +0.046 |
| Wind speed | +0.033 | −0.081 | +0.046 |
| Precipitation, log(1 + mm) | −0.018 | −0.025 | +0.052 |
| Cloud cover | +0.062 | −0.066 | +0.062 |

Net sunlight retained a negative correlation at 60 of 77 sites after adjustment. Humidity’s large unadjusted association largely disappeared on matching the calendar. Correlated weather fields, time of day and differences between sites can all mask useful information. Only paired predictive comparisons can tell us what improves forecasts.

### Forecast timing and radiation

The [weather inventory](weather.md) checks local coverage against eligible forecast cases. For day one we use the previous day’s 00 UTC cycle and assume delivery by 08:00 UTC, before the 16:30 local issue. Original delivery times are unknown. The [site extraction](../../../../code/src/sense_energy/data/tigge.py) selects the nearest archived grid point. Six-hourly control forecasts are mapped to local clock time without a fitted bias correction or ensemble calibration. The seasonal reference trajectory and adjustments to electricity forecasts are separate steps. Six-hourly TIGGE values cover all eligible test cases for day one with the control plus ten perturbed members and for day two with the control. The descriptive comparisons use the control. Temperature, dew point, wind components and cloud cover are interpolated to local half hours. Wind speed and relative humidity are calculated before daily averaging. Cumulative precipitation and net surface shortwave energy are differenced within a run and apportioned by time overlap. [Negative increments](accumulations.csv) within the stated rounding tolerances were clipped to zero.

Net energy accounts for reflection. [Downward shortwave energy](https://codes.ecmwf.int/grib/param-db/?id=169) measures incident sunlight. All 51 IFS members cover this second quantity for 23,720 of 25,206 eligible day-one test cases and every eligible summer case in 2024 and 2025. The [summer comparison](summer_weather.csv) uses 07:00–19:00 BST. For each member, we difference cumulative energy at +42 and +30 hours and integrate temperature by the trapezoid rule over +30, +36 and +42 hours. We average across the 77 sites before taking member quantiles. Each point in Figure 3b is a forecast for one day. Two summers cannot establish a trend.

The local TIGGE control stops at +72 h. A seven-day comparison at a fixed issue requires [steps through +192 h](weather_horizons.csv). A [retrieval check](weather_sample.json) on the [ECMWF archive](https://ecds.ecmwf.int/datasets/tigge-forecasts?tab=overview) returned all seven requested fields at all 21 steps from +72 to +192 h on 24 June 2025. The full extension remains to be acquired and checked. Later forecast cycles would introduce information unavailable at issue.

## 4   Does the temperature association change with season?

[Figure 4](figure4.pdf) compares summer 2023 and 2024 with the winters of 2023/24 and 2024/25. For each site and season we remove year-by-month-by-weekday means from the 48 import readings and the day-ahead forecast of daily mean temperature. We fit a separate least-squares slope to each half hour and divide by that site’s mean import for the same half hour and season. The daily slope uses the sum of the 48 coefficients divided by mean daily imports. All slopes are expressed in percent per °C. Only complete ordinary weekdays in cells with two or more days contribute. We require 30 comparable days per fit. In the pooled analysis this retains 75 sites in summer and 77 in winter.

| Clinical use | Summer sites | Median summer slope | Winter sites | Median winter slope | Positive in both summers, among sites with two estimates |
|---|---:|---:|---:|---:|---:|
| Acute | 11 | +1.26% | 11 | −0.63% | 6 of 11 |
| Other inpatient | 25 | +0.42% | 26 | −0.99% | 12 of 23 |
| Other clinical | 39 | +0.23% | 40 | −1.50% | 19 of 38 |

At acute sites, the calendar-adjusted median correlation across the full year was +0.023. The [summer slopes](seasonal_slopes.csv) show why an annual summary can hide important variation. The median acute association was largest in the afternoon. In each half hour between 14:00 and 17:30 local time, the median slope exceeded +3% per °C relative to the same half hour’s summer average. [Half-hourly results](seasonal_profiles.csv) use the same forecast daily temperature at all 48 positions.

- Nine of the 11 acute sites had positive summer slopes when both years were pooled. [Six were positive in both years](seasonal_repeat.csv) and five changed sign. The group median was +1.69% per °C in 2023 and +1.27% in 2024.
- The pooled acute summer median was +1.29% per °C with net solar energy included and +1.21% with solar energy, humidity, wind and log precipitation included. Omitting each of the seven acute trusts in turn gave calendar-only medians of +1.24% to +1.32%. The corresponding range in other clinical sites was −0.05% to +1.03%.
- The shaded bands and lines in the figure span the middle half of the sites. The trust omissions assess sensitivity to the composition of the sample. Neither gives confidence intervals. The analysis uses ordinary summer variation. Applying these linear slopes to extreme heat would be an unsupported extrapolation.

### Do the same sites show the seasonal contrast?

Among the [75 sites with both seasons](context_temperature.csv), 62 had a higher temperature slope in summer than in winter. Of these 75, 42 had a positive summer and negative winter slope. Repeating the comparison with ERA5 daily temperatures yielded the same two counts. This checks sensitivity to using a day-ahead forecast instead of retrospective reanalysis. The two weather sources share large-scale weather patterns.

For the 11 acute hospitals, a 1 °C higher daily temperature forecast in summer was associated with **3.48% higher imports during 14:00–18:00**, compared with **0.74% during 00:00–06:00**. Each percentage refers to the same hours' mean at each site. The group summaries are medians, with 1,342 complete site-days underlying the pooled estimates. The afternoon estimate was positive at all 11 sites, at ten in 2023, at nine in 2024 and at eight in both years.

| Summer afternoon comparison at acute hospitals | Median slope per °C | Sites with positive slope |
|---|---:|---:|
| Calendar adjustment, issued temperature | +3.48% | 11 of 11 |
| Also adjust for sunlight, humidity, wind and precipitation | +2.33% | 11 of 11 |
| Exclude each site's hottest week in each summer, calendar adjustment | +2.82% | 10 of 11 |
| ERA5 temperature, calendar adjustment | +3.75% | 11 of 11 |

The [summer sensitivity check](summer_check.csv) takes the hottest seven consecutive calendar days at each site in each summer from ERA5 temperature alone. The calendar-adjusted afternoon slopes were +0.42% at the 25 other inpatient sites and +0.68% at the 39 other clinical sites with enough summer days. These are associations within the observed temperature range.

### How much did imports differ on comparable summer weekdays?

For each site, month, year and day of week, select dates with the warmest and coolest forecast daily mean temperatures. Require complete, non-holiday weekdays in June–August 2023 and 2024, at least two distinct forecasts per comparison and 30 eligible days per site. The [direct contrasts](temperature_contrasts.csv) average ties within a date group and then give each group equal weight within the site. They use the full range of summer weather within a month. The warmer of two days need not be an extreme heat day.

| Median within-site difference, warmer minus cooler | Acute | Other inpatient | Other clinical |
|---|---:|---:|---:|
| Sites | 11 | 25 | 39 |
| Comparable groups | 327 | 723 | 1,160 |
| Forecast daily mean temperature, °C | +4.83 | +5.24 | +5.31 |
| Daily imports, points of site mean | +7.11 | +2.42 | +1.55 |
| Afternoon imports, points of 14:00–18:00 mean | +12.68 | +2.25 | +4.41 |
| Share of peaks at 14:00–18:00, percentage points | +13.33 | +5.00 | +8.06 |

Ten of 11 acute hospitals had higher afternoon imports on the warmer dates. The daily peak occurred in those hours more often at all 11 in the pooled comparison. The median within-site change in peak share was +6.7 points in 2023 (eight positive) and +26.7 in 2024 (ten positive). Split each day's weight among tied maximum half hours. The median paired difference in peak shares need not equal the difference of the two marginal medians. These estimates concern observed timing. They do not measure forecast skill.

### How do weekly routines and local conditions differ across sites?

The [profile groups](sites/clusters/README.md) combine two rankings calculated from June 2023 to March 2025. The first describes the rise during a weekday and the drop at weekends. The second describes absolute changes between the same half-hours seven days apart. We use four groups as a way to display these two dimensions. Comparable separation arose in 40 of 199 shuffled comparisons. Four distinct hospital populations cannot be inferred. Because the profiles use the same meter history, some differences in weekly routines follow from the grouping itself.

| Weekly cycle | Week-to-week variation | Sites | Acute | Typical weekday imports | Daytime bank-holiday reduction |
|---|---|---:|---:|---:|---:|
| Weaker | Lower | 20 | 4 | 2,567 kWh | 19.4% |
| Weaker | Higher | 18 | 2 | 315 kWh | 6.1% |
| Stronger | Lower | 19 | 2 | 437 kWh | 51.5% |
| Stronger | Higher | 20 | 3 | 268 kWh | 49.9% |

The [context table](context_groups.csv) also gives medians and quartiles by weather and building attributes. Imports use complete days between 1 June 2023 and 31 May 2025. The area and rainfall comparisons describe different groups of sites. Median ordinary weekday imports were 395, 304 and 1,636 kWh across increasing thirds of annual liquid rainfall. The wettest third included eight acute hospitals, while the driest included none. Their median floor areas were 11,320 and 1,199 m². Comparing these groups alone would mix location, weather, site size and clinical use. The rainfall ranking uses ERA5 on the same calendar at all sites, from 31 May 2023 through 30 May 2025, independent of gaps in meter readings.

## Local weather and air quality

[Hourly rain onset and daily lags](lags/README.md) show that imports already differed before rain began. The one-day association depends on the rain transformation. These estimates do not identify a pathway through collisions or emergency attendances.

The [CAMS geographical check](pollen/geo.csv) matched postcode centroids to 52 distinct cells among 77 sites. The [pollen analysis](pollen/README.md) used hourly grass and birch forecasts in two spring and summer seasons. The shared comparator averages the 52 sampled cells. The [air quality study](air/README.md) covers particulate matter, nitrogen dioxide, ozone, sulphur dioxide and carbon monoxide separately.

For PM₂.₅, 86.8% of the variation in daily concentrations was shared across the 52 cells. For NO₂ it was 55.4%. In [18,111 ordinary weekday site-days](air/associations.csv), one within-site standard deviation higher NO₂ forecasts over the preceding three days corresponded to 1.01 percentage points higher daily imports (approximate 95% interval +0.44 to +1.58). This was the only one of 24 primary import and visit comparisons to pass a Holm adjustment at 5%. After additionally accounting for the area-wide time series, the estimate fell to +0.44 (−0.50 to +1.38). The data give limited support for a specifically local relationship. No association with visits survived the adjustment for multiple comparisons.

The [grid comparison](grid/README.md) found the daily sample peak within one hour of the GB peak on nine of 340 dates. The hospital sites still imported 75.3% of their own daily maximum on average at the GB peak. The stable-site check and changing site counts are given alongside the primary results.

## Scope of the later sections

Part I ends with the descriptive comparisons. The [forecasting Results plan and brief for Figures 4–7](figure_agent/forecasting.md) separates the [completed site analyses](sites/README.md) from proposed comparisons. It covers the benchmark, site and day differences, extra inputs, transfer and checks during hot and cold weather. Use it for the next manuscript pass after reviewing the descriptive section. Scenario work depends on the forecasting results.

## Reproduction

Run from the repository root with the local study data, existing clinical panel, KH03 archive and downloaded [CAMS products](air/README.md).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python code/scripts/hospital_profiles/run.py --tables-only --extensions
```

The [offline driver](../../../../code/scripts/hospital_profiles/run.py) rebuilds the panel in a temporary directory, compares it with the original and writes the Part I tables. The command keeps all artwork intact and excludes the electricity forecast experiments. Use `--new PATH` for another KH03 location or `--profiles-only` to reuse completed inventories. The [single-cycle sample](../../../../code/scripts/hospital_profiles/weather_sample.py) from the ECMWF archive is a separate network operation. The [figure agent](figure_agent/README.md) has the input tables, caption notes and original artwork references.

Contains modified [Copernicus Atmosphere Monitoring Service information](https://doi.org/10.24381/a4005cee) (2024–2026). NHS England region boundaries from ONS, January 2024. Contains OS data © Crown copyright and database right. Forecasts from ECMWF Open Data and TIGGE. TIGGE forecasts © European Centre for Medium-Range Weather Forecasts (ECMWF), CC BY-NC 4.0.

This product contains data provided by The Oxford Partnership. Other than providing certain data sets, The Oxford Partnership has not been involved in the development of this product and accepts no responsibility whatsoever for the accuracy, completeness or reliability of this product, nor for any advice contained within it or for the use or reliance any reader may give to it.
