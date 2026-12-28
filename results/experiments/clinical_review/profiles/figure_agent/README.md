# Figure brief · Hospital electricity demand

> **22 December 2026.** Use the [current brief and plotting data for Figures 3–5](current/README.md). For Figures 1 and 2, follow the feedback given directly to the figure agent. The notes below document previous proofs.

**Review copy, 21 December** · [Article](integrated/main.pdf) · [Supplement](integrated/supplements.pdf) · [Sources](integrated/). The separate proof uses Fig. 1a–d, Fig. 2 with e and the new Fig. 3. The submitted proofs and original revision remain intact. Reserve 1e until the joint heat and sunlight experiment has support. Replace the illustrative 31-day smooth with the two actual inputs in [temperature inputs](temperature_inputs.csv) on the next pass. Both columns give daily mean temperatures in °C over the 77 sites. The four clock-change Sundays explain the mean-power discrepancy in Fig. 2. Keep the original panel values and label the day exclusion. In Fig. 3 the map interpolates to the selected point. Its 28.955 °C and the native trace's 28.937 °C at +36 h agree within 0.02 °C. Do not equate the nearest map pixel with the interpolation.

The [next Results sections and briefs for Figures 4–7](forecasting.md) are for planning. Finish reviewing Figures 1–3 first. The later brief identifies panels that still need analysis.

**Current direction from Nicolas, 21 December 2026.** This brief supersedes the first page 3 proof. Please work from the [full manuscript](../revision/main.pdf), especially the original pages 3, 5, 6 and 11. Reuse its [vector panels](../revision/figures/), [article macros](../revision/main.tex) and [supplement](../revision/supplements.pdf). Keep the original article and the [first framework proof](framework/figure1/proof/page3.pdf) intact. Return working copies for review.

| Figure | What the reader should learn | What to deliver |
|---|---|---|
| **1. Study framework** | Which data are linked, when they exist, how a seven-day forecast looks and how we evaluate it | Revise a–d following the [dedicated brief](framework/README.md). Suggest treatments for e. The model and scenario design are provisional. |
| **2. Electricity demand across clinical sites** | What types of facilities contribute, where they are, when they draw power and how their buildings differ | **Ready for a full proof.** Reorder the original panels b, a, d, c. Show a separate connection-capacity option. Do not wait for the scenario work. |
| **3. Weather forecasts and visitation** | How a regional weather forecast translates to uncertainty at one location, and what the daily footfall data capture | Repurpose the original Fig. 6 and the linked fortnight. Start with one large map, four weather traces and a distinct 2024 visitation example. |

The table gives the editorial intent. Keep internal stage labels and “meet the data” out of the artwork. Use **electricity demand from the grid** for the measured quantity, shortened to **grid demand** on axes. A site may generate some of its electricity locally. Distinguish kWh per half-hour from average power in kW. A half-hour's average power is twice its energy in kWh. Preserve a consistent service-class key across the figures. Give colour a second cue such as shape or direct labelling.

## Figure 1 · What changes from the first proof

Follow the [panel instructions and checked archive paths](framework/README.md). The [first proof](framework/figure1/proof/page3.pdf) is a starting point for the symbols and timing. Move the linked fortnight from its **c** to Figure 3. Replace its one-day example with one seven-day issue in **1c**. Use **1d** for model families, the progression from meter history to additional covariates and spatial information, and probabilistic verification. Remove the input matrix. Reserve **1e** for possible heat and sunlight scenarios. Offer one design without **e**. Do not draw projected outcomes.

## Figure 2 · Electricity demand across clinical sites

Keep the successful style on the original page 5. The first two panels introduce the cohort. Make the time profiles easy to compare before introducing building characteristics. Let the profiles run full width if necessary. Preserve the current figures until the writer has reviewed the new proof.

### a · Which services are represented? Old 2b

- Start with the [existing service comparison](../../../../papers/clinical_forecasting/focused/figure_code/fig1b_scale.py). Keep one point per site, the log scale and the original period, June 2023–May 2025. Label the axis **Mean grid demand (kW)**. This is measured power averaged over available half-hours.
- Keep the rows for acute hospitals (11), community hospitals with inpatient beds (4), mental health sites (19), mixed or other inpatient sites (3) and other clinical sites (40). Group the middle three visually as **26 other inpatient sites**. Other clinical sites include facilities whose inpatient status was uncertain.
- Keep the original service colours in 1a, 2a, 2c and 2d. Label **acute hospitals**, **other inpatient sites** and **other clinical sites** directly. If shading or symbol fill indicates combined heat and power (CHP), apply the three-state correction below here too. A simpler option is to keep **a** about services and encode CHP only in **d**.

### b · Where are the sites? Old 2a

Reuse the [existing map](../../../../papers/clinical_forecasting/focused/figure_code/fig1a_map.py) and [masked point counts](../../../../papers/clinical_forecasting/figures/fig1a_map_data.csv). Place the map second. Keep circles with area proportional to count, a small size key and NHS region outlines. There are **77 sites, 18 trusts and 48 rounded positions across six regions of England**. Points combine sites at postcode centroids rounded to the nearest 10 km on the British National Grid. Point size counts sites, not trusts. Do not reveal individual sites or suggest nationally representative coverage. Retain the Office for National Statistics boundary credit and Crown copyright notice.

### c · How does the working week change grid demand? Old 2d

Reuse the [profile panel](../../../../papers/clinical_forecasting/focused/figure_code/fig1c_day_profiles.py) and its [underlying definitions](../../../../papers/clinical_forecasting/focused/figure_code/_descriptive.py). Keep the four day types in order, **ordinary weekdays, Saturdays, Sundays, weekday bank holidays**. The June 2023–May 2025 window contains 506, 105, 100 and 16 of these dates, respectively, after excluding clock changes.

Directly label each service row in words, with the same colour as in **a**. Preserve local midnight to midnight, the 100% reference and the common vertical scale. Each site is normalised by its own mean weekday demand. Lines show the median across sites, bands the middle half of sites. The band describes variation across sites. The forecast bands in Figures 1 and 3 have a different meaning. Keep the original Saturday and Sunday estimates. The newer combined-weekend table uses different eligibility rules and changes the reported reduction for other inpatient sites.

### d · How do size and local generation relate to demand? Old 2c

Keep the [floor area comparison](../../../../papers/clinical_forecasting/focused/figure_code/fig1c_area.py) of mean grid demand in kW against gross internal area in m². Preserve both logarithmic axes, individual sites and the three service groups. A marginal strip or rug on the area axis can show the distribution of size. Give the reported presence of CHP a separate cue that remains legible in greyscale. For example, use a light outer ring for reported units and a grey tick for unknown status. Explain all states once.

[ERIC 2023/24](../estate_coverage.csv) gives **62 sites with floor area**. Among these, **11 reported CHP units, 46 reported zero, 5 have unknown status**. Another 15 have no matching estate return. Across all 77, 20 are unknown. The earlier binary flag silently counted missing values with zero. Use the corrected service and CHP fields from [estate_patterns.observed](../../../../../code/scripts/hospital_profiles/estate_patterns.py). Join by the existing site key in memory. The frozen plot coordinates are for comparison only. Check the calculation of mean power against the original. Do not infer CHP output at a specific half-hour from annual records.

### e · Optional extension on electrical connections

Show a version with and without a small distribution of **Agreed electrical capacity (kVA)**, aligned by the three service groups. If space is tight, favour this extension over a rating plot. Use points on a log scale, labelled with the available sample. Do not compare kW to kVA on a common axis or classify hospitals as overloaded.

- Reproduce the check with [estate.roster and load_eric](../../../../../code/scripts/hospital_profiles/estate.py). Reindex to the 77 sites, use financial year `2023_24`, take `capacity_kva` and keep positive entries. There are **51 sites** with usable capacity, comprising **11/11 acute, 19/26 other inpatient and 21/40 other clinical**. Values span 40–8,000 kVA with median 210 kVA. All 51 have floor area. Of the 26 excluded sites, ten recorded zero, one was marked not applicable and 15 had no matching return.
- The number refers to contracted capacity and may aggregate connections at a site. See [the unit and coverage checks](../infrastructure/README.md). Do not use the national denominator of 263 acute sites in this study figure.
- **Building ratings are a secondary option for the supplement.** ERIC supplied no site efficiency grade. At 30 May 2025, the [Display Energy Certificate checks](../estate_patterns_dec.csv) identified 33 unique site postcodes with one rated building. Seven were A–C, 17 D and nine E–G. Only 17 of the 33 had a floor area agreeing with the estate record within 20%. If used, show an unlinked distribution for matched buildings, with the selection stated. Do not assign a grade to an entire hospital, infer inefficiency or colour the site map by this measure.

## Figure 3 · Weather forecasts and visitation

Use the weather products to show what a forecast contains and where it applies. Give visitation comparable visual weight as a separate source. The weather event and visitation records refer to **different years**. Keep independent dates and axes. The calendar needs no separate chart.

### a · One regional forecast map from the original Figure 6

Start with the heat example on page 11 and [the map code](../../../../papers/clinical_forecasting/focused/figure_code/weather_maps.py). Replace the matrix of small maps with one large temperature field for **1 July 2025**, issued **30 June at 00:00 UTC**. Retain geographical context around England and the rounded site positions. Mark one broad area corresponding to the shared weather grid point used in **b**. A locator and subtle connecting rule should let the reader follow map to time series. Use the same temperature scale and units as **b**. Keep the cold example in reserve.

Preferred map statistic is the ensemble median temperature at **12:00 UTC on 1 July** (lead +36 h). Mark that instant on the local traces. The old [grid_daily helper](../../../../papers/clinical_forecasting/focused/figure_code/_weather.py) averages four steps. For a noon map select +36 h from each of the two `2025-06-30` control and perturbed GRIB files in `code/data/external/weather/tigge_maps/` before calculating the median across 51 members. If retaining the existing daily mean instead, label it as such and do not point to a single time on the trace. Check the legend range for clipping. Preserve map, boundary and weather credits.

### b · What did that forecast look like locally?

Use a shared UTC time axis with four aligned traces for **2 m air temperature (°C), incoming solar irradiance (W m⁻²), precipitation (mm per 6 h) and 10 m wind speed (m s⁻¹)**. Put the map and traces side by side or directly adjacent. Retain the same issue for all members, steps and variables. Align the map time with the appropriate point or interval in each trace.

- **Verified example.** The 00 UTC run in `code/data/external/weather/ifs_ens/sites/20250630T00z.parquet` has 51 members at all nine six-hour steps from +0 to +48 h for the 77 sites. Use the **24-hour window +24 to +48 h** covering 1 July UTC. The entire 48 hours are an alternative if the traces need more context. This local ensemble does not reach +72 h. A later forecast cycle must not extend it.
- **Location rule.** Restrict [the site extraction](../../../../../code/src/sense_energy/data/ifs_ens.py) to the study roster. Group by nearest 0.25° grid point from the private site coordinates, then choose the one serving most study sites. The largest group covers **13 sites in three trusts**. Across the 77 sites there are 35 distinct sets of weather traces. The 13 have identical values for all five underlying fields. Take one copy per member and step. Display a regional locator without precise site coordinates. The 48 rounded map positions, 35 weather points and 52 air-quality cells are different geographies.
- **Summarise members last.** Convert each member's temperature from kelvin to °C. Calculate wind speed as the magnitude of the 10 m vector before taking percentiles. Difference cumulative downward solar radiation (`ssrd`, J m⁻²) over consecutive six-hour steps and divide by 21,600 seconds. Difference cumulative precipitation (`tp`, metres) over the same steps and multiply by 1,000 for mm. Derive increments before filtering the displayed window. Show temperature and wind at valid times, rain and irradiance over intervals. Keep the six-hour resolution. Downward irradiance differs from net shortwave energy in the TIGGE files.
- **Precision check.** Two increments ending after +24 h at this location are very slightly negative, at worst approximately −0.008 mm. Inspect the raw differences, set only verified rounding artefacts to zero and report the correction in the technical note. Investigate larger negative values. Use a zero baseline for accumulated rain per interval.
- Show a median and pointwise 10th–90th percentile shading across 51 members. If space allows add the 25th–75th band. Use one key. The shading describes forecast ensemble spread. Avoid claiming verified 80% coverage or representing the lines as observed weather. At +36 h the local temperature median is **28.94 °C** and the middle 80% spans **27.37–31.29 °C**. Use this as a check, not an extra annotation.
- The original map uses the gridded TIGGE archive. The four local traces use IFS Open Data at the same issue, on a separate grid. Identify both in the handback. The locator joins the examples geographically. Do not claim identical interpolated map and local values. The previous benchmark used the temperature control series. The broader ensemble here illustrates the data available for analysis.

### c · What do daily visits look like?

Give this panel a clear date reset to **20 May–2 June 2024**. Reuse the [first proof's fortnight](framework/figure1/fig1c_fortnight.py) and its [daily](../activity_fortnight.csv) and [half-hourly](../fortnight_profiles.csv) sources. Let daily footfall lead, with the measured grid profile aligned beneath it on a shared date axis. Highlight weekends and the spring bank holiday on Monday 27 May with restrained shading. One daily estimate should occupy one day. Avoid interpolation to half-hours. Keep temperature in this inset only if the year break is unmistakable.

The same 15 sites have complete data across this fortnight. Each series is indexed within site to its ordinary weekday mean in 2024, then summarised across sites. For demand the denominator is the site's ordinary weekday mean per half hour. Visits have a daily denominator. If using the bands, they show the interquartile range across sites. [The generator](../../../../../code/scripts/hospital_profiles/linked.py) defines the supports. These are mobile-phone footfall estimates and can include staff and repeat visits. Neither patient arrivals nor simultaneous occupancy are observed.

Keep the wider [23-site comparison](../activity.csv) visible in the notes. It covers 7,856 matched site-days across 11 trusts in 2024. The separate 31-site forecasting exercise includes the 23 sites. Do not overlay visits on the July 2025 weather event.

### d · Optional spatial example or air quality

Prefer a small **spatial example** if the page remains legible. Interpret “craning” as **kriging**. Show a target location and neighbours from the same and different trusts using masked positions, or draw the existing [distance and error relationship](../../../../papers/clinical_forecasting/focused/figure_code/spatial_dependence.py). Identify the quantity, for example correlation of daily forecast errors. Use a common issue time. The [supplement](../revision/supplements.tex) distinguishes four-neighbour checks from simple kriging with the eight nearest sites having observations. Kriging uses earlier errors to estimate a local correction. Do not imply that physical proximity establishes common demand or improves forecasts. Do not compute distances from the rounded display coordinates.

If air quality is clearer, show one local **NO₂ or PM₂.₅** example over the same July date where possible. [CAMS](../air/README.md) provides hourly forecasts on 52 cells for the 77 sites from 25 May 2024 through 8 May 2026. Use the site's own matched cell, not a national average. If adding [pollen](../pollen/README.md), keep separate units and seasonal coverage. One optional inset at most. A clean page ending at **c** is welcome.

## Retain for later comparisons

Keep the analysis below available for the results sequence. The new Figure 3 introduces the sources. The paired comparisons can follow it or move to the supplement, with numbers assigned only after the proofs are reviewed.

### Visits and electricity

**Original Figure 3 on page 6.** Preserve the monthly imports and peak timing panels where they remain useful. Rethink panels c and d. The current separate distributions make it hard to see how visits and imports change at the same site.

- Show the weekend reduction in visits against the reduction in imports for each of the 23 linked sites. An equal-scale scatter with a diagonal would let the reader count the 22 sites where visits fell proportionally more. Use [the existing paired calculation](../../../../../code/scripts/hospital_profiles/relationships.py) and [aggregate checks](../activity_contrasts.csv). The two medians are 44.6% and 14.3%. The median of paired gaps is 27.5 percentage points.
- Compare monthly totals on one indexed scale. The [December check](../activity_december.csv) covers 500 other areas with complete records. Retain the distinction between estimated visits and clinical activity.
- Show what remains after matching the same weekday within a month. The [correlation table](../activity_matched.csv) uses the same 7,666 site-days for all four adjustments. Select sample `Matched` and transform `levels`. The month-resampling intervals represent uncertainty in the mean correlation.
- Consider a separate half-hourly view of imports on high- and low-visit dates. Use the [profile table](matched_profiles.csv) with `selection=visits`. This [comparison](../activity_extremes.csv) uses 1,873 calendar groups from 7,664 site-days. Only daily visit counts select the dates. We have no measure of within-day occupancy.

### When do the profiles diverge?

Show the measured electricity profiles on comparable summer weekdays with warmer and cooler forecasts. Make the time of day and differences across clinical services visible. The question is whether a small daily association conceals a larger afternoon difference. The import series are meter observations. The temperatures come from the previous day’s forecast.

Use [matched_profiles.csv](matched_profiles.csv) with `selection=temperature_c`. Consider showing both the physical scale in kW and the within-site differences on a common percentage scale. A companion view using [seasonal slopes](../seasonal_profiles.csv), adjustment `Calendar`, can show the change between winter and summer. Separate the units of the paired comparison from the fitted slopes in percent per degree.

| Group | Sites | Summer site-days | Matched comparisons | Median temperature gap |
|---|---:|---:|---:|---:|
| Acute | 11 | 1,342 | 327 | 4.83 °C |
| Other inpatient | 25 | 2,965 | 723 | 5.24 °C |
| Other clinical | 39 | 4,903 | 1,160 | 5.31 °C |

The [window totals](../temperature_contrasts.csv) and [seasonal checks](../summer_check.csv) are independent checks of scale and support. For acute hospitals, the warm–cool difference for 14:00–18:00 is 12.7% of average afternoon imports. The fitted slope is 3.48% per degree. Use June–August 2023 and 2024 for this comparison. The original Figure 6 supplies the separate 2025 weather illustration for the new Figure 3. Preserve the remaining materials for the supplement.

## Shared delivery and credits

The [profile table](matched_profiles.csv) has 48 rows per group. Use local half-hour starts, ordered by `slot`. The [generator](../../../../../code/scripts/hospital_profiles/part1_matched_profiles.py) averages ties and weights matched day-of-week groups within each site equally. The two samples use different sites and dates.

- `low_kw` and `high_kw` give separate medians of site mean power on selected dates.
- `delta_pct_median` and `delta_pct_q25` through `delta_pct_q75` summarise the within-site difference divided by each site’s same-half-hour mean over eligible days. Use these columns directly. The band describes variation across sites. Subtracting the kW curves gives a different quantity.
- `sites_higher` counts sites with positive differences at each half hour.

Reuse the [original plotting utilities](../../../../papers/clinical_forecasting/focused/figure_code/) and [style definitions](../../../../papers/clinical_forecasting/focused/figure_code/_nature.py). Keep the original 168 mm grid, type, line weights and colour meanings. Check at print size and in greyscale. Keep internal workstream names and numbers off the pages.

Return editable plotting code, vector panels, an in-context PDF proof and short technical notes on the sample, units, matching, uncertainty and any changes from the original. Identify retained, moved and new panels. Leave caption text to the manuscript writer. Keep raw records, site identifiers and precise locations out of exports. Retain map and weather credits. For IFS Open Data include “Contains ECMWF open data” and retain its CC BY 4.0 attribution. Include the provider acknowledgement with deliverables using visit data.

This product contains data provided by The Oxford Partnership. Other than providing certain data sets, The Oxford Partnership has not been involved in the development of this product and accepts no responsibility whatsoever for the accuracy, completeness or reliability of this product, nor for any advice contained within it or for the use or reliance any reader may give to it.
