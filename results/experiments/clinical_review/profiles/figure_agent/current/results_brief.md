# Figure sequence for the hospital electricity manuscript

> **Archived on 22 December 2026.** The [current figure notes](README.md) and [live article](../../revision/main.pdf) supersede this request.

The [working manuscript](../../revision/main.pdf), [six figure pages](../../revision/figures_1-7.pdf) and [source](../../revision/main.tex) use the sequence below. Follow the article labels. Some source files retain earlier numbers. This brief supersedes the older numbering. Preserve the existing vector originals. Prepare new versions with distinct names and return a page proof, plotting data, calculations and a suggested caption for every changed figure. The writer reviews each caption against the data and edits it before integration.

**Current artwork request** · Proceed with Figures 3, 5 and 6 using the completed daily comparisons. For Figure 4 keep a,b and follow the [replacement brief for c,d](figure4_brief.md). The [temperature proofs](temperature/CHECKS.md) are integrated. The seasonal sensitivity check belongs in the supplement text and tables only.

The new numerical panels 3e, 5c,d and 6d are typeset from the verified results. Replace them with graphics using the same evidence. Use the established type, line weights and panel widths. Use direct labels, one shared key where needed and the same left-to-right reading order. Keep interpretation and study design details in captions. Check at print size and in greyscale. No synthetic data in any results panel.

## Common data and scales

Use [input_comparisons.csv](data/24h/input_comparisons.csv), identical to [Supplementary Data 3](../../revision/supplementary_data_3.csv). For the weekly comparison select `service=All`, `lead_window=week` and the exact reference and run below. The same file provides days 1–7 and the three clinical groups. Use each row's own limits. The score is CRPS as a percentage of the site's estimation mean, first averaged within sites and then equally across sites. The signed change in percentage points is the score with the added input minus its reference. Negative means better. Keep the zero line visible. Whiskers use `difference_lo95` and `difference_hi95` from 3,999 paired draws of 14-day issue blocks. The columns `sites_improved` and `sites` give the numerator and denominator for a direct label. Counts describe the sample, without a significance test for each site.

The matched main sample has 399 daily issues at 16:30 local time, up to 336 half-hours each, and 9,584,082 scored cases per model at 77 sites. Testing covers 1 April 2025 to 8 May 2026. A separate visit test uses 31 sites in 2024. The older midnight-to-midnight analysis appears in Supplementary Figure 2. Keep the daily forecast and calendar-day evidence separate.

## Figure 1 • Framework

Keep the [integrated proof](../../revision/figure1.pdf), including the revised temperature bands in d. The visits row uses the corresponding weekdays in 2024. The real Easter example appears only in 1e.

## Figure 2 • All six panels belong together

The author wants the monthly imports and daily peak timing in the open lower row of the existing Figure 2 on page 5. The composition is now in the article. Preserve a–d, their key and the 77-site denominator. Keep the two original 81 × 58 mm plots at the same scale.

- **e**, [monthly imports](../../revision/figures/fig2a_month.pdf). Each point is one site's monthly mean daily grid import on ordinary weekdays divided by its mean across all ordinary weekdays. Eight outlying values appear at the limits of the axis. The question is whether sites share the same winter rise.
- **f**, [hour of the weekday peak](../../revision/figures/fig2b_timing.pdf). Each bar is the mean across sites of the share of daily maxima in the hour. Credit ties fractionally. Preserve the row order and alignment with e. The visual finding is the concentration of acute hospital peaks in the morning.

Keep the agents' original data series, labels and group colours. If tightening the layout, use the common service key and make the row order explicit. Both lower panels use 37,097 complete site-days on non-holiday weekdays in June 2023–May 2025. Figure 2a uses available observations in each half-hour slot. The [calendar summaries](data/descriptive/calendar.csv), [distance check](data/descriptive/distance.csv) and [estate measures](data/descriptive/estates.csv) support the text. Leave the finance measures in Supplementary Table 1.

## Figure 3 • What can meter history and the calendar predict?

Extend the four-method proof to cover the ten methods in Table 1 and retain a distinct panel for calendar information. If tight, use Table 1 for the full list and keep the main families in the lead-time curves. Aim for a single page in the existing house style. Keep the current panels for reference. The following instructions on the ten models apply to the meter-only comparison. Use the actual 16:30 daily forecasts on the 77-site test from 1 April 2025 to 8 May 2026. All ten methods use only local meter history and timing at prediction. LightGBM was fitted across sites. The pretrained models received each site's own history with no further training. No weather or service indicators enter these forecasts.

Use [benchmark_by_service.csv](data/24h/benchmark_by_service.csv) for scores and pointwise 95% confidence intervals, [benchmark_differences.csv](data/24h/benchmark_differences.csv) for changes in percentage points, [benchmark.csv](data/24h/benchmark.csv) for the original check and [benchmark_reliability.csv](data/24h/benchmark_reliability.csv) for all ten reliability curves. The first file contains 320 rows, ten methods by four populations by eight windows. Filter to `service=All` before drawing the pooled comparison. The other populations are Acute (11), Other inpatient (26) and Other clinical (40). Use the same model order as Table 1 throughout.

1. **a • Lead time.** Two aligned dot-and-interval columns for day 1 and day 7 with one row per method. Share the scale. Show the growth of errors from day 1 to day 7 for fitted and pretrained models. The eight-week mean changes little. Preserve the existing seven-point lead curves as an alternative panel or supplement.
2. **b • Accuracy over the week.** Alongside a, show mean CRPS with its 95% interval and threshold-weighted CRPS with its own axis. A dot with a fine interval in each column is enough. Conditional differences can be seen in the paired data. The two Chronos-3 variants are nearly tied. Avoid a winner badge. All scores are percentages of each site's estimation-period mean demand.
3. **c • Coverage.** Show coverage with the 80% reference and 95% confidence intervals across the same methods. Include mean interval width in an adjacent column if legible. Retain the current four-model reliability curve in the proof or supplement. Chronos-2 has 21 native levels and each other method has 103. Use only observed probability grids. No fabricated reliability values.
4. **By service.** Keep the service-level comparisons in Supplementary Data 2. Weekly improvements from LightGBM to Chronos-3 Large are 5.09, 2.34 and 2.62 percentage points in group order. Preserve the MAE plot in the main or supplementary proof.

Do not force all information into a legend. Use a shared row-label column and label score axes directly. Keep uncertainty in the same units as the points. The `site_crps_p25_pct` and `site_crps_p75_pct` fields show heterogeneity between sites. They are distinct from the 95% block intervals. The high-load score integrates above the site's estimation-period 95th percentile at every half-hour. It measures forecast quality at high loads, including false alarms. It is separate from the distribution of a daily maximum.

**Numerical checks.** Every method has 9,584,082 scored half-hours from 399 issues. The first and last lead days have 1,398,521 and 1,337,689. Daily means must come from the supplied windows. The weekly score uses the original denominators within site before averaging sites equally. Weekly CRPS is 12.87% for LightGBM, 10.96% for Chronos-2, 10.00% for Base and 9.99% for Large. The 95% interval on Large minus Base spans zero. Coverage for Large rises from 80.33% to 84.49%. The reliability file includes all 948 native method–probability combinations.

**Calendar panel.** Show the weekly change after adding calendar information in the order LightGBM, Chronos-2, Chronos-3 Base, Chronos-3 Large. Use `cpu_uni → cpu_calendar`, `c2 → chronos2flag`, `base → baseflag`, `large → flag`. Keep the row order for Figure 5. Only LightGBM receives the explicit clock, weekday, month and holiday proximity. Chronos receives a holiday indicator. Give the reader the baseline and change. For Chronos-3 Large the weekly change is −0.20 points. The first-day changes are −5.25 on bank holidays and −0.05 on ordinary weekdays. The latter contrasts use `day_1_bank_holiday` and `day_1_weekday`. The eleven holidays contribute eight issue blocks. Avoid mixing them with the seven calendar-day holidays in the supplement.

## Figure 4 • Where forecast errors concentrate

Follow the [Figure 4 brief](figure4_brief.md). Keep a,b exactly. Replace c with lead-day scores by reported CHP status and d with the increase in error against earlier variation in weekday demand. All four panels use Chronos-3 Large with meter readings alone. Keep the old weekday figure for the supplement. Drop the model winner counts from the article.

## Figure 5 • What does the issued weather forecast add?

Retain [the map and local ensemble traces](../../revision/figure5.pdf), originally `fig3a_map` and `fig3b_traces`. Panels a and b depict one ECMWF cycle on two grids. The new comparison uses the nearest 0.25° IFS ENS archive point. Use two aligned dot-and-interval columns for c and d. Label the number of sites with lower weekly CRPS alongside each row. Keep the result legible if the weather example needs less space.

| Model | c · Add temperature to calendar and history | d · Then add irradiance |
|---|---|---|
| LightGBM | `cpu_calendar → cpu_control` | `cpu_control → cpu_solar` |
| Chronos-2 | `chronos2flag → chronos2temperature` | `chronos2temperature → chronos2solar` |
| Chronos-3 Base | `baseflag → basetemperature` | `basetemperature → basesolar` |
| Chronos-3 Large | `flag → temperature` | `temperature → solar` |

For Chronos-3 Large the temperature gain is widespread (77/77). The smaller additional irradiance gain is concentrated (40/77). LightGBM also receives irradiance spread and a solar index. If a lead comparison fits, use the same pairs at day 1 and day 7. Exclude rows with `normal` in either forecast column from all figures. Wind, humidity, precipitation and broader ensemble comparisons are available for the supplement. Separate ensemble weather spread from forecast uncertainty in demand.

## Figure 6 • What do other sources add to weather and the calendar?

The [current page](../../revision/figure6.pdf) puts the fortnight of visits and demand above the weekday and monthly distributions. The original filenames are `fig3c_visits`, `visits_week`, `visits_month`. Retain the 15-site illustration and the 23-site descriptive comparison. Give sufficient space to the incremental forecast results in d.

- Hold meter history, calendar and issued temperature fixed. Use LightGBM on 77 sites, `cpu_control` against `cpu_air`, `cpu_pollen`, `cpu_beds` and `cpu_joint`. The joint fit includes those three sources together. Forecasts are local for air pollutants and pollen. Bed returns are quarterly and trust-wide. The pollen archive is seasonal. Keep the retrospective traffic check in Supplementary Data 3 because release dates were unverified.
- Use a separate strip for the November–December 2024 visit test at 31 sites, with 61 daily issues and 582,157 scored cases per model. Compare `cpu_visit → cpu_visits` for LightGBM and `visit → visits` for Chronos-3 Large. Both references already use calendar and temperature. Use points only for these rows. There are five fortnight blocks and no confidence intervals. The two small changes have opposite signs. Avoid any line connecting the two populations.

## Figures 7 and 8 • Open

Leave both numbers unassigned. The choice between interventional, hierarchical and spatial analyses depends on the later results. Preserve the current Supplementary Figures 5 and 6. No placeholder should appear in the article.
