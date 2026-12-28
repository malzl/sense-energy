# Figure 4 · Where does accuracy fall most over a week?

> **Archived on 22 December 2026.** The [current figure notes](README.md) and [live article](../../revision/main.pdf) supersede this request.

Build a separate proof against the [live article](../../revision/main.pdf). Keep [panels a and b](../../revision/figure4.pdf) exactly as supplied, including the 15 sites without area, the service colours and the combined heat and power (CHP) symbols. The two lower panels should explain why some sites become much harder to forecast as the lead increases. Use the same forecasts as a and b throughout.

The original meeting questions concerned size, CHP, differences by weekday and the full week of forecast leads. The weekday result is worth retaining in the supplement. Set aside the counts of model wins. The two leading forecasts often differed by only a few hundredths of a percentage point.

## Proposed page

| Left | Right |
|---|---|
| a · First-day CRPS in kW against floor area | b · First-day CRPS relative to site mean against floor area |
| c · Mean scaled CRPS over seven lead days by reported CHP status | d · Increase from day 1 to day 7 against prior variation in weekday demand |

Use the existing 168 mm grid and the original panel lettering. Keep the two lower panels aligned. A reader should be able to follow a site symbol from b to d. Keep explanatory copy in the caption. Preserve the existing vector originals.

### c · How quickly does accuracy deteriorate?

Use [fig4_lead.csv](data/24h/fig4_lead.csv). Select `method=large` and the three exact group names below. Each series has seven points. Plot `crps_pct` with `crps_pct_lo95` and `crps_pct_hi95` against `lead_day`. Use small offsets for coincident intervals. Reuse the ring, filled and open marks for the reported counts. Reserve colour for service group as in a,b. Direct labels or a small shared key are enough.

| ERIC 2023/24 group | Sites | Day 1, % | Day 7, % | Increase, percentage points with 95% interval |
|---|---:|---:|---:|---:|
| Reported units | 11 | 11.09 | 20.37 | 9.28 [7.70, 11.25] |
| Reported zero | 46 | 6.80 | 8.63 | 1.82 [1.57, 2.20] |
| Unknown | 20 | 9.09 | 11.22 | 2.13 [1.62, 2.83] |

The chart uses levels. Differences in the last column were calculated before rounding. Keep the unknown group separate. Use “CHP units reported”, “Zero units reported” and “Unknown” or equivalent unambiguous labels. The return records the number of fossil-fuel-led CHP units operated on site during the reporting year. It gives no half-hourly operating status.

### d · Could the difficult sites be identified from their earlier readings?

Use the [local site table](../../rolling/private/figure_brief/24h/fig4_site_changes.csv) on this machine only. It has 77 rows in exactly the same order as the local data for a,b. Use the service colour and symbol and the CHP coding already in b. Plot one point per site.

* **Horizontal axis** · `earlier_cv_pct`, the standard deviation of complete ordinary weekday totals divided by their mean, expressed as a percentage. Use a log scale with ticks in the original units if that separates the cluster. Values range from 4.33% to 132.62%. Retain the rightmost observation.
* **Vertical axis** · `increase_pp`, day 7 minus day 1 scaled CRPS in percentage points. Values range from 0.25 to 24.03. Keep zero visible on a linear scale. Give the lower values enough space. If the points overlap, return a second proof with a log scale and natural tick labels. Avoid moving the data points.
* Meter history for this characteristic ends on 30 January 2025, before validation or testing. Exclude bank holidays and days missing any of their 48 readings. Each site has 151 to 424 eligible days. The earlier variation is a descriptive characteristic. Neither it nor CHP status was provided to the model.
* No regression line or causal arrow. The [rank checks](data/24h/fig4_associations.csv) give Spearman correlations of 0.60 over 77 sites and 0.64 over the 62 with floor area available. On the same 62 sites the correlation of the increase with floor area is 0.10. These are associations with the **increase** in score. The corresponding first-day correlations in a,b are 0.89 and −0.22.

## Caption and verification

Return a suggested caption for the whole figure, a colour and a greyscale page, the two new vector panels, source and checks. Keep identifiable or paired site data on this machine, out of the proof package. Leave the live manuscript and the earlier proofs intact. Flag the references to the old c,d in Results and Methods for the writer.

The forecast uses Chronos-3 Large with meter history alone and its 103 quantiles. The 399 daily issues start at 16:30 local time. Each lead day consists of 48 elapsed half-hours. Target dates span 1 April 2025 to 8 May 2026. Clock changes and incomplete windows follow the benchmark. There are 1,398,521 scored forecasts on day 1 and 1,337,689 on day 7. Both a and b use the first day. Divide CRPS by the site's mean half-hourly demand during estimation for b–d. Average within site before weighting sites equally. Confidence intervals are pointwise across 3,999 draws of common exponential weights on 29 fortnightly issue blocks. They condition on these sites.

## Context for the writer

* The [11 sites with reported CHP](data/24h/fig4_share.csv) represent 14.3% of the sample and account for 44.6% [38.6, 51.1] of the aggregate increase in scaled CRPS from day 1 to day 7. The denominator is the sum of all 77 site increases. This share describes the degradation with lead time. It does not measure a share of electricity, absolute error or causation.
* The median increase among those 11 sites was 4.81 points. The mean was 9.28. Eight are acute hospitals. Of the 11 acute hospitals, only three report zero units. The [difference in increases](data/24h/fig4_checks.csv) between sites reporting units and zero was 7.45 points [5.91, 9.44]. It ranged from 6.54 to 8.22 when omitting one trust at a time. In the largest third by area the analogous contrast was 8.60 points, with 10 sites in each group. Those groups still differ in size and service mix. Among non-acute sites the contrast is sensitive to the omission of a single trust.
* The [same-target check](data/24h/fig4_same_targets.csv) requires a valid score for both leads at exactly the same site and half-hour, with the earlier issue six days before the later issue. The gap in increases is 7.27 points [5.83, 8.97] for meter history, 7.25 with the holiday indicator and 7.22 with the temperature forecast added. Lead comparisons use 1,325,937 paired targets across all sites, including 999,458 with known CHP status. Weight pairs together by the later issue block. Use the original full benchmark in the artwork.
* [Direction of errors](data/24h/fig4_direction.csv) and [lead scores](data/24h/fig4_lead.csv) distinguish frequency and magnitude. At the 11 sites reporting units, demand exceeded the median in 47.5% of cases on day 7, yet the median forecast minus the reading averaged −11.24% of historical mean demand. The 80% interval had 83.9% coverage at a mean width of 93.7% of historical mean demand. Similar coverage can conceal large differences in width.
* Retain the [weekday analysis by lead and CHP](data/24h/fig4_weekdays.csv) and the original [weekday analysis by service](data/24h/fig5c_calendar.csv) for the supplement. Sunday's lower first-day CRPS contradicts the idea that weekends are generally less predictable. Holidays are a separate group. Keep the calendar gains with Figure 3.

Source and reproduction instructions are in the [build guide](../../revision/BUILD.md). Keep this proof on daily issues. Update all four panels together once the six-hourly study is complete.
