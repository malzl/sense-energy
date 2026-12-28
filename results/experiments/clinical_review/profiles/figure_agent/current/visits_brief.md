# Figure 7 | Visits, weather and the accuracy of hospital demand forecasts

For the figure agent, 22 December 2026. Start with the [live article](../../revision/main.pdf), pp. 15–16, and [Supplementary Tables 15–16](../../revision/supplements.pdf), p. 34. The paper agent has integrated the results. The live artwork and caption still refer to the three old panels. Please prepare a four-panel proof on a copy, preserving both the live version and the previous artwork. Return your suggested caption for readers, numerical checks, vector panels, regenerating scripts, a page proof and a greyscale proof. The paper agent will review the caption and update the live references.

**Question.** Does a busier hospital draw more power, and can earlier mobile phone counts tell us where a forecast will improve? Across the sites a visible weekly pattern conceals both little correlation within the same weekday and changes in which forecasts benefit. The most interesting subgroup is small. Show how a week of extra reporting delay changes its result.

Use the visual system of the existing article. Let the measurements and short axis labels do the work. Use the existing service colours and markers, with direct labels where helpful. No decorative headings, map, model icons or tables inside the graphic. A full-width time series above a compact set of three comparisons is one option. Another is two full-width rows with b and c in between. Please exercise your judgement about layout. Keep enough room for a concise caption. No smoothing, synthetic values, clipped points or rescaling of one model alone.

**Weather labels.** Use “realised temperature” and “realised precipitation” in b for ERA5. In d use “temperature forecast” for the local ECMWF forecast available at issue. A shared axis or column heading can carry the qualifier for a group of rows. Apply the same rule to the suggested caption.

## a  |  Visits and demand around the spring bank holiday

Keep the existing panel a in [fig3c_visits.pdf](../../revision/figures/fig3c_visits.pdf). Its original filename is historical. The [drawing script](../figure3/fig3c_visits.py) has the half-hourly demand data. Do not interpolate daily visits into an occupancy trace. The medians and middle halves are across 15 sites with complete data for 20 May–2 June 2024. The grey marks distinguish weekends and the bank holiday. Each series has its own ordinary weekday reference. Across the wider 23-site linked panel, visits fell more at weekends at 22 sites. The medians were 44.6% and 14.3% for visits and demand.

## b  |  Do visits and demand change together in the same weather?

Use [matched_contrasts.csv](../../visitation/matched_contrasts.csv). Filter service = all, lag_days = 0, metric in visits and imports, event in cold5, warm18, rain10, freeze, snow1. Ten rows. Put both measures side by side for each condition on a single horizontal scale centred on zero. Use median and p25–p75 across sites. The bars show site variation. They are not confidence limits. Direct labels for visits and grid demand could replace a key.

| Realised weather (ERA5) | Visits | Grid demand | Sites | Dates with contrasts |
| --- | ---: | ---: | ---: | ---: |
| Daily mean temperature ≤5 °C | +0.24 | +2.39 | 23 | 52 |
| Daily mean temperature ≥18 °C | +2.21 | +6.30 | 23 | 45 |
| Rain ≥10 mm | +1.28 | +0.40 | 23 | 83 |
| Minimum temperature below 0 °C | +0.38 | +4.45 | 23 | 32 |
| Snowfall ≥1 mm water equivalent | −0.77 | +4.56 | 22 | 9 |

The contrast is days meeting the condition minus other days at the same site, weekday and month in 2024. Both sides must be present. Average within each side, then across matched groups within a site. Each series is scaled by that site's daily mean over matched days. Use “Difference (% of site mean)”. The conditions overlap. Snow is water equivalent, never snow depth, ice or road conditions. Flag nine snow dates next to the snow row. Lag sensitivity is in the supplement. No claim about admissions. If space is tight, please retain rain and snow.

## c  |  Did the same sites improve in both months?

The [local site score file](../../rolling/private/visit_score_audit/sites.csv) contains pseudonymous scores only. Read locally, filter to finite nov and dec, 30 sites per model. Keep the file and any row-level derivatives on the private host. Use two small scatter plots, one per model, with shared x and y limits. November on x and December on y, signed changes in CRPS in percentage points. Include zero rules, no fitted trend. Values span −0.960 to +0.721. Mark the lower-left quadrant “Improved in both months” once. The existing site-type marks can show which services they represent. No labels that identify facilities. Use all observations without jitter. If overlap is severe, a count of the four quadrants by group is an acceptable alternative.

| Model | Both | November only | December only | Neither |
| --- | ---: | ---: | ---: | ---: |
| LightGBM | 4 | 16 | 5 | 5 |
| Chronos-3 Large | 2 | 7 | 8 | 13 |

In the 11 acute hospitals with both months, five improved with LightGBM each month and only one in both. The full 31-site study includes one acute hospital without December scores. Its exclusion from this panel is deliberate. Across both months together 16 sites improved with LightGBM, 12 with Chronos-3 Large and eight with both. These are different questions. [repeatability.csv](../../visitation/repeatability.csv) is the independent count check.

## d  |  Did earlier visits help when the temperature forecast fell below freezing?

Read [condition_contrasts.csv](../../visitation/condition_contrasts.csv) for condition = issued_freeze. Use both models and service = all, acute, other_inpatient, other_clinical, mental_health. Ten rows. Two aligned columns with a common zero line. Plot off (other forecasts), on (subzero forecast) and stale (subzero forecast, visits delayed a further week). Distinguish these by shape or fill. Each point compares adding the stated counts with the same model without any count. The axis is change in CRPS in percentage points. Negative means improved throughout c and d. Keep the mental health subset visually indented or separate. It comprises six sites in three trusts within the ten other inpatient sites.

Check the mental health row against Supplementary Table 16. LightGBM gives +0.003, −0.229 and −0.158 for off, on and stale. Chronos-3 Large gives +0.089, −0.202 and −0.179. Most of the gain remains when counts are a week older. The two-month window limits interpretation. There were 5,792 qualifying forecasts at mental health sites in November and 672 in December, covering 13 distinct target dates overall. Explain in the caption that these are repeated forecasts. No error bars from only five issue blocks. This comparison uses weather forecasts available at issue, whereas panel b describes realised weather.

## For the caption and handback

- Separate the 2024 descriptive panel, 23 sites with 15 in the fortnight, from the November–December test at 31 sites, including those 23. Earlier counts were assumed to become available at 16:30 the following day. References include meter history, calendar and the local temperature forecast. Scores use 103 quantiles. The weekly score in c uses all eligible leads. Panel d uses the six complete calendar days in each seven-day forecast. A subzero temperature forecast means the control forecast fell below 0 °C at one or more of 00:00, 06:00, 12:00 and 18:00.
- Retain the credit to The Oxford Partnership. Keep ECMWF and Copernicus credits in the article. Mobile phone estimates can include staff and repeat visits and do not give occupancy or admissions.
- The writer must change the Fig. 7b,c citations in Results and the description of those panels in Supplementary Methods after artwork approval. The old monthly and weekly panels can remain available as reserve material.
- Please deliver the caption as a suggestion alongside the proof. Leave article text, compiled article, supplement and Overleaf package to the paper agent.

