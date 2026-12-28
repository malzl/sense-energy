# Temperature forecasts before and after issue

Use the [current article](../../revision/main.pdf) and [supplement](../../revision/supplements.pdf) for figure numbering. This revision covers Figure 1d, Supplementary Figure 2d and Supplementary Figure 6b. Keep the comparison with a seasonal temperature average in the supplementary sensitivity text and tables only. Preserve the electricity demand climatology in Figure 1e. That benchmark uses past meter readings.

## Figure 1d

Start from [the current page](../../revision/figure1.pdf) and [the panel script](fig1/fig1d_inputs.py). Retain the meter history, earlier visits, calendar and **one temperature forecast row**. Remove the entire “Typical temperature” row. Move the dates under the remaining temperature row. Keep the same issue marker as in c, at 16:30 local time on 30 April 2026. Preserve panels a–c and e, the visits cut-off and the common time axis.

Use the freed height to make the central 50% and 80% weather ensemble bands visible on **both sides** of the issue line. The existing code already fills both bands. In the 8 mm row with a 25 °C range, the historical 80% band averages only 0.31 mm in height. Try a row about 18–20 mm high, a fine dark control line and stronger blue fills. Check at print size and in greyscale. Keep one scale and the actual quantile boundaries. Use the same key on both sides. Avoid a minimum display width, smoothing, added spread or centring the bands on the control member.

Use the existing local `fig1/private/inputs_example.csv` from [the extraction script](fig1/inputs_example.py). Plot `temp_c` as the control, with `temp_q10` to `temp_q90` and `temp_q25` to `temp_q75`. Calculate limits from those columns alone. Keep the site data local.

* Before issue, each half-hour uses the latest ensemble available at that time. The 00:00 UTC runs become available at 08:00 UTC under the study assumption. This example spans 15 archived runs before issue. Do not extend the issue day's run backwards.
* After issue, use the same issue-day run for all 336 half-hours. The control is the input in the temperature comparison. The bands show variation across 51 weather members. Panel c uses meter history alone.
* Both bands have positive width at every one of the 672 earlier and 336 later half-hours. Check mean widths in °C against the values below.

| Interval | Central 50% | Central 80% |
|---|---:|---:|
| Before issue | 0.504 | 0.954 |
| First 24 hours after issue | 0.477 | 0.901 |
| Last 24 hours of the week | 2.389 | 4.473 |

In the suggested caption distinguish earlier forecasts from observed weather and the weather ensemble from the demand intervals in c. Preserve the ECMWF and mobility credits, the 2024 weekday alignment and the one-day visit lag. Keep the worked example on one page.

## Supplementary Figure 2d

Retain the six groups and style from [the existing panel script](../../../../../papers/clinical_forecasting/focused/figure_code/temperature_crps.py). Use `issued_minus_calendar` for the whole distribution, points, mean and interval. The old grey summary alone cannot supply the distribution. Remove the other comparison and the redundant two-entry key. The distributions in [the site cache](../../../../../papers/clinical_forecasting/focused/figure_code/cache/temperature_crps_sites.csv) extend from −6.73 to +1.25 points. Expand the positive axis limit beyond +1.25 so the points remain visible. Check against [the published summaries](../../../../../papers/clinical_forecasting/weather/temperature_crps_data.csv).

| Condition | Sites | Change in CRPS, percentage points | 95% interval |
|---|---:|---:|---:|
| All days | 77 | −0.54 | −0.64 to −0.47 |
| Moderate days | 77 | −0.47 | −0.54 to −0.41 |
| Cold days | 77 | −0.86 | −1.10 to −0.67 |
| Hot days | 77 | −0.74 | −1.07 to −0.48 |
| Cold spells | 76 | −0.81 | −1.19 to −0.64 |
| Hot spells | 77 | −0.80 | −1.17 to −0.56 |

The comparison adds the issued temperature forecast to the calendar and meter history for Chronos-3 Large on the next calendar day. Negative changes indicate improvement. Keep the definition of spells and the 3,999 draws of weights on 14-day blocks in the caption. The 13-quantile calendar-day test is separate from the seven-day test in Figure 5.

## Supplementary Figure 6b

Start from [the trust comparison](../../../../../papers/clinical_forecasting/focused/figure_code/changes.py) and [the paired scores](../../../../../papers/clinical_forecasting/hierarchy/changes_data.csv). Remove the row with `b=chronos_climatology_empirical` from both facets. The four remaining comparisons cover temperature versus calendar, historical ranks versus a common rank, historical ranks versus shuffled sites, and site versus direct ridge regression. Preserve the separate horizontal scales and leave a and c unchanged. In the caption, only the first row now compares weather inputs.

## Return to the manuscript writer

Return each revised page in colour and greyscale, the vector panels, reproducible source, numerical checks and **a suggested caption for each changed figure**. Keep the originals and the live revision intact. Use the current article and supplement for layout. The writer will check the proposed captions, revise the wording and integrate the approved panels.
