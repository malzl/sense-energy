# Figure proof request for the hospital paper

> **Archived on 22 December 2026.** The [current figure notes](README.md) and [live article](../../revision/main.pdf) supersede this request.

Use the [current article](../../revision/main.pdf) and [supplement](../../revision/supplements.pdf). Keep the live files intact and return a proof, vector artwork, source, data checks and suggested captions for readers. The article now uses the new TimeXer results, Tables 1–3 and Supplementary Table 14. The previous integration script has already run. Figures 5 and 6 now show the weather and activity data alone.

## Figure 3c · How often does demand exceed the forecast 99th percentile?

A forecast can do well on the whole distribution and miss the upper tail. Add one panel beneath the existing CRPS and MAE panels. Use the 168 mm width and about 48–56 mm of height reserved for c. The source now has a commented position for c. The live PDF has no empty frame or caption for it.

Use [tail_by_day.csv](fig4_peaks/data/tail_by_day.csv), filtered to level 0.99. Plot lead days 1–7 horizontally and the observed percentage of readings above the forecast quantile vertically. The column above_pct is already a percentage. Use a linear axis starting at zero, a fine reference at 1% and the supplied pointwise 95% limits lo95 and hi95. Show the eight-week weighted mean, LightGBM and Chronos-3 Large using the same colours and symbols as a,b. Include Chronos-2 as a useful fourth series close to 1% if it remains legible. Direct labels at day 7 will help. Avoid putting the near-identical Chronos-3 Base curve over Large. Keep all lead days visible.

| Model | Day 1 (%) | Day 7 (%) | Day 7 interval (%) |
|---|---:|---:|---:|
| Eight-week weighted mean | 4.39 | 4.75 | 3.74–6.03 |
| LightGBM | 3.09 | 3.89 | 3.19–4.73 |
| Chronos-2 | 1.12 | 1.10 | 0.84–1.55 |
| Chronos-3 Large | 0.61 | 0.04 | 0.02–0.06 |

The source contains five verified methods. Label this panel as selected models. TimeXer, previous week and the original SARIMA have no matching equal-site estimates in this table. If extending the set, use the same site counts, issue eligibility, original forecast quantiles and block intervals. The pooled rank counts in the TimeXer archive give greater weight to sites with more valid observations. They cannot supply the required equal-site intervals on their own.

Use the 399 daily forecasts issued at 16:30 local time for 77 sites, from meter history alone. A day here is 48 elapsed half-hours. Average frequencies within site, then across sites with equal weights. Use the 3,999 shared draws of weights on fortnightly issue blocks. This is a forecast quantile that moves every half-hour. The threshold in Table 1 is a fixed historical quantity. The distinction matters. The 1% reference is the expected exceedance rate for a continuous calibrated forecast. It is not a limit on safe demand.

## Figure 4 · Prepare a second layout for review

Return the current a–d version alongside an alternative with the [existing generation panel](fig4_peaks/out/errors_generation.pdf) in d. Use the same dimensions, type and line weights as the current right-hand panel. Keep a–c unchanged. Label the three lines by reported presence of combined heat and power units, reported zero and unknown. The source for these traces is [fig4_lead.csv](data/24h/fig4_lead.csv), method large, groups Reported units, Reported zero and Unknown. The measure is ordinary CRPS as a percentage of the estimation mean, with 95% intervals. The increases between days 1 and 7 are 9.28, 1.82 and 2.13 percentage points respectively. Keep the 20 sites with missing returns separate.

In the alternative, move the current 4d to Supplementary Figure 7a and keep the comparison of variability and weekdays in b,c. Supply revised captions and list any affected cross-references. The comparison of half-hourly demand and directly forecast maxima holds in proportional terms. The difference in absolute increases is 0.43 percentage points with a 95% interval from −0.15 to 0.95. Do not infer that peak demand is easier to predict. Eight of the eleven sites reporting CHP units are acute hospitals and we lack half-hourly generator output. The grouping is descriptive.

## Figures 5 and 6

Keep all retained panels unchanged. If preparing a future weather proof, prioritise a comparison of the timing of peak demand on hot and matched moderate afternoons at acute hospitals. Only use the separate calendar-day analysis and its existing matched dates and uncertainty. The main value is the shift from 23.6% to 46.8% of peaks between noon and 18:00. Leave small shifts in weekly score in the tabular supplement.
