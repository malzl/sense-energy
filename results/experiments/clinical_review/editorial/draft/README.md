# Forecasting peak electricity imports and scheduling heat storage at English hospitals

Use pdfLaTeX in Overleaf. Select **main.tex** for the article or **supplements.tex** for Supplementary Information. The supplement includes **additional_results.tex**, which holds the peak, generation and storage comparisons. Keep it alongside the two master files.

The article uses BibTeX with **references.bib** and **naturemagnourl.bst**. All figure panels are PDFs under **figures/**. Each master contains the display numbers for both documents. Update both preambles if the order changes. See [local build instructions](BUILD.md).

## Supplementary data

- [Supplementary Data 1](supplementary_data_1.csv) contains aggregate predictor contributions to LightGBM forecasts and sampling standard errors for Supplementary Table 6.
- [Supplementary Data 2](supplementary_data_2.csv) compares 1,789 matched hospital-days at six hospitals in five trusts. Each hospital receives equal weight. The 311 calendar dates span 23 fortnightly blocks. All schedules in this file require a four-hour shift. Each uses the same weather scenarios and replenishes the store after discharge.

The reference in Data 2 is Chronos-3 Large with 13 quantiles and 28 profiles, selecting the largest expected reduction in kW. The refitted tree is LightGBM. The analogue uses 28 previous complete days of the same type. The two 103-quantile variants use either 28 profiles or 560 subdivisions of the same 28 profiles. The peak timing variants select the most likely four hours of the peak. All other variants maximise expected kW reduction.

| Field in Data 2 | Interpretation |
|---|---|
| base_crps_kw | Empirical half-hourly CRPS for monitored grid power |
| electrified_crps_kw | Empirical half-hourly CRPS after simulated electrification, before storage |
| reduction_pct | Mean percentage reduction in the daily maximum |
| reduction_kw | Mean reduction in the daily maximum in kW |
| increase_pct | Percentage of hospital-days with higher peaks after storage, averaged by hospital |
| overlap_with_chronos_hours | Mean overlap in hours of selected periods, averaging tied choices |
| estimate | Hospital-weighted mean for the indicated row |
| chronos_minus_model | Reference minus row estimate, in the same units. For percentage outcomes this is a difference in points. Lower scores and fewer increases are preferable. Larger reductions are preferable. |
| lo, hi | Central 95% of 3,999 paired reweightings of trusts and 14-day blocks for that difference. Overlap is descriptive and has no contrast. |

For a comparison of the two objectives with identical profiles, compare the two means for the same quantile and profile count. The contrast columns always use the 13-quantile reference. The empirical scores in kW represent the finite distributions used by the scheduler. Table 1 evaluates interpolated quantile forecasts and normalises each score by the site's historical mean.
