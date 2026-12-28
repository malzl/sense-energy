# Hospital electricity forecasting · review experiments

[Experiment record and definitions](METHODS.md) · [Storage comparison, PDF](ordered_recharge.pdf) · [Reproduction script](reproduce.sh) · [Verification](checks.json)

**The strongest distinction is between forecasting the peak and choosing what to do about it.** A model can forecast imports more accurately yet offer little additional benefit over recent comparable days when both schedules use the same weather scenarios and account for recharge. We tested this on the existing periods. The [revised article](../editorial/draft/main.pdf) and [supplement](../editorial/draft/supplements.pdf) now incorporate the results. [Supplementary Data 2](../editorial/draft/supplementary_data_2.csv) adds empirical CRPS and the 103-quantile storage checks on the same six hospitals.

## 1. Would a peak forecast help schedule heat storage?

![Conditional heat-shifting results](ordered_recharge.png)

Six hospitals in five trusts had sufficiently consistent gas, electricity, demand and generation accounts. There are 1,789 eligible hospital-days. In the central scenario they electrify the weather-related component of boiler and CHP heat and replace electricity from retired CHP. Mean daily grid peak rises from **975 to 2,022 kW**. The fraction of peaks between 08:00 and noon changes from **72.7% to 59.3%**. The timing of today's imports is an unreliable stand-in for the timing of this simulated demand.

The following test starts the store full, limits discharge to heat-pump load and 10% of imports, and starts recharging only after the shift. Each percentage is the hospital-weighted mean change in the daily maximum, including occasions when the peak rises. The severe-weather and high-peak rows describe the same evaluation period. The high threshold is recomputed from each scenario's prior profiles.

| Four-hour choice | All days | Oct–Mar | Cold days | High peaks | Days made worse |
|---|---:|---:|---:|---:|---:|
| Fixed, optimised for kW | 1.71% | 2.17% | 2.73% | 3.62% | 25.1% |
| Season and day type, optimised for kW | 1.73% | 2.17% | 2.73% | 3.64% | 28.0% |
| Chronos, maximum peak probability | 1.68% | 1.75% | 2.13% | 3.30% | 29.6% |
| Chronos, predicted kW saved, one issued temperature path | 1.85% | 1.96% | 1.40% | 2.76% | 29.6% |
| Recent comparable days and weather scenarios | 2.19% | 2.55% | 3.28% | 4.47% | 25.1% |
| Refitted LightGBM and weather scenarios | 2.17% | 2.46% | 3.18% | 4.22% | 26.3% |
| Chronos and weather scenarios | 2.20% | 2.50% | 3.28% | 4.27% | 25.8% |
| Chronos, skip if expected saving is nonpositive | 2.34% | 2.67% | 3.43% | 4.38% | 16.5% |

Three comparisons isolate the sources of value. All contrasts are percentage points of daily peak reduction, with paired 95% resampling intervals.

- With the same Chronos import paths and weather scenarios, targeting kW saved improves on targeting peak probability by **0.52 [0.31, 0.79]**. With the kW objective held fixed, sampling historical weather errors improves on using a single issued temperature profile by **0.34 [0.15, 0.61]**.
- Chronos with weather scenarios gains **0.46 [0.21, 0.77]** over the seasonal schedule, improving at all six hospitals. Its gain is **0.007 [−0.146, 0.157]** over comparable days and **0.028 [−0.049, 0.106]** over the refitted tree. On cold days there are only 160 hospital-days in six fortnights. The apparent precision of point estimates does not imply reliable model rankings.
- Allowing Chronos to skip leaves the store idle on 18% of days and increases average savings from 39.0 to 42.5 kW. Comparable days with the same option save 43.8 kW. The risk of creating a new peak remains material. Even the daily average reduction is conditional on the assumed thermal load shape. For Chronos with mandatory shifts it varies from 1.13% with the empirical gas shape to 2.92% under boiler-only conversion.

[Ordered recharge](chronological.csv) · [Paired contrasts](chronological_pairs.csv) · [Other heat scenarios](heat.csv) · [Scenario contrasts](heat_comparisons.csv) · [Scenario maxima](heat_maximum.csv)

A second calculation spreads charge over all other slots, including earlier ones. It tests sensitivity to the assumed charging pattern. Under that idealisation, the original single-temperature peak-location rule saves 1.62% on cold days versus 2.67% for a fixed hospital window. Giving the heat calculation the day's realised temperatures raises this to 2.63%. A feasible historical error correction gives 2.48%. With the same charging assumption, optimising expected kW using weather scenarios gives 2.39% over all days versus 2.34% with comparable days. These are engineering scenarios. Annual data cannot establish half-hourly generator dispatch, the heat actually available for storage, plant capacity, comfort limits or a realised bill saving.

## 2. What would a four-hour intervention do to today's peak?

The target here is existing **grid import** at the 11 acute hospitals in seven trusts. The four-hour rule maximises peak probability. The intervention reduces every selected half-hour by 10% with no recharge in the main calculation. We then find the maximum over all 48 modified readings. This is a measure of available headroom under an assumed cut. The heat-constrained simulations above answer a different question.

| Evaluation group | Hospital-days | Fortnights | Peak captured, fixed → fresh Chronos | Daily reduction, fixed → fresh Chronos |
|---|---:|---:|---:|---:|
| All | 3,043 | 23 | 68.84 → 75.24% | 3.79 → 4.29% |
| October–March | 1,828 | 14 | 75.54 → 79.34% | 4.21 → 4.57% |
| Cold forecast day | 268 | 7 | 79.51 → 79.82% | 4.58 → 4.78% |
| Cold forecast morning | 326 | 8 | 79.49 → 80.36% | 4.65 → 4.84% |
| Hot forecast afternoon | 297 | 6 | 40.18 → 63.18% | 1.85 → 3.35% |
| Observed peak above historical 90th percentile | 206 | 23 | 79.72 → 77.81% | 4.59 → 4.50% |

The average advantage is **0.49 percentage points [0.07, 1.16]**, or approximately **2.3 kW** on average. Seven hospitals improve. The October–March gain is 0.36 [−0.02, 1.05]. The high-peak difference is −0.09 [−1.22, 1.36]. With one hot fortnight removed at a time, the estimated gain ranges from 1.02 to 1.85 points. There is too little independent hot-weather support to give a stable bootstrap interval. The results are differences before rounding.

- The season-and-day-type baseline captures 69.38% and cuts peaks by 3.72%. The last 28 calendar days give 70.56% and 3.95%, the last 28 complete days 70.45% and 3.96%, and refitted LightGBM 69.57% and 3.90%. Fresh Chronos gains 0.34 points [0.03, 0.71] over the calendar rolling baseline and 0.39 [0.16, 0.70] over refitted LightGBM.
- Choosing by forecast kW savings instead of peak probability captures fewer peaks (72.59%) while achieving a greater average reduction (4.37%). Redistributing all curtailed electricity uniformly outside the chosen window lowers the timing rule's result to 2.76%, compared with 2.28% fixed.
- The full 10% reduction is achieved by the fresh timing rule on 14.79% of days on a hospital-weighted basis. With perfect knowledge and one continuous four-hour window, the limit is **29.53%**. Pooling dates gives **918/3,043 = 30.17%**. Two independent calculations agree. Every reading above 90% of the maximum must fit in eight consecutive slots. Allowing disconnected slots raises the pooled proportion to 45.42%. The **42%** figure in the report remains unreconciled with these definitions.
- Across the available evaluation days, the mean reduction in each hospital's single largest peak is 1.27% fixed, 1.63% with the fresh timing rule and 4.07% with hindsight. Four hospitals see no improvement in their maximum with the timing rule. The observed dates do not span a complete year. The experiment cannot establish a saving on capacity charges.
- Weighting hospitals by prior import gives a 3.48-point capture gain and 0.22-point reduction gain. Weighting individual days by observed kWh gives 1.84 and 0.19 points. Dropping the lowest-import hospital gives 4.62 [−0.54, 12.54] and 0.32 [−0.01, 0.85]. Weighting and the small number of trusts materially affect the interpretation.

[Two-period schedules](schedules.csv) · [Paired uncertainty and deletion ranges](comparisons.csv) · [Weighting](weights.csv) · [Period maxima](period_peak.csv) · [Feasibility](feasibility.csv)

## 3. What can CHP and weather explain?

Among ordinary weekdays before June 2025, the equal-site share of peaks from 08:00 to noon was 68.0% at acute hospitals and 46.4% at other inpatient sites. Within acute hospitals, it was 57.5% at the seven reporting generation in 2025/26 and 86.5% at the other four. The eighth hospital with installed CHP reports zero generation in 2025/26 and is the low-import outlier. It did generate in the preceding year. These annual strata describe the sites and cannot establish operating status at a particular time.

Matching hot afternoons to moderate forecasts within hospital, year, month and weekday, afternoon peak probability rose by **17.4 points** at generating hospitals and **27.5 points** at the three without installed units. A change in CHP dispatch alone cannot account for the entire pattern. The data cannot separate cooling load from other temperature-related changes. In the scheduling experiment, the additional peak reduction over fixed was 0.45 points for positive annual generation, 0.56 for zero or no reported output, and only 0.02 for the three without installed units. The distinction between installed and operating plant matters.

The sustained-step screen flags 316 hospital-days. At generating sites, the observed maximum exceeds all 48 half-hourly 95th percentiles on **42.1%** of flagged days and **6.4%** of other days. Of 1,809 generating-site days 209 are flagged, compared with 11 of 932 days at sites without a unit. The low-import site alone accounts for 96 flags. Removing flagged days leaves a 0.46-point average reduction advantage [0.06, 1.06], and −0.19 [−1.18, 1.60] on high days. This association is descriptive because both the screen and maximum use the realised imports. No generator outage was independently verified.

[Morning peaks](morning.csv) · [Weather matching](weather_match.csv) · [Step signatures and alternatives](steps.csv)

## 4. Forecast accuracy, intervals and tails

The day-ahead test contains 1,199,016 scored half-hours at 77 sites. CRPS, MAE and interval width are each expressed as percentages of the site's prior mean half-hourly import with hospitals and other sites weighted equally. Coverage here is pooled to reproduce the original table. The file also provides equal-site coverage. The marker † indicates a fitted or foundation model whose forecast array was retained as a comparator.

| Day-ahead model | CRPS | MAE | 80% width | Coverage |
|---|---:|---:|---:|---:|
| Last reading | 32.73 | 41.87 | 105.05 | 62.61% |
| Same time last week | 15.15 | 19.05 | 68.48 | 80.52% |
| Weighted weekly analogue | 13.52 | 17.24 | 59.12 | 78.82% |
| Holiday-aware kernel forecast | 11.42 | 15.33 | 51.32 | 80.57% |
| Neural network, calendar | 9.91 | 13.39 | 39.46 | 79.61% |
| Neural network, weather | 9.74 | 13.18 | 39.52 | 80.24% |
| Static LightGBM, weather | 9.61 | 13.01 | 38.75 | 77.53% |
| Refitted LightGBM, calendar † | 9.58 | 13.00 | 39.08 | 78.71% |
| Refitted LightGBM, weather † | 9.41 | 12.76 | 38.00 | 77.88% |
| Chronos, meter only † | 8.60 | 11.75 | 40.37 | 84.21% |
| Chronos, calendar † | 8.49 | 11.59 | 41.30 | 85.46% |
| Chronos, weather, 13 levels | 7.95 | 10.85 | 34.87 | 81.23% |
| Chronos, weather, 103 levels | 7.93 | 10.85 | 34.87 | 81.23% |

The full-grid Chronos forecast has lower CRPS at all 77 sites than either the weather neural network or the weather tree refitted every 28 days. The mean advantage over the refitted tree is 1.48 points [1.34, 1.64]. This compares particular models and input choices. It makes no claim about the full class of trained models or the contents of pretraining data. The neural networks selected epochs 17 and 10. All seven static tree fits selected the same iteration counts as the archive and reproduced every prediction after conversion to the stored precision.

[All four leads and CHP strata](half_hour.csv) · [Paired comparisons](half_hour_pairs.csv) · [Tree tuning](tree_archive.csv) · [Neural calendar](nn_calendar_fit.json) · [Neural weather](nn_weather_fit.json)

### Daily maximum

All 21,240 complete site-days with sufficient previous errors are retained. The common-grid column evaluates each peak distribution at the same 13 probability levels. Coverage and widths use central 80% intervals with sites weighted equally. The maximum head consumes the same half-hourly history and weather forecast as the timing model, and targets only the next local day.

| Daily peak method | Common-grid CRPS | MAE | Coverage | Width |
|---|---:|---:|---:|---:|
| Prior daily maxima as Chronos inputs † | 16.59 | 22.60 | 82.46% | 74.15 |
| Refitted tree trained on maxima † | 14.12 | 19.06 | 74.36% | 58.21 |
| Original 28 error-rank paths † | 13.33 | 17.96 | 69.93% | 43.59 |
| Replayed 13 levels, 28 paths | 13.34 | 17.98 | 69.88% | 43.57 |
| Replayed 103 levels, 28 paths | 13.37 | 18.28 | 78.46% | 59.45 |
| Replayed 13 levels, 560 paths | 13.33 | 17.97 | 70.41% | 44.03 |
| Replayed 103 levels, 560 paths | 14.20 | 18.42 | 84.31% | 89.19 |
| Normal extension with shared calibration † | 13.04 | 17.73 | 79.57% | 53.50 |
| **Chronos native maximum** | **12.66** | **17.26** | **81.29%** | **56.59** |

Full-grid CRPS for the native maximum is **12.64%**. The direct maximum improves common-grid CRPS by 0.67 points [0.42, 1.19] over the archived rank reconstruction. Across 3,043 acute days it scores 19.79% on the full grid with 80.17% coverage. This score differs substantially by generation status, at 28.25% for positive annual generation and 4.97% for the other four. Low mean net imports can inflate normalised scores.

The original 14.25% exceedance is an equal-site statistic across **all 77 sites**. In the fresh forecasts, the daily maximum exceeds every half-hour's 95th percentile on 14.20% of days, every 99th percentile on 2.13% and every 99.9th percentile on 0.056%. Extending the half-hourly tails removes most of the artificial ceiling. The width and calibration of a reconstructed peak still depend strongly on how within-day errors are coupled. In the 560-path comparison, holding all ranks fixed and extending the marginals increases common-grid CRPS by 0.87 points [0.52, 1.48]. The direct maximum cannot supply the timing of the peak. The time-window comparisons therefore still require paths.

[Daily peak scores](peaks.csv) · [Paired scores](peak_pairs.csv) · [Marginal exceedances](tails.csv) · [Path timing](path_timing.csv)

The common-grid advantage is 0.68 points [0.42, 1.21] over the newly replayed 13-level reconstruction and 0.38 [0.18, 0.75] over the calibrated normal extension. The paired comparisons use the existing period and should be read alongside the calibration and sharpness checks.

### Reproducibility

The earlier 3,288 hospital-days reproduce 72.83% fixed capture and 77.06% with the archived weather forecast. The corresponding simulated daily reductions are 3.92% and 4.21%. On the main test period the archived timing models reproduce 68.84% and 75.76%. The new inference gives 75.24% for the weather forecast. With a fixed batch the 13 common quantiles matched exactly in all 128 repeatability cases regardless of how many output levels were requested. Changing the batch changed numerical predictions. At the archive's default batch size, 110 of 128 cases matched every archived value. The exact window choice can change when near-tied rankings move. The native output comparison holds these differences fixed.

The classical models passed 28 exact array comparisons across the four leads. The one-day and two-day kernel runs used the existing validation-selected settings after their validation sweeps were interrupted. Seven-day and fourteen-day validation sweeps reproduced the archived selections. The fresh runs, archived inputs and simulation boundaries are documented in the [experiment record](METHODS.md). The [repeatability check](repeatability.csv) records the model batching sensitivity.

## 5. When would a trust peak enter a decision?

The test uses 1,924 days across 12 multi-site trusts. Consider a hypothetical buyer booking a single flexible reserve for the combined monitored imports. In one scenario the target is to cover consumption above the prior 75th percentile of the portfolio peak, with a tenfold penalty per uncovered kW relative to a reserved kW. The new Chronos path forecast reserves 126.4 kW on average, with 16.8 kW uncovered. The last 28 complete portfolio days yield 192.5 kW reserved and 14.9 kW uncovered. Forecasting site maxima separately and adding their 90th percentiles reserves 166.4 kW with 14.0 kW uncovered.

Against the 28-day rule, the Chronos portfolio forecast improves the scale-adjusted loss by 12.27 points [1.79, 24.83] in that scenario. The reduction in reservation outweighs greater average uncovered kW under the assumed loss. Results are less certain for larger penalties. The monitored sites are a subset of each estate with distinct connections. This example requires transferable flexibility and cannot support a claim about a real connection tariff, contractual savings or the trust's entire estate.

[All nine reserve scenarios](portfolio.csv) · [Coincident peak scores](trust_scores.csv)

## 6. Data checks and remaining evidence gaps

- The panel has **4,434,289 valid half-hourly site totals** from 84 meters at 77 sites. Excluding the seven clock-change dates leaves **4,415,282**. These counts refer to different masks on the site panel. [Counts](counts.json)
- All 24 weekday bank holidays between 7 December 2022 and 31 May 2025 are flagged in the panel. The separate event analysis starts on 2 January 2023, leaving out **26 and 27 December 2022**. [Event builder](../../../../code/scripts/hospital_forecast_v2/special_days.py)
- The median paired December weekday visit index was 147.6% of the 2024 weekday mean. Relative to November, the December median rose 75.3% at the 23 linked sites, 81.1% across the 602 other NHS polygons and 73.3% across four campus series. Matched import changed by −0.2%. Scaling linked visits by the daily total across the other NHS polygons gives a median change of −1.0%. The common shift makes an activity interpretation unsafe. This does not establish a provider methodology change. Ask the provider about changes in panel size, expansion weights, capture rates and processing from November to December 2024 before interpreting raw levels. No external contact was made. [Visits and attribution](visits.csv)
- There are no independent generator trip labels, half-hourly CHP measurements, plant dispatch records or actual reserve terms in these experiments. A thermal result is conditional on the chosen heating and storage assumptions. The reviewer-supplied 42% figure still needs a precise definition to reconcile with the continuous-window calculation.
- The [review archive](evidence.zip) is local. No code DOI was minted, provider contacted, submission made or external disclosure sent. The package excludes the case-level data. A public release would need repository dependencies and licence checks. Related-submission disclosure remains an author/editor task outside this experimental review. Codex assisted with experiment implementation, execution, checks, the diagnostic graphic and this technical record. The authors should verify the results and record AI assistance in any eventual submission.
