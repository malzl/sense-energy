# Which hospital imports are hard to forecast?

**The most informative distinction was how much demand changed from one week to the next.** Sites with large changes were harder to predict and needed wider intervals to achieve similar coverage. The size of the weekday cycle told us something different. It identified where the bank-holiday flag helped most. Service class remains informative for describing load, error and calibration.

The comparisons use the existing 77 sites in 18 trusts. All groups are defined from earlier data or recorded site characteristics. The analysis is exploratory. The models were already evaluated on the later period when we chose these questions. No new test period was created.

## 1. How does accuracy differ by service?

For the main day-ahead forecast we used frozen Chronos-3 Large with up to 32,768 half-hours of local import history, the holiday calendar and forecast temperature. We integrated all 103 native quantiles. The evaluation spans 1 June 2025 to 8 May 2026, 25,206 site-days and 1,199,016 original readings. Each site's scores average over its observed half-hours, then each site receives the same weight. CRPS, MAE, signed bias and interval width are percentages of that site's mean half-hour import from 1 June 2023 to 30 March 2025. Negative bias means underprediction. Coverage is the share of readings inside each central 80% interval.

| Service | Sites | CRPS | MAE | Bias | Width | Coverage | MAE in kW |
|---|---:|---:|---:|---:|---:|---:|---:|
| Acute | 11 | 10.18 | 13.13 | −4.36 | 43.45 | 82.25% | 64.29 |
| Other inpatient | 26 | 7.63 | 10.62 | −1.91 | 34.05 | 80.88% | 3.07 |
| Other clinical | 40 | 7.50 | 10.38 | −1.61 | 33.04 | 81.21% | 1.89 |
| All | 77 | 7.93 | 10.85 | −2.11 | 34.87 | 81.25% | 11.20 |

The other clinical category includes 15 sites with unknown inpatient status. The kW column gives absolute error in half-hour mean power. For absolute CRPS, [scores.csv](scores.csv) records kWh per half-hour. The peak bias in that file refers to the maximum of the profile medians on complete days. The [separate daily-target study](../native/README.md) addresses peak distributions.

### How do the methods compare on the same quantile grid?

The paired comparisons below use the **13 common archived levels**, including for the temperature forecast. This keeps changes in quantile resolution out of the input comparison. The first table above retains the full forecast distribution. Scores are normalized CRPS, lower is better.

| Service | Weekly analogue | LightGBM with weather | Chronos-3 history | Plus holiday | Plus temperature |
|---|---:|---:|---:|---:|---:|
| Acute | 23.02 | 13.49 | 11.06 | 10.95 | 10.24 |
| Other inpatient | 11.81 | 8.98 | 8.28 | 8.24 | 7.65 |
| Other clinical | 12.02 | 8.95 | 8.14 | 7.99 | 7.52 |
| All | 13.52 | 9.61 | 8.60 | 8.49 | 7.95 |

Adding temperature to the calendar model reduced CRPS at all 77 sites. The mean reduction was 0.71 points at acute, 0.59 at other inpatient and 0.47 at other clinical sites. Adding the holiday flag to the history model helped at 60 of 77 sites overall. On bank holidays the respective reductions were 6.10, 1.95 and 6.26 points. The [paired contrasts](gains.csv) use new minus reference, so negative is better. The main model and its comparison arms do not receive a service label.

### Does supplying the model with the class label help?

The [pooled LightGBM experiment](../type_lgb/README.md) held the 37-feature training recipe and validation-selected boosting rounds fixed and added three service indicators. Normalized CRPS went from 9.610 to 9.626. The change was +0.016 points (joint trust and calendar block 95% interval −0.010 to +0.066). MAE increased by 0.063 points (+0.011 to +0.152). CRPS improved at 41 of 77 sites and nine of 18 trusts. At nominal 80%, coverage increased by 0.80 points at other inpatient sites and decreased by 0.92 at other clinical sites. The class label remains useful for checking subgroup calibration. Under this training procedure it gave no clear average forecast benefit. Adding columns also changes random feature subsampling.

## 2. What can we learn from past meter profiles?

Two pre-test summaries separate the size of the weekly cycle from variation at the same time a week apart. The cycle combines the daytime rise and the weekend drop. The variation score ranks the median absolute change between matching half-hours seven days apart, scaled by the weekday profile. Neither score uses forecast errors, estate fields or site labels.

| Weekly cycle | Week-to-week variation | Sites | CRPS | 80% width | Coverage | Flag gain | Temperature gain |
|---|---|---:|---:|---:|---:|---:|---:|
| Weaker | Lower | 20 | 4.20 | 19.11 | 81.29% | 0.04 | 0.33 |
| Weaker | Higher | 18 | 9.94 | 44.49 | 80.94% | 0.00 | 0.64 |
| Stronger | Lower | 19 | 7.59 | 32.81 | 81.40% | 0.20 | 0.36 |
| Stronger | Higher | 20 | 10.16 | 43.92 | 81.33% | 0.19 | 0.85 |

The [group scores](clusters/score_groups.csv) use 103 levels for performance and common 13-level differences for gains. Positive gain means lower CRPS. Across sites, week-to-week variation correlated with later CRPS (Spearman 0.625), interval width (0.639) and the benefit of temperature (0.448). Its association with coverage was small (−0.035). The weekly cycle correlated with the benefit of the holiday flag (0.735) and weakly with temperature gain (0.047). See [continuous scores and trust deletions](clusters/score_axes.csv).

[Cluster checks](clusters/README.md) recovered 74 of 77 assignments when trusts were left out. Removing seven uncertain assignments preserved the ordering by mean CRPS but changed the stronger-cycle, lower-variation mean from 7.59 to 6.29. Forty of 199 shuffled comparisons had separation at least as large as observed. Use the four groups to illustrate two continuous patterns. The data give limited support for four distinct site populations.

## 3. Can we tell which forecasts will be difficult before seeing the outcomes?

### Across sites

We took each site's **earlier forecast interval width**, using all 48 predicted intervals per eligible ordinary-length day from 1 June 2024 to 30 May 2025, including days with gaps in the subsequent readings. These earlier Chronos-3 forecasts used the holiday flag. We formed thirds by the site's mean scaled width and kept them fixed for later verification of the full temperature model.

| Earlier 80% width | Sites | Later CRPS | Later MAE | Later width | Later coverage |
|---|---:|---:|---:|---:|---:|
| Narrower | 26 | 3.51 | 4.86 | 15.52 | 81.18% |
| Intermediate | 25 | 7.73 | 10.65 | 33.65 | 81.23% |
| Wider | 26 | 12.54 | 17.04 | 55.39 | 81.32% |

[Earlier width versus later CRPS](width_check.csv) had rank correlation 0.901. Replacing the later denominator with that period's observed site mean gave 0.928. Earlier width also ranked later LightGBM errors (0.920) and weekly analogue errors (0.917). Shared scale and model-specific scoring alone seem unlikely to explain this pattern.

A separate [earlier error grouping](difficulty/README.md) used the realized CRPS of the holiday model. With that model and the same 13 quantiles in both periods, 66 of 77 sites remained in the same third. Rank correlation was 0.899. The corresponding groups evaluated with the later temperature model at 103 levels averaged 3.51, 7.45 and 12.80.

### Within a site

We compared complete non-holiday dates with the same site, year, month and weekday, taking the widest and narrowest mean 80% interval issued by the temperature model. This gives [5,551 pairs](width_pairs.csv). Choosing extremes within a month is retrospective. The average CRPS was 9.46 on the wider days and 7.32 on the narrower days. It was higher on wider days at 72 of 77 sites. Coverage was 82.14% and 80.42%, respectively. On the very same pairs, LightGBM CRPS rose from 8.61 to 11.79 and weekly analogue CRPS from 11.94 to 16.73. The wider days were also higher-load days.

We therefore tested a rule that could be evaluated **at issue**. For each site and weekday, estimate the 80th percentile of the mean daily interval width using only earlier temperature forecasts, then flag later forecasts above that threshold. Use the same archived 13-level forecast to construct both periods' widths. Evaluate on complete non-holiday days with the full 103-level forecast. The cutoff is exploratory.

* The rule flagged 5,149 of 23,001 eligible site-days. Of the 74 sites with both kinds of day, **71 had higher CRPS on flagged days**. Mean CRPS rose from 6.98 to 11.15 and MAE from 9.47 to 15.54. Width rose from 29.39 to 52.61 and coverage stayed close to 81% in both groups. The matched comparison covers 22,166 site-days. The CRPS increase was 4.17 points (95% range 3.11 to 5.37 using 3,999 joint exponential reweightings of trusts and shared 14-day calendar blocks). The CRPS difference ranged from 3.82 to 4.40 points when omitting one trust at a time.
* After dividing interval width by the daily mean of predicted medians, with a floor of 5% of historical mean import, 70 of 76 comparable sites had higher CRPS on flagged days. Mean CRPS rose from 7.23 to 10.50. [Full results](width_alerts.csv) include the cross-model checks. A flag signals uncertainty about imports. Its operational value depends on the decision and costs.

### Can information from other trusts help rank these sites?

We separately [estimated a site's later CRPS](predict_difficulty.csv) for the holiday model. For each held-out trust, we fitted ridge regression to **earlier log CRPS from other trusts**, using only those trusts to rank and scale predictors. The held-out sites supply their own historical summaries. The prediction target is the site's later average score. This is a check on anticipating error levels. It does not evaluate end-to-end transfer of a fitted electricity model to new trusts.

| Information about the site | MAE in predicted CRPS points, 77 sites | MAE, 57 sites with area and CHP known |
|---|---:|---:|
| Geometric mean from other trusts | 3.90 | 3.88 |
| Service only | 3.98 | 3.85 |
| Long-term local weather only | 4.02 | 3.87 |
| Area and CHP | — | 3.50 |
| Both profile scores | 2.75 | 3.00 |
| Earlier forecast width | 1.52 | 1.18 |
| Own earlier CRPS, used directly | 1.45 | 1.02 |

The final row requires historical verification at the site. The profile scores require only meter history. Across-fold rank correlations for coarse labels can reflect the changing training sample, so use paired errors as the primary comparison. Local historical weather here means retrospective summaries. Production availability of reanalysis on the last historical dates was not tested.

## 4. Do size, on-site generation and local weather explain the differences?

### Floor area and combined heat and power

The [estate comparison](attributes.csv) uses the 2023/24 ERIC gross internal area. Fifteen sites have no usable value, all in the other clinical group. Missing CHP records stay unknown. Reported units describe equipment and give no half-hourly operating status. A meter can cover only part of a building or estate.

| Gross internal area | Sites | Mean CRPS | Median CRPS | Mean absolute error in kW |
|---|---:|---:|---:|---:|
| 409–1,385 m² | 21 | 7.72 | 7.36 | 0.93 |
| 1,452–4,874 m² | 20 | 7.01 | 6.66 | 2.45 |
| 5,086–147,930 m² | 21 | 7.58 | 4.16 | 36.81 |
| Missing | 15 | 9.94 | 10.73 | 1.42 |

Absolute CRPS in kWh correlated strongly with area (Spearman 0.883). The normalized relationship was weak (−0.205). In a linear regression on log₂ area the unadjusted slope was +0.25 points per doubling and changed sign on deleting individual trusts. After accounting for service and three-state CHP reporting it was −1.02 (trust deletion range −1.23 to −0.89). Adding trust indicators gave −0.87. The [gradients](gradients.csv) are descriptive and depend on limited overlap between groups.

Within the largest third, ten sites reported CHP units, ten reported zero and one was unclassified. The [comparison](chp_contrasts.csv) gave mean normalized CRPS of 12.64 versus 2.85 for the two known groups. Median CRPS was 11.15 versus 3.02. The gap remained 8.06–11.00 points on deleting any single trust, and was 8.96 points when scaling by the test-period mean. Wider intervals (53.58 versus 12.63) gave similar coverage (82.15% versus 81.50%). Weekday import variability was also higher, with mean site coefficients of variation of 40.2% versus 9.9%.

These are broad area bands. Mean area was still 81,785 versus 26,097 m². Only five trusts contributed both kinds of site. All 11 acute hospitals fall in the upper third, and eight reported CHP units. The sample cannot isolate a CHP effect from differences in scale, service mix, data coverage and the metered share of the estate.

### A wetter location and a wet day are different comparisons

For each location the [weather summaries](attributes.csv) use the same two years from 31 May 2023 through 30 May 2025, including days with missing meter data. Liquid rain is total precipitation less snowfall water equivalent, bounded below at zero. Equal weather values stay together. The 77 sites have 35 distinct historical rain totals. These two years describe the study period only.

| Mean annual rain | Sites | Trusts | Acute sites | Mean CRPS | Median CRPS |
|---|---:|---:|---:|---:|---:|
| 733–778 mm | 27 | 5 | 0 | 7.50 | 7.34 |
| 781–903 mm | 24 | 11 | 3 | 9.37 | 9.81 |
| 905–1,351 mm | 26 | 6 | 8 | 7.03 | 4.33 |

There is no monotone increase in error with rainfall. The rank correlation was −0.171. The unadjusted slope per additional 100 mm varied between −0.62 and +0.52 points when trusts were omitted. Weather covaries with service mix and geography. The [full scores](scores.csv) also split sites by mean humidity, wind, sunlight and temperature.

To compare days **within** a site we matched complete non-holiday dates on weekday, calendar month and year. Each exposed day receives the mean of the corresponding control days. We average within site, then across sites. The [matched differences](matched_weather.csv) below use realized local weather as a retrospective grouping variable. The forecasts still contain only information from issue time.

| Condition versus other matched days | Eligible sites | Sites with higher CRPS | Change in mean CRPS | Median site change | Change in coverage |
|---|---:|---:|---:|---:|---:|
| Rain ≥10 mm | 77 | 31 | −1.65 | −0.37 | +0.49 |
| Previous day rain ≥10 mm | 77 | 37 | −0.52 | −0.04 | −0.80 |
| Mean humidity ≥90% | 77 | 22 | −0.91 | −0.33 | +0.60 |
| Mean temperature ≥18 °C | 76 | 54 | +2.14 | +0.56 | −1.30 |

The mean wet-day difference is sensitive to individual sites. Removing the site with the most negative difference reduces it to −0.58. Among acute hospitals the mean difference was −7.85 and the median −0.05. [Sensitivity checks](wet_robustness.csv) include a second denominator and competing models. The [earlier weather association study](../lags/README.md) addresses changes in imports with additional weather controls. The [forecast feature test](../lags/forecast.csv) addresses changes in accuracy from adding lagged forecasts.

On warm days matched imports averaged 6.90 points higher, while the mean of forecast medians rose by 3.96 points. **All 11 acute sites** had higher CRPS on these days. Their median change was +2.49 and the mean +7.83. The mean is influenced by a few large differences. The acute comparison contains 242 warm site-days. One site outside this group had no warm-day contrast. This pattern justifies a closer look at forecast temperature, sunlight and upper-tail coverage. No inference about cooling systems or resilience follows from these contrasts.

### Weekdays and holidays

[Day-of-week scores](weekday.csv) for the full day-ahead forecast are 8.63, 8.93, 9.14, 8.78, 8.45, 6.18 and 5.41 from Monday through Sunday, with bank holidays separate at 7.13. Weekends have smaller errors on the historical mean scale. This denominator stays fixed across day types. A smaller score can reflect lower imports.

## Reproduction and limits

Use the repository Python to run [site_clusters.py](../../../../../code/scripts/hospital_profiles/site_clusters.py), site_difficulty.py, site_analysis.py, cluster_scores.py, site_validation.py and site_width.py in the same folder. The first two supply labels independently of later outcomes. The site analysis reproduces 28 published archive model and lead combinations to numerical tolerance. The [LightGBM test](../type_lgb/README.md) has its own instructions. In scores.csv the 103-level series ends in _103. The available model sets differ by lead. Use [cross.csv](cross.csv) for intersections, with scores suppressed for cells below five. The unlabelled internal plotting table can still identify rare sites through combinations of attributes and must stay local.

Trust-deletion ranges check influence. They are not confidence intervals. The comparisons span many correlated groups and weather definitions. All results are conditional on inclusion in this panel. The separate analysis of daily air quality is [here](../air/README.md).

## Work held for later sections

The earlier background checks include [six refresh schedules](../cadence/baseline.md), [direct daily forecasts](../daily/README.md) and [Chronos-3 aggregate distributions](../native/README.md). The refresh study uses a statistical model. The native daily comparison uses 42 issues. The [air quality study](../air/README.md) has a separate Part II analysis in preparation.

**Part II.** Evaluate 77 leave-one-site-out folds after the time cutoff. For a fitted model, exclude the held-out unit from every fitting, tuning, preprocessing and calibration step. Compare with 18 leave-one-trust-out folds to test the role of other sites from the same trust. Separate these questions from how much local meter history is available at forecast issue. A frozen single-site model with no pooled training or calibration would give the same base forecast under either exclusion. Reuse its predictions and evaluate any pooled correction out of fold.

**Part III.** If the forecasting evidence supports it, test generalisation to entire withheld warm spells, keeping their dates out across all sites. A held-out hospital can test spatial transfer but cannot validate an unseen climate. The [climate evidence for Main](../climate/README.md) covers the IPCC European assessment and UKCP18 country and regional changes, including England. Keep climate projections separate from retrospective observations, and record the ensemble, baseline years, future periods, geographic boundaries and joint temperature–sunlight assumptions. Local joint projections of temperature and sunlight for hospital stress tests remain outstanding.
