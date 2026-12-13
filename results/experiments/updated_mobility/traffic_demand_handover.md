# SENSE handover · 27 November 2026

Stopped at the user’s request. Work belongs in /home/malzn/sense-energy. The runner is code/scripts/research_scope/updated_mobility_traffic_demand.py. The current [study note](weather_mobility_traffic_demand.md) documents data sources, timing, joins and the two verified comparisons.

Across 20 English hospitals and 3,519 hospital-days in May–December 2024, the meter-history/calendar/issued-weather baseline had 17.20% daily import error. Adding lagged venue visits and nearby historical road traffic gave 18.98%. In a separate July–December comparison on 2,496 hospital-days, using forecast visits and historical traffic gave 19.14% versus 18.44% for its matched baseline. Road traffic in these verified results is a matching-weekday historical estimate from 9–16 weeks earlier.

A sensitivity adding observed road counts lagged two days was started. Its outputs, if present, were not verified before the stop. Confirm historical publication timing before interpreting it as operational. No GPU was used. Local study files were retained. No further work is scheduled.

## Continuation on 27 November 2026

All 30 output tables and cohort files from the three traffic/visit experiments reproduced in a separate output directory. On the two-day traffic sensitivity, the combined model had 21.92% daily-kWh error against 21.25% on the matched baseline (16 sites, 2,038 site-days). National Highways describes a usual one-month publication lag, so this sensitivity uses retrospectively available information. [WebTRIS data update schedule](https://webtris.nationalhighways.co.uk/Home/Faqs)

The continuation now includes local Chronos-2 forecasts, monthly residual models, 2025 temporal validation and orthogonal response estimates. [Illustrated study](demand_hierarchy/hospital_demand.pdf) · [Site and trust workbook](demand_hierarchy/hospital_and_trust_results.xlsx)

The study uses the [2022/23 site CSV](https://files.digital.nhs.uk/41/5787C9/ERIC%20-%202022_23%20-%20Site%20data.csv) from NHS England. Its local path is `code/data/external/eric_2022_23/site.csv` and its SHA-256 is `9f7e1aabd433b03624207ca8e5b27a211f489bc2ec49b869c7f570745fdc6116`. From the project root, run these scripts with the project interpreter, the cached Chronos-2 checkpoint and local SENSE, IFS and WebTRIS inputs.

```bash
.venv/bin/python code/scripts/research_scope/mobility_demand_panel.py
.venv/bin/python code/scripts/research_scope/mobility_demand_learners.py
.venv/bin/python code/scripts/research_scope/mobility_demand_scores.py
.venv/bin/python code/scripts/research_scope/mobility_demand_replication.py
.venv/bin/python code/scripts/research_scope/mobility_demand_exhibits.py
```

The aggregate report source is `demand_hierarchy/hospital_demand.html`. The workbook contains local site identifiers. All linked outputs cover historical grid import and depend on the site's metered boundary.

## CauKer and the hospital forecast

Xie and colleagues use Gaussian-process roots and nonlinear structural equations to generate time series for pretraining. Their main tests concern classification with frozen representations. Appendix J also trains the earlier Chronos family on one million synthetic sequences. Across 27 forecasting subsets, Chronos Base scored 0.83 MASE with synthetic pretraining and 0.81 with official weights. Those numbers motivate a data-efficiency experiment. They leave open whether a short hospital meter history contains transferable information about tomorrow’s forecast error. [Paper, Appendix J and Table 11](https://arxiv.org/pdf/2508.02879) · [Official generator](https://github.com/ShifengXIE/CauKer)

**Real forecast test.** The primary outcome was a day when actual imported kWh fell outside 80–120% of the issued Chronos-2 forecast. This exploratory threshold flagged 2,370 of 18,182 hospital-days in 2025. We fitted logistic warning and ridge log-residual demand heads using July–30 December 2024, excluding every hospital in the test trust. We retained the existing issue-time weather, first-quarter site descriptors and meter histories. All sites could supply their own history. The main control used meter summaries, calendar and issued weather. Other controls added all 42 normalized daily lags, randomly initialized embeddings or time-shuffled synthetic pretraining. Predictions share the same targets on 52 hospitals across 18 trusts.

The local prototype used the first 8,192 released series of length 512, a three-layer temporal convolutional encoder, two non-overlapping 42-step views per positive pair, eight epochs and three initializations. During transfer the encoder was frozen. Missing days were interpolated inside the historical crop ending two days before the target. Each neural result is the mean of the three seed scores. These settings test a compact application of the paper’s idea. A full Mantis or MOMENT replication would require its larger models and training budgets. [Pinned synthetic corpus](https://huggingface.co/datasets/paris-noah/CauKer2M/tree/5e9dc9e5949c083d7096508b563b79f384ab2d52)

| Method | High-error probability, Brier ↓ | Pooled average precision ↑ | Daily import nMAE ↓ |
|---|---:|---:|---:|
| Native Chronos-2 | — | — | 10.57% |
| Summary features | 0.1056 | 0.348 | 10.92% |
| Summary features plus daily lags | 0.1059 | 0.347 | 11.04% |
| Plus random encoder instead of lags | 0.1073 | 0.337 | 11.20% |
| Plus encoder pretrained on shuffled series | 0.1079 | 0.340 | 11.16% |
| Plus encoder pretrained on ordered CauKer series | 0.1084 | 0.328 | 11.24% |

Brier and demand error give each hospital equal weight. Adding CauKer embeddings to the summary features changed Brier by +0.0028 (paired 95% interval −0.0028 to +0.0075). The demand correction increased error over native Chronos-2 by 0.68 percentage points [+0.14, +0.97]. Intervals resample trusts and synchronized 14-day date blocks, conditional on the fitted models. The same 2025 observations have appeared in earlier project analyses. [Results figure](demand_hierarchy/cauker/cauker_results.pdf) · [Paired comparisons](demand_hierarchy/cauker/contrasts.csv)

**Known-effect test.** A second experiment uses ordered CauKer source paths for a shared temperature disturbance, a local disturbance at each site and load noise. In 100 simulated estates of 48 sites over 184 days, the three equal-sized groups have true warm-side slopes of 0, 1.5 and 3 log-percent per degree. These are assigned mechanisms. We vary local temperature variation and add or remove a common disturbance that also affects load. When common confounding is present and local temperature SD is 0.25°C, the zero-effect group’s average estimated slope is +1.41 within sites and −0.02 after common-date adjustment. The latter ranges from −0.55 to +0.53 across the middle 90% of simulations. At local SD of 1°C its range narrows to −0.12 to +0.16. This isolates the final slope adjustment on simulated disturbances. It supplies no causal labels for actual hospitals. [All scenarios](demand_hierarchy/cauker/known_effects.csv)

For the paper, retain the native demand forecast. The stronger research use is a recovery test for the full orthogonal learner. Preserve actual visit missingness and weather geography, vary the true visit effect independently of shared schedules, and measure false positives, slope bias and interval coverage by site type. An analyst can then tell which mechanisms the observational design could recover even with known truth.

From the repository root, run the project interpreter on `code/scripts/research_scope/cauker_hospital.py`, then `cauker_response_check.py` and `cauker_figure.py` in the same directory. The encoder experiment uses a CUDA device and the existing 2024/25 daily replay. Only public synthetic data are downloaded.

## EconML on observed hospital demand

The earlier heat analysis fitted a LightGBM R-learner and an EconML causal forest to 99,181 observed site-days at 83 metered sites. Its heat dose used daily mean temperature above 20°C and its outcome used log demand. The broader weather analysis includes two-way fixed effects, event studies, placebo checks and sensitivity bounds for unmeasured confounding. The first weather–mobility study fitted its own forward-time orthogonal learner. The CauKer recovery experiment used simulated responses with known effects. [Heat study results](../heat_causal_ml/summary.json) · [Weather panel](../weather_causal/summary.json) · [Observational sensitivity bounds](../causal_sensitivity/summary.json)

The new analysis fits EconML 0.17.0 directly to routine meter observations, linked site weather, Oxford Partnership venue counts, National Highways WebTRIS counts and ERIC building descriptors. The target is log(actual daily grid import / Chronos-2 forecast). Percentages describe the adjusted change in this ratio, averaged equally across supported hospitals. Realized weather and traffic belong to the explanatory analysis. The separate forecast replay evaluates information available at issue time. [Forecast study](demand_hierarchy/hospital_demand.pdf)

**Design.** The nuisance models use historical import, calendar, building and site descriptors, site indicators and exposure-specific controls. The activity models also include observed weather, precipitation and past activity. The temperature model fits cold and warm degree terms jointly and adjusts for precipitation. Each July–December 2024 month gets predictions from gradient-boosted models trained from April through two days before that month starts. The final stages pool those six months. Four modifiers describe hospitals using their pre-evaluation load level, weekend/weekday ratio, night/day ratio and floor area. Slopes are model estimates shared across similar profiles. Inference about an individual hospital's response to an intervention would require further identifying evidence.

**Estimators and support.** LinearDML and a 160-tree honest CausalForestDML estimate continuous responses. A calendar-date fixed-effect sensitivity uses the same fitted nuisance residuals and linear interactions and absorbs a separate intercept for each evaluation date. This removes common daily shocks at the cost of identifying the average slope from less local exposure variation. Continuous estimates require 35 observed hospital-days, residual exposure SD above 0.03 and at least 12 exposed days for each degree term. A separate DRLearner fits the probability and outcome regressions for a busy visit day, defined here as at least 20% more (1 + visits) than seven days earlier. Its ridge final stage smooths the doubly robust scores across hospital profiles. The AIPW estimate averages the same augmented inverse-probability-weighted scores separately by hospital, requiring at least ten days in each arm and 35 in total. Propensities are clipped at 0.05 and 0.95. A secondary estimate restricts to observations within those bounds. [LinearDML](https://www.pywhy.org/EconML/_autosummary/econml.dml.LinearDML.html) · [CausalForestDML](https://www.pywhy.org/EconML/_autosummary/econml.dml.CausalForestDML.html) · [DRLearner](https://www.pywhy.org/EconML/_autosummary/econml.dr.DRLearner.html)

**Uncertainty.** Intervals use 1,000 synchronous 14-day circular date-block resamples across hospitals. The linear final stage is refitted on each draw, and AIPW averages are recomputed. These intervals condition on the observed hospitals, supported set and fitted nuisance models. Forest and smoothed DR estimates are reported as point estimates. The England comparison reweights supported hospital types to their ERIC counts. Covered types represent 1,116 of 1,220 English inpatient sites in that frame. Selection within types still limits generalization. Trust figures average supported hospitals in each trust and do not estimate the effect on total trust electricity.

**Results.** The six evaluation months include 9,516 hospital-days at 53 inpatient sites in 18 trusts. The continuous contrasts below use equal hospital weights. Brackets give conditional 95% date-block intervals.

| Observed exposure contrast | Hospitals | LinearDML | CausalForestDML | Linear stage with date fixed effects |
|---|---:|---:|---:|---:|
| 1°C colder below 12°C daily mean | 53 | +0.68% [+0.39, +1.04] | +0.64% | +0.23% [−0.68, +1.05] |
| 1°C hotter above 18°C daily mean | 40 | +1.64% [+1.09, +2.43] | +1.63% | −0.16% [−0.85, +2.26] |
| 10% increase in (1 + visits) | 26 | −0.12% [−0.43, +0.20] | −0.15% | −0.14% [−0.47, +0.18] |
| 10% increase in (1 + nearby vehicle count) | 30 | +0.52% [−0.11, +1.07] | +0.70% | +0.29% [−0.04, +0.74] |

Only 3.8% of residual cold-dose variance and 21.4% of warm-dose variance remained within calendar dates, compared with about 75% for visits and 76% for traffic. The models agree on a warm-weather association in the main specification, but contemporaneous site differences provide little precision on the average heat response. The forest estimated +2.43% per warm degree in the 11 supported hospitals with the lowest night/day ratio and +1.13% in the 20 with the highest. The same groups’ date-adjusted linear estimates were +1.16% [−0.04, +4.43] and −1.08% [−1.70, +0.84]. Subgroup contrasts are exploratory. Local estates variables characterize heterogeneity and adjustment. These fits do not identify the return to a building retrofit.

Of 4,587 observed hospital-days with visits, 1,315 met the busy-day threshold. The smoothed DRLearner estimate was −0.58%, and the equal-hospital AIPW contrast was −0.25% [−2.31, +2.49]. Restricting to the 4,492 days with estimated busy-day probability between 0.05 and 0.95 gave −0.23% [−2.43, +2.58]. A timing placebo used the previous calendar day’s metered forecast deviation on 4,527 matched observations. Its AIPW contrast was −1.56% [−3.96, +1.29]. The timing check and the width of the same-day interval leave substantial uncertainty about any effect of additional attendance on import. Venue visits capture movements without distinguishing staff, patients and other visitors. Weather and activity were observed without assignment, and local service schedules may affect both attendance and electricity.

The binary heatwave and cold-spell indicators had zero treated hospital-days in the April–June training window, followed by 20 heatwave and 117 cold-spell hospital-days in July–December. The new panel therefore supports the continuous weather estimates above. The multi-year event study and confounding bounds linked above cover the extreme-event question separately.

[Results figure](demand_hierarchy/econml/observational_results.pdf) · [Site, cluster, trust and England-weighted estimates](demand_hierarchy/econml/estimates.csv) · [Exposure and overlap diagnostics](demand_hierarchy/econml/support.csv)

To reproduce the tables and figure, run these commands from the repository root using the existing daily replay and EconML 0.17.0.

```bash
.venv/bin/python code/scripts/research_scope/mobility_observational_econml.py
.venv/bin/python code/scripts/research_scope/mobility_observational_figure.py
```

This product contains data provided by The Oxford Partnership. Other than providing certain data sets, The Oxford Partnership has not been involved in the development of this product and accepts no responsibility whatsoever for the accuracy, completeness or reliability of this product, nor for any advice contained within it or for the use or reliance any reader may give to it.

## Issued degree-days and multi-station thermal exposures

The 2024 demand panel now carries 12 issued and 10 observed thermal columns. The 2025 replication panel carries the 12 issued columns. Both joins preserve the original rows and values. The full meter period has native NOAA station temperatures, half-hour site temperatures, complete-day degree integrals, station support and a geometry-based free-running temperature scenario. The common output grid is half-hourly. The reporting cadence of the source stations varies. [Illustrated study](../thermal_weather/study.html) · [Figure](../thermal_weather/thermal_results.pdf) · [Data dictionary](../../../doc/data_dictionary.md#multi-station-observations-and-issued-thermal-exposures)

On the 2025 station comparison, applying the 18°C cooling threshold within the issued temperature path reduced exposure MAE from 0.270 to 0.150 degree-days. The daily demand correction trained in 2024 gained 0.002 percentage points on 17,834 hospital-days in 2025. The separate half-hourly experiment fed heating and cooling channels directly into Chronos-2, T0-gamma and Timestral on the original 69 origins and 91 sites. The tabular experiment reran Causilo, Kumo and matched LightGBM on the original samples and held out entire trusts at 2, 6 and 12 weeks. The fitted model inputs, weather source and scope of each comparison are given in the study.

From the repository root, refresh or reconstruct the analysis in this order. The NOAA downloader uses the saved object manifest on reruns. The tabular workers use the isolated interpreter and cached model versions documented in the original transfer study.

```bash
.venv/bin/python code/scripts/external/fetch_thermal_stations.py
.venv/bin/python code/scripts/weather/build_thermal_covariates.py stations
.venv/bin/python code/scripts/weather/build_thermal_covariates.py forecast
.venv/bin/python code/scripts/research_scope/thermal_daily_forecasts.py
.venv/bin/python code/scripts/research_scope/mobility_observational_econml.py --thermal
.venv/bin/python code/scripts/research_scope/thermal_evaluation.py panel
.venv/bin/python code/scripts/research_scope/thermal_evaluation.py weather
for model in chronos2 t0gamma timestral; do .venv/bin/python code/scripts/research_scope/thermal_foundations.py "$model"; done
.venv/bin/python code/scripts/research_scope/thermal_evaluation.py forecast
.venv/bin/python code/scripts/research_scope/tabular_transfer.py prepare --thermal
for model in causilo kumo; do /tmp/sense-tabular-20261126/bin/python code/scripts/research_scope/tabular_transfer_worker.py "$model" --thermal; done
.venv/bin/python code/scripts/research_scope/tabular_transfer.py score --thermal
.venv/bin/python code/scripts/research_scope/thermal_figure.py
.venv/bin/python code/scripts/research_scope/thermal_report.py
```

The earlier ERIC vintage used before the 2022/23 publication is in `code/data/external/eric_2020_21/site.csv`, SHA-256 `09da1f2d1684c841fd1d03adb53577aba02a75d24ca10fca17dbc125fe426477`. [NHS England site CSV](https://files.digital.nhs.uk/0F/46F719/ERIC%20-%20202021%20-%20Site%20data%20v2.csv)
