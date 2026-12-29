# Part three: demand in weather that was not measured (protocol)

Written 2026-12-22, 23:54 UTC. At this time the results of the temperature regression, LightGBM, TimeXer
(partly) and the measured reaction were known. No result of Chronos-3 with changed weather was known.

## Question
How would grid demand at the 77 sites change in extreme heat, in cold spells and in a warmer climate, and can
forecast models answer this question?

## What stays the same
Sites, meter readings, calendar, time of issue (16:30), seven lead days, estimation period (1 June 2023 to
30 January 2025), validation period (February and March 2025) and test period (1 April 2025 to 8 May 2026) are
those of the forecast comparison. No model is trained again. Only the weather forecast for the seven days after
the issue is replaced. Past readings and past weather are never changed.

## Models
All models that can receive a weather forecast: LightGBM, TimeXer, Chronos-2, Chronos-3 Base, Chronos-3 Large.
Reference: one linear regression per site with separate slopes for heat and cold (same samples as LightGBM).
The other six methods cannot receive weather. They appear only in the comparison on hot and cold days.

## Steps
1. **Hot and cold days.** Error and bias of all eleven methods on days above the 95th and below the 5th
   percentile of temperature of each site (estimation period), by lead day.
2. **Response test.** (a) The same regression within site, month and type of day for measured and forecast demand.
   (b) Exchange of the forecast temperature for the realised temperature: slope 1 between the remaining error and
   the movement of the forecast means a correct size of the reaction. (c) -8, -4, +4 and +8 deg C.
   A model is used for the main scenario result only if the interval in (b) includes 1 and excludes 0.
3. **Scenarios.** Climate 2, 3 and 4 deg C warmer than before industry, against 1.5 deg C (present): 12 models of
   NEX-GDDP-CMIP6, SSP3-7.0. Events: summer 2022, summer 2026, winter 2010-11, also in a warmer climate.
   Irradiance: cloudy and sunny days with and without +4 deg C.
4. **Sites.** Reaction of each site with shrinkage, stability between periods, spatial dependence, link with
   floor area, energy intensity, combined heat and power, build year and overheating reports. Share of the
   differences between sites that comes from the place (temperature change) and from the site (reaction).

## Issues used
CPU models: all 399 issues. Chronos: every 8th issue for changed temperatures (50, all weekdays at all lead
days), every 2nd issue for the exchange (200), every 3rd issue of the season for events. Reason: shared card.

## Intervals
95 % intervals from resampled fortnights (1,000 draws). Site values with empirical Bayes shrinkage.

## Limits set in advance
Relations, not causes. Buildings, equipment and use stay as today: new cooling is not in the scenarios. Meters
measure grid demand, so sites with combined heat and power are shown apart. No ranking of single sites.

## Addition of 23 December 2026: how the counterfactual is built, and a rehearsal for summer 2026
Written after the user asked how the counterfactuals are constructed. All readings to 8 May 2026 had been seen.

- **Rehearsal** (`counterfactual.py`, `rehearsal.csv`): one season is hidden, the effect of weather is learned from
  the other readings (only earlier ones, or all others), and the contrast "hottest (coldest) 5 % of days of a site
  minus its other days of the same month and type of day" is predicted from the realised weather.
- **Estimators**: regression per group and per site, double machine learning, causal forest (EconML), LightGBM with
  exchanged weather.
- **Correction of the shape.** The first version had one slope above 16 deg C. It predicted 5.4 % for the hottest days
  of summer 2025 at sites other than acute hospitals with CHP. The meters show 10.2 %. A second slope above 20 deg C
  was added after this result (difference between the slopes +1.48 [0.56, 2.32] % per deg C). Prediction from
  earlier readings only: 7.6 %. The second slope was chosen after seeing summer 2025, so only summer 2026 can test it.
- **Cold**: the slope below 4 deg C is steeper than from 4 to 12 deg C (difference -1.08 [-1.61, -0.53]). It improves
  the winters 2024-25 and 2025-26 and makes winter 2023-24 worse.
- **Summer 2026** (`summer_2026.py`, `summer_2026_draft.csv`): DRAFT, not frozen. 93 % of the hottest site-days are
  hotter than every earlier day at the site, so this is a test of extrapolation.
- **Done on 23 December, 08:50 UTC**: relation.csv, scenario_changes.csv, annual_peak.csv, connections.csv, climate_spread.csv,
  place_and_site.csv and irradiance_measured.csv now use five slopes (changes at 4, 12, 16 and 20 deg C).
- **Power of the summer 2026 test**: with the misses of the three hidden summers added, the 95 % interval of the contrast
  is -1 to 28 % (daily mean, sites other than acute hospitals with CHP). The contrast alone cannot separate "keeps rising"
  (14 %) from "stops rising" (10 %). Candidate for the main test: the slope above the earlier maximum of each site
  (0 or about 2.4 % per deg C). Its power still has to be checked before anything is frozen.

## Second addition of 23 December 2026, 09:20 UTC
- **Main test for summer 2026** (`power_2026.py`, plan in `SUMMER_2026_TEST.md`): slope above the earlier maximum of each
  site. Simulations separate "keeps rising" from "stops rising" in 100 % (daily mean) and 96 % (daily peak) of cases.
- **Summer 2026 in other climates** (`summers.py`): 1950-1969 (12 models, `fetch_nex_early.py`), 2, 3 and 4 deg C.
- **Rarer summers**: 1 of 240 simulated summers of today has hottest days as hot as 2026. The models may be too cool.
- **More cooling**: what if every site reacts to heat like the strongest quarter of its group. Not a projection.
- **Site slopes** keep the plain mean of their group (`shrink_level`), because a precision-weighted mean lies too low.
- **All eleven methods** now have a bias on extreme days (`sarima_median.py`, `timexer_median.py`).

## Third addition of 23 December 2026, 12:00 UTC
- **Share of past warming** (`attribution.py`): the warming since 1950-1969 is removed from all days of summer 2026, not only from the
  hottest. The contrast falls from 13.7 to 10.0 % (27 % [3, 55] of it). The earlier "one third" compared unequal baselines.
- **Hospitals that were left out** (`new_hospital.py`, idea of the user): one hospital, its trust, or its trust and the season are left out.
  Group means stay correct (hottest days 6.2 % measured, 6.2 % predicted); the error for one hospital is 7.5 % (2.8 % with its own
  other seasons, 8.2 % without any reaction). Correlations are not reported: a mean without the hospital itself is
  negatively correlated with it by construction. `new_hospital_ml.py` does the same for double machine learning and the causal forest.
  All readings had been seen before this test.

## Fourth addition of 23 December 2026, 12:10 UTC: hospitals that the forecast models have not seen (written before the runs)
Planned for 22:00 UTC (`run_unseen.sh`), at the request of the user; put on hold at 16:28 UTC, before any run, to free the machine. One trust at a time is left out (18 rounds).

- **Causal machine learning** (`new_hospital_ml.py`): double machine learning and causal forest, next to the regression.
- **LightGBM**: one fit per trust, estimation and error distribution without the trust. Reference: one fit for all sites with the same
  pooled error distribution (`lightgbm_all`), because the main version takes its error distribution from each site.
- **TimeXer** (`unseen_fit.py`): 18 trusts x 3 seeds with the chosen setting, periods and seeds of the comparison. The trust is
  absent from estimation and from the validation score that stops the training. The setting itself was chosen with all sites.
- **Chronos models**: no new runs. They have not been trained on readings of these hospitals.
- **What stays the same**: test period, sites, issues, lead times. The models still receive the recent readings of the hospital when they
  forecast. The test is therefore about a new hospital with a meter, not about a hospital without readings.
- **Measures** (`unseen_results.py`, `unseen_models.csv`): CRPS on all, coldest and hottest days, bias on the coldest and hottest days,
  reaction to temperature, exchange test, change on extreme days of summer 2026 and winter 2010-11. Main result: paired difference
  "trust left out minus all hospitals" with a 95 % interval (fortnights resampled). All measures are reported, whatever the result.
- Known before the runs: overall CRPS of LightGBM without the trust is 0.0 to 0.2 points higher (rolling study).

## Fifth addition of 27 December 2026, 20:25 UTC: all weather variables, joint forecasts from meter to region, and place
Written before any result of the runs with all weather variables. The first 146 issues of one reconciliation (LightGBM with
temperature) had been seen when this was written; no other result of the hierarchy had been seen.

**A. Heat, cold and warmer climates with five weather variables** (temperature, irradiance, humidity, wind, precipitation)
- Test period, sites, issues at 16:30, lead times, estimation and validation periods: unchanged.
- *Past events*: summers 2022 and 2026, winter 2010-11, February and March 2018 (realised ERA5 weather on the dates of the test period).
- *Warmer climates*: 2, 3 and 4 deg C above the level before industry (the present is 1.5), and the past events in these climates.
  Changes of humidity, wind and precipitation: median of the CMIP6 models, per deg C, by month and place.
- *Realised against forecast*: each event once with realised weather, once with the errors of the weather forecasts added. For the
  test period: issued forecasts against realised weather.
- Models: LightGBM, regression, TimeXer, Chronos-2, Chronos-3 Base, Chronos-3 Large. Costly models run on every 2nd to 8th issue; comparisons
  between models use only the issues that all of them have.
- Measures: change of mean demand and of the daily peak against the same dates with the issued weather, all lead days, by clinical group.
- Emission scenarios are read from the runs by warming level, not run one by one.

**B. Joint forecasts: meter, site, trust, region, sum of all sites** (`code/scripts/hospital_hierarchy/`)
- 67 sites with at least 93 % of readings in validation and test (96 % of demand), 92 different series. The sum of all sites is the sum of
  this sample, not England. Integrated care boards are left out: in this sample nearly every board has one trust.
- Dependence and weights only from February and March 2025. Methods: direct, bottom-up, independent bottom-up, OLS, WLS, MinT.
- **Main comparison**: MinT with shrinkage against the direct forecast, CRPS by level, all lead days, 95 % interval from fortnights.
  WLS and the others are secondary and all are reported. A gain counts only if the interval excludes zero and at least
  three of the five models agree in sign.
- Questions: is the gain larger at trusts and regions than at meters; which sites are corrected most; how much of the site errors cancels in the
  sum; does the value of the calendar and of the temperature forecast grow with the level.
- Published site scores are not replaced.

**C. Place**: north and south, London and the rest, urban and rural, clinical group, single sites, for the reactions in A and the gains in B.
Weights by trust. Six contrasts for each outcome, therefore also intervals at 99.2 %.

**D. Clusters** (ERIC, KH03) and **surroundings** (kriging, neighbourhood indicators): exploratory. A cluster or an indicator is reported as a finding
only if it predicts demand or reaction for trusts that were left out.

### Changes and additions after results had been seen (27 December 2026, 21:45 UTC)
- *Shared errors on hot days* (`extreme_sums.py`, `extreme_left.py`), *correction of location only* (`shift.py`) and *weights from nine months*
  (`more_history.py`): exploratory, added after the main comparison had shown no gain from MinT. None of them changed the conclusion.
- *Days beyond the range of the estimation period* (`outside_range.py`): exploratory, added after the models had been seen to disagree in the
  extreme events. The mean over site-days depended on a few acute hospitals with CHP; the report uses the median site without them.
- *Agreement of the models about places* (`place_agreement.py`): rule set after the single contrasts had been seen to contradict each other.
- No interval where the days come from fewer than four fortnights.
- Not run for lack of GPU time: node forecasts of Chronos-3 Large without weather or without calendar, TimeXer nodes with all weather variables.

### Additions of 28 December 2026 (exploratory, after results had been seen)

- Full distribution (`full_distribution.py`, `daily_quantiles.py`): change of all 103 quantiles of Chronos-3, width of the 80% range in all models, probability of a new highest demand, and share of readings below each quantile on days hotter than the estimation period. The daily peak uses Chronos-3 Base; Chronos-3 Large follows after its archived daily distributions are restored.
- Sums of quantiles (`sum_quantiles.py`): same quantiles added, independent draws, correlated draws, separate forecast. 2,000 draws, Chronos-3 Large with calendar and temperature.
- Checks of apparent differences between places: London (`london_winter.py`, not in the readings) and northern England (`north_cold.py`, in the readings, but 10 sites in two trusts, p = 0.19 for a random choice of trusts).
- CRPS of Chronos-3 Base and Chronos-2 with realised weather (`score_later.py`). Chronos-3 Large with realised weather stopped at the time limit (6 of 50 issues) and is not scored.
- Emission scenarios now show Chronos-3 Large (every eighth issue), with the regression as comparison.
- Curves beyond the known range (`extrapolation.py`): all scenarios as one curve for each model, against the readings of all years; without acute hospitals with CHP.
- Other clinical sites (`clinical_sites.py`, `clinical_heating.py`): sites divided by their measured reaction to cold in the estimation period (at least 3% per deg C), checked with later readings, time of day, fuel in ERIC and energy certificates.

## Additions of 28 December 2026, 13:15 UTC (written before the results)
User: leave-one-trust-out for LightGBM and TimeXer on both GPUs; scenarios for the 2030s and 2040s instead of 2081 to 2100; precipitation extremes and
irradiance from the IPCC scenarios; differences between sites, places, times of day, types of clinic and ERIC data.
1. **Left-out trusts.** 18 trusts, settings and seeds of the comparison, trust removed from estimation and validation. Inputs: temperature, and all five weather
   variables. Reference for LightGBM: one fit for all sites with pooled errors (`lightgbm_all`), because errors of single sites are not available for a new hospital.
   Main result: difference in CRPS (left out minus all), all sites, days 1 to 7; second: change in demand on the hottest and coldest 5% of days. An earlier test of
   LightGBM exists in the rolling study (`strict_trust_0_control`, about 2% higher CRPS), with other issue times and another scoring sample.
2. **2030s and 2040s.** Global warming by year and scenario: IPCC AR6 WGI, data of Figure SPM.8a. Change = mean of 2030-2039 or 2040-2049 minus 2025-2026 of
   the same series; events minus the year of the event. Demand is interpolated between the runs at +0.5, +1.5 and +2.5 deg C. Expected: small changes in the mean,
   and past extremes in the climate of these decades as the main result. SSP1-2.6, SSP2-4.5, SSP5-8.5.
3. **Extremes of all variables.** From the 12 NEX-GDDP-CMIP6 models at the sites: how often the hottest and coldest 5% of days, the wettest 5% and 1% of days, and the
   brightest and darkest 5% of days of the present climate occur in these decades, and how strong they are. Median and full range of the models.
4. **Rain and irradiance on demand.** Readings: daily demand on the wettest and darkest 5% of days against the other days of the same site, month and kind of day with
   the same temperature curve. Models: runs with only rain (wet, dry) or only irradiance (dark, bright) changed on every day. Expected: rain near zero, dark days higher.
5. **Differences between sites.** Outcomes: change on the hottest days of summer 2026 and the coldest days of winter 2010-11 (Chronos-3 Large and mean of the six models)
   and measured reaction to heat and cold. Traits: clinical group, CHP, region, rural, latitude, and ERIC (floor area, building year, electricity and heating fuel per m2,
   backlog, beds, clinical space, weekend and night load from the meters). One trait at a time, clinical group fixed, intervals from trusts, false discovery rate 10%. A
   trait counts only if the models and the readings agree. Time of day: change by half-hour for each group, checked with readings.

### Results of these additions (28 December 2026)
1. **Left-out trusts.** CRPS, left out minus all hospitals, days 1 to 7. Temperature as input: LightGBM +0.10 [0.08, 0.12] (12.33 to 12.43), TimeXer +0.12 [0.09, 0.16]
   (11.22 to 11.34); Chronos-3 Large, never trained with these hospitals, 8.98. Five weather variables: LightGBM +0.12 [0.10, 0.14] (12.58 to 12.70), TimeXer +0.20
   [0.16, 0.24] (11.46 to 11.66); largest at acute hospitals (+0.32 and +0.39). Hottest days of summer 2026, all sites: LightGBM 3.03 to 2.89, TimeXer 1.78 to 2.16;
   acute 4.99 to 4.31 and 4.35 to 5.07. No difference in a clinical group and season exceeds 1% of mean demand (`unseen_models.csv`, `unseen_rich.csv`).
2. **2030s and 2040s**, 3. **extremes**, 4. **rain and irradiance**, 5. **differences between sites**: see `decade_demand.csv`, `climate_extremes.csv`, `rain_and_light.csv`,
   `heterogeneity*.csv` and the captions in `report/main_figure.tex`. The expected increase on dark days holds for the full year (+2.0 [1.2, 2.9]%); in winter the interval includes zero.
   Only rain or irradiance changed, all sites, brightest winter days: readings -5.8 [-8.2, -2.8]%; Chronos-2 -2.4, Chronos-3 Base -2.0, Chronos-3 Large -1.9 [-2.5, -1.4], regression -0.9,
   LightGBM -0.1, TimeXer 0.0. Wettest winter days: readings -0.2 [-1.5, 1.1]; all models between -0.2 and +0.5 except Chronos-2 (+2.0 [1.5, 2.6]). Darkest winter days: Large +1.8 [1.5, 2.3].

## Additions of 28 December 2026, 17:00 UTC (two layers; exploratory)
User: divide the results into what the data show and what only forecasts show; what one group of hospitals teaches about others; clusters in ERIC that are neglected or do
well; the financial "opportunity" in ERIC; all points of the audit in `audit_20261228/`. The readings and ERIC tables were seen before this section was written. The spell
runs, the transfer test and the tail check were planned with these expectations: longer heat raises demand a little, cold does not add up; acute hospitals need acute
hospitals; the upper quantiles are too low on hot days.
1. **Readings only** (`readings_only.py`): demand by hour and temperature, five hottest and coldest dates, spells, nights, irradiance, days with the highest demand, bounds for CHP.
2. **Spells** (`spells.py`, `run_rich.py`, `spell_results.py`): the same day 5 after 0, 2 or 4 hot (cold) days; warm and cool nights with the same daytime; bright and dull hot days.
3. **Tail check** (`tail_quality.py`): shares above the 90, 95 and 99% quantile and threshold-weighted CRPS, days chosen with the forecast or the realised temperature;
   a margin for the 99% quantile learned on other spells and other trusts.
4. **Often and size, sources of the range** (`often_and_size.py`); common dates from the audit.
5. **Transfer** (`group_transfer.py`, `group_transfer_check.py`): LightGBM, five weather variables, 150,000 rows for every model, five folds of trusts; fortnights and trusts resampled.
   Not done: the same test with TimeXer.
6. **ERIC** (`code/scripts/estates/eric_money.py`, `who_does_well.py`): gap to comparable sites, backlog, schemes; a result counts if it is clear in both years.
7. **Correction** in `outside_range.py`: at least three separate dates for each site (before: windows, so one date counted up to seven times). Heat: 8 sites instead of 54,
   measured rise 7.0 [-1.9, 10.2]%, Chronos-3 Large -3.7 [-7.3, 1.6]. Cold: one date, no result. The advice to plan reserves with the 99% quantile is withdrawn.

## Additions of 28 December 2026, 18:00 UTC (attribution and people at risk)
User: run both attribution analyses and map who is at risk. Winter was added by the agent, because warming also removes demand in cold weather. The CPU models and all
tables without forecasts were seen before this section was written; the Chronos runs were not.
1. **Attribution with forecasts** (`past_climate.py`, `attribution_forecast.py`): the issued temperature forecast minus the warming since 1950-1969 (12 climate models, by month and place of the
   day in its month; summer -1.9 deg C), all other inputs unchanged. Six models, summer 2025 and winter 2025-26, and the weather of summer 2026. Main result: the difference on the hottest
   (coldest) 5% of days. Check: the same change scaled to the warming measured in Central England (1.62 deg C in summer, 2017-2026 against 1950-1969).
2. **Change in likelihood** (`likelihood.py`): 240 seasons today and 240 of 1950-1969, demand from the curves of the readings with today's buildings. Main result: how often days with the demand
   of today's highest 5% occurred. The ratios for one season in 10 or 20 have very wide intervals and are not used as headlines.
3. **People at risk** (`hospital_places/risk_map.py`): hot days, old buildings with severe backlog, older people and bad health. Upper thirds, expected overlap by chance, eight variants,
   nearest acute hospital for every small area. Limits: ERA5 does not contain the heat of cities; nearest hospital is not a catchment; one threshold (25 deg C) for all regions.
4. Added after the Chronos runs were seen: the increase that the meters show on the same hot days ("measured" in `attribution_forecast.csv`), because the forecasts and the curves of the readings gave
   different effects of the warming (2.3% and 5.1% at an average site). The meters show +10.0%, Chronos-3 Large +5.9%, the curves +12.8%; the effect is therefore given as 2 to 5%.
   Chronos runs: every third issue; winter 2025-26 has only 9 issues in 4 fortnights with days among the coldest 5%.

## 28 December 2026, 22:50 UTC: city heat, temperature within the day, buildings in bad condition

Asked by the user in the evening ("why only daily mean temperatures", "get realistic city heat everywhere", "how did we get the bad condition
sites", "run all of it overnight"). Written before any result with the 2 km data. Already seen: (a) in the readings, the daily mean explains
summer demand better than the daily maximum or minimum, and both together add nothing in summer; (b) the first table on buildings in bad condition.

**Data.** Air temperature: hourly 2 m temperature of the 2 km Met Office model (UKV, Open-Meteo archive), summers 2022 to 2026 at 1,596 cells with NHS
sites or weather stations, and all months from April 2022 at the metered sites. Surface temperature: MODIS Terra and Aqua, 1 km, June to August 2018 to 2026.
Check against 76 weather stations (error and bias of UKV and ERA5 for daily maximum, daily minimum and the number of hot days and warm nights).

**A. City heat.** (1) How much warmer are cities at night and by day, in air (UKV) and at the surface (MODIS)? (2) Maps of England at 1 km: hot days
(maximum above 25 deg C) and warm nights (minimum above 15 deg C), from UKV with the surface temperature as a covariate, checked by leaving out blocks of 50 km.
(3) The risk map again with the local values in place of ERA5; same thirds, same draws of trusts. Main measures: hot days and warm nights, both reported.

**B. Does it matter for demand?** (1) Readings: share of the variation explained with UKV against ERA5 at the site. (2) Forecasts without new training,
temperature as the only weather input, history and future from the same source, all 399 issues, Chronos-3 Base and Large:
issued forecast as in the comparison; issued as daily means only; issued with a city correction that is learned before February 2025;
and with perfect weather: ERA5 as daily means, six-hourly, hourly; UKV six-hourly, hourly. Measure: CRPS over seven days, difference with 95% interval over fortnights;
also for the hottest 5% of days and for the daily peak.

**C. Rule for the full comparison.** LightGBM and TimeXer are fitted again, and all models run with the city temperature, only if the city correction
lowers the CRPS of the issued forecast for Base or Large with an interval below zero, or perfect hourly UKV beats perfect six-hourly ERA5 by more than 0.1 points.
Otherwise the comparison stays as it is.

**D. Buildings in bad condition.** Condition alone (severe backlog per m2) and age alone, next to the combined measure; ranks within the kind of site as a check,
because acute hospitals report more backlog per m2. Incidents, floods, overheating, energy use and spending against sites of the same kind and size.
For the metered sites: rise of demand per deg C in heat and cold by condition and age, within the clinical group.

**Changes after the first tables (28 December 2026, 22:45 UTC).** The rank within the kind of site ("alike") became the main comparison for D, because three quarters of the acute
hospitals are in the worst third of all sites. Added after the first results: a test of different ways of reporting (sites of the same trust; trusts that report backlog at most or at few sites),
the risk map with buildings ranked within their kind, and the share of people whose nearest acute hospital is hot, old and in bad condition with the local temperature.
The forecasts of part B were not finished when this was written. `score_paths.py` applies rule C.

**29 December 2026, 07:50 UTC: outcome of rule C.** All nine paths are complete for Chronos-3 Base; for Large, five are complete (the three issued paths, `era5_6h`, `city_1h`) and four perfect-weather paths were
stopped in the morning, because the GPU permission was for the night (`era5_1h` after 138 of 399 issues; finished issues are kept). The four tests of the rule are complete.
Both conditions hold for Base (city correction -0.006 points [-0.011, -0.002]; perfect hourly UKV against perfect six-hourly ERA5 -0.116 [-0.137, -0.098]) and none for Large (+0.002 [-0.004, 0.009];
-0.084 [-0.110, -0.062]). The rule therefore asks for the full comparison, although the gain of the issued forecast is only 0.07% and most of the second difference comes from hourly values (-0.083), not from city heat (-0.033).
The same input run twice differs by 0.0001 points, so -0.006 is not noise of the computation.

Full comparison with the city temperature: `city_models.py`, on the CPU. Regression and LightGBM: temperature alone and five weather variables, each fitted with the issued and with the corrected temperature.
The fits with the issued temperature reproduce the stored forecasts exactly. TimeXer: three seeds, both temperatures fitted again on the CPU. Added after the first LightGBM result (-0.038 with temperature alone,
+0.006 with five variables): the same pairs with five other training samples, because the interval over fortnights does not contain the difference between fits.
Not run yet, because they need a GPU: Chronos-2 with temperature, and Chronos-2, Base and Large with five weather variables.
Result of the six samples (07:58 UTC): LightGBM with temperature -0.013 points (standard error 0.006), with five variables -0.003 (0.004). The first value of -0.038 was mostly the luck of one sample.

**29 December 2026, 09:21 UTC: TimeXer.** The user moved TimeXer to the GPU (08:52 UTC); the CPU fits were stopped before any had finished, and nothing of them is used. Settings, seeds and half precision are those of the
comparison; the reference fits give the stored forecasts (mean difference 0.0001 points). Change with the city temperature, seeds of the comparison and the next three seeds: temperature alone +0.057 [0.008, 0.094] and +0.047 points;
five variables +0.032 [0.008, 0.058] and -0.118. No model has a gain that is clear and repeated; the largest repeated gain is that of LightGBM with temperature alone (0.1%).
Open under rule C: Chronos-2 with temperature, and Chronos-2, Base and Large with five variables. The comparison of the article stays as it is until the user decides.
