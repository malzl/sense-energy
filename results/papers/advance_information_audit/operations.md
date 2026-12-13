# What the weather, visits and warning tests establish

The [protocol](../../experiments/hospital_forecast_v2/protocol.html#L60-L62) assigns H6 to exploratory analysis, H7 to a separate cohort and H8 to illustration. **Weather is the strongest candidate for a second result.** The current comparison changes all the temperature history together with the forecast. One additional comparison would isolate the information received about tomorrow. The warning results show why measuring this difference at a realistic workload matters. Move visits to the supplement unless a second season and an actual release schedule become available.

## H6 · Issued weather

I recomputed seven-quantile WIS from saved day-ahead grids. Scores are percentages of each site's fixed mean import, averaged over sites. Lower is better. The calendar model scores **7.065**, the same model with site climatology **6.976**, and the model with issued temperature **6.578**. The issued model beats climatology by 0.398 points [0.327, 0.475] at equal site weight and 0.450 at equal trust weight. All 77 site means and 18 trust means favour issued weather. These sites share weather systems and dates. The [archived scores](../../experiments/hospital_forecast_v2/scores/scores.csv) also show a useful calibration check. Pooled 80% interval coverage moves from 85.46% with the calendar to 81.22% with issued temperature while mean width falls from 24.51 to 19.50 kWh.

| Issued minus climatology | Eligible site-days | With scored slots | Dates contributing | WIS change |
|---|---:|---:|---:|---:|
| All | 25,377 | 25,206 | 340 | −0.398 |
| Forecast warming ≥3 °C | 2,831 | 2,829 | 75 | −0.828 |
| Other | 22,546 | 22,377 | 335 | −0.344 |

The [draft](../advance_information_ncomms/results.tex#L40) compares warm days with an overall mean that includes warm days. **The difference between warm and other conditions is −0.485 points [−0.707, −0.276]**. The gain is larger on warm days at 66 sites and all 18 trust means. Warming compares the predicted target-day mean with 336 prior half-hours of chained forecasts. Conditions can differ by site on the same date. The interval is exploratory. Resampling all calendar blocks jointly across conditions retained 2,545 of 3,999 draws with data for all 77 sites in both groups. The [original warm-only interval](../../experiments/hospital_forecast_v2/weather/paired_tempclim.csv) samples 21 active blocks and retains 2,595 draws. Report the exclusion counts alongside any subgroup result. [Recomputed contrasts](operations_weather.csv)

**Issue timing.** I independently interpolated member 0 of each issue date's 00 UTC run from the local TIGGE archive at London wall times converted to UTC. The 15 lead-in and 48 target slots across all 25,226 regular eligible cases agree with the stored future input to within 0.000008 °C. The [builder](../../../code/scripts/hospital_forecast_v2/weather.py#L293-L327) checks eight hours elapsed since initialisation. Actual historical delivery remains unverified. In [Methods](../advance_information_ncomms/methods.tex#L33), describe eight hours as assumed. The first 2-m temperature messages of both retained February and March 2023 control GRIBs report a reduced Gaussian grid, N640, via ecCodes. The [extractor](../../../code/src/sense_energy/data/tigge.py#L249-L298) supports multiple grid types. Remove the blanket 0.5° claim and document nearest-point extraction and grid changes if known.

**The earlier comparison uses a retrospective climatology.** The test period Y3 starts June 2025 and uses pre-period climatology. The newly generated June 2024–May 2025 Y2 inputs use [every year except Y2](../../../code/scripts/hospital_forecast_v2/weather.py#L399-L465). I reconstructed all 48 target temperatures for each of the 27,525 eligible cases. Every case used Y3, with mean weight 40.09% (range 11.43–50.00%). Restricting the climatology to data through May 2024 changes these values by 0.599 °C on average in absolute terms. This quantifies the difference between two definitions of climatology. The specified retrospective comparison excludes the year under assessment, as intended. The change in WIS cannot be inferred from that difference in inputs. The [tree feature builder](../../../code/scripts/hospital_forecast_v2/weather.py#L541-L570) likewise includes later weather in earlier training and validation climatologies. This concern applies to the climatology arm. The issued paths use their original forecast runs. [Reconstruction](operations_climatology.csv)

For a separate validation with data available at the time of forecast, freeze climatology before each evaluation year and compute training controls from earlier data only. Use a longer historical archive or restrict origins until calendar coverage is adequate. Preserve the existing retrospective comparison under its original label. Record the change and which results were visible. For Y2 also specify a scoring scale fixed before June 2024 if presenting the analysis as forward validation.

**Most informative experiment.** Keep the [actual issued history and calendar](../../../code/scripts/hospital_forecast_v2/foundation.py#L74-L94) fixed and vary only the future path. Compare the current 00 UTC run with the previous day's 00 UTC run for the same valid times and with a pre-period climatology forecast. The previous run covers through 71.5 hours in the existing archive. It tests the value of an updated forecast while preserving a plausible temperature trajectory. Compare with a weather-equipped tree using the same issue rules. The original [deviations](../../experiments/hospital_forecast_v2/deviations.html) document dropping lead two and adding the climatology control after seeing the initial weather result. Keep claims to lead one until repeated.

## H7 · Lagged visits in a separate cohort

The [v2 runner](../../../code/scripts/hospital_forecast_v2/visits_by_trust.py#L1-L53) reuses the [earlier replay](../hospital_forecasting_audit/visit_transfer.py#L52-L203). The recipient contributes local history and stays out of fitting and early stopping. The test covers 87,204 half-hours at 31 sites in 15 trusts during November–December 2024. The cohort has its own meter construction and linkage. It overlaps the primary roster at 23 sites.

I re-averaged the trust losses and reproduced the earlier site and trust estimates. Added counts at D−2 and D−7 increase equal-trust WIS from 8.448 to 8.528, worse in 11 of 15 trusts. Equal-site change is +0.112. The +0.080 equal-trust change has a trust resampling interval [+0.014, +0.153] and an [earlier paired time interval](../hospital_forecasting_audit/visit_uncertainty.csv) [+0.046, +0.114]. These reflect different uncertainties conditional on fitted models. There are only about four fortnights of observations. Older counts and relative counts yield +0.145 and +0.067. The change in 90th-percentile pinball is −0.037 [−0.097, +0.023] under time resampling. [Recomputed estimates](operations_visits.csv)

Suggested wording for [Results](../advance_information_ncomms/results.tex#L42-L44) is “Lagged mobile visit counts raised average day-ahead WIS in a two-month test at withheld trusts.” D−2 requires delivery by 16:30 the following day. Receipt and revisions remain undocumented. [Linkage](../hospital_forecasting_audit/data.md#L73) uses 2026 polygons, counts can include repeat visits and staff, and December counts rose at every site relative to January–October. Avoid a general conclusion about occupancy or transfer. Retain the [supplier acknowledgement](../advance_information_ncomms/main.tex#L80).

## H8 · Ranking versus daily capacity

[The original rule](../../../code/scripts/hospital_forecast_v2/warning.py#L48-L99) ranks all complete outcomes together, then calls exactly as many reviews as there were events. Both the verification set and budget become known afterwards. It resamples those fixed calls. I reproduced all seven published models' Brier scores and matched miss fractions and added three omitted grids. The event is a daily maximum above a site's training 90th percentile, with 2,260 events on 23,467 complete site-days.

| Day-ahead model | Retrospective misses | Misses with seven reviews per day | Unverified reviews at seven per day | Brier score |
|---|---:|---:|---:|---:|
| Static long-history trees | 37.12% | 54.69% | 96 | 0.05564 |
| Refitted long-history trees | 37.17% | 54.78% | 108 | 0.05512 |
| Chronos-3 Large, history | 34.07% | 53.58% | 125 | 0.05227 |
| With calendar | 33.94% | 53.27% | 138 | 0.05186 |
| With calendar and temperature climatology | 33.98% | 53.58% | 142 | 0.05201 |
| With calendar and issued temperature | **29.47%** | **52.21%** | 144 | **0.04844** |

Under retrospective matching, weather misses 666 events against 767 with the calendar alone. The difference is −4.47 percentage points [−6.01, −3.23] when recalculating the budget and ranking in each resample. Under an illustrative pooled capacity of seven daily reviews across all eligible sites, weather misses 1,180 against 1,204, a difference of −1.06 points [−1.84, −0.38]. That rule allocates 2,380 reviews on 340 regular dates before learning which outcomes are complete. Miss percentages use verified events only. At four and ten reviews per day the differences are −0.58 and −1.73 points. At a fixed score cutoff of 0.20 the weather difference is −1.77 points [−4.08, +0.42] with unequal workloads. The small calendar-only contrast is uncertain. [All rules and counts](operations_warnings.csv)

**Probability caveat.** The [warning score](../../../code/scripts/hospital_forecast_v2/warning.py#L39-L45) interpolates between daily maxima taken at 13 common quantile levels and clips to 0.05–0.95. Some 78.7% of calendar and 82.7% of issued-weather scores lie at the edges. Under a common uniform rank and linear half-hour quantile functions with constant tails, exact peak exceedance equals the largest marginal exceedance probability. Invert each half-hour curve first, allowing zero and one outside the support. Under that sensitivity the retrospective weather miss rate stays 29.47%, while its mean probability drops from 9.41% to 5.35% against 9.63% observed. Rank performance alone offers little assurance about probabilities. Prefer a separately validated daily-peak or binary model, report calibration by risk band, and ask partners which sites share reviewers, how many alerts can be acted on and what a miss costs. These simulations establish no savings.

## Reproduction

From the repository root with the governed source files, saved grids, confirmation inputs and previous visit tables available, run

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python results/papers/advance_information_audit/operations.py
```

[The audit script](operations.py) writes four aggregate tables alongside itself. It scores existing grids and recomputes trust summaries without refitting. Reported audit intervals are paired percentile ranges over 3,999 draws, seed 413. H6 and H8 resample common non-overlapping 14-day calendar blocks including the short final block. H7 resamples recipient trusts. All additional comparisons are exploratory.

This product contains data provided by The Oxford Partnership. Other than providing certain data sets, The Oxford Partnership has not been involved in the development of this product and accepts no responsibility whatsoever for the accuracy, completeness or reliability of this product, nor for any advice contained within it or for the use or reliance any reader may give to it.
