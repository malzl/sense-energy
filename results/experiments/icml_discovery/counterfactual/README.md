# Forecasts of electricity imports without a solar intervention

**The records support a test of counterfactual prediction. They do not identify the savings attributable to the funding programme.** The most useful result is that lower forecast error need not mean better detection of changes. On sites that reported no solar generation, a regression gave lower daily error than a simple adjustment for the night load. The adjustment detected more of the simulated solar changes, with one additional flag on unmodified data.

The [hourly detection study](DETECTION.md) tests the additional information in the local solar profile against a public solar time series, independent connection dates and first positive annual reports. The simulations show gains when the hourly shape is informative. The independent records do not establish an advantage in detection of actual installations.

## Programme and linkage

The [UK solar roadmap](https://www.gov.uk/government/publications/solar-roadmap/solar-roadmap-united-kingdom-powered-by-solar-accessible-webpage) dates the first Great British Energy announcement to March 2025. The government [expanded the NHS programme](https://www.gov.uk/government/news/nhs-sites-to-cut-bills-with-great-british-energy-solar-panels) later. The local award file (`code/data/external/gbe_solar/gbe-nhs-solar-projects.csv`) records listed locations, without commissioning dates. Some projects include battery storage, according to the [2025/26 finance returns](https://assets.publishing.service.gov.uk/media/6ae48230713f8880fe5461dd/financial-assistance-under-section-40-national-health-service-act-2006-in-2025-to-2026.pdf#page=59).

All 78 trust codes in the local list occur in the 2024/25 NHS Estates Returns Information Collection (ERIC). Only one code and normalised trust name agree as a pair. Exact code and postcode matching produces three locations. Normalised names and postcodes give 134 locations. The source of the mismatch remains unresolved. We use the latter linkage and exclude all other records at listed postcodes from controls ([linkage](linkage.csv)). We do not infer that every listed site received a working system.

## Annual contrasts

We sum reported solar generation within each trust and postcode and require at least one numeric entry each year from 2022/23 to 2025/26. Missing reports do not count as zero. Among 128 listed and 1,532 comparison locations, the difference in mean changes from 2024/25 to 2025/26 was +4.93 MWh (95% interval −2.35 to 15.31). We estimate the probability of appearing on the list from baseline type, region, combined heat and power (CHP), floor area, site count and electricity and gas use. Overlap weights give listed locations one minus this probability and controls the probability. The maximum absolute standardised difference in covariate means fell from 0.864 to 0.008.

The weighted contrast was −6.43 MWh (−26.97 to 7.34). The difference in the change in the share reporting positive generation was +1.59 percentage points (−3.49 to 7.67). The two prior annual contrasts were +1.55 and −2.31 points. First reports of heat pumps were also less frequent among listed locations by 2.46 points (0.37 to 4.66), consistent with differences in investment or reporting. The [annual checks](annual_comparisons.csv) include within-trust comparisons, stable sites, earlier solar reports and an alternative postcode linkage. Years use the start of the financial year. Intervals use 999 exponential resamples of whole trusts with propensity refitting. Selection, reporting changes and timing remain unresolved.

## Daylight and night checks in SENSE

We mask daily mean imports from 10:00 to 16:00 local time, 1 March to 8 May 2026. The inputs are SENSE meter readings and the project weather archive (`weather_daily.parquet`). Site models use records from January 2023 through February 2025, observed weather and calendar terms. A separate exercise masks the same dates in 2024 after fitting through February 2024. We require 270 training days, including 45 in March to May, and 45 test days with complete daylight and night readings. Each site receives equal weight. The nighttime controls are not proved independent of the intervention. They test one mechanism, instantaneous solar output. Units are percentage points of the median daytime import in training. Each contrast below conditions on the fitted models.

Only five listed sites in three trusts passed the strict linkage and coverage checks for 2026. Relative to 108 unlisted sites, the daylight residual from LightGBM decreased by 3.41 points per kWh/m² of daily irradiation (0.33 to 7.27). A model of midnight to 04:00 imports also gave a decrease of 2.83 points (0.20 to 6.32). Excluding reported CHP left a daylight slope difference of −0.52 (−2.71 to 2.09). These [contrasts](meter_contrasts.csv) do not isolate solar generation. Their intervals are particularly uncertain with three listed trusts.

## Recovery of known changes

Adding the overnight load to ridge regression reduced mean absolute error from 26.27 to 18.05 points on 7,213 unlisted site days. LightGBM with the same information gave 18.29. The difference between the two models was inconclusive. In a retrospective subset of 53 unlisted sites with three years of zero reported solar generation and no reported CHP, ridge scored 11.75 against 13.31 for the weekday median of daytime minus night load added to the observed night load (difference −1.56, −2.90 to −0.30). See [masked forecasts](masked_forecasts.csv). The estimates use the recorded weather and night load and concern reconstruction after the event.

We subtract a known daylight offset of two percentage points of historical daytime imports per kWh/m² of daily irradiation, capped at observed imports. We fit the slope of predicted minus observed imports against irradiation at each site. A second statistic divides the slope by its standard error from omitting one week at a time. For each statistic we use the 95th percentile of the 2024 unmodified scores outside the test trust as the cutoff. The standardised statistic flags 8 of 108 unmodified sites and 41 after the injection with ridge and overnight load. The corresponding counts for the unscaled slope are 4 and 6. The unlisted group can include real installations.

For the 53 sites with zero reported solar generation, the standardised ridge score flagged 3 unmodified and 28 modified sites. The simpler weekday adjustment flagged 4 and 36. Standardised ridge detection rose from 14 of 53 at half the simulated dose to 41 at twice the dose. Replacing the irradiation predictor in the slope with irradiation seven days later flagged only 5 at the original dose. This check also shortens the evaluation window. It retains some seasonal correlation. See [dose and timing tests](power.csv) and [all methods](standardized.csv).

On all 108 sites the injected change averaged 7.54 points. The mean ridge forecast minus the modified outcome gave 14.14 points because of existing forecast bias. If the night load also fell by twice irradiation on the previous day in the same units, the inferred daylight reduction fell by 4.37 points (2.62 to 6.10) with no change in the actual daytime intervention ([sensitivity](control_contamination.csv)). This simulation tests an assumption about the control. It does not represent a calibrated battery model.

Meter intervals use 3,999 paired exponential resamples of trusts and common seven-day blocks. The dose analysis resamples trusts conditional on dates and fitted cutoffs. The tests are exploratory, with shared sites and no adjustment for multiple comparisons. The cutoffs carry no coverage guarantee. The synthetic changes describe recovery only for these profiles, offsets and algorithms. These results do not set a bound on the performance of other methods. The zero-solar restriction uses later ERIC reports and serves as a retrospective sensitivity check.

## Reproduction

Run from the repository root in the project environment with the authorised data available. Only aggregate outputs are saved. The meter cohort is broader than the clinical sample in the peak scheduling paper.

```bash
export PYTHONPATH="$PWD/code/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
folder=results/experiments/icml_discovery/counterfactual
.venv/bin/python -B "$folder/annual.py"
.venv/bin/python -B "$folder/masked.py"
.venv/bin/python -B "$folder/power.py"
```
