# Do past visits help at a trust excluded from model fitting?

**Exploratory analysis added on 12 December 2026.** The extra visit features made the average day-ahead forecast slightly worse on the linked 2024 sample. The loss increase persisted in both months and under every single-trust omission. A small reduction in upper-quantile loss was uncertain. This exercise concerns a particular mobile-derived proxy, a pooled tree and an assumed delivery clock.

## Matched comparison

| Inputs at the recipient | WIS | Change | Trusts with lower WIS | MAE of median | 90th-percentile pinball | 80% coverage |
|---|---:|---:|---:|---:|---:|---:|
| Meter + calendar + issued temperature | 8.448 | — | — | 12.874 | 4.536 | 77.28% |
| Same + log visits at D−2 and D−7 | 8.528 | +0.080 | 4/15 | 13.065 | 4.498 | 78.02% |
| Same baseline + visits one week older | 8.593 | +0.145 | 4/15 | 13.030 | 4.630 | 77.35% |
| Same baseline + visit deviations | 8.515 | +0.067 | 3/15 | 13.003 | 4.511 | 77.69% |

D denotes the target day. Each row represents the same **87,204 original half-hours, 31 sites, 15 trusts and 61 dates**. Losses are percentages of each site's pre-test training mean. Calculate each site mean first, average sites within trust and then give each trust equal weight. Lower WIS, MAE and pinball are better. Coverage should be read relative to the 80% target. MAE evaluates the median forecast. WIS is twice the mean of pinball losses at .05, .10, .25, .50, .75, .90 and .95. Its quantile representation is explained by [Bracher et al.](https://doi.org/10.1371/journal.pcbi.1008618).

**Interpretation.** The increase of 0.080 percentage points corresponds to about 0.95% higher loss relative to the baseline. Weighting sites equally gives +0.112 points. The median trust change was +0.061 points. Re-averaging after omitting one recipient trust at a time gives +0.058 to +0.098. These omissions assess influence and do not refit the other donor folds. November gave +0.067 and December +0.092. One site has no scored slots in December. Visit counts rose at every site relative to January–October in December. Treat any stability claim cautiously.

**Time sensitivity.** I refitted the baseline and visit models and checked all four paired changes against the first run. Across all 48 ways of removing a contiguous 14-day stretch, the WIS change was +0.059 to +0.097. A circular moving-block bootstrap resampled all trusts and arms together, preserving the fixed recipients and paired dates. With 14-day blocks, the 2.5th–97.5th percentile range was +0.046 to +0.114 for WIS, +0.120 to +0.276 for median MAE, −0.097 to +0.023 for 90th-percentile pinball and −0.184 to +1.498 points for coverage. With seven-day blocks the WIS range was +0.040 to +0.120. Of 3,999 draws, 3,871 and 3,967 respectively retained every site. This is a short test, with around four 14-day blocks of information and a possible reporting break. Treat the ranges as conditional sensitivity checks. They omit uncertainty over the donor mix, model selection, release times and future seasons.

[Aggregate scores](visit_transfer.csv) · [Block sensitivities](visit_uncertainty.csv) · [Model runner](visit_transfer.py) · [Independent refit and paired checks](visit_uncertainty.py)

## What was held out

* The fixed roster is the study's linked 31-site roster. Each of 15 folds withholds every site in the recipient organisation, identified by trimmed organisation name. No recipient examples enter training or early stopping. Verify stable ODS organisation codes and reorganisations in the next release. The recipient supplies its own recent meter readings, calendar, forecast weather and, where tested, historical visit counts. Its pre-test mean is used only for scoring. This is transfer of a fitted mapping to sites **with local history**.
* I treated the stored meter stamps as wall time. The 16:30 issue uses readings through the 16:00–16:30 slot, assuming immediate receipt. Fixed 48-slot lags use the extract's clock. Weather joins use physical UTC on unambiguous days. I excluded the October clock-change target. The test period is in standard time throughout. I halved the one site series with an exact two-ID match confirmed on pre-test data and applied the same factor to its input history. The upstream membership, cleaning rules and geographic linkage remain retrospective. Coverage gates require ≥269 original observations in the last 336 slots and at least one in the last 48. Only original targets are scored. See [the data audit](data.md) for limitations including the 2026 polygon vintage.
* Training targets cover 1 April–29 September 2024, validation 1–30 October excluding 27 October, test 1 November–31 December. Across the roster before fold exclusion there are 265,268 training and 41,830 validation labels. Use every eligible donor row. The same LightGBM settings, validation-only stopping rule and site-level moving weekly input scale apply in all arms. Each model sees the same lagged readings, level, clock, weekday, bank holiday, 00 UTC issue-day TIGGE control forecast and heating and cooling degrees. All scored test rows have complete weather and visit predictors.
* Seven separate quantile fits per arm and trust give 420 fits, plus 210 replication fits. Crossed quantiles are sorted and floored at zero. The visit feature is log(1 + count) for the latest complete day and the previous matching weekday. The older case uses D−9 and D−14. Deviations subtract the median log count for each lag's preceding four matching weekdays. No contemporaneous target-day visit value is used.
* This test admits the entire D1-eligible roster at each origin and does not screen on other lead times. The earlier comparison in [the input ladder](../../experiments/hospital_forecast/mobility/input_ladder/paired.csv) used 86,632 observations, a common five-lead intersection, the previous clock, pooled known sites and outcome-scaled CRPS. Both comparisons use internally identical support. The difference between their effects cannot be attributed solely to holding out trusts.

## What this leaves open

The issue-date provider file, its revision ledger, stable visit definition and independent later season are missing. The best test is a locked repeat over a full subsequent year, withholding recipient trusts in all learned preprocessing and testing actual and delayed availability. Compare an appointment or operating list available at issue if obtainable. Use one predeclared upper-tail decision with justified asymmetric cost, or fit a separate daily-peak distribution to complete site-days in this same cohort. A shift in half-hourly q90 loss cannot establish that a daily peak review would change. Cost-effectiveness needs a measured feed price, integration burden and review value.

## Reproduction

Run in the existing project environment from the repository root with the governed input files, local paths and archives in place. The scripts write aggregate CSVs only, without site identifiers. The first command scores existing site and portfolio estimates. The second runs the 15-fold experiment. The third repeats the primary fits and checks the paired contrasts. The fitted comparisons used Python 3.13.13, LightGBM 4.7.0, pandas 2.3.3 and NumPy 2.5.3.

```bash
.venv/bin/python results/papers/hospital_forecasting_audit/recheck.py
AUDIT_JOBS=12 .venv/bin/python results/papers/hospital_forecasting_audit/visit_transfer.py
.venv/bin/python results/papers/hospital_forecasting_audit/visit_uncertainty.py
```

This product contains data provided by The Oxford Partnership. Other than providing certain data sets, The Oxford Partnership has not been involved in the development of this product and accepts no responsibility whatsoever for the accuracy, completeness or reliability of this product, nor for any advice contained within it or for the use or reliance any reader may give to it.
