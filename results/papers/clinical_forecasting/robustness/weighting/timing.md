# Forecast issue dates and the screening cut-off

The test period started on 1 June 2025 by **target date**. Meter coverage, duplicate checks and outlier thresholds used readings through 31 May. Site coverage and scaling used the estimation period ending 30 March. Validation already excluded targets still open at the first forecast issue for each lead. The final validation and first LightGBM refit targets were 30, 29, 24 and 17 May at leads 1, 2, 7 and 14 days. The corresponding first issues were 31, 30, 25 and 18 May at 16:30 local time. Checks against all 52 refit logs confirmed that only completed target days entered each 28-day refit. Chronos-3 Large used fixed weights and meter history ending at issue.

Restricting forecasts to **issues from 1 June** changed each estimated reduction by less than 0.007 percentage points. Values below give refitted LightGBM minus Chronos-3 Large in scaled CRPS percentage points, with equal weights for all 77 sites. Paired 95% intervals use 3,999 resamples of 14-day calendar blocks starting on the first retained target date. Observation counts match the models within each lead.

| Lead (days) | First target (June) | Dates | Site-days | Half-hours | Reduction (95% interval) |
|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 339 | 25,132 | 1,195,556 | 0.978 (0.828 to 1.139) |
| 2 | 3 | 338 | 25,053 | 1,191,725 | 0.913 (0.727 to 1.091) |
| 7 | 8 | 333 | 24,692 | 1,173,699 | 0.792 (0.595 to 0.966) |
| 14 | 15 | 326 | 24,215 | 1,150,379 | 0.882 (0.670 to 1.095) |

The earliest retained forecasts still used a LightGBM refit dated in May. Excluding the entire first refit block left 312 scored dates from 29 June 2025. Reductions were 0.961, 0.902, 0.797 and 0.881 points. Both checks reused archived forecasts and the original roster.

Run `.venv/bin/python -B results/papers/clinical_forecasting/robustness/weighting/timing.py` from the repository root. [Aggregate results](timing.csv) include both restrictions and the original comparisons. See `common.py` lines 38–43, `build_panel.py` lines 80–125, 156–184 and 240–249, `trees.py` lines 347–395 and 494–497, and `foundation.py` lines 75–84 and 137–146 in `code/scripts/hospital_forecast_v2/`.
