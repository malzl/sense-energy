# Direct forecasts of daily peak imports

The target is the largest of the 48 half-hourly imports on the next local calendar day. The forecast issue time is 16:30 local time. Each comparison uses the 21,240 complete site days in the archived analysis of temporal dependence, which cover 77 sites across 311 dates from 30 June 2025 to 8 May 2026. A separate sensitivity analysis uses a subset of those dates.

## Main findings

Chronos-3 Large with calendar, temperature and historical error ranks gave a mean CRPS of 13.33. The strongest direct forecast, quantile LightGBM refitted every 28 days, scored 14.12. The difference was 5.55% in favour of Chronos (95% interval 3.71–7.67%). The direction held at 63 of the 77 sites and after exclusion of any single trust. Coverage of the central 80% interval was lower for Chronos with historical ranks (69.9%) than for direct LightGBM (74.4%).

The comparison within LightGBM gave a different result. The direct forecast scored 10.81% lower than the forecast from half-hourly LightGBM with historical ranks (95% interval 9.79–11.80%). Both models used 28-day refits. This difference favoured the direct forecast at 73 sites. The relative performance of the two approaches therefore depends on which models supply the forecasts.

On all 21,240 site days, direct Chronos with 112 days of previous maxima scored 16.59, with coverage of 82.5%. On the matched subset of 1,232 site days, the longer history reduced CRPS from 16.01 to 15.33 (difference −0.68, 95% interval −1.16 to −0.18). Chronos with historical ranks, calendar and issued temperature scored 12.36 on that subset.

## Forecasts

| Key in the forecast files | Information available at issue | Forecast of the maximum |
| --- | --- | --- |
| `historical` | Chronos-3 Large with up to 32,768 half-hours of imports, bank holidays and issued temperature | Maximum of each of 28 paths with historical error ranks |
| `historical_meter` | Chronos-3 Large with up to 32,768 half-hours of imports | Same construction |
| `historical_refit` | LightGBM with long meter history, calendar and issued temperature, refitted every 28 days | Same construction |
| `historical_static` | LightGBM with the same inputs, fitted before the test period | Same construction |
| `direct_lightgbm` | Recent half-hourly imports, previous daily means and maxima, calendar and issued temperature | Thirteen pooled quantile regressions fitted before the test period |
| `direct_lightgbm_refit` | Same predictors as the static direct model | Same regression models refitted every 28 days |
| `chronos_daily` | Chronos-3 Large with 112 days of previous maxima | Second step of a daily forecast |
| `chronos_daily_728` | Chronos-3 Large with 728 days of previous maxima | Second step on a random subset of 16 days per site |

At 16:30 the maximum on the issue date is still unknown. For a target date D the direct Chronos forecasts use daily maxima through D minus two days. The two forecast steps cover the issue date and D. The 112-day and 728-day contexts span 16 and 104 weeks. Earlier maxima use the same gap-filled input series as the half-hourly models. Evaluation requires all 48 original readings. The models use the same frozen Chronos-3 Large revision and inference options as the archive. Direct daily inference uses CPU float32. Archived half-hourly inference used GPU bfloat16. The daily model has no extra covariates and does not observe the partial day. Differences from half-hourly forecasts therefore combine several changes in the information available to the model.

The direct LightGBM models use 97 predictors. The input includes readings through 16:30, recent peak levels and variation, peaks on the same weekday up to a year earlier, bank holidays, issued temperatures, and past associations of temperature with weekly changes in peak demand. Each target is divided by the mean import over the latest 336 half-hours, with a floor of 0.1 kWh. The model predicts the difference from the median of the previous four peaks on the same weekday. We reverse both transformations, sort the quantiles and impose a lower bound of zero.

The initial models use 48,736 complete training targets and 3,877 validation targets. Validation determines the number of trees per quantile with a maximum of 1,200 trees and patience of 60 iterations. The refits use those same iteration counts in every block of 28 days from 1 June 2025. Each refit uses all eligible complete targets that ended by the first forecast issue in the block. The archive requires 28 previous complete forecast errors per site, so the first scored date falls in block 1 when the initial block is numbered 0.

## Scores and uncertainty

The continuous ranked probability score (CRPS) integrates the piecewise linear quantile function at the 13 archived probabilities, with constant tails below 0.05 and above 0.95. We scale CRPS, median forecast error and central 80% interval width by the fixed mean half-hourly imports at each site before the test period and multiply by 100. Coverage is the percentage of observations within the central 80% interval. Each site receives equal weight after we average its scores over eligible days.

The paired bootstrap resamples non-overlapping 14-day calendar blocks across all sites together. The files include sensitivity analyses with 7-day and 28-day blocks. We use 3,999 draws with seed 413 and exclude draws that do not represent every site. Reported limits are the 2.5th and 97.5th percentiles. In `pairs.csv`, changes equal the method score minus the reference score. The relative change is 100 times the ratio of these two mean scores minus 100. All models in each comparison use the same site days.

These are exploratory comparisons on the existing test period. Calendar block intervals describe variability across dates for the sampled sites. The long history comparison draws 16 eligible days without replacement per site with seed 413, independently of forecast errors. It cannot establish performance on the entire panel.

## Outputs

- `forecasts.npz` contains forecast quantiles in kWh. Its `case_index` is the zero-based row in the eligible test subset of `cases/d01.parquet`, in archive order. The `levels` array gives the common probabilities.
- `scores.csv` and `pairs.csv` contain estimates and paired contrasts. Files with the suffix `_history` contain the 1,232 matched cases. Any `_interim` files describe partial runs and should be excluded from a final comparison.
- `services.csv` and `sites.csv` report the averages for each service group and site. `influence.csv` reports the range of paired differences after omitting one site or one trust at a time.
- `availability.json` records chronological checks and the test of predictor stability after changes to post-issue meter values. `validation.json` and `fitting.json` contain the iteration counts, feature names and refit cutoffs.
- The evaluation verifies the archived CRPS, coverage, width and bias for Chronos forecasts with historical ranks. It also reproduces the archived CRPS for refitted LightGBM with historical ranks.

## Reproduction

Run these commands from the repository root with the archived input arrays and cached model revision available. The three batches with 112 days use disjoint rows. Each batch saves its own predictions and resumes at the last complete batch. Set the number of parallel refits to match available CPU cores. If a refit stops before all blocks finish, repeat the same command with `--resume` and unchanged inputs and settings.

```bash
export D=results/experiments/clinical_review/direct
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
.venv/bin/python "$D/tree_direct.py"
.venv/bin/python "$D/parallel_refit.py" --workers 12
export CHRONOS_PYTHON=/home/malzn/fm-envs/chronos3/bin/python
"$CHRONOS_PYTHON" "$D/chronos_direct.py" --start 0 --limit 48
"$CHRONOS_PYTHON" "$D/chronos_direct.py" --start 48 --limit 140
"$CHRONOS_PYTHON" "$D/chronos_direct.py" --start 140 --limit 342
"$CHRONOS_PYTHON" "$D/chronos_direct.py" --context 728 --start 0 --limit 16 --batch 32
.venv/bin/python "$D/evaluate.py"
.venv/bin/python "$D/verify.py"
```
