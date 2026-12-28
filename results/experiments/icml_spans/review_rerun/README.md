# Peak reduction experiments

This folder accompanies the analysis. It contains aggregate results and the code to repeat the experiments. The manuscript and the submission files are separate.

Start with [the findings](results.md). The [overview](tables/selected_overview.csv) reports averages. Each task also has a file named `selected_<task>.csv`, which reports paired differences. In each row, subtract the reference from the named method. Read `low` and `high` as limits for that **difference**. Use rows with `block_days = 14` for the main comparisons. The task names identify the source and sampling interval. The NHS acute group belongs to the full NHS sample. Redset and solar series recur at different resolutions.

## What was selected

The split uses common dates across series. The last fifth of the original training dates defines the validation period. We exclude the preceding day group from the initial fit and require every label to be complete by the relevant forecast origin. The public half-hourly panels therefore also omit the last day before testing. The final fits include all eligible training labels, including those from validation. No original test case was removed. These are retrospective comparisons on previously studied panels.

For each panel, we selected the configuration that maximised mean simulated capacity use across nine duration and power settings. Each series has equal weight. Each of three independently initialised models makes a decision, then we average the scores. The search compared convolution widths 24 and 48, minimum feature standard deviations 0.01 and 0.10, checkpoints after 5, 15 and 30 epochs and weights 0, 0.25, 0.50, 0.75 and 1 on the fitted forecast. The remaining weight goes to history. Direct prediction also compared squared error and binary cross entropy on fractional targets. The feature definitions and optimiser were fixed. We applied the selected forecasts unchanged when the operator could choose duration or decline to act.

Duration and gap specialists used width 48 and a minimum standard deviation of 0.10. For these models, validation CRPS determined the number of epochs and the mixture weight. The label subsamples and the training date sensitivity use a common fixed design so the fitting budget or training period can be varied separately. The three seeds measure variation in optimisation. The time and cluster intervals condition on the refits and on the chosen specifications. They do not account for the original study design, selection uncertainty or multiple comparisons.

## Interpreting the tables

| Column or method | Definition |
|---|---|
| `nine` | Percent of nominal capacity that lowers the daily peak, averaged over 2, 4 and 6 hours at 5%, 10% and 20% of historical mean demand. |
| `four` | Same measure for a compulsory four-hour window at 10% of historical mean demand. |
| `full` | Percent of days when that window delivers the full amount. This is a realised outcome. |
| `duration`, `gap` | Duration CRPS in hours and gap CRPS in percentage points of historical mean demand, on the common grid. Lower is better. A blank indicates a distribution that the method does not provide. |
| `joint_0`, `joint_5` | Net reduction at activation costs of 0 or 5 percentage points of historical mean demand. Available actions are a two-hour block at 20%, a four-hour block at 10% or no action. |
| `joint`, `independent_costs` | Net reduction averaged uniformly over costs from 0 to 20 in the same units. The first assumes one common cost. The second allows independent costs for the two durations. |
| `optional_net` | Net benefit across the nine settings, integrated within each over a cost from 0 to 100% of the respective capacity. |
| `gain_*` | Improvement from daily joint choice relative to the indicated rule, expressed in points of historical mean demand. The zero reference denotes a paired gain. |
| `history`, `other` | Historical error ranks and import ranks on SENSE. On public panels, profiles from the same type of day and all recent days. |
| `alternative`, `rank_choice` | Validation mixture of the two historical forecasts, and a broader SENSE choice that also allows ranks from matching day types or a Gaussian copula. |
| `fixed`, `morning` | Best site schedule under each menu on eligible training days, and an 08:00 start for four hours. |
| `nested`, `separate`, `direct` | Selected mixtures for nested spans, separate spans and direct prediction. The suffix `_alone` uses that fitted model with no historical mixture. |
| `incompatible` | Percentage of profiles for which some adjacent pair of bands requires more than 1% probability on inconsistent spans. |
| `transfer` | The clinical nested model and its mixture weight, applied without local fitting. |
| `hindsight`, `any_uniform`, `threshold` | Perfect information with the specified menu, any one uniform block or flexible dispatch. All three are simulation bounds. |

The primary estimates use common 14-day blocks and independent weights for trusts or public series. We used 3,999 paired replicates with exponential weights. Five-day blocks provide a second comparison on native benchmark windows. The number of independent time blocks can be small, especially on the public tasks. Every result concerns simulated changes in recorded profiles. The analysis does not measure demand flexibility, emissions savings or operational outcomes.

## Checking the results without observations

In a fresh extraction, the following commands validate the aggregate differences and regenerate the workbook. They require Python with NumPy, pandas and openpyxl. The output workbook goes to the review_rerun folder under icml_spans.

```bash
S=results/experiments/icml_spans
TEMPORAL_TABLES="$PWD/tables" python -B "$S/temporal_audit.py"
TEMPORAL_TABLES="$PWD/tables" python -B "$S/temporal_workbook.py"
```

## Repeating the experiments

The ZIP preserves the experiment directory structure. It contains source code, public manifests and aggregate statistics. It excludes clinical observations and identifiers, forecast arrays and weights. The inherited files used to verify earlier results are in the source tree. Use the top-level `tables` directory for the new results.

Start in the extracted root on Linux. Follow the environment and source preparation instructions in `results/experiments/icml_spans/REPRODUCTION.md` for the original public tasks and historical forecasts. The original fixed fits are only needed for archive checks. Set `FEV_CACHE` to the verified local source directory if available. The following commands repeat the new public analysis once the panels are prepared.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
S=results/experiments/icml_spans
public=(electricity redset fev_entsoe_15T fev_solar_with_weather_15T fev_solar_with_weather_1H fev_redset_15T fev_redset_1H)
python -Bu "$S/validation_history.py" "${public[@]}"
python -Bu "$S/validate_panels.py" --public-cache .cache/icml-public
python -Bu "$S/temporal_run.py" select "${public[@]}" --jobs 4
python -Bu "$S/temporal_run.py" refit "${public[@]}" --jobs 4
python -Bu "$S/temporal_test.py" "${public[@]}"
python -Bu "$S/temporal_specialists.py" select electricity redset --jobs 3
python -Bu "$S/temporal_specialists.py" refit electricity redset --jobs 3
python -Bu "$S/temporal_subsets.py" electricity redset --jobs 3
python -Bu "$S/fev_intervals.py"
python -Bu "$S/temporal_shenzhen.py"
```

The archived PathFM forecasts are combined with history in equal proportions, with no additional weight selection on the matched test dates. The transfer comparison is a retrospective sensitivity across domains. The clinical training dates postdate the public data.

For the restricted runs, use the authorised project environment and the same archived foundation model forecasts. Add `nhs` to the relevant panel lists, use `--include-nhs` for the input checks and run `temporal_dependence.py` before scoring. The clinical checks also require the original forecast inputs and clinical helper modules. The matched PathFM analysis requires the archived scenarios, which cover a subset of the dates for SENSE and Portugal. The public PathFM instructions describe how to regenerate public scenarios.

```bash
python -Bu "$S/dispatch.py" nhs electricity
python -Bu "$S/cutoff_inputs.py"
python -Bu "$S/cutoff_refit.py"
python -Bu "$S/temporal_paths.py" --paths "$D" nhs electricity redset
python -Bu "$S/temporal_audit.py"
```

Run the final audit only when all eight tasks, the clinical transfer and both matched and subset experiments are available. The data access arrangements support the assumption that the licensed SENSE records were absent from foundation model pretraining. The comparison around 15 January 2025 tests changes over time and cannot verify pretraining membership.
