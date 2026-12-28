# Forecast updates after fine-tuning

A backtest on training dates favours the forecast origin at which a model was fine-tuned. This package reproduces the evidence for that statement. It estimates the optimism of a model at each forecast origin (held-out minus in-sample loss) and the in-sample gap (the benefit of updating on held-out dates minus the benefit on the same dates in training). It covers the main experiment on two electricity datasets, three models on eight datasets, the growth of the gap with training, a confirmation on two further datasets, and an audit of studies, tutorials and libraries. Aggregate results are supplied for every dataset and code for the public ones. The SENSE observations, individual losses and trained weights remain private.

## Build the paper from the supplied data

Extract both archives into the same directory. The Makefile and main.tex should be next to each other. After setting up Python and a TeX distribution with pdfLaTeX and BibTeX, run the following in that directory.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 15 make paper PYTHON="$(command -v python)"
```

This checks the supplied results and rebuilds the manuscript and interactive comparison without downloading data or training any models. Open `forecast_updates.html` in a browser to explore the comparison across models and training origins. The remaining commands start in the replication directory.

## Locate each result

| Paper | Calculation | Sources |
| --- | --- | --- |
| Figure 1 | The two forecasts, and the benefit of updating on training, held-out and later dates in SENSE | `visuals.design`, `tables/issue_values.csv` |
| Figures 2 and 3, Tables 1, 2, 13 to 18, 28 and 29 | Proposition 1, optimism at a second input, passes, archive size and default budgets, boosted trees, confirmation, context length, checks without held-out dates | [Practice study](practice/README.md) |
| Table 32 | Example in an unmodified library (separate environment, no GPU) | [Practice study](practice/README.md) |
| Tables 30 and 31 | Audit of studies, tutorials and libraries | `practice/audit/` |
| Figure 6, Tables 3 to 7 | Optimism and benefit at successive origins, pretrained weights, updating and retraining | `issue_summary.py`, `issue_tables.py`, `issue_figures.py`, `tables/issue_*.csv` |
| Figures 4 and 9, Tables 24, 25 and 27 | Backtests on eight datasets and accuracy on later dates | [Analysis and training instructions](domains/README.md), `domains/tables/`, `domains/draw.py`, `domains/paper_tables.py` |
| Figure 5, Tables 21 and 26 | In-sample gap split by the training origin of each date or target | `exposure_halves.py`, `domains/halves.py`, `origin_split.py`, `tables/exposure_halves.csv`, `domains/tables/halves.csv` |
| Tables 7 to 10 | Chronos-Bolt Tiny by training method, distance from the training origin, positions, repetitions and omissions | `transfer_tables.py`, `transfer_groups.py` |
| Table 11 | Intervals with the fitted models fixed and with whole repetitions resampled | `interval_table.py`, `tables/repetitions.csv` |
| Appendix C.5 | Separate choices per site or customer | `transfer_decisions.py`, `tables/transfer_decisions.csv`, `practice/tables/site_rules_*.csv` |
| Table 12 | Hourly air temperature | `issue_weather.py`, `noaa.py`, `issue_summary.py` |
| Table 20 | Seven model configurations with individually selected checkpoints | `grid_policy.py`, `tables/grid_*.csv`, `tables/issue_shares.csv` |
| Appendix F.2 | Common learning rate and number of passes for two schedules | `comparison_checks.py`, `tables/exposure.csv` |
| Figure 8, Tables 22 and 23 | Four training origins, and input and output positions | [Four forecast origins](issue_times/README.md), `tables/intermediate.csv`, `test_comparison_checks.py` |
| Appendix C.2, last paragraphs | Initial comparison on one division of the dates, and the separate experiment with low-rank adaptation | `origins.py`, `tables/origins.csv`, `issue_lora.py`, `tables/lora.csv` |

In code, file names and column names, *issue time* means the forecast origin, *gain* or `R` the optimism, *withheld* or `held` the held-out dates, and `gap` the in-sample gap.

The package includes earlier analyses and tests for continuity. The table above identifies the analyses in the current manuscript. The numbers in earlier technical notes refer to older drafts.

## Environment

The reference runs used Linux, CPython 3.13.13 and PyTorch 2.5.1 with CUDA 12.1. The primary training experiments require one CUDA device with bfloat16 support. Model and checkpoint choices can vary across hardware.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1
python -m pip install -r requirements.txt
python -m pip install --no-deps --only-binary=:all: granite-tsfm==0.3.12
```

## Repeat the public fits

For the eight datasets in Sections 5.3 and 5.4 and Appendix H, see [the separate instructions](domains/README.md). For training budgets, boosted trees, context length and the confirmation, see [the practice study](practice/README.md). The commands below reproduce the electricity and temperature experiments in Appendix C and the comparisons in Appendix F.

Run the following from the replication directory. The first command verifies the public observations and model weights and downloads missing inputs. For just the primary experiment, the required inputs are `uci bolt modern`. Set `AUDIT_INPUTS` to change the default location of the inputs or `UCI_ZIP` to specify the location of the UCI archive. The separate weather check has a download command for public NOAA data. All calculations run offline once the corresponding inputs are available.

```bash
nice -n 15 python -B inputs.py --download --only uci bolt mini modern ttm
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export AUDIT_OUTPUTS="$PWD/outputs"
nice -n 15 python -B forecast_transfer.py --sources uci
nice -n 15 python -B transfer_estimates.py --sources uci
nice -n 15 python -B transfer_groups.py --sources uci
nice -n 15 python -B transfer_decisions.py --sources uci
```

These commands run 160 fits for eight methods, four repetitions and five folds. They resume from the first missing file under `$AUDIT_OUTPUTS/forecast_transfer/folds`. For a new experiment choose a fresh output directory. In all four repetitions the training, validation and held-out groups use earlier dates. The later dates remain fixed. The data had already been studied when the repeated comparisons were designed.

## Forecasts at successive origins

Run the following commands after the Chronos-Bolt fits above. Keep the same environment variables. The first command scores the initial Chronos-Bolt weights and replays the 20 public fits trained at random origins with a fixed target day, because the first run saved their scores only at 16:30 and midnight. The code checks the replays against both endpoints, the validation choices and fold membership. Each fit enters the estimates once, so the replays add no repetitions.

```bash
nice -n 15 python -B issue_bolt.py --sources uci
nice -n 15 python -B issue_c2.py --sources uci
nice -n 15 python -B issue_summary.py --model bolt --sources uci --dest "$AUDIT_OUTPUTS/issues"
nice -n 15 python -B issue_summary.py --model c2 --sources uci --dest "$AUDIT_OUTPUTS/issues"
```

The Chronos-2 script evaluates the initial weights and runs 80 public fits for four training methods. It preserves the [optimisation defaults in version 2.3.1](https://github.com/amazon-science/chronos-forecasting/blob/v2.3.1/src/chronos/chronos2/pipeline.py). It uses the same validation score as Chronos-Bolt in place of the library validation loss. Each training batch draws 256 univariate records independently with replacement. All four training methods for a fold have the same record order. The sampled windows use 63 future readings and at least 63 past readings. For the other methods, unavailable observations and labels outside the target day are masked. The number of output patches is fixed at four. The optimisation uses the native loss on 21 quantiles. The reported CRPS uses nine deciles. CUDA graphs reuse allocations within a process. Parameters, optimiser states and random seeds reset before each fit.

### Public temperature data

```bash
nice -n 15 python -B noaa.py --fetch
nice -n 15 python -B issue_weather.py
nice -n 15 python -B issue_summary.py --model bolt --sources noaa --dest "$AUDIT_OUTPUTS/issues"
```

The first command verifies the pinned 2025 GHCNh sample. The 80 Chronos-Bolt fits preserve the number of observations and target readings. The unit is one hour. The forecast at 09:00 UTC uses all hours up to 08:59. The update at midnight uses 15 additional hours. The 48 target readings cover the next two days. The two dates of each training pair are 28 days apart. The earliest later target begins on 1 October 2025. Target windows start every other day. The scale of 100 cancels the normalisation multiplier, so absolute scores are in degrees Celsius.

### Recreate the summaries

Each command for `issue_summary.py` writes two CSVs. Compare them with the corresponding model and source in `tables/issue_values.csv` and `tables/issue_checks.csv`. The latter reports the distribution of validation choices and number of series that improve. The former reports pooled estimates, ranges across repetitions and intervals from shared draws for complete repetitions, groups and 14-day periods. For a curve, `band` is the 95th percentile of the largest absolute departure from the estimate over the 15 additions in one resample. Pointwise bounds use `lo` and `hi`. The column `extra` is the number of new readings. The value −1 denotes a diagnostic one reading before the reference. Single estimates have index 15, with the time indicated by the measure. `transfer_curves.csv` has simultaneous bands for each curve (`sim_lo`, `sim_hi`): the 95th percentile, across resamples, of the largest standardised deviation over the 17 origins, multiplied by the standard deviation at each origin. For measures named `vs_uniform`, `vs_pretrained` or `vs_time_specific`, positive values favour sampled windows.

The per-model update uses the early forecast from that model. The change in procedure uses the early forecast from the model trained at 16:30. Ratios in `tables/issue_shares.csv` compare the separate experiment with validation across rates and passes. The function `issue_summary.grid_shares` first pools unrounded losses across both rate schedules. The tests recreate these ratios from `tables/grid_selected.csv` and check both loss identities at every forecast time.

## Compare models under common training budgets

The comparison across models uses 2,800 public fits. Follow the [training instructions](README_grid.md) with the **same** output directory for both experiments. To reuse existing scores for both studies, start with the last command.

```bash
nice -n 15 python -B update_grid.py --sources uci
nice -n 15 python -B grid_summary.py --sources uci
nice -n 15 python -B grid_policy.py --sources uci
nice -n 15 python -B comparison_checks.py --sources uci
nice -n 15 python -B exposure_halves.py --sources uci
```

The last two commands write `repetitions.csv`, `exposure.csv` and `exposure_halves.csv` under `$AUDIT_OUTPUTS/comparison_checks/`. The third file splits the gap by the training origin of each date. Compare the outputs with the rows marked `uci` in the corresponding aggregate files. Public fits should be evaluated on the public data without adding the supplied reference values for England.

- In `repetitions.csv`, each estimate uses the same four fitted repetitions as the main study. The conditional calculation applies one set of weights to all fits. The joint calculation also samples four repetitions with replacement. Columns ending in `fraction` report the fraction of strictly positive draws. For `reversal` this means a negative in-sample benefit and a positive held-out benefit.
- In `exposure.csv`, `early` and `balanced` supply each target once per pass. The first schedule trains every date at 16:30 and the second trains one date of each pair at each origin. The `mix70` and `varied` rows compare the two schedules that keep the early group at 70%. The five learning rates and passes in each row apply to both schedules. Validation considers the mean of both schedules across both times within each fold and excludes initialisation. All comparisons use earlier scores.
- The [interactive comparison](README_grid.md) separates these common choices from selecting checkpoints independently. The latter is the basis for Table 20.

## Additional comparisons

```bash
nice -n 15 python -B origins.py --source uci
nice -n 15 python -B issue_lora.py --sources uci --out "$AUDIT_OUTPUTS/issue_lora"
nice -n 15 python -B issue_times/neither.py --source uci
```

The first command reconstructs the initial comparison on one division of the dates. Appendix C.2 reports its gaps in one sentence, and none of its fits enter the other results. The second runs five fits of Chronos-2 with low-rank adaptation, 70% of the dates at 16:30 and a learning rate that falls from 0.00001 to zero over 1,000 updates. They preceded the full fine-tuning of Chronos-2 and do not enter the paper. Their in-sample gaps were 0.48 points in SENSE (95% interval 0.17 to 1.07) and 0.78 in Portugal (0.25 to 1.71), as given in `tables/lora.csv`. The final command replays the balanced assignments to four origins and checks every fold mean against the supplied archive before calculating the intervals in Table 23. The [instructions for four origins](issue_times/README.md) describe all four position conventions. The tests reconstruct the position interaction from unrounded fold scores and count each later forecast once per model and origin.

The [original Chronos-Bolt Tiny weights](https://huggingface.co/amazon/chronos-bolt-tiny/tree/6904c2c38d12fb281d38cbf589c9171bfc050066) have the same digest as the file checked by `inputs.py`. The later SENSE evaluation uses targets recorded after publication of those weights. This date comparison does not extend to other model families or Portuguese observations.
