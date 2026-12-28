# Forecast updates after fine-tuning

The paper compares a forecast at 16:30 with two midnight forecasts for the same day. One keeps the existing parameters. The other uses a model trained for midnight. The extension tests full fine-tuning at one issue time and at alternating times on eight datasets. The package includes aggregate results for all eight and code for the seven public datasets. The SENSE observations, individual losses and trained weights remain private.

## Build the paper from the supplied data

Extract both archives into the same directory. The Makefile and main.tex should be next to each other. After setting up Python and a TeX distribution with pdfLaTeX and BibTeX, run the following in that directory.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 15 make paper PYTHON="$(command -v python)"
```

This checks the supplied results and rebuilds the manuscript and interactive comparison without downloading data or training any models. Open `forecast_updates.html` in a browser to explore the comparison across models and the effect of holding the number of presentations fixed. The remaining commands start in the replication directory.

## Locate each result

| Paper | Calculation | Sources |
| --- | --- | --- |
| Figure 1 | Inputs and issue times | `visuals.design` |
| Figures 2 and 3, Tables 1 to 4 | Forecasts at successive times, initial weights, updating and retraining | `issue_summary.py`, `issue_tables.py`, `issue_figures.py`, `tables/issue_*.csv` |
| Figure 4 | Common number of updates and common learning rate for both schedules | `comparison_checks.py`, `tables/exposure.csv` |
| Figures 5 and 8, Tables 15 and 16 | Backtests on eight datasets and forecast accuracy on later dates | [Analysis and training instructions](domains/README.md), `domains/tables/`, `domains/draw.py`, `domains/paper_tables.py` |
| Figure 6 and Table 12 | Comparison across models with individually selected checkpoints | `grid_policy.py`, `tables/grid_*.csv`, `tables/issue_shares.csv` |
| Tables 5 to 8 | Chronos-Bolt scores, changes across issue times, positions, individual omissions and variation over repetitions | `transfer_tables.py`, `transfer_groups.py` |
| Table 9 | Conditional intervals compared with resampling entire repetitions | `interval_table.py`, `tables/repetitions.csv` |
| Appendix B.4 | Separate choices per site or customer | `transfer_decisions.py`, `tables/transfer_decisions.csv` |
| Table 10 | Initial comparison on one split | `origins.py`, `tables/origins.csv` |
| Table 11 | Hourly air temperatures | `issue_weather.py`, `noaa.py`, `issue_summary.py` |
| Appendix C.3 | Separate Chronos-2 experiment | `issue_lora.py`, `tables/lora.csv` |
| Figure 7 and Tables 13 and 14 | Random assignment to four times and changes in input and output positions | [Four issue times](issue_times/README.md), `tables/intermediate.csv`, `test_comparison_checks.py` |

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

For the eight datasets in Section 5.7 and Appendix E, see [the separate instructions](domains/README.md). The commands below reproduce the electricity and temperature experiments in Appendix B and the comparisons in Appendix C.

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

These commands run 160 fits for eight methods, four repetitions and five folds. They resume from the first missing file under `$AUDIT_OUTPUTS/forecast_transfer/folds`. For a new experiment choose a fresh output directory. In all four repetitions the training, validation and withheld groups use earlier dates. The later dates remain fixed. The data had already been studied when the repeated comparisons were designed.

## Forecasts at successive times

Run the following commands after the Chronos-Bolt fits above. Keep the same environment variables. The first command scores the initial Chronos-Bolt weights and replays the 20 public fits that varied the issue time on a fixed day. The earlier run saved those scores only at 16:30 and midnight. The code checks the replays against both endpoints, validation scores and fold membership. They do not add independent repetitions.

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

Each command for `issue_summary.py` writes two CSVs. Compare them with the corresponding model and source in `tables/issue_values.csv` and `tables/issue_checks.csv`. The latter reports the distribution of validation choices and number of series that improve. The former reports pooled estimates, ranges across repetitions and intervals from shared draws for complete repetitions, groups and 14-day periods. For a curve, `band` is the 95th percentile of the largest absolute departure from the estimate over the 15 additions in one resample. Pointwise bounds use `lo` and `hi`. The column `extra` is the number of new readings. The value −1 denotes a diagnostic one reading before the reference. Single estimates have index 15, with the time indicated by the measure. For measures named `vs_uniform`, `vs_pretrained` or `vs_time_specific`, positive values favour sampled windows.

The per-model update uses the early forecast from that model. The change in procedure uses the early forecast from the model trained at 16:30. Ratios in `tables/issue_shares.csv` compare the separate experiment with validation across rates and epochs. The function `issue_summary.grid_shares` first pools unrounded losses across both rate schedules. The tests recreate these ratios from `tables/grid_selected.csv` and check both loss identities at every forecast time.

## Compare models under common training budgets

The comparison across models uses 2,800 public fits. Follow the [training instructions](README_grid.md) with the **same** output directory for both experiments. To reuse existing scores for both studies, start with the last command.

```bash
nice -n 15 python -B update_grid.py --sources uci
nice -n 15 python -B grid_summary.py --sources uci
nice -n 15 python -B grid_policy.py --sources uci
nice -n 15 python -B comparison_checks.py --sources uci
```

The last command writes `repetitions.csv` and `exposure.csv` under `$AUDIT_OUTPUTS/comparison_checks/`. Compare these outputs with the rows marked `uci` in the corresponding aggregate files. Public fits should be evaluated on the public data without adding the supplied reference values for England.

- In `repetitions.csv`, each estimate uses the same four fitted repetitions as the main study. The conditional calculation applies one set of weights to all fits. The joint calculation also samples four repetitions with replacement. Columns ending in `fraction` report the fraction of strictly positive draws. For `reversal` this means a negative benefit on training records and a positive benefit on withheld records. This is a descriptive frequency.
- In `exposure.csv`, `early` and `balanced` supply each target once per epoch. The first schedule uses only 16:30 and the second assigns one date in each pair to each time. The `mix70` and `varied` rows compare the two schedules that keep the early group at 70%. The five learning rates and epochs in each row apply to both schedules. Validation considers the mean of both schedules across both times within each fold and excludes initialisation. All comparisons use earlier scores.
- The [interactive comparison](README_grid.md) separates these common choices from selecting checkpoints independently. The latter is the basis for the comparison of the existing and retrained models on subsequent dates in Table 12.

## Additional comparisons

```bash
nice -n 15 python -B origins.py --source uci
nice -n 15 python -B issue_lora.py --sources uci --out "$AUDIT_OUTPUTS/issue_lora"
nice -n 15 python -B issue_times/neither.py --source uci
```

The first command reconstructs the initial validation comparison. These fits are separate from Figures 2 and 3. The second runs the five low-rank fits for Appendix C.3. The final command replays the balanced assignments to four times and checks fold means against the supplied archive before calculating intervals. The [four-time instructions](issue_times/README.md) describe all four position conventions. The tests reconstruct the position interaction from unrounded fold scores and count each later forecast once per model and issue time.

The [original Chronos-Bolt Tiny weights](https://huggingface.co/amazon/chronos-bolt-tiny/tree/6904c2c38d12fb281d38cbf589c9171bfc050066) have the same digest as the file checked by `inputs.py`. The later SENSE evaluation uses targets recorded after publication of those weights. This date comparison does not extend to other model families or Portuguese observations.
