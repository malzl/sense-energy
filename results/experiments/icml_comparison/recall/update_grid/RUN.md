# Forecast updates after fine-tuning

All 1,400 fold files are complete. Each contains the results of four learning rates. We counted each fold once. Both training workers and the summary process finished successfully on 20 December 2026 UTC. All selected estimates passed the validation and score checks. All Portuguese rows in the seven aggregate tables matched the independent calculation with the public scripts and saved fold losses.

[Results](tables/SUMMARY.md) · [Interactive comparison](tables/forecast_updates.html) · [Retraining at midnight](tables/grid_policy.csv) · [Training schedule chosen by validation](tables/grid_optima.csv)

The paper and replication package use only aggregate results. Keep model outputs for individual targets on the private machine.

## Original launch notes

[Live status](PROGRESS.md) · [Earlier interim snapshot](interim/SUMMARY.md)

The two A100s are running the issue time comparison on SENSE and Portugal. Completed files contain scores and fold assignments. They must stay on the private machine. The monitor writes aggregate results to tables/SUMMARY.md and tables/forecast_updates.html when all 1,400 files exist. It leaves the paper unchanged. The two workers approach the final Chronos-2 folds from opposite ends. A final fold can be calculated twice but contributes only one file. The grid contains 5,600 distinct fits and five checkpoints after training for each. The 280 sets of validation results use one chosen fit per fold in the later period. The auto-generated tables cover both datasets.

The named tmux server is forecast-grid-20261220. GPU 0 uses grid0c for Bolt Tiny and Mini, TinyTimeMixer, linear and the patch model, then shares Chronos-2 and LoRA. GPU 1 started in the original shell. The grid1b session resumes remaining Chronos-2 work if that shell exits. A CPU session called summary checks progress each minute. See grid0c.log, grid1.log, grid1b.log if present, and summary.log here. Zero in summary.exit means that aggregation and checks finished. If training is interrupted, update_grid.py skips existing files. Both devices are authorised for this experiment. Use the same offline environment and a CPU nice level of 15.

The public scripts for the new grid and data-free checks are in the local replication directory. The current paper and existing archives predate the grid results. Before release, check all 280 comparisons, regenerate the public summaries from the Portuguese archive, and transfer only aggregate CSV files after review. The strong default-schedule experiment in Figure 2 and the common training budget here are distinct. These settings share observations. Counts of reversals describe the settings that were tried.
