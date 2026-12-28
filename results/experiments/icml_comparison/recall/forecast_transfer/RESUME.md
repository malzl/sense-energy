# Complete on 20 December 2026 UTC

All 320 fits in this comparison and the 5,600 distinct fits in the separate model study have finished. The two workers on each experiment exited successfully. No restart is required. The four repetitions have 80 files each. Checksums in batch.sha256 match all training sources. The older inputs.sha256 preceded the first successful fit.

[Predictions and design](TRANSFER_PREDICTIONS.md) · [Pooled estimates](tables/transfer_metrics.csv) · [Curves](tables/transfer_curves.csv) · [Site decisions](tables/transfer_decisions.csv) · [Model results](../update_grid/tables/SUMMARY.md)

The earlier interim folders, notes and work in progress archive describe partial results. The completed paper and archives are under results/papers/icml_forecast_audit. Keep individual records and fold files private. Public summary checks reproduced every Portuguese row of the five new tables from the original input and saved fold losses.

## Historical pause

### Forecast updates paused on 20 December 2026 at 16:18 UTC

All four workers and both progress monitors were stopped at the request of the user. Both GPUs showed zero memory in use. No automatic restart is scheduled. Wait for the user to resume. Completed fits are on disk.

- The half-hourly transfer comparison has 143 of 320 fits saved. Repetitions have 80, 63, 0 and 0 files respectively. The 177 missing fits include any interrupted fits. The first repetition in interim1 is preliminary. No manuscript changes are published.
- The model grid has 1,244 of 1,400 fold files, equivalent to 4,976 of 5,600 fits. There are 156 missing files for Chronos-2 and LoRA. The other models have finished.
- Data and individual scores remain private. All job scripts skip completed files. There are no partial files. The sources in batch.sha256 matched after the pause. The design is in TRANSFER_PREDICTIONS.md.

## When the user resumes

Use the offline .venv environment from the project root and nice level 15. Set CUDA_VISIBLE_DEVICES to one authorised GPU per process. The previous PYTHONPATH prepended /tmp/sense-icml27-ttm/packages:/home/malzn/.cache/uv/archive-v0/-fKtwjxqn24etNfC:/home/malzn/.cache/uv/archive-v0/l-l7tusREWSoCqHw. Scripts are in code/scripts/icml_comparison/recall. The transfer workers ran forecast_transfer.py --part 0 and --part 1. The grid workers ran update_grid.py --models c2 c2_lora --reverse and update_grid.py --models c2 c2_lora. The CPU grid_monitor.py checks for completion and produces summaries. Check allocations before restarting.

After all 320 files exist run transfer_estimates.py then transfer_groups.py on CPU. The temporary layout at /tmp/transfer-review.lWPTaRlb has work and paper-before folders. The included draft_work_in_progress.zip saves the editing templates and changed scripts in case temporary files expire. It contains preliminary text from one repetition. Reread the results and revise all interpretations and placeholders before building. Within work, copy only the four aggregate transfer CSV files into replication/tables, regenerate the plots, check all numerical claims and rebuild from an independent extraction. The existing paper in results/papers/icml_forecast_audit is intact.
