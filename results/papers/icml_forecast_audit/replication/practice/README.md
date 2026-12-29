# Default search, training budgets, input similarity and checks

These scripts cover the default search of a forecasting library, accuracy and optimism by forecast origin, how the bias of an in-sample backtest changes with the number of passes, the size of the archive and the training recipe, the comparison with a ridge regression, the confirmation on two further datasets, context length, and the checks that need no held-out dates. `PROTOCOL.md` and `CONFIRM.md` are the analysis plans, with every later change dated.

## Rebuild the results in the paper

The tables folder holds the aggregate results for all datasets. From the replication directory:

```bash
nice -n 10 python -B practice/tables.py            # prints the rows of every table
nice -n 10 python -B practice/figures.py           # figures 3, 5, 7, 4, 8, 10 and 11 and those of Appendix L.2
```

`tables.check()` compares the printed rows with the manuscript, and `test_paper.py` does the same for the numbers quoted in the text.

| Paper | Script | Aggregates |
| --- | --- | --- |
| Figure 3a,b,d, Appendix C, Table 4 | `library_example.py`, `library_report.py` | `library.csv`, `library_searches.csv`, `library_validation.csv` |
| Figure 3c to h, Table 5 | `library_example.py` with `--network` and `--data`, `library_queue.py`, `library_report.py` | `library_grid.csv`, `library_grid_searches.csv`, `library_grid_validation.csv`, `library_grid_predictions.csv`, `library_grid_omitted.csv` |
| Table 6, last paragraph of Appendix C | `library_matched.py`, `library_matched_report.py` | `library_matched.csv`, `library_matched_summary.csv`, `library_matched_candidates.csv` |
| Table 1, Appendix A.4 | `../keep/keep.py`, `../keep/keep_main.py`, `../keep/bolt_cpu.py`, `../keep/three_scores.py` | `scores_domains.csv`, `scores_main.csv`, `scores_reproduction.csv` |
| Figure 5, Table 15 | `skill_curves.py`, `saved_curves.py` | `skill_curves_*.csv`, `saved_curves_*.csv` |
| Figure 4, Table 9, Appendix D | `ridge.py`, `saved_curves.py` | `ridge_*.csv`, `saved_curves_*.csv`, `positions.csv` |
| Proposition 1, Table 7 | `ridge_terms.py` | `ridge_terms_*.csv` |
| Appendix D.4, the training mix without bias | `ridge_root.py` (the ridge regressions fitted again for 21 weights on 16:30, a few minutes on four cores) | `ridge_root.csv` |
| Proposition 2, Table 8 | `ridge_mix.py` (the same regressions by part of the target day: cross-fitting, removal of single dates and its first-order form; `python ridge_mix.py` for the table, `python ridge_mix.py 0.1 10` for the other penalties, four minutes each on one core) | `ridge_mix.csv`, `ridge_mix_roots.csv`, `ridge_mix_penalties.csv`, `ridge_mix_penalties_roots.csv` |
| Figure 1c, Table 20, Appendix E.7 | `../keep/worth.py` (reads the kept forecasts, which stay local), `leaderboards.py` (reads the public results of fev-bench and GIFT-Eval) | `worth_blocks.csv`, `worth_steps.csv`, `worth_misses.csv`, `leaderboards_20261229.csv` |
| Bias in all tables, Figure 11, Table 38 | `factors.py`, `bias_parts.py` | `factors.csv`, `factors_grid.csv.gz`, `bias_*.csv` |
| Figure 10, Table 30 | `shares.py`, `ridge_shares.py` | `shares_*.csv`, `ridge_shares_*.csv` |
| Figure 7, Tables 22, 23 and 24 | `fits.py`, `report.py` | `studies_passes.csv`, `studies_default.csv`, `studies_sizes.csv`, `studies_chronos2.csv`, `later_default.csv`, `crossed.csv` |
| Table 25 | earlier fits of the main experiment's dates | `factors_grid.csv.gz` |
| Table 26 | `trees.py`, `report.py` | `studies_trees.csv` |
| Figure 8, Table 27 | `confirm.py`, `confirm_report.py` | `confirm.csv` |
| Table 28 | `crossed.py` | `crossed.csv` |
| Table 39 | `fits.py`, `report.py` | `studies_passes.csv`, `studies_default.csv`, `studies_scratch.csv` |
| Table 40 | `saved_curves.py` | `saved_curves_*.csv` |
| Appendix L.2 | `similarity.py`, `gradients.py`, `clipping.py`, `steps.py`, `size_term.py` and the three report scripts | `similarity.csv`, `gradients.csv`, `gradient_steps.csv`, `size_terms.csv` |
| Appendix E.6 | `site_rules.py` | `site_rules_*.csv` |
| Tables 42 and 43 | | `audit/papers.csv`, `audit/tutorials.csv`, `audit/libraries.csv`, sampling rules in `audit/` |

In the aggregates, `train` and `held` are the in-sample and held-out benefit of updating in percent, `gap` their difference in points, `bias` the measure of the paper (difference in optimism in per cent of the held-out loss of the early forecast), `acquired` and `kept` the optimism at the earlier origin and the share of it left at the later one, `R_early` and `R_late` the optimism at 16:30 and at midnight, and `stage` the number of the scored checkpoint (for `passes`, stages 1 to 5 are 1, 2, 4, 8 and 16 passes). The columns `min_run` and `max_run` give the range over the repetitions. In `skill_curves_*.csv`, `at` is the forecast origin in half hours after 16:30 (−1 is 16:00 and 15 is midnight), `excess_later` and `excess_held` the CRPS above that of the model trained at random origins, in per cent, on later and on held-out dates, `gain_later` the reduction relative to the weights before fine-tuning, and `link` the correlation over the 17 origins between the excess and the share of optimism left.

## Repeat the public fits

Set up the environment in the parent README first. The scripts read the Portuguese electricity data and the public weights. SENSE cannot be shared, so `SOURCES` holds the public panel only. All outputs go to `$AUDIT_OUTPUTS/practice`. Finished fits are skipped, so an interrupted run can be repeated.

```bash
nice -n 15 python -B inputs.py --download --only uci bolt mini modern
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd practice
nice python -Bu fits.py default          # about 25 minutes on one A100
nice python -Bu fits.py passes
nice python -Bu fits.py scratch
nice python -Bu fits.py chronos2
BOLT_ROOT=/path/to/weights nice python -Bu fits.py sizes     # folders small and base with the public weights
CUDA_VISIBLE_DEVICES="" nice python -Bu trees.py uci 0       # one process per repetition, 0 to 3
nice python -B ridge.py uci
nice python -B ridge_terms.py uci
nice python -Bu report.py default        # or passes, scratch, chronos2, sizes, trees
```

The confirmation needs the package `timesfm==3.0.1` from the instructions for the eight datasets, the weights of TimesFM 2.5 and two files of the fev collection.

```bash
hf download google/timesfm-2.5-200m-pytorch model.safetensors --revision 1d952420fba87f3c6dee4f240de0f1a0fbc790e3
hf download autogluon/fev_datasets --repo-type dataset --revision d3e7e720f4158eab03ebcb021f1cce779cd92acc --include 'M_DENSE/1H/*.parquet' 'proenfo_gfc12/*.parquet'
nice python -Bu confirm.py run
nice python -B confirm_report.py
nice python -Bu crossed.py bolt          # Chronos-Bolt Tiny on the same two datasets
nice python -Bu crossed.py tfm25         # TimesFM 2.5 on the Portuguese data
nice python -B crossed.py report
```

The example in an unmodified library needs an environment of its own and no GPU. NeuralForecast 3.4.1 asks for PyTorch 2.9.1 or later, and its default search stops with PyTorch 2.16, so we used 2.9.1. The example reads the load and traffic files of the confirmation.

```bash
python3.11 -m venv nf && nf/bin/pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu && nf/bin/pip install neuralforecast==3.4.1 pyarrow
export RAY_USAGE_STATS_ENABLED=0 RAY_FOLDER=/a/short/path CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2
nice nf/bin/python -B library_example.py search 1 2 3 4 5 6 7 8 9 10     # about an hour on six processors
nice nf/bin/python -B library_example.py fit 1 2 3 4 5 6 7 8 9 10
nice nf/bin/python -B library_example.py validate 1 2 3 4 5 6 7 8 9 10     # both spacings on common validation days
export OMP_NUM_THREADS=1
nice nf/bin/python -B library_queue.py quick --workers 4     # DLinear on both datasets and NHITS on traffic, 3.5 hours
nice nf/bin/python -B library_queue.py slow --workers 4      # PatchTST on both datasets, 21.5 hours
nice python -B library_report.py
nice nf/bin/python -B library_matched.py all --workers 4     # all ten configurations of the 60 searches, 15 hours
nice nf/bin/python -B library_matched_report.py
```

`saved_curves.py`, `skill_curves.py` and `site_rules.py` use the fits of the main experiment (`forecast_transfer.py`, `issue_bolt.py` and `issue_c2.py` in the parent directory). `gradients.py` replays fits of the eight-dataset study and checks them against the saved losses. `size_term.py` does the same for fits that alternated the origin, which leaves the norm term alone. `clipping.py` adds the clipping factor of each target's own batch, and `steps.py` measures directly what one optimiser step does to the loss of a target.

`factors.py` collects every comparison in one table (`python factors.py practice`, then `trees`, `planned`, `domains`, `main`, `grid` and `merge`). `bias_parts.py` repeats the summaries that earlier versions reported as a gap and checks that the gap comes out again.

Tests on the public panel: `python -m pytest -q .` in this directory.
