# Training budgets, input similarity and checks

These scripts cover how the in-sample gap changes with the number of passes, the size of the archive and the training recipe, the comparison with a ridge regression, the confirmation on two further datasets, context length, and the checks that need no held-out dates. `PROTOCOL.md` and `CONFIRM.md` are the analysis plans, with every later change dated.

## Rebuild the results in the paper

The tables folder holds the aggregate results for all datasets. From the replication directory:

```bash
nice -n 10 python -B practice/tables.py            # prints the rows of every table
nice -n 10 python -B practice/figures.py           # figures 2 and 3 and those of Appendix J.2
```

`tables.check()` compares the printed rows with the manuscript, and `test_paper.py` does the same for the numbers quoted in the text.

| Paper | Script | Aggregates |
| --- | --- | --- |
| Figure 2, Table 2, Appendix B | `ridge.py`, `saved_curves.py` | `ridge_*.csv`, `saved_curves_*.csv`, `positions.csv` |
| Proposition 1, Table 1 | `ridge_terms.py` | `ridge_terms_*.csv` |
| Figure 3, Tables 13, 14 and 15 | `fits.py`, `report.py` | `studies_passes.csv`, `studies_default.csv`, `studies_sizes.csv`, `studies_chronos2.csv`, `later_default.csv`, `crossed.csv` |
| Table 16 | earlier fits of the main experiment's dates | `rates.csv` |
| Table 17 | `trees.py`, `report.py` | `studies_trees.csv` |
| Figure 7, Table 18 | `confirm.py`, `confirm_report.py` | `confirm.csv` |
| Figure 3b, Table 19 | `crossed.py` | `crossed.csv` |
| Table 28 | `fits.py`, `report.py` | `studies_passes.csv`, `studies_default.csv`, `studies_scratch.csv` |
| Table 29 | `saved_curves.py` | `saved_curves_*.csv` |
| Appendix J.2 | `similarity.py`, `gradients.py`, `clipping.py`, `steps.py` and the two report scripts | `similarity.csv`, `gradients.csv` |
| Appendix C.5 | `site_rules.py` | `site_rules_*.csv` |
| Appendix K.3, Table 32 | `library_example.py`, `library_report.py` | `library.csv`, `library_searches.csv` |
| Tables 30 and 31 | | `audit/papers.csv`, `audit/tutorials.csv`, `audit/libraries.csv`, sampling rules in `audit/` |

In the aggregates, `train` and `held` are the in-sample and held-out benefit of updating in percent, `gap` their difference in points, `R_early` and `R_late` the optimism at 16:30 and at midnight, and `stage` the number of the scored checkpoint (for `passes`, stages 1 to 5 are 1, 2, 4, 8 and 16 passes). The columns `min_run` and `max_run` give the range over the repetitions.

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

The example in an unmodified library needs an environment of its own and no GPU. NeuralForecast 3.4.1 asks for PyTorch 2.9.1 or later, and its default search stops with PyTorch 2.16, so we used 2.9.1. The example reads the load file of the confirmation.

```bash
python3.11 -m venv nf && nf/bin/pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu && nf/bin/pip install neuralforecast==3.4.1 pyarrow
export RAY_USAGE_STATS_ENABLED=0 RAY_FOLDER=/a/short/path CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2
nice nf/bin/python -B library_example.py search 1 2 3 4 5 6 7 8 9 10     # about an hour on six processors
nice nf/bin/python -B library_example.py fit 1 2 3 4 5 6 7 8 9 10
nice python -B library_report.py
```

`saved_curves.py` and `site_rules.py` use the fits of the main experiment (`forecast_transfer.py`, `issue_bolt.py` and `issue_c2.py` in the parent directory). `gradients.py` replays fits of the eight-dataset study and checks them against the saved losses. `clipping.py` adds the clipping factor of each target's own batch, and `steps.py` measures directly what one optimiser step does to the loss of a target.

Tests on the public panel: `python -m pytest -q .` in this directory.
