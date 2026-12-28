# Forecast updates after fine-tuning

These extensions accompany the research note under `results/papers/icml_forecast_followup`. They use the existing private experiments in `results/experiments/icml_comparison/recall`, the local SENSE and Portugal arrays from `overlap` and the Python modules in the adjacent `recall` directory. They do not modify any original scores, weights or paper files.

## Reproduction on a licensed machine

Use the project environment for Chronos, PEFT, GluonTS and TinyTimeMixer. The original model files and Python paths are those for `recall/update_grid.py`. Use low CPU priority and a single visible physical GPU per worker. In each of the following programs, part 0 selects SENSE and part 1 selects Portugal. The part is independent of the visible device. Run both parts. Avoid parallel writers to the same output path.

1. Run `transfer.py --part 0` and the corresponding second part. The experiment stores losses for nine combinations of model and position and seven full-day timing procedures. Run `estimates.py` for curves and contrasts.
2. Run `substitution.py` for Bolt and `substitution_c2.py` for Chronos-2 with the same part arguments. Then run `paired.py` to calculate the decomposition and the input tests. The Bolt job reselects an early checkpoint as well as reproducing the original one. The Chronos-2 job reproduces the checkpoint previously chosen for both times.
3. Run `rank.py` for each part before `adaptation.py`. This evaluates the changes in adapter rank in a common training schedule. The four rank-eight replays check the saved scores before either alternative rank is used.
4. Run `random_times.py` for each part. Run `configuration.py` once after all 140 fold files are available. It combines new and stored losses for the 28 settings. The comparison with common optimisation averages validation losses equally across fixed time, fixed assignment to either endpoint and a fresh random time on every presentation. For the forecast accuracy comparison each procedure has its own validation choice. The separate selection at each issue time uses only validation scores at that issue time among stored forecasts from all leads, sampled windows, fixed assignments and random times, plus the specialist at midnight for the midnight comparison.
5. The rolling statistical comparison in `seasonal.py` needs only the local data and CPU. The model uses a separate ridge regression for each series, with a penalty of 0.05 times the sum of squared deviations of each column about its mean, with a floor for nearly constant columns. It uses prior forecast errors for the deciles.
6. Run `gradient.py` after `transfer.py` on both parts, then `alignment.py`. The latter compares a regression on the two scaled times, their squares, the absolute distance, its square and cube, and an exponential of the distance with a scale of three readings. It then adds the summed gradient product relative to the product on the original issue time, or uses the initial product alone in addition to the time terms. The four checkpoints have equal weight.
7. Run `test_views.py` for input alignment, target counts, direct score calculations and future-data checks. Run `validate.py` for cross-checks against archived tables and a copy of the aggregate CSV files. Run `draw.py` and `offset_plot.py` to draw the figures. The note uses one LaTeX source file and the figures. It can be compiled with pdflatex twice.

Each invocation uses the project interpreter, for example `nice -n 10 env CUDA_VISIBLE_DEVICES=0 python transfer.py --part 0` after activation of the project environment. Disable retrieval from the model hub for these local runs.

## Outputs

Only aggregate files belong in the research note. Keep the example losses, fold membership, arrays of errors, identifiers and original histories in the private environment. The analyses use the same historical data as the paper and are exploratory.

The 12 input offsets, three choices of position and one-sided changes of issue time are defined in PLAN.md. The experiments do not estimate the value of the information independently of a method or establish how a model represents records internally.
