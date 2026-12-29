# Fits repeated with every forecast kept

These are the scripts as they ran in the working repository on 28 December 2026 (study O of `practice/PROTOCOL.md` and its completion without a graphics card). They use the paths of that repository and are included to document what was run, not as part of the package that runs on its own.

| Script | What it does |
| --- | --- |
| `keep.py` | Runs the unchanged scripts of the eight-dataset comparison and records the nine deciles of every forecast that they score. |
| `keep_main.py` | The same for the main experiment on electricity. |
| `queue.sh` | The order of the runs on one graphics card. |
| `bolt_cpu.py` | Chronos-Bolt Tiny on the five datasets that the graphics cards did not reach, fitted on a processor. Data, split, order of batches, seeds, optimiser and checkpoint rule are those of the first run. Dropout draws other random numbers and forecasts are computed in 32-bit floats, so these are new fits. |
| `cpu_queue.sh` | Starts these fits on several cores, one thread per process. |
| `worth.py` | From the kept forecasts of the model trained at 16:30: the benefit of the midnight update and the bias for each half hour and each quarter of the target day, large misses and the error in kWh on later dates (study Q of the protocol, 29 December). Writes only aggregates. |
| `three_scores.py` | Compares every repeated fit with the stored one (exactly for the fits on graphics cards, by the distance of the mean CRPS for the fits on a processor), then computes the bias under the CRPS, twice the mean pinball loss and the absolute error of the median with the functions of `practice/factors.py`. Writes `practice/tables/scores_domains.csv`, `scores_main.csv` and `scores_reproduction.csv`. |

The forecasts themselves are not in the package. Those of the SENSE series are by site and cannot be shared.
