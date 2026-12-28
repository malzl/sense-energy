# Comparing four forecasts of the same day

All commands assume the working directory is the parent replication directory. The supplied tables contain mean scores and counts by forecast time and fold. They contain no individual predictions, meter readings, site codes, model parameters or dates.

## Reconstruct the estimates and figures

Run the following offline with NumPy, pandas, SciPy, Matplotlib and pytest. The check of CRPS with synthetic quantiles also uses PyTorch and skips itself if PyTorch is unavailable.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 15 python -B -m pytest -q -p no:cacheprovider issue_times/test_issue_times.py
nice -n 15 python -B issue_times/reproduce.py
```

The program checks each count against a new draw with the original seed. It verifies all four folds, the 16 combinations of assigned and evaluated times, both inclusion conditions and scores after one, four and 16 epochs. It saves results in `outputs/issue_times/reference/`. The figures in `figures/issue_times.pdf` and `figures/issue_times_wide.pdf` show the same estimates with different arrangements. The environment variables `AUDIT_OUTPUTS` and `AUDIT_FIGURES` change the two destinations.

## From scores to estimates

Each row of `tables/balanced.csv` gives the mean scaled CRPS for one group. Lower values indicate better forecasts. Each date appears in three training folds and one withheld fold. We weight the fold averages by the corresponding number of dates within each condition. The mean score on later dates appears once for each training group, so we count it only once per fitted model and evaluated time. Each configuration uses the same dates for all four forecasts. The three seeds vary the times assigned to dates, the groups withheld and the batch order.

* `bolt_cells.csv` contains the mean scores with the dates included in training and withheld, averaged across seeds. The difference is the withheld score minus the score on reused dates.
* `bolt_rates.csv` shows the mean of the four diagonal differences, the mean of the twelve other differences and their difference for each random assignment. The last column of `bolt_means.csv` gives the mean across assignments of the percentage reduction in withheld CRPS from 16:30 to midnight.
* `later_intervals.csv` reports mean reductions in scaled CRPS on later dates at 16 epochs and paired 95% intervals. Each difference uses the same assignment, folds and evaluation dates for the two representations. Positive differences favour positions fixed relative to midnight. The three repetitions supply two degrees of freedom for the paired t interval. It describes variation across fits with these dates held fixed.
* `bolt_effects.csv` gives percentage reductions after pooling scores across assignments. It varies the weight on the dates assigned to 16:30 while dividing the remaining weight equally among the other three times. The trained models stay fixed. Percentage reductions after pooling can differ from averages of percentage reductions. This file also gives the largest change in the difference between two forecast scores across choices of assignment weights.
* With `tables/early.csv` the program compares a change in weights with a change in the training data. The proportion of dates assigned to 16:30 increases to 1,132 of 1,612 in England and 1,344 of 1,920 in Portugal. The reweighted comparison uses those exact proportions. `early_comparisons.csv` gives the percentage reduction in CRPS from the 16:30 forecast to the midnight update. The final column subtracts the reduction on reused dates from the reduction on withheld dates. `early_allocations.csv` gives results by seed, and `early_scores.csv` and `early_fits.csv` give scores for the four issue times. Both schedules include three random assignments.

The first part of each model name specifies the input positions. In `issue`, the history ends at the final input position. In `target`, each reading keeps its position relative to the start of the target day and the model receives missing values for the gap before midnight. The second part specifies the output positions. In `lead`, the first output refers to the first half hour after issue. In `clock`, it always refers to the first half hour of the target day. Each model receives the same 336, 337, 343 or 351 readings at 16:30, 17:00, 20:00 or 00:00, respectively. All four models predict the same 48 target readings.

## Refit the public models

Use the [parent instructions](../README.md) to create the training environment. The two inputs are [ElectricityLoadDiagrams20112014](https://doi.org/10.24432/C58C86) and [Chronos-Bolt Tiny](https://huggingface.co/amazon/chronos-bolt-tiny/tree/b2a474ce261ca45f27a2113e01fc731cf34f9095). The first command below can download missing inputs. All subsequent commands work offline.

```bash
nice -n 15 python -B inputs.py --download --only uci bolt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
nice -n 15 env CUDA_VISIBLE_DEVICES=0 python -B issue_times/fit.py --schedule balanced --device cuda
nice -n 15 env CUDA_VISIBLE_DEVICES=0 python -B issue_times/fit.py --schedule early --device cuda
nice -n 15 env CUDA_VISIBLE_DEVICES="" python -B issue_times/reproduce.py --public-runs
```

The balanced schedule fits 48 models for Portugal. The early schedule fits 24. Both commands also support `--device cpu` with `CUDA_VISIBLE_DEVICES=""`. GPU training uses bfloat16 under automatic mixed precision. CPU training uses single precision. The selected hardware, numerical precision and software versions can change the results. To reproduce only the balanced study omit the early fit and add `--balanced-only` to the final command.

The public sample contains 480 groups of four dates from 80 customers. Within a customer and weekday we join consecutive complete pairs from `forward.ordered` and omit any remaining single pair. The sets of observations for dates within a customer do not overlap. The later evaluation uses 27,760 customer days. The fit for each fold withholds entire groups. For balanced training, an independent random permutation assigns one date in each group to each time. For the early majority, we assign all four dates to 16:30 for a random 60% of the groups within each fold and keep the original permutation for the others. All dates in either comparison contribute exactly once per training pass when included.

The public fits write fold averages under `outputs/issue_times/bolt/` or `outputs/issue_times/early/`. The public summaries go in `outputs/issue_times/public/` and leave the supplied tables unchanged. `collect.py` is only for assembling aggregate tables from complete runs in **both** panels. Processing the English panel requires separate authorisation under the [SENSE access terms](https://www.sdr-sense.org.uk/faqs).

The comparison of two forecasts for targets assigned to 17:00 or 20:00 appears in Table 10. See the [reproduction instructions](../README.md) for the calculation of the intervals.
