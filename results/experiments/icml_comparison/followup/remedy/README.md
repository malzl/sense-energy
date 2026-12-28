# Varying the forecast inputs during training

**The case for varying inputs is stronger for the validity of the comparison than for forecast accuracy.** The 70% experiment shows that random variation reduces the discrepancy between training and withheld dates. At the same number of updates this change reduced withheld CRPS by just 0.59% in SENSE (95% interval −3.57 to 4.96%) and increased it by 1.50% in Portugal (−3.01 to 6.03%). With nine earlier windows added to both schedules, random variation increased CRPS by 1.19% in SENSE and 2.14% in Portugal. These estimates compare the two issue times with equal weights on the same withheld dates. They do not measure subsequent deployment.

## Alternation and forecast selection

Using the saved Chronos-Bolt Tiny fits, we compare schedules that start with identical assignments and train on identical dates in the same order. The fixed schedule keeps the original task. The alternating schedule reverses the tasks within each pair after every pass. After 16 passes, each task has an equal share of examples in both schedules.

| Reduction in CRPS on later dates (%) | SENSE | Portugal |
| --- | ---: | ---: |
| 16:30, original allocation | 4.55 [3.26, 5.98] | 4.50 [2.47, 7.71] |
| Midnight, original allocation | 0.13 [−1.59, 1.20] | 2.24 [0.86, 4.17] |
| Both times, original allocation | 2.47 [1.14, 3.49] | 3.41 [1.99, 5.42] |
| Both times, second allocation | 2.78 [1.88, 3.77] | 3.52 [1.40, 6.04] |
| One fit selected for both times | 1.28 [0.33, 4.03] | 3.80 [0.89, 5.30] |
| Fit selected separately at each time | 0.53 [−0.26, 2.13] | 0.32 [−0.69, 3.44] |

The first four rows cover 19,950 SENSE and 27,760 Portuguese days across sites and customers. The last two use the first calendar quarter of that period for selection, omit the day immediately before the scoring period, and score the remaining 14,995 and 20,720 days. We allow 0, 4, 16 or 64 passes. The fixed schedules include both 50% allocations and 10% and 90% early training. Alternation has two starts and 50% early training. Restricting the fixed schedules to 50% increases the last Portuguese estimate to 1.58%. When selecting separately either approach can deploy two sets of parameters.

The estimates use pooled CRPS normalised by series, averaged over both issue times where indicated. The brackets report the 2.5th and 97.5th percentiles over 3,999 paired draws of exponential weights for trusts or customers and 14-day periods. For the last two rows each draw repeats selection on its weighted validation sample. The intervals condition on available fits. The dates have been used in previous work and this is a retrospective assessment.

## Independent comparison

We trained a small network from scratch under four schedules for each of three seeds. A fixed assignment, alternation after each pass, alternation after two passes and a fresh random assignment all use one example per target per pass and equal totals for each task. Initial weights, first assignments, training pairs and order of examples match within seed. The network has one hidden layer with 128 rectified linear units. It predicts nine deciles for each of 48 steps. Both tasks use a common mean and scale from the first 336 readings, and the update also sees the next 15. We minimise mean quantile loss with AdamW and evaluate the same nine-point CRPS as in the paper.

The electricity experiments use the same pairs and later cases as the chronological study. The third panel uses cached 2025 NOAA hourly temperatures. We train on 402 station dates through day index 234 and evaluate on 1,003 later station dates from day 253. The two tasks predict 48 hours after a gap of 15 or zero hours. We select among 4, 16 and 64 passes on the first quarter of later calendar time, leaving a gap of one day for electricity and two for temperature. For each training schedule we average the scores of three fits before computing the percentage reduction.

| Reduction relative to fixed assignments (%) | SENSE | Portugal | NOAA |
| --- | ---: | ---: | ---: |
| Alternate each pass | −0.52 | 0.68 | −0.06 |
| Alternate every two passes | 0.10 | 0.65 | 0.31 |
| Redraw each pass | −0.19 | 0.83 | 0.58 |

The small network gives no consistent improvement across panels. The NOAA results come from one year and few training examples. They provide a check on generalisation across tasks.

## Exposure and learning rate

At 70% early training, we estimated the distortion from fivefold fits after 1, 2, 4, 8 and 16 passes. For each of two panels we used the other to estimate a single slope through zero. The outcome is the percentage point difference in the benefit of updating between withheld and reused dates. A second comparison transfers the measured distortion from the other panel with the same model, rate and pass count. The prediction from a balanced fit instead uses an additional local fit with equal exposure to both tasks.

| Mean absolute error in percentage points | Chronos-2 | Chronos-2 and Chronos-Bolt Tiny |
| --- | ---: | ---: |
| Zero distortion | 2.73 | 3.45 |
| Passes | 1.63 | 1.79 |
| Passes × learning rate | 0.66 | 2.39 |
| Same settings on the other panel | 0.70 | 1.34 |
| Prediction from one local balanced fit | 0.55 | 0.76 |

The two Chronos-2 rates are 0.000001 and 0.00001. Chronos-Bolt Tiny uses 0.0001. The nominal rate does not measure parameter movement under AdamW. Model size, architecture and learning rate vary together across families. The 20 and 30 rows in this calculation reuse trajectories, so the results do not establish a general exposure law. At 16 passes, reducing the Chronos-2 rate also lowered withheld error by 5.23% in SENSE and 4.42% in Portugal. This comparison alone does not establish an advantage over stopping earlier.

## Reproduction

Run the following from the project root using the existing local data and fitted scores.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
folder=code/scripts/icml_comparison/followup/remedy
for job in cached sequential selection checks
do
  nice -n 15 .venv/bin/python -B "$folder/$job.py"
done
```

[Chronological comparisons](chronological.csv) and [fivefold comparisons](fivefold.csv) verify the relevant means against the manuscript tables. [Selection](selection.csv) and [repeated selection](selection_draws.csv) contain conditional and reselected intervals, respectively. [Independent models](mlp_summary.csv) summarises the [36 fits](mlp.csv). [Exposure estimates](exposure.csv), [prediction errors](exposure_summary.csv) and [rate comparison](learning_rate.csv) use the matched 70% designs. [Sparse comparisons](sparse.csv) use a separate random split. Only rows with matching initial assignments isolate alternation there. In the score files, a positive reduction favours the alternative. The two fields headed fixed and changed refer to the first and second conditions named on each row.
