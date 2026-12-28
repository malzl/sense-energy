# Comparing issue times after brief exposure to the same dates

The fivefold experiment tests whether the estimated benefit of a midnight forecast update changes when an earlier training period includes the evaluation dates. It uses the same dates, assignment vectors and division into folds as the comparison with 70% earlier forecasts in the main study. The input archive, Chronos-Bolt Tiny weights and Python environment are described in README.md.

## Run the public experiment

Use the replication directory as the working directory. The two tests use synthetic observations on CPU. The 15 Portuguese fits require a CUDA device with bfloat16 support. The script sets the PyTorch allocator limit to 7 GiB. Set a new output directory to start a fresh run. The script skips previously saved fits in that directory.

```bash
export CUDA_VISIBLE_DEVICES=0
export AUDIT_OUTPUTS="$PWD/outputs/vary_fold"
python -m pytest -q vary_fold_test.py
python vary_fold.py
python vary_fold_scores.py
python vary_fold_verify.py
```

The scores are written to `$AUDIT_OUTPUTS/vary_fold.csv`. The table `tables/vary_fold.csv` contains the reference results for Portugal (`uci`) and aggregates for the restricted English panel. No clinical observations, identifiers, fitted models or individual scores are included.

## Dates and issue times

The analysis uses 1,200 pairs of days in Portugal and 993 in England. Each pair contains two complete records from the same series. Their target days are 14 days apart. Each of five fits withholds one group of pairs and trains on the remaining four groups. In Portugal, each fit trains on 960 pairs. In England, the five fits train on 794, 794, 794, 795 and 795 pairs.

For each fit the supplied random signs assign one day per training pair to the earlier forecast and the other to the later forecast. A random 40% of training pairs, rounded to the nearest pair, receives the earlier forecast on both days. The sign still indicates the order of those two dates. Thus the share of earlier forecasts on the audit dates is 70% up to rounding. These choices stay fixed between passes.

Each complete record has 399 half hours. The last 48 readings are always the target. For a variable training example, draw an initial history length uniformly from 96 to 336 readings. This history ends 15 half hours before the target begins. Add further observed readings until the gap is 8 to 15 half hours for the earlier forecast or 0 to 7 for the later forecast. Sample these integer gaps uniformly within each range. For a fixed example, keep the full 336 readings and use gaps of 15 and zero, respectively. All evaluations use the fixed forecasts at 16:30 and midnight.

## Three schedules

| Schedule | Audit examples | Earlier historical windows |
| --- | --- | --- |
| `variable` | Redraw history length and issue time within the assigned range on every pass | Nine per audit example, with variable history and issue time |
| `fixed` | Fixed history and issue time | The same historical windows, gaps and lengths as in the variable schedule |
| `undiluted` | The same fixed examples in the same relative order | None |

For the first two schedules, draw complete historical windows uniformly with replacement on every pass. Eligible windows end before the first possible observation in any audit history, including withheld histories. Their target can start at any half hour. There are 1,274,160 eligible windows across 80 customers in Portugal and 1,532,364 across 77 sites in England. Keep the share of earlier forecasts at exactly 70% across the whole training stream by adjusting the number of earlier forecasts among the background windows for rounding on the audit dates.

Each pass includes one exposure to every training date. The first two schedules therefore use 19,200 examples per pass in Portugal and 15,880 or 15,900 in England. The third uses 1,920 in Portugal and 1,588 or 1,590 in England. The model starts from the same pretrained weights in each fit. Matched schedules use the same optimiser seed. The two schedules with historical windows also match minibatch order. All schedules use AdamW with learning rate 0.0001, a maximum gradient norm of one, and batches of up to 64 pairs. Scale each date loss by the inverse of the population standard deviation of the initial history with a floor of 0.0001. This divisor stays fixed under a change in issue time for a given history.

The undiluted control uses the same divisor rule as the other two schedules. The main training share experiment scales each loss by the variation in the full supplied context. Its scores may differ from this control. Adding earlier records increases the number of updates per pass and changes which records occur together in minibatches. Comparing the two schedules with earlier records varies both history and issue time. It measures transfer to the two evaluation times and cannot separate the effects of history and issue time.

## Interpretation of the table

After one, two and four passes, evaluate both issue times on all audit dates in each fit. For each date and issue time, average CRPS over the four fits in which that date entered training. The remaining fit supplies the withheld score. The four series of date scores are `reused_early`, `reused_midnight`, `withheld_early` and `withheld_midnight`. Their means are in scaled CRPS units, as percentages of historical series means.

For each status, compute the percentage reduction in mean CRPS from 16:30 to midnight. The column `distortion` gives the withheld reduction minus the reused reduction, in percentage points. For example, `fixed_minus_variable` gives the difference between the two schedules in each column, with the fixed schedule first. The column `positive_series` counts series with positive distortion or, in difference rows, a positive difference in distortion.

For uncertainty, apply the same weights across all schedules, issue times and training statuses. Draw independent mean-one exponential weights for groups of series and blocks of calendar days. The groups are customers in Portugal and trusts in England. The product gives the weight for each series and date. Compute each difference separately in each of 3,999 draws. The suffixes `14_lo` and `14_hi` denote the 2.5th and 97.5th percentiles with 14-day blocks. The corresponding `28` columns use 28-day blocks. These intervals describe variation among groups and dates conditional on the fitted models.
