# Comparing issue times after up to 16 exposures to the same dates

The fivefold experiment tests whether the estimated benefit of a midnight forecast update changes when an earlier training period includes the evaluation dates. It uses the same dates, assignment vectors and division into folds as the comparison with 70% earlier forecasts in the main study. For the public data, model weights and Python environment, see the README in the replication directory.

## Run the local experiment

Use the code/scripts/icml_comparison/recall directory as the working directory. The local loader reads the existing electricity panels and assignment vectors. The five tests use synthetic observations on CPU. The 40 fits across both panels require a CUDA device with bfloat16 support. The script sets the PyTorch allocator limit to 7 GiB. The script saves each completed fit in a file with the suffix `_16.npz` and skips these files when it resumes. Each fit records five sets of predictions during one training run. When a run resumes, the script verifies saved signs, training masks and scores before it skips a completed fit. The five checkpoints within one fit are dependent.

```bash
export CUDA_VISIBLE_DEVICES=0
python -m pytest -q vary_fold_test.py
python vary_fold.py
python vary_fold_scores.py
python vary_fold_verify.py
```

The scores are written to `results/experiments/icml_comparison/recall/vary_fold.csv` from the project root. The table `results/papers/icml_forecast_audit/replication/tables/vary_fold.csv` contains the reference results for Portugal (`uci`) and aggregates for the restricted English panel. No clinical observations, identifiers, fitted models or individual scores are included.

The verification script reconstructs each comparison from the date scores and recomputes the 14-day and 28-day intervals. If the output directory also contains the earlier fits through four passes, run `python vary_fold_verify.py --check-short` to check that all scores, fold assignments and task assignments from the three original schedules agree exactly. The fourth schedule, `variable_alone`, was added with the extension to 16 passes. Results across different hardware and libraries can differ.

Use `python vary_fold_verify.py --exposures` to reconstruct how often the variable examples matched the evaluation inputs. Each date enters training in four fits, so it contributes four times to this count. Within a fit, count each date once if any pass used its assigned endpoint (16:30 or midnight), and separately if a pass also used the entire evaluation history. The first count concerns the issue time alone. The second requires both the same start and the same end of the history.

## Dates and issue times

The analysis uses 1,200 pairs of days in Portugal and 993 in England. Each pair contains two complete records from the same series. Their target days are 14 days apart. Each of five fits withholds one group of pairs and trains on the remaining four groups. In Portugal, each fit trains on 960 pairs. In England, the five fits train on 794, 794, 794, 795 and 795 pairs.

For each fit the supplied random signs assign one day per training pair to the earlier forecast and the other to the later forecast. A random 40% of training pairs, rounded to the nearest pair, receives the earlier forecast on both days. The sign still indicates the order of those two dates. Thus the share of earlier forecasts on the audit dates is 70% up to rounding. These choices stay fixed between passes.

Each complete record has 399 half hours. The last 48 readings are always the target. For a variable training example, draw an initial history length uniformly from 96 to 336 readings. This history ends 15 half hours before the target begins. Add further observed readings until the gap is 8 to 15 half hours for the earlier forecast or 0 to 7 for the later forecast. Sample these integer gaps uniformly within each range. For a fixed example, keep the full 336 readings and use gaps of 15 and zero, respectively. All evaluations use the fixed forecasts at 16:30 and midnight.

## Four schedules

| Schedule | Audit examples | Earlier historical windows |
| --- | --- | --- |
| `variable` | Redraw history length and issue time within the assigned range on every pass | Nine per audit example, with variable history and issue time |
| `fixed` | Fixed history and issue time | The same historical windows, gaps and lengths as in the variable schedule |
| `undiluted` | The same fixed examples in the same relative order | None |
| `variable_alone` | The same variable examples in the same relative order | None |

For the first two schedules, draw complete historical windows uniformly with replacement on every pass. Eligible windows end before the first possible observation in any audit history, including withheld histories. Their target can start at any half hour. There are 1,274,160 eligible windows across 80 customers in Portugal and 1,532,364 across 77 sites in England. Keep the share of earlier forecasts at exactly 70% across the whole training stream by adjusting the number of earlier forecasts among the background windows for rounding on the audit dates.

Each pass includes one exposure to every training date. The first two schedules therefore use 19,200 examples per pass in Portugal and 15,880 or 15,900 in England. The last two use 1,920 in Portugal and 1,588 or 1,590 in England. The model starts from the same pretrained weights in each fit. Matched schedules use the same optimiser seed. Within each pair of schedules that share the same historical data, the order of the examples in the minibatches also matches. All schedules use AdamW with learning rate 0.0001, a maximum gradient norm of one, and batches of up to 64 pairs. Scale each date loss by the inverse of the population standard deviation of the initial history with a floor of 0.0001. This divisor stays fixed under a change in issue time for a given history.

All four schedules use the same divisor rule. The main training share experiment scales each loss by the variation in the full supplied context. Its scores may differ from this control. Adding earlier records increases the number of updates per pass and changes which records occur together in minibatches. Comparing fixed and variable examples at either level of historical data varies both history and issue time. It measures transfer to the two evaluation times and cannot separate the effects of history and issue time.

## Interpretation of the table

After 1, 2, 4, 8 and 16 passes, evaluate both issue times on all audit dates in each fit. For each date and issue time, average CRPS over the four fits in which that date entered training. The remaining fit supplies the withheld score. The four series of date scores are `reused_early`, `reused_midnight`, `withheld_early` and `withheld_midnight`. Their means are in scaled CRPS units, as percentages of historical series means.

For each status, compute the percentage reduction in mean CRPS from 16:30 to midnight. The column `distortion` gives the withheld reduction minus the reused reduction, in percentage points. For example, `fixed_minus_variable` gives the difference between the two schedules in each column, with the fixed schedule first. The interaction compares how much distortion changes between fixed and variable audit examples, first without historical records and then with historical records. The column `positive_series` counts series with a positive value of the corresponding distortion, difference or interaction.

| Table row | Quantity in the distortion column |
| --- | --- |
| `fixed_minus_variable` | Fixed minus variable with historical records |
| `undiluted_minus_variable_alone` | Fixed minus variable without historical records |
| `undiluted_minus_fixed` | Without minus with historical records for fixed examples |
| `variable_alone_minus_variable` | Without minus with historical records for variable examples |
| `undiluted_minus_variable` | Fixed without historical records minus variable with historical records |
| `interaction` | Fixed minus variable without historical records, less the corresponding difference with historical records |

A positive interaction means that changing from fixed to variable inputs reduces distortion more when the historical records are absent. All rows use the same dates. Each difference in relative score reduction and each interaction is measured in percentage points.

For uncertainty, apply the same weights across all schedules, issue times and training statuses. Draw independent mean-one exponential weights for groups of series and blocks of calendar days. The groups are customers in Portugal and trusts in England. The product gives the weight for each series and date. Compute each difference separately in each of 3,999 draws. The suffixes `14_lo` and `14_hi` denote the 2.5th and 97.5th percentiles with 14-day blocks. The corresponding `28` columns use 28-day blocks. These intervals describe variation among groups and dates conditional on the fitted models.


## Sensitivity to individual groups

At 16 passes the script also writes `vary_fold_leaveout.csv`. Omit one NHS trust in England or one customer in Portugal at a time from the evaluation of all four schedules. Each omission removes all dates for the group on both sides of the comparison. Recompute the percentage reduction in CRPS from the remaining observations before calculating the distortion and each paired difference. The models stay fixed.

The table reports the estimate from all groups (`distortion`), the range after omitting groups individually (`minimum` and `maximum`), the number of positive estimates among the omissions (`positive`) and the largest absolute deviation from the estimate on all groups (`max_abs_change`). The range summarises sensitivity to the groups included in the comparison. It has no confidence level.
