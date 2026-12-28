# Chronos-Bolt Tiny at two issue times

Table 29 and Appendix I.2 report these two checks. They use the existing 993 SENSE pairs and 1,200 Portuguese pairs. Both compare forecasts at 16:30 and midnight of the same 48 half hours. About 70% of training forecasts use 16:30.

A positive percentage means that the midnight forecast reduced the continuous ranked probability score (CRPS). The gap equals the percentage reduction on dates held out minus that on training dates. The last column gives the mean scaled CRPS at the two issue times on dates held out. The 95% intervals use 3,999 common draws of weights for trusts or customers and 14-day periods. They condition on the fitted models and the selected checkpoints. They do not measure variation across training runs.

The main comparison now tests a model adapted exclusively for 16:30 with validation at the documented rate. See [the results](replication/tables/origins.csv) and [differences by schedule](replication/tables/origin_contrast.csv). The [chronological replays](replication/tables/later_scores.csv) include these earlier 70% comparisons. Those replays check the same-date scores before reporting later accuracy.

## Choosing the epoch on separate dates

| Dataset and fit | Training (%) | Held out (%) | Gap (points) | Held out CRPS |
| --- | ---: | ---: | ---: | ---: |
| SENSE, validation | 3.7 [1.8, 5.9] | 5.5 [3.0, 8.8] | 1.8 [-0.3, 4.5] | 9.99 |
| SENSE, epoch 16 | -4.8 [-7.9, -2.1] | 5.4 [1.7, 10.2] | 10.2 [6.4, 15.6] | 10.50 |
| Portugal, validation | 0.1 [-3.2, 2.7] | 4.0 [0.8, 8.1] | 3.9 [0.7, 8.3] | 7.84 |
| Portugal, epoch 16 | -7.6 [-13.8, -3.6] | 4.1 [0.1, 8.7] | 11.7 [6.6, 20.2] | 8.06 |

Each fit used three of the original five groups for training. We used the next group after the test group, in cyclic order, for validation. Across the five fits we averaged three training scores for each pair and compared them with its single test score. We excluded validation scores from both sides of the comparison. The rule selected the lowest validation CRPS averaged across issue times, with the first minimum preferred. It stopped after two epochs without improvement or at epoch 16. The selected epochs in fold order were 4, 4, 4, 4, 2 for SENSE and 2, 6, 6, 1, 5 for Portugal.

We continued each fit to epoch 16 to measure the difference on the same training trajectory. Both checkpoints used the original learning rate of 0.0001, fixed inputs, 64 pairs per batch and the original scaled quantile loss. The matched epoch 16 estimates differ from Figure 3c because fewer pairs entered each fit.

In SENSE, both estimates favoured midnight at the selected epochs. In Portugal the estimate on training dates was close to zero and its interval included both signs. The point estimates gave the same ranking after selection in both datasets, although the gap in Portugal remained positive. The average of the two scores on dates held out was lower at the selected checkpoints in both datasets.

## Using the documented training schedule

| Dataset and fit | Training (%) | Held out (%) | Gap (points) | Held out CRPS |
| --- | ---: | ---: | ---: | ---: |
| SENSE | 3.5 [1.3, 6.1] | 6.2 [3.9, 9.0] | 2.7 [1.3, 4.5] | 9.85 |
| Portugal | 0.6 [-4.4, 4.0] | 5.7 [1.6, 11.9] | 5.1 [1.9, 11.2] | 7.72 |

With this schedule the point estimates favoured midnight in both evaluations, although the interval on training dates in Portugal included zero. In both datasets training dates understated the benefit of the extra observations. The gap was 2.7 points in SENSE and 5.1 points in Portugal. Both intervals for the gap excluded zero.

We used the [AutoGluon fine-tuning settings for Chronos-Bolt](https://auto.gluon.ai/dev/_modules/autogluon/timeseries/models/chronos/model.html) for the initial learning rate (0.00001), linear decay, no warm-up, AdamW, 1,000 updates and 32 examples per update. We retained the original groups and assigned issue times for each pair. The training sample comprised four groups and the test sample one. We drew 32,000 assigned records with replacement per fit. The realised share of early forecasts ranged from 69.43% to 70.57%.

The model used 336 or 351 readings, with the same 48 targets at leads 16–63 or 1–48. We used single precision and masked unused target positions before computing the quantile loss. We checked the masked loss against the native loss on the first batch of each fit. This comparison uses the documented optimiser and schedule within the experiment. A standard AutoGluon run on continuous series would also choose forecast origins. Several training choices differ from the original experiment, so these results do not isolate the learning rate.

## Reproduction

From the repository root, the two modes of the script are `--mode stop` and `--mode default`. Each accepts `--source sense` or `--source uci`. A new run requires the original data and assignments. To check the saved aggregates without new fits, run `python code/scripts/icml_comparison/recall/bolt_check_summary.py`.

The [training script](../../../code/scripts/icml_comparison/recall/bolt_checks.py) reads the original five groups and assignments. The [summary script](../../../code/scripts/icml_comparison/recall/bolt_check_summary.py) verifies the sample counts, realised shares and score calculations. The local [aggregate results](../../experiments/icml_comparison/recall/) have names that start with bolt_sense or bolt_uci. No weights, individual scores or forecasts were saved for these checks.
