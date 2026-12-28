# How the position of a reading affects comparisons between forecasts

Consider four forecasts of electricity imports at 08:00 tomorrow. The first uses observations through 16:30 today and the last uses observations through midnight. All four include the reading at noon today. In a model that counts back from the issue time, noon moves to a different position in each input. A model that counts back from midnight keeps noon in the same position. The model can also predict 08:00 at the same output position every time. We tested both changes separately and together in Chronos-Bolt Tiny.

## How far does the benefit of reusing a date extend?

![Decrease in scaled CRPS at each combination of training and evaluation times](issue_times.png)

**Figure 1.** Each row groups dates by the issue time assigned during training. Each column gives the issue time at evaluation. The cells show how much lower the continuous ranked probability score (CRPS) was when we included a block of dates in training. Each value is the score with the block withheld minus the score with the block included. Higher values indicate a larger benefit from reusing those dates. The left panels use the usual forecast lead and the right panels align both observations and predictions with the target day. Each panel averages three random assignments after 16 passes. [Figure PDF](issue_times.pdf) · [Scores for all four models](bolt_cells.csv)

Consider the dates assigned to 16:30 in SENSE. With conventional indexing, reuse reduced the score by 3.43 points at 16:30, 2.52 points at 17:00 and 1.15 points at midnight. With both inputs and outputs aligned to the target day, the corresponding reductions were 3.06, 3.03 and 2.03 points. The advantage of seeing the date extended to forecasts at other issue times even though no other forecast for that date entered training.

We measured how much more a forecast benefited at the assigned issue time than at the other three times. This difference is the mean of the four diagonal entries in Figure 1 minus the mean of the twelve other entries. It can fall if the benefit at the assigned time declines or if more of that benefit extends to other times. The final column measures accuracy on later dates. All columns use scaled CRPS, for which a change of one point corresponds to 1% of historical mean imports.

| Data | Input positions | Output positions | At assigned time | At other times | Difference | Later CRPS |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| SENSE | Relative to issue | Lead | 3.120 | 1.225 | 1.895 | 10.389 |
| SENSE | Relative to issue | Time of day | 2.904 | 1.388 | 1.516 | 10.955 |
| SENSE | Relative to midnight | Lead | 2.730 | 1.526 | 1.204 | 10.871 |
| SENSE | Relative to midnight | Time of day | 2.919 | 2.508 | 0.411 | 10.289 |
| Portugal | Relative to issue | Lead | 2.884 | 1.361 | 1.523 | 8.741 |
| Portugal | Relative to issue | Time of day | 2.735 | 1.590 | 1.145 | 9.389 |
| Portugal | Relative to midnight | Lead | 2.478 | 1.366 | 1.112 | 9.247 |
| Portugal | Relative to midnight | Time of day | 2.655 | 2.362 | 0.292 | 8.647 |

Changing both positions reduced the difference by 78.3% on SENSE and 80.8% in Portugal. The reductions across the three assignments ranged from 71.7% to 86.5% and from 78.2% to 84.4%, respectively. The same direction held at one and four passes. The large change arose mainly because other issue times benefited more. At 16 passes the extra advantage of the assigned time fell by 1.484 points in SENSE. Of these, 1.283 points came from the increase at other times. Later CRPS fell by 0.96% in SENSE and 1.08% in Portugal. It rose in one of the three Portuguese repetitions. Aligning only one of the two sets of positions worsened later scores in both panels.

## What would we conclude about a midnight update?

The same forecasts can give different estimates of the value of waiting. We compare CRPS at 16:30 with CRPS at midnight. A positive reduction favours the update. Each row of the previous matrix represents a quarter of the sample. We also ask what the comparison would show if the dates assigned to 16:30 contributed 70% of the evaluation weight and each other group contributed 10%. We keep all fitted parameters fixed. [The derivation](../theory/STABILITY.md) explains why the calculation is exact for a change in evaluation weights and why a change to the actual training mix needs new fits.

| Data | Positions | Weight on 16:30 | CRPS reduction on reused dates | With those dates withheld | Difference in percentage points |
| --- | --- | ---: | ---: | ---: | ---: |
| SENSE | Forecast lead | 25% | 0.36% | 6.94% | 6.57 |
| SENSE | Time of day | 25% | 3.14% | 8.72% | 5.58 |
| SENSE | Forecast lead | 70% | −13.09% | 5.96% | 19.05 |
| SENSE | Time of day | 70% | −1.00% | 7.74% | 8.73 |
| Portugal | Forecast lead | 25% | −3.05% | 4.45% | 7.50 |
| Portugal | Time of day | 25% | 0.97% | 3.64% | 2.67 |
| Portugal | Forecast lead | 70% | −17.80% | 3.51% | 21.32 |
| Portugal | Time of day | 70% | −2.34% | 4.49% | 6.83 |

When dates assigned to 16:30 contribute 70% of the weight, the two representations both favour 16:30 over midnight on reused dates. Withholding the dates favours midnight in both datasets. Aligning the positions reduces the size of the discrepancy, but it does not justify evaluation on training dates.

## What changes if we retrain the model?

In a second experiment we assigned all four dates to 16:30 in a random 60% of the blocks within each fold. Allocation stayed balanced in the other blocks. Rounding gave an early share of 70.22% in SENSE and 70.00% in Portugal. The other three times occurred equally often. The groups of dates, folds, batch order and starting weights stayed the same within each comparison. We compared the forecast at 16:30 with the midnight update. The estimates below first average scores across the three assignments and then calculate the percentage reduction in CRPS.

| Panel | Positions relative to | Reused (%) | Withheld (%) | Later (%) | Difference after retraining (points) | Difference after reweighting (points) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SENSE | Issue time | −13.70 | 3.13 | 4.04 | 16.83 | 19.12 |
| SENSE | Midnight | −0.88 | 6.98 | 6.78 | 7.87 | 8.75 |
| Portugal | Issue time | −18.67 | 1.06 | 0.40 | 19.73 | 21.32 |
| Portugal | Midnight | −2.13 | 3.49 | 3.36 | 5.62 | 6.83 |

Positive reductions favour midnight. The difference is the reduction on withheld dates minus the reduction on reused dates. For the last column we kept the balanced models fixed and weighted the assignment groups by the exact frequencies in the new experiment for both reused and withheld dates.

We also refitted the models with about 70% of forecasts issued at 16:30. When the input and output positions were fixed relative to midnight, the difference between the estimates of the update benefit on withheld and reused dates fell from 16.8 to 7.9 percentage points in SENSE and from 19.7 to 5.6 in Portugal. In both panels, the pooled scores still favoured 16:30 on reused dates and midnight on withheld dates. In the separate two-time experiment we varied the history length and issue time across passes. Both evaluations then favoured midnight.

All 144 primary fits used the same precision on GPU 0. Where separate CPU results exist, they serve as a check on sensitivity to numerical precision and do not enter these averages.

[Mean comparisons](early_comparisons.csv) · [Results by random assignment](early_allocations.csv) · [All four times](early_scores.csv) · [All fits](early_fits.csv)

## Experimental design

We used the [same four issue times and matched groups](../theory/README.md) as in the linear model. The SENSE training sample contains 1,612 days across 72 sites. The [Portuguese sample](https://doi.org/10.24432/C58C86) contains 1,920 days across 80 customers. We grouped four dates from the same series and weekday, then assigned each of the four issue times once within the group by random permutation. We used the same date assignments, batches, random seeds and initial weights for each choice of positions. All four forecasts use the 336 half hours available at 16:30 plus 0, 1, 7 or 15 further readings. All predict the same 48 half hours.

We split whole groups into four folds. Each of four fits excludes one fold. For every date we compare the mean score of the three fits that included it with the score of the fit that excluded it. Each fit therefore uses approximately three quarters of the training sample. This contrast includes changes to the other groups in the training data. It cannot isolate the effect of deleting one example. We repeated the allocation, fold assignment and optimisation with three seeds, for a total of 96 fits. Scores on later dates use 19,950 days across 77 SENSE sites and 27,760 days across 80 customers in Portugal. We average scores across individual fits. We never pool forecasts from multiple fits before scoring. The three repetitions quantify sensitivity on these panels. They provide no confidence interval across new datasets.

**Inputs.** Each history occupies 351 positions. With observations indexed by issue time, the last observation is at position 351. Unused positions precede the history. With observations indexed by the target day, the first observation is at position one. Missing positions follow the last available observation and end at midnight. The mask in Chronos-Bolt excludes the unavailable readings. In both cases the observed numbers and the order in which they occur are identical. We checked that changing every reading after the issue time leaves the inputs unchanged.

**Outputs.** The conventional model reads the 48 predictions that begin 15, 14, 8 or 0 positions after the first output. When predictions align to the target day, we use the first 48 outputs in all four cases. Changing either the input or output positions alone shifts the relation that the original checkpoint learned between the two. The comparison therefore includes the extent to which its parameters adapt during continued training.

**Training and scoring.** We updated all 8,652,672 parameters with AdamW at a learning rate of 0.0001 for 16 passes in batches of 128, with gradient norm at most one. The loss is twice the pinball loss averaged over the nine deciles and the 48 targets, divided by the standard deviation of the initial 336 readings with a floor of 0.0001. At evaluation we sorted the deciles and computed CRPS for the discrete distribution with mass 0.15 on each outer decile and 0.10 on each other decile. We averaged across the 48 targets, divided by the fixed historical mean for the series and multiplied by 100. The balanced experiment used bfloat16 for model operations with full precision for the loss and score. We evaluated all configurations at one, four and sixteen passes. The later dates were scored at sixteen passes.

## Reproduction

[The 96 balanced fits](bolt/) contain only aggregate scores. [Comparisons by assignment](bolt_rates.csv), [means](bolt_means.csv), [scores by training and evaluation time](bolt_cells.csv), [rankings](bolt_choices.csv) and [weighted estimates](bolt_effects.csv) describe the same experiments. The ranking file records decisions separately by assignment. The weighted estimates compare means over assignments before taking ratios. All results are exploratory.

The [code](../../../../../code/scripts/icml_comparison/followup/alignment/) uses the project environment, the existing SENSE and Portugal panels and [Chronos-Bolt Tiny](https://huggingface.co/amazon/chronos-bolt-tiny) at `/tmp/sense-icml27-bolt` (weight file SHA-256 `75068728d376d2bec670379eeef4bfb4d24c0cfe24d957451f8d19b447030a32`). Run the following from the project root. The GPU runs require a free GPU 0.

~~~bash
set -eu
S=code/scripts/icml_comparison/followup/alignment
export CUDA_VISIBLE_DEVICES='' CUDA_DEVICE_ORDER=PCI_BUS_ID OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
test "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 50
nice -n 15 env CUDA_VISIBLE_DEVICES=0 .venv/bin/python -B "$S/bolt.py"
nice -n 15 .venv/bin/python -B "$S/bolt_summary.py"
nice -n 15 .venv/bin/python -B "$S/bolt_figure.py"
nice -n 15 .venv/bin/python -B -m pytest -q -p no:cacheprovider "$S/test_positions.py"
test "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 50
nice -n 15 env CUDA_VISIBLE_DEVICES=0 .venv/bin/python -B "$S/early.py" --match-balanced
nice -n 15 .venv/bin/python -B "$S/early_summary.py"
~~~
