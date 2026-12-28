# Can average forecast accuracy explain the gap between two evaluations?

The relevant comparison is what a developer can predict before choosing how often to train at each issue time. With one balanced Chronos-Bolt fit, the four mean scores in Section 3 predicted the gap with a mean absolute error of **1.46 percentage points**. The simpler rule based on average accuracy gave **2.60 points**. The difference narrowed when we allowed the simpler rule to use five balanced fits. These results come from a retrospective analysis of saved scores.

## What the two calculations use

Let s be the training share of the first setting (16:30 or a short history). Let T and H be the mean CRPS across both settings on training dates and dates held out, respectively. Define the percentage reduction in average CRPS as R = 100(1 − T/H). The proposed rule predicts the gap with k(2s − 1)R. A positive gap means the training dates understate the gain from the second setting.

The rule needs H. A log of training loss alone cannot supply it. If both scores by setting are already available on dates held out for the proposed schedule, the developer can measure the gap directly. If only their mean is available, the difference between settings is unknown. For example, suppose both training scores are 9. Held-out scores of 11 and 9 imply a gap of +18.2 points, whereas 9 and 11 imply −22.2 points. Both cases give R = 10% at the same share.

For each calculation we estimated k by least squares through the origin on Portugal and applied it to SENSE, then reversed the roles. We used one coefficient per source dataset across all its relevant shares and epochs. The prediction in Section 3 uses the four mean scores for the two settings evaluated within both assignment groups. It uses no coefficient from another dataset.

## How well does the rule describe completed experiments?

We reconstructed the four training and held-out scores for all 90 comparisons in Figure 3. We then used R from each completed schedule. Table 1 gives mean absolute errors in percentage points. The last column therefore describes an association after the refits.

| Table 1. Comparisons | Count | Predict zero | Four means from a balanced fit | Rule using the completed schedule |
|---|---:|---:|---:|---:|
| All | 90 | 3.69 | 1.18 | 1.21 |
| Unequal shares | 70 | 4.43 | 1.21 | 1.24 |
| 70% share | 40 | 3.39 | 0.77 | 0.97 |
| Unequal shares at epoch 16 | 14 | 10.02 | 2.21 | 2.35 |
| Chronos-Bolt issue time at epoch 16, unequal shares | 8 | 12.46 | 3.03 | 2.97 |

Both calculations predict zero at equal shares. The other 70 estimates comprise 14 comparisons at five checkpoints each. The two datasets gave similar overall coefficients (0.88 in SENSE and 0.91 in Portugal). Separate descriptive estimates varied by epoch (0.57 at epoch 1 and 1.01 at epoch 16) and comparison (0.71–0.73 for Chronos-2 issue time, 0.92 for Chronos-Bolt issue time and 1.17 for Chronos-Bolt history length). The evidence does not establish a universal conversion factor. At epoch 16 the simpler rule was slightly closer on the eight Chronos-Bolt issue time comparisons.

## What can one fit predict before the training share changes?

For Chronos-Bolt we have five saved fits with equal shares, each trained on four fifths of the pairs. For each fit we calculated the four means from its training pairs. The simpler rule used the mean CRPS on those pairs and on the remaining fifth. We predicted the gap at each unequal share and compared both predictions with the same fivefold estimate for that share. We took absolute errors before averaging across splits. Chronos-2 lacks these balanced splits.

| Table 2. Matched comparisons | Distinct comparisons | Four means | Rule using one balanced split |
|---|---:|---:|---:|
| SENSE | 25 | 1.36 | 2.04 |
| Portugal | 25 | 1.57 | 3.16 |
| Both datasets | 50 | 1.46 | 2.60 |
| Both datasets at epoch 16 | 10 | 2.55 | 4.18 |

The four means gave lower error in 41 of 50 comparisons after averaging over splits. The overall reduction was 44%. Those 50 comparisons share ten training configurations, two datasets and five checkpoints. We do not interpret them as independent replications. The errors concern prediction of a change in relative accuracy. They say nothing about a 44% reduction in electricity forecast error.

Pooling the five balanced splits before calculating R reduced the error of the rule to 1.55 points. The original prediction from one balanced fit on all available pairs gave 1.47 on the same 50 comparisons. This suggests that part of the one-split difference comes from comparing groups of dates that differ in difficulty. On the 40 issue time comparisons we also divided the training to held-out score ratio by its value before fine-tuning. With coefficients recalculated for issue time only, this adjustment increased error from 2.80 to 3.34 points. The four means gave 1.60.

**Recommendation.** If the paper needs a stronger comparison, add Table 2 and the five-split result to Appendix E. The narrower inference is that one randomised fit can estimate sensitivity to the training mix more precisely than the average score difference from a single split in these experiments. For a schedule already chosen, evaluate the settings directly on dates excluded from training.

## Priorities for further research

1. **Covariate selection.** This would broaden the question from when to forecast to which inputs are useful. Compare an issued temperature forecast, a realistic temperature trajectory assigned independently of the outcome, and a masked temperature channel. Match the input layout, lead, scaling and model capacity. Keep the assigned noise fixed across epochs and compare reuse with a fresh draw at evaluation. A gain that disappears when the random trajectory is redrawn would distinguish sensitivity to a specific input from an advantage of supplying any channel. An equal share alone can conceal a preference, so compare the two assignment groups separately and check the ranking at an unequal share. A null result would apply to this control and training schedule.
2. **Patch alignment.** The local Chronos-Bolt Tiny checkpoint uses patches of 16 with stride 16 and pads on the left. I passed a sequence of 336 distinct readings through the installed patch function. Trimming 0–15 observations from the start left all retained readings in their original positions relative to the right edge. Appending 1, 8, 15 or 17 steps changed the within-patch index of every original reading. Appending 16 or 32 preserved that index for all 336. To isolate alignment, vary the number of masked positions at the right edge of a fixed tensor while preserving observations, issue time and output positions. A rebound at 16 in an issue time sweep alone could also reflect a change in available information, normalisation or distance to the target.
3. **Target perturbations.** First establish the link between the response to a perturbation and a difference in CRPS. A local derivative alone need not measure the effect of withholding a record. A failed approximation would not establish a mechanism for memorisation.
4. **Interpolation and pretraining.** The fivefold scripts saved score arrays. I found no matching fine-tuned weights in the experiment directory, so weight interpolation would require new fits. Controlled pretraining would answer a separate question about how exposure affects benchmark comparisons.

No new forecast models were trained for this analysis. The manuscript and submission archives are unchanged.

## Reproduction

The [calculation](../../../code/scripts/icml_comparison/recall/share_rule.py) reads the original fivefold scores locally and checks them against the paper. The [verification script](../../../code/scripts/icml_comparison/recall/share_rule_check.py) checks the predictions and patch alignment. The [outputs](../../experiments/icml_comparison/recall/share_rule/) contain aggregate results only. The files [all.csv](../../experiments/icml_comparison/recall/share_rule/all.csv), [bolt.csv](../../experiments/icml_comparison/recall/share_rule/bolt.csv) and [subgroups.csv](../../experiments/icml_comparison/recall/share_rule/subgroups.csv) give the main comparisons. The columns Psingle and single50 in [single.csv](../../experiments/icml_comparison/recall/share_rule/single.csv) contain the two predictions for each balanced split. The adjusted comparison is in [adjusted.csv](../../experiments/icml_comparison/recall/share_rule/adjusted.csv).
