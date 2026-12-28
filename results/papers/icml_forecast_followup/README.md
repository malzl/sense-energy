# The value of a forecast update after fine-tuning

[Read the nine-page research note](review.pdf) or open the [single LaTeX source](review.tex). The main ICML manuscript is unchanged.

## Recommendation for the paper

Keep the opening of the current draft. The practical decision is whether a team should change when it forecasts. The strongest new evidence comes from the model a team could have selected before it considered changing the time.

**Lead with Table 2 on page 3.** A team that has only issued forecasts at 16:30 would plausibly choose its model on accuracy at 16:30. When we did this with Chronos-Bolt Tiny, updating on later dates reduced loss by 0.5% in SENSE and increased it by 0.4% in Portugal. Both intervals include zero. After training for midnight, the combined reductions reached 6.7% and 5.9%. This comparison shows why a team could dismiss a useful change even with a valid chronological backtest. The backtest answers how much the existing model benefits.

**Use Figure 1 to explain the two differences.** In SENSE, the difference between updating Chronos-2 and retraining for midnight was small. The discrepancy between the training and withheld comparisons remained large. This is the clearest reason to distinguish a decision about training from a decision about evaluation. The decomposition uses identical earlier dates and scaled loss units. It avoids mixing the later period with the earlier one or adding percentages with different denominators.

**Use Figure 3 to explain what changes.** At 20:00 the forecast can use seven new readings. Even when all seven values were missing, only about half the original training gain remained. New information is unnecessary for that decline. Input positions and forecast leads change together, so a claim that the model recognises individual records would go beyond the experiment.

**End with the choice of training procedure.** If the existing model also has to forecast at the new time, test training across issue times and compare it with sampled windows. A fresh draw for every presentation improved agreement on individual days relative to fixed assignments in all 28 comparisons. It did not always achieve the best accuracy on later dates. Continue to hold out entire target days.

I would keep the 63-lead comparisons, statistical reference, adapter ranks and issue-time curves in the appendix. The patch study concerns a shorter target. Gradients added little to prediction for the usual forecast positions. Neither needs to drive a change in the main argument.

## Scope of the evidence

These are retrospective extensions. Selection at 16:30 alone was replayed through the full validation schedule for Bolt Tiny. For Chronos-2 the primary substitutions use the original joint criterion. The separate seven-model experiment also permits selection at 16:30 alone on earlier records. Later results exist only for the choices that received later forecasts.

The timing experiments use the full day wherever the output length allows it. The comparison of 49 offsets instead uses the common first eight hours. The full-day exposure experiment varies times only towards midnight. In the seven-model comparison the legal range begins at 16:30 because some models have 63 outputs. The two-model study can start at 16:00. The statistical reference uses its own rolling history of errors.

The new experiments address the two electricity datasets and the two cached Bolt sizes. They do not establish a model size law or address pretraining at a different frequency. They do not test the original token-based Chronos, a new collection of public benchmarks or a weather intervention. Those require separate designs and are outside the current claim.

## Files

- [Figures](figures/) are available as PDF and PNG.
- [Aggregate tables](tables/) contain no individual forecasts or customer records.
- [Analysis scripts](../../../code/scripts/icml_comparison/transfer_views/) use the original project modules and private inputs. The research note and its figures can be read and compiled without those inputs.
- [Archive](review.zip) contains the note, source, figures, aggregate tables and analysis scripts. It excludes private fold files and model weights.
