# How forecast timing affects model comparisons

[Three-page research brief](research_summary.pdf) · [Four issue times](alignment/ISSUE_TIMES.md) · [Released models](released/README.md) · [Value of waiting](waiting/README.md)

[Revised manuscript](../../../papers/icml_forecast_audit/main.pdf) · [Overleaf](../../../papers/icml_forecast_audit/overleaf.zip) · [Replication](../../../papers/icml_forecast_audit/replication.zip)

**Comparing four forecasts of the same day.** The current study asks whether a model appears more accurate when we evaluate a date in the same way it was used for training. The new experiment shows how that advantage spreads to nearby forecasts and how much the result depends on the positions of the observations and predictions. This gives a direct explanation for the original finding and a practical way to test it.

## The result to lead with

Suppose we want to know whether a hospital should update a forecast at midnight. The forecasts issued at 16:30, 17:00, 20:00 and midnight all use the reading at noon. If the model counts back from the issue time, noon moves to a different position in each input. If it counts back from midnight, noon stays in the same position. Both choices give the model exactly the observations available when it must forecast. We can make the same choice for the 48 predictions that cover the next day.

![The benefit of seeing a date across four issue times](alignment/issue_times.png)

**Figure 1.** Each row groups dates by the time assigned in training. Each column gives the time at evaluation. The entries show the decrease in scaled continuous ranked probability score (CRPS) when the training data include the group of dates. Larger values mean a greater advantage from reuse. The left panels show that advantage concentrated around the assigned time. The right panels show how it extends to other forecasts when inputs and outputs are aligned to the same target day.

We measured the extra benefit at the assigned issue time relative to the three other times. In 96 fits with equal training shares, the difference fell from 1.895 to 0.411 points in SENSE and from 1.523 to 0.292 in Portugal. This is a reduction of **78% and 81%**, respectively. Most of it came from a larger benefit at the other three issue times. On later dates CRPS fell by **0.96% and 1.08%**. The first result describes a change in comparisons made on training dates. The second measures the improvement in forecasts of new observations.

We also refitted the models with about 70% of forecasts issued at 16:30. When the input and output positions were fixed relative to midnight, the difference between the estimates of the update benefit on withheld and reused dates fell from 16.8 to 7.9 percentage points in SENSE and from 19.7 to 5.6 in Portugal. In both panels, the pooled scores still favoured 16:30 on reused dates and midnight on withheld dates. In the separate two-time experiment we varied the history length and issue time across passes. Both evaluations then favoured midnight.

The [linear calculation](theory/README.md) explains why input positions matter. The effect of one example on another prediction depends on how closely their inputs align after accounting for the other training examples. [Corrections to a frozen model](alignment/README.md) test the separate role of output positions. The [full Chronos-Bolt experiment](alignment/ISSUE_TIMES.md) changes both in the same design. These experiments support the same interpretation without assuming that a linear model describes the full network.

## What the public forecasts establish

On 19,934 cases across all 100 tasks in the fev-bench archive, TimesFM 2.5 had 27.4% lower CRPS than TimesFM 3 on the ten tasks flagged for training use. With three copies of each reading it had 4.0% higher CRPS. However, the original relative scores already distinguished the ten tasks about as well as repetition. Adding the response to repetition improved predictions of the flags for a new data source for TimesFM 2.5 and worsened them for Moirai. Only 13 of the 86 tasks that permitted a chronological split showed the same reversal in both halves. In the [GIFT-Eval comparison](released/README.md#do-the-rankings-also-change-on-gift-eval), repeating inputs reversed 30 of 97 rankings. Only four had a margin above 5% in both directions.

The strongest check comes from the controlled SENSE data. Repeating 90-minute means restored the time step used for continued training. Even when that training used only earlier observations from other sites, repetition reduced CRPS by 48.8%. With access to the target sites through the evaluation period, the reduction was 49.2%. In the [comparison of released models](released/README.md), repeating inputs could reveal a fragile ranking. **It could not tell us reliably whether a particular date had been used for training.** The paper uses the public results as motivation and the controlled comparisons to measure the effect of the training assignment.

## Which extensions warrant further work?

The table separates the evidence for the forecasting paper from work that would require a separate study.

| Question | Finding and recommendation |
| --- | --- |
| Can a user test a released model? | [TimesFM, Moirai and Chronos-Bolt](released/README.md) show that the presentation of a history can affect the ranking. The changes around the release of TimesFM 2.5 were inconclusive for 4,433 matched SENSE forecasts and 160 wind forecasts. Use this as a sensitivity check. |
| Can we compare more than two forecasts? | The [four issue times](alignment/ISSUE_TIMES.md) show how the preference extends across forecasts of the same target. The [matrix calculation](theory/STABILITY.md) gives exact comparisons for any evaluation weights with a fixed model. |
| Can we give an interval for the expected preference? | [A bound under stability assumptions](theory/STABILITY.md) allows effects on other dates. Even ignoring those effects, a common worst-case limit gives a half-width of at least 7.87 points for an observed SENSE preference of 2.13. It is too wide to settle the sign. |
| What happens in pretraining? | [The published Moirai comparison](gift/README.md) changes the preferred size on four of 15 internally consistent configurations. All four use two traffic datasets. We did not retrain Moirai from scratch. The [pretraining corpus](https://huggingface.co/datasets/Salesforce/GiftEvalPretrain) lists 975 GB which exceeded local storage available at the time of the experiment. A streamed experiment with a defined sampling plan remains possible. |
| Does exposure predict the discrepancy? | Across Chronos-2 and Chronos-Bolt, [passes multiplied by the learning rate](remedy/README.md) gave a mean absolute error of 2.39 percentage points. A local fit with balanced training gave 0.76. The comparison provides little support for a transferable rule based on the learning rate. |
| Does alternating the task improve forecasting? | After [selecting the training schedule and duration separately at each issue time](remedy/README.md), the estimated improvement on later dates was 0.53% [−0.26, 2.13] on SENSE and 0.32% [−0.69, 3.44] in Portugal. This weakens the case for a general method to improve accuracy. |
| Would the result extend to language models? | We did not run language model experiments. Extending the design to different prompts would require a separate study of which changes preserve the task. |
| When should a user commit to an electricity volume? | At 21:00, the [forecast of daily imports](waiting/README.md) captured 78% of the reduction in simulated absolute imbalance available by midnight in SENSE and 76% in Portugal. Procurement terms and prices were unavailable. I would keep this application separate. |

All analyses are retrospective. The SENSE observations stayed in the authorised workspace. The public experiments sampled cases within tasks and used a common discrete CRPS. They do not reproduce official leaderboard scores. The [code](../../../../code/scripts/icml_comparison/followup/) and linked notes specify the assumptions, samples and checks. Figure 5, Section 5.5 and Appendix J of the revised paper report the results for the four issue times.
