# Comparing released forecasts on the same observations

**The version of TimesFM with lower error depended on how we presented the same observations.** On the ten tasks with a training flag for TimesFM 2.5, it had 27.4% lower CRPS than TimesFM 3 with the original input. After repeating every reading three times and averaging the corresponding forecast quantiles, it had 4.0% higher CRPS. The difference between versions changed less on the remaining 90 tasks. We tested the same procedure with Moirai and reviewed experiments where we could control access to training dates. The evidence supports a check on the stability of a comparison. It gives little basis for inferring which dates a released model saw.

![Forecast scores on fev-bench and under controlled access](analysis_256/representation.png)

**Figure 1.** Panel a compares TimesFM 2.5 with TimesFM 3 on [fev-bench](https://github.com/autogluon/fev/tree/6bd73527501b18701b3410dde9064b0e10e96375/benchmarks/fev_bench/results). A positive number favours 2.5. We give each task equal weight in the geometric mean of score ratios. Panel b shows a separate controlled experiment with Chronos-Bolt Tiny on 90-minute averages. Repeating each average three times restores the half-hourly interval at which we trained the model. A positive number favours repetition. Intervals describe variation across trusts or customers and 14-day periods conditional on the fitted models. Each panel has its own comparison. [Figure PDF](analysis_256/representation.pdf) · [Task scores](analysis_256/tasks.csv) · [Controlled estimates](analysis_256/control_figure.csv)

## Which rankings changed?

We evaluated TimesFM 2.5 and TimesFM 3 on 19,934 histories and 1,385,251 observed target values across 100 tasks in 34 source families. The 10 flags come from five families. A flag refers to the archived submission for a given task. An unflagged task can share records with a flagged task. For example, the 10-minute KDD series has a flag and the 30-minute series does not. This comparison uses fresh forecasts from pinned public checkpoints on a sample of the benchmark windows. The published leaderboard uses different forecasts and a different score.

| Input | Relative CRPS reduction for 2.5 on ten flagged tasks | On 90 remaining tasks | Tasks where the order changed | Changes with a ratio above 1.05 in favour of each winner |
| --- | ---: | ---: | ---: | ---: |
| Original | 27.4% | −4.7% | — | — |
| Two copies | −6.2% | −3.8% | 32 | 5 |
| Three copies | −4.0% | −1.0% | 35 | 10 |
| Last quarter of history | 13.9% | 2.8% | 36 | 8 |

At two copies, all ten flagged tasks changed order, but the differences after repetition were below 0.03% on two of them. With three copies, 15 of the 35 reversals occurred where both models made worse forecasts. The 1.05 ratio describes the sizes of the margins. It is an exploratory summary with no statistical interpretation. [Complete counts](analysis_256/robustness.csv)

The order also varies over evaluation dates. Of 86 tasks with a common chronology and at least two forecast periods, 32 changed order under three copies when we pooled the cases. Thirteen showed a change in the same direction in both halves of the forecast period. Of those, five met the 1.05 criterion on the pooled cases and none met it separately in both halves. The two halves can share series and histories. The shorter sample in each half reduces precision. Eight tasks had one sampled period and six had different calendar dates across series at the same window index. We excluded them from this check. [Calendar comparisons](analysis_256/calendar.csv)

The KDD wind series illustrates how the time step affects this comparison. With three copies of each 30-minute reading the model operates at a nominal interval of ten minutes. This reduced CRPS for TimesFM 2.5 by 82.3%. Repeating each ten-minute reading instead increased CRPS by 112.7%. The two benchmark tasks sample different forecasts, so their relative changes describe the role of the original time step without isolating its cause.

To test whether users can exploit this sensitivity, we selected one, two or three copies separately for each model and task on the first half of the forecast windows. On the second half, the selected representation reduced CRPS by 2.08% for TimesFM 2.5 and raised it by 0.74% for TimesFM 3. Excluding KDD reduced the former gain to 0.39%. The data do not support a general recommendation to repeat inputs. [Selection results](analysis_256/selection.csv)

## What do the training flags predict?

For each task we divided the CRPS of TimesFM 2.5 by the CRPS of TimesFM 3. We then divided that ratio after repetition by its value with the original history. A ratio above one means that repetition reduced the relative performance of 2.5. Finally, we compared geometric means of this change on flagged and unflagged tasks. The log of this final ratio is a difference in differences on log relative CRPS. Model versions differ in architecture and training. The study does not assume parallel trends or identify a causal effect of pretraining.

| Comparison for three copies | Excess change on flagged tasks | Central 95% of source reweightings |
| --- | ---: | ---: |
| All tasks | 48.5% | 18.9 to 87.8% |
| Equal weight per source within each group | 47.8% | 19.4 to 87.0% |
| Omit KDD | 42.3% | 13.2 to 81.2% |
| Omit ProEnFo | 28.5% | 10.9 to 60.9% |
| Omit both | 18.8% | 6.3 to 34.9% |
| Scale each target column by prior magnitude | 47.4% | 18.5 to 87.4% |
| Replace CRPS by absolute error of the median | 47.2% | 17.1 to 85.4% |

We repeated the comparison with 4,999 draws of independent exponential weights, one per source, shared across models and presentations. These ranges assess sensitivity to the contribution of the observed sources. The five flagged families are not a random sample of all forecasting applications. After excluding KDD and ProEnFo, only three remain. [All estimates](analysis_256/contrasts.csv)

All five tasks with the largest adverse change for TimesFM 2.5 had a flag. Three came from ProEnFo. We checked whether this ranking added information to the original scores. The area under the ROC curve (AUC) here is the probability that a random flagged task ranks above a random unflagged task, with half credit for a tie. The labels are self-reported task flags, without any information about individual observations. The analysis is retrospective.

| Diagnostic statistic | TimesFM 2.5, 19,934 cases | TimesFM 2.5, 5,930 cases | Moirai 2.0, same 5,930 cases |
| --- | ---: | ---: | ---: |
| Original advantage over TimesFM 3 | 0.930 | 0.834 | 0.604 |
| Relative penalty for two copies | 0.910 | 0.867 | 0.468 |
| Relative penalty for three copies | 0.921 | 0.869 | 0.638 |
| Relative penalty for truncating history | 0.732 | 0.628 | 0.450 |

The original relative score already separated the TimesFM task groups as well as either repetition statistic in the larger sample. The ordering between these diagnostics changed on the smaller sample. Moirai 2.0 had 28 flags from 14 source families. With TimesFM 3 as the same reference on the same cases, the excess change was −1.0% for two copies and 10.7% for three. On excluding all ten TimesFM 2.5 flags, 20 Moirai flags remained on 90 tasks. The corresponding changes were −0.8% and 11.2%. This is a second family comparison. It does not isolate a Moirai version change. [TimesFM](analysis_256/flags.csv) · [Matched TimesFM](analysis_256/same_cases.csv) · [Moirai](analysis_moirai/flags.csv) · [Moirai contrasts](analysis_moirai/contrast_all.csv)

We also checked whether repetition adds information *conditional on* the original relative score. For each of 34 source families we fit a logistic regression to the flags in the other 33 and predicted the flags in the omitted family. We standardised inputs on those 33 and penalised half the squared slope norm, with a penalty of one. The mean squared error of the predicted probabilities (the Brier score) fell from 0.0547 to 0.0489 when we added the response to three copies for TimesFM 2.5. It rose from 0.2177 to 0.2217 for Moirai. The direction held with penalties of 0.1 and 10. Only five families had TimesFM 2.5 flags. This suggests some extra information for that submission but gives little evidence of a general diagnostic. Scores from different omitted families have different training prevalences. We therefore compare squared errors within this exercise. [Source comparisons](incremental.csv)

## Can repetition detect access to evaluation dates?

We tested this interpretation where the training data were known. The [controlled study](../../../../../code/scripts/icml_comparison/EXPOSURE_AND_FREQUENCY.md) recorded scores on the same 19,964 days across 77 SENSE sites and 27,760 days across 80 Portuguese customers for three training seeds. For each series, we divided the average CRPS for 90-minute inputs by that obtained with three copies of each reading. In this experiment a larger ratio favours the interval used during continued training.

On SENSE, the score dropped by 48.8% under repetition when the model had trained on earlier observations from other sites. With access to the target sites through the evaluation period, the reduction was 49.2%. A model need not have seen the evaluation series to respond strongly. When both models saw earlier dates from the same series, extending access through the evaluation period increased the response at only 25 of 77 sites and 37 of 80 Portuguese customers. Comparing the distributions of this ratio with and without access to the target period gave AUCs of 0.492 and 0.483. The two conditions differ in the periods available for random sampling. Access does not mean every exact forecast example occurred in a training batch.

A small average difference can coexist with poor discrimination at individual sites. We subtracted the change in log response when training on other sites from the change when training on the same sites. In both cases we extended the pool of training dates through the evaluation period. The adjusted change, multiplied by 100, was 1.11 [0.65, 1.57] on SENSE and 0.52 [−0.57, 1.57] in Portugal. These ranges vary weights across trusts or customers for the same dates and fitted models. [Controlled comparisons](controlled.csv)

## Does a model release mark a change?

The fev-bench cases predate the [release of the TimesFM 2.5 checkpoint](https://huggingface.co/google/timesfm-2.5-200m-pytorch/commits/main) in October 2025. To examine forecasts on either side of that date, we paired histories of 768 half hours from the same series 52 weeks apart and forecast the next 96 half hours. The later histories start no earlier than 3 October 2025. The first targets start at 23:30 after 16 days of history. We considered origins two days apart and required complete data in both periods. The SENSE comparison excludes dates when the clocks change and divides each score by mean imports at that site before either period.

The table reports the percentage reduction in CRPS when each reading appears three times. Negative values mean that repetition increased the error. The final column subtracts the change for TimesFM 3 from that for TimesFM 2.5, in percentage points. The ranges use 4,999 common reweightings of 14-day periods and, for SENSE, trusts.

| Data | TimesFM 2.5 before | TimesFM 2.5 after | Change for 2.5 | Difference in changes between versions |
| --- | ---: | ---: | ---: | ---: |
| SENSE, 4,433 pairs at 71 sites in 18 trusts | −12.0% | −13.2% | −1.2 [−9.2, 3.2] | −3.0 [−11.2, 2.0] |
| British wind generation, 160 pairs | −4.7% | −9.4% | −4.6 [−9.1, 0.2] | −2.4 [−7.4, 2.6] |

The SENSE pairs span 82 distinct forecast dates in each period. The size of the penalty depends on the weight given to larger sites. In kWh, the change for 2.5 was +2.1 points [−3.7, 7.3]. Neither series provides clear evidence of a change between years. The comparison cannot separate training access from changes in the series or in the models. The release date establishes an upper limit on which observations could have entered a checkpoint. It does not establish that earlier observations did enter it. [Full SENSE comparison and alternative weights](before_after_all.csv) · [NESO and initial fortnightly sample](before_after.csv)

## Do the rankings also change on GIFT-Eval?

We generated fresh TimesFM forecasts for [5,139 histories across all 97 GIFT-Eval tasks](../gift_windows/SAMPLING.md). The tasks include 1,417,353 observed target values and 23 datasets when the six M4 frequencies count as one. Some datasets also appear in fev-bench. We compare model versions on the same cases. The [published Moirai comparison](../gift/README.md) provides no task-specific training labels for these two TimesFM versions.

A forecast of 900 steps needs 2,700 steps after we repeat each reading three times. The installed TimesFM 2.5 implementation limits its continuous quantile head to 1,024 steps. We therefore used the standard output for that model in all four comparisons on GIFT-Eval. We also tested the option used on fev-bench for all 55 tasks on which it supports the full experiment. Each task carries the same weight in the geometric mean of score ratios.

| Tasks | Number | Excess CRPS of 2.5 over 3, original | Three copies | Order changed | Ratio above 1.05 in favour of each winner |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 97 | 6.3% | 11.4% | 30 | 4 |
| With 64 sampled cases | 71 | 6.4% | 12.2% | 27 | 3 |
| Short horizons | 55 | 2.4% | 3.7% | 26 | 1 |
| Medium and long horizons | 42 | 11.6% | 22.4% | 4 | 3 |
| Short horizons, continuous quantile head | 55 | 2.7% | 2.7% | 21 | 2 |

Most changes of order occurred on short horizons where the two versions had similar scores. In contrast, the larger average increase in relative error occurred over 480 to 900 steps. Across the 97 tasks, the CRPS ratio of 2.5 to 3 rose by 4.83% with three copies. The central 95% of 4,999 dataset reweightings spanned 1.04% to 8.63%. The corresponding changes were 1.27% [−2.41, 6.89] on short horizons and 9.67% [4.51, 16.12] on longer horizons. On 14 of the 30 tasks where the ranking changed, both versions made worse forecasts. Four tasks exceeded the 1.05 ratio in both directions. They cover Bitbrains fast storage and Rnd, BizITObs L2C and Jena weather. The different frequencies and domains preclude attribution to horizon alone.

With the continuous quantile head on the 55 short tasks, the average change was 0.03% [−3.92, 6.31] even though 21 rankings changed. The near-zero average describes the balance between changes in opposite directions.

The main GIFT-Eval run used GPU 0 for 190 of 194 task and model combinations. Low-priority CPU workers completed TimesFM 3 on temperature and rain and the three US births tasks. Excluding those four tasks left 29 changes in 93 tasks and all four larger changes. The extra calculation with the continuous quantile head used CPU inference for TimesFM 2.5 and reused the same TimesFM 3 forecasts. [Scores](gift_scores.csv) · [Summaries](gift_summary.csv)

## Forecasts and scoring

We used the [fev task archive](https://github.com/autogluon/fev/tree/6bd73527501b18701b3410dde9064b0e10e96375/benchmarks/fev_bench/results) and [time series](https://huggingface.co/datasets/autogluon/fev_datasets/tree/d3e7e720f4158eab03ebcb021f1cce779cd92acc). The reconstructed counts agree on all 100 tasks, with 235,039 candidate forecasts. For each task we sampled up to 256 series, target and origin combinations without replacement from a fixed random ordering. We used up to 512 historical readings per forecast and omitted covariates. We carried the latest observation forward for gaps within the input and used zero before the first observation. We required at least one observed target and scored only observed values. Each case used the same date, observations and physical target across models and representations. The Moirai comparison uses up to 64 combinations per task from the same ordering.

Repeating a reading twice or three times is reversible. We requested twice or three times as many forecast steps and averaged equal quantile ranks within each group. This assumes a common rank across those predictions. The procedure changes the time step, length in model positions, forecast horizon in steps and aggregation of outputs. Truncation discards information, as does shifting the issue time to an earlier hour. We treated truncation as a separate comparison and studied issue times separately in the [electricity application](../waiting/README.md).

We computed CRPS for a discrete forecast with mass 0.15 on each outer decile and 0.10 on each interior decile. We pooled observed target slots within a task. For multivariate tasks this gives greater weight to columns with larger units, so we also divided each column by its total mean absolute historical magnitude over the scored cases before taking ratios. Absolute error uses the average of predicted medians and requires no assumption about forecast spread.

The primary TimesFM results use GPU 0 throughout. The smaller initial run included both CPU and GPU forecasts. The 5,930 matched TimesFM results above are the corresponding cases from the larger GPU run. A numerical check on those common cases found discrepancies above 1% in some task means, most clearly for two copies of the five-minute BizitObs series. Removing the Boomlet, BizitObs and UK COVID families together left the original and repeated means of the flagged group unchanged. The unflagged relative reductions were −5.3% and −0.7% for one and three copies. The Moirai calculation used low-priority CPU workers and GPU 0. [Scripts](../../../../../code/scripts/icml_comparison/followup/released/) · [Reproduction instructions](REPRODUCE.md)

