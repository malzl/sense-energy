# Which Moirai model looks best on GIFT-Eval?

The strongest comparison concerns the same four tasks in two traffic datasets. In the [GIFT-Eval paper, Appendix F.2 and Table 23](https://arxiv.org/pdf/2410.10393v2#page=27), the original Moirai-Large outperforms Moirai-Small at 480 and 720 steps in Seattle and M_DENSE. The order reverses in all four cases for the models that the authors trained on their new corpus. The public leaderboard still favours Large in these four comparisons. To reproduce this comparison, researchers need the model version and the source of the scores.

## Comparison of two training corpora

The table shows the percentage reduction in the benchmark approximation to CRPS for Large relative to Small. Negative numbers favour Small. The first two columns use rounded scores from Table 23, which normalises by a common baseline within each task. The third uses weighted quantile losses from the [public GIFT-Eval submissions](https://huggingface.co/spaces/Salesforce/GIFT-Eval/tree/d0984c1a006683152555eda484c7262266eaf92a/results) at revision `d0984c1`. The common baseline cancels in each ratio.

| Dataset, resolution and horizon | Original corpus | New corpus | Public submissions |
| --- | ---: | ---: | ---: |
| Seattle, five minutes, 480 steps | 45.6% | −6.6% | 45.2% |
| Seattle, five minutes, 720 steps | 32.1% | −3.5% | 32.7% |
| M_DENSE, hourly, 480 steps | 34.3% | −36.4% | 33.3% |
| M_DENSE, hourly, 720 steps | 32.3% | −36.4% | 33.7% |

Across the 17 configurations in Table 23 there are five reversals as printed. Two rows warrant exclusion. For hourly Seattle at medium and long horizons the six scores across sizes and corpora repeat those for hourly M_DENSE at short and medium horizons, respectively. The corresponding retrained Seattle scores disagree with [Table 21](https://arxiv.org/pdf/2410.10393v2#page=25) by more than rounding permits. The two five-minute Seattle results are consistent across tables. On the 15 remaining configurations, four rankings reverse. Excluding Seattle and M_DENSE leaves no reversal in six configurations from three datasets.

On these 15 configurations the original models have 18.9% lower CRPS for Large, 11.0% lower for Base and 0.4% higher for Small than the retrained models, from the geometric mean of score ratios. Giving each dataset equal weight yields 12.7% lower, 8.8% lower and 0.3% higher. Each horizon reuses the source data. The five contributing datasets and two sources of reversals do not support an inference about the prevalence of this pattern in other domains. The training corpus changed in several ways, so this comparison cannot attribute the differences to any individual training records.

## What the public results establish

The [submission instructions](https://github.com/SalesforceAIResearch/gift-eval) define one indicator for overlap with the test data per submission. All three Moirai submissions declare no overlap. The [Small configuration](https://huggingface.co/spaces/Salesforce/GIFT-Eval/blob/main/results/Moirai_small/config.json) links to a Large model. A declaration gives no task-specific exposure counts or proof that a particular checkpoint generated the scores.

We checked whether one common scale factor per configuration and metric could map the three public scores to their published counterparts. If a submission prints a value x to within a and Table 23 prints y to within b, the admissible scale lies between (x − a)/(y + b) and (x + a)/(y − b). We intersect these intervals for Small, Base and Large. Here a is half the last digit at three significant figures, and b is 0.005. For example, on Seattle at 480 steps the raw scores for Small, Base and Large are 0.0703, 0.0453 and 0.0385. The common scale can be 0.1222–0.1242 for the original scores. No common scale works for the retrained scores.

In 14 of the 15 consistent configurations, all three submitted CRPS scores are compatible with the original triplet and incompatible with the retrained triplet. The same 14 configurations show this pattern for MAPE, a secondary check on score provenance from the same forecasts. The result holds when treating the submitted scores as exact. If both rounding margins double, 14 CRPS triplets remain compatible with the original scores and six are compatible with the retrained scores. Five of these fit both. The exception under ordinary rounding is Shenzhen taxi at 15 minutes and 480 steps, where CRPS agrees only with the retrained comparison and MAPE agrees with neither.

This numerical correspondence cannot identify which weights, data or forecast windows a submission used. Across the 79 configurations from other datasets, only one submitted CRPS triplet is compatible with the corresponding rounded scores in Tables 20–22. This also shows that the public scores and the retrained scores differ outside Table 23. A direct comparison of exposure requires verification of the checkpoints and procedures.

## All 97 tasks

For each configuration we took log(Large CRPS / Small CRPS) in the public submission and subtracted the corresponding value in Tables 20–22. We compared the mean change across the 17 tasks listed in Table 23 with the mean across 79 tasks from 18 other datasets. We kept the remaining weekly sales task apart as it shares its source with daily sales. The reported contrast is 100 × (1 − exp(difference of the two means)). Positive values favour Large more in public results on the listed tasks. This descriptive comparison does not have a causal interpretation.

| Choice of tasks | Equal weight per configuration | Equal weight per dataset |
| --- | ---: | ---: |
| As listed in Table 23 | 17.54% | 12.45% |
| Exclude two inconsistent hourly rows | 19.19% | 13.67% |
| Include weekly sales with the listed tasks | 16.72% | 12.66% |
| Exclude Seattle and M_DENSE | −0.98% | −0.21% |

Across the same two task groups, public Moirai 2.0 reduced scores relative to public Small by 12.15% and 22.49%, respectively. The [new version](https://www.salesforce.com/blog/moirai-2-0/) changed architecture, training inputs and objective. For the two public MoiraiAgent submissions, the submission marked for overlap had 0.13% higher and 1.02% lower scores in the two groups. Neither comparison supplies per-task flags for these other models. No input transformation was run here. The original-corpus model scores for the other 80 tasks are absent from Table 23. Substituting leaderboard scores for them would assume the very correspondence that requires verification.

## A controlled pretraining experiment

The [official training code](https://github.com/SalesforceAIResearch/uni2ts/blob/main/project/moirai-1/README.md) provides the 14M Moirai-Small architecture and a recipe for LOTSA. The [original paper](https://arxiv.org/pdf/2402.02592#page=6) used 100,000 optimisation steps, batch size 256 and sequence packing. [GiftEvalPretrain](https://huggingface.co/datasets/Salesforce/GiftEvalPretrain) lists 975 GB, against about 43 GB free on the machine when checked. A local full copy would exceed the available disk. A small subset or streamed corpus requires a different data loader or sampling design. Neither constitutes replication of the original training run.

To test history selection directly, keep the target dates and number of updates fixed and assign one of the four published context lengths at random within matched groups of dates. Draw the assignment independently from the other training choices. Compare all four histories on each date and repeat with assignments permuted. Train a matched control that omits these targets and replaces them with other records. Check context availability, model token limits and packing so that the requested histories reach the model and later examples cannot include held-out targets. Compare the selected history on both reused and withheld dates. A smaller pilot could test the mechanism before a large training run. These experiments have not been run here.

## Reproduction

Run from the project root using the existing Python environment. The default script downloads the v2 paper and six result files with their metadata. The analysis used local copies of the same public sources. To run offline supply `--pdf PATH --results PATH` where the latter points to the Space results directory. See [source identifiers](sources.json).

```bash
nice -n 15 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python code/scripts/icml_comparison/followup/gift/compare_gift.py
nice -n 15 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q code/scripts/icml_comparison/followup/gift/test_compare_gift.py
```

[Table 23 calculations](table23_comparisons.csv) and [summaries](table23_summary.csv) reproduce the corpus comparison. [Scale intervals](rounding.csv) record both metrics. [Public results](public_tasks.csv) give log ratios for all tasks. [Grouped comparisons](public_summary.csv) and [consistency checks](consistency.csv) use the same rows. M4 frequencies count as one dataset. The dataset-weighted summaries average logs within each dataset before averaging across datasets.

