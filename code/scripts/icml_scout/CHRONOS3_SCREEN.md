# Chronos-3 and time above a threshold

This exploratory comparison is separate from the forecast update study. It uses existing local forecast and benchmark caches. All predictions were computed locally. The [model card](https://huggingface.co/amazon/chronos-3-base) documents aggregate forecasts, group attention, covariates and text steering. The release does not provide pipeline fine-tuning. The implementation in version 3.0.0 also excludes combining text inputs with the aggregate output in one call.

## Can subset forecasts recover duration?

Suppose K of T future readings exceed a specified threshold. Conditional on the path, a random subset of m readings has maximum at or below the threshold with probability binom(T−K,m)/binom(T,m). Its minimum exceeds the threshold with probability binom(K,m)/binom(T,m). Taking expectations gives linear constraints on the distribution of K. With exact answers for every size the first family is triangular after reversing the order of the counts. With only a few masks and noisy quantiles, inversion needs a reference distribution. This does not recover the times of the events.

[The CPU analysis](count_pilot.py) uses a reference distribution from forecast error ranks on the latest 64 complete days available at issue. It adds full-day extrema, then extrema over random subsets of size 3, 6 and 12. The adjusted version uses the same masks on the reference paths to correct for the particular subsets sampled. The criterion is CRPS for K/48, averaged across thresholds set to the historical 50th, 80th, 90th and 95th percentiles. The sample comprises 18,535 site-days at 77 sites in 18 trusts. Intervals use 2,000 paired resamples of trusts and common 14-day periods.

| Model | Historical ranks | Full-day extrema added | Subsets added | Gain over ranks, % [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| Base | 0.04610 | 0.04587 | 0.04544 | 1.44 [1.08, 1.81] |
| Large | 0.04619 | 0.04594 | 0.04552 | 1.44 [1.10, 1.85] |

The incremental gain from the subsets was under one percent for both models. This is too small to justify a paper about the inversion method.

## Can the model forecast duration directly?

[The second experiment](grouped_queries.py) replaces each historical observation with the indicator of exceeding a threshold and requests the distribution of the future sum. Four indicator series can be modelled separately, as a group, or as a group with their original series. We clipped the predicted fraction to [0,1] and scored the discrete distribution over 103 quantiles. All four historical thresholds are computed before issue. In the hospital data all methods score the same 48 target half-hours after a gap of 15 slots.

| Method | Mean CRPS on 2,048 matched SENSE site-days | Relative decrease from historical ranks |
| --- | ---: | ---: |
| Historical ranks | 0.04691 | — |
| Adjusted subsets | 0.04624 | 1.43% |
| Separate indicators | 0.04590 | 2.15% |
| Grouped indicators | 0.04504 | 3.99% |
| Grouped indicators and original readings | 0.04484 | 4.41% |

Adding the original readings to grouped indicators reduced the score by 0.44%. The full grouping improved on separate indicators by 2.31%. These are sample means on an evenly spaced subset. No paired interval was estimated for the grouped comparison.

Across 5,619 forecasts on 31 cached univariate fev-bench tasks, the full grouping beat separate indicators on 25 tasks. The mean improvement across tasks was 7.97% and the median was 1.93%. On four annual tasks with five forecast steps the mean was 36.74%. On the other 27 tasks it was 3.71%. That split was examined after the results. Frequency, horizon, context length and dataset vary together. The differences cannot be attributed to horizon alone. The comparison uses at most 192 cases per task and historical thresholds specific to each case. It is not an official benchmark ranking.

## Timing check on the earlier exploratory path analysis

The previous implementation in tomo_paths.py selected donors by target date. At 16:30 the last 15 readings of the current day remain unknown. In 18,206 of 18,609 older comparisons the last selected donor day extended beyond the forecast issue. This affects the older donor-based path comparisons, which require a separate rerun before use. The count scripts require the last slot of each complete donor day to be no later than the issue time. The controlled forecast update study uses neither this donor pool nor the archived forecasts.

## Local reproduction

The two count scripts require the existing hospital panel, roster and tomography caches. The second also requires the 31 prepared public contexts and the local Base model cache. Their source data are separate from the ICML submission. Commands from the workspace root use one CPU thread per numerical library for the count calculation and physical GPU 0 for group attention.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -B code/scripts/icml_scout/count_pilot.py --model base
.venv/bin/python -B code/scripts/icml_scout/count_pilot.py --model large
.venv/bin/python -B code/scripts/icml_scout/count_pilot.py --model base --limit 2048
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 ~/fm-envs/chronos3/bin/python -B code/scripts/icml_scout/grouped_queries.py
```

Local [aggregate comparison files](../../../results/experiments/icml_scout/count_pilot/) contain no individual series or predictions.
