# Do released forecasters change rank on tasks with declared overlap?

The strongest reversal occurs for TimesFM 2.5. Its submitted scaled quantile loss was 36.9% lower than that of TimesFM 3 on ten tasks with declared overlap and 10.6% higher on the other 90. Two sources account for most of this difference. The SENSE and UCI electricity comparisons do not support the original inference about Chronos-Bolt Tiny. Under the same scoring protocol, that model trailed Chronos-3 Large on both sources.

## Released leaderboard results

We used the [fev-bench submissions at commit 6bd7352](https://github.com/autogluon/fev/tree/6bd73527501b18701b3410dde9064b0e10e96375/benchmarks/fev_bench/results), dated 15 December 2026, and the [submission metadata](https://github.com/autogluon/fev/blob/6bd73527501b18701b3410dde9064b0e10e96375/benchmarks/fev_bench/models.yaml). The 72 entries contain 7,185 reported results for 100 tasks. Fifteen missing results affect five entries. The [benchmark definition, section 4.4](https://arxiv.org/pdf/2509.26468#page=6) asks whether any part of the dataset at the same frequency entered training. A different sampling frequency of the same source does not trigger a flag. Flags are self-reported. A positive flag cannot establish that the specific targets appeared in training, and a negative flag cannot establish absence from training.

For the public comparison we retained all 46 pretrained entries with zero-shot status and complete scores. Seven declare overlap on at least one task, with 32 tasks flagged by at least one model. TimesFM 2.5 has ten flags, Moirai 2.0 has 28, FlowState and Toto 1.0 each have eight, Tafsut has two, and TiRex and Sundial each have one. The **Chronos-Bolt entry is Base**, with no flagged fev-bench tasks. The comparison thus covers seven entries with flags against 39 entries with no flags. Several entries differ only in model size, so the resulting 273 pairs are dependent.

The [official analysis](https://github.com/autogluon/fev/blob/6bd73527501b18701b3410dde9064b0e10e96375/scripts/generate_fev_bench_figures.py#L215-L225) replaces flagged errors with the corresponding errors from Chronos-Bolt Base and missing entries with Seasonal Naive. We reproduced the 72 SQL ranks in the archived standings and every displayed skill to its rounding precision. On all entries, TimesFM 2.5 moves from rank 37 with submitted scores to 50 after imputation. Among 51 entries visible by default it moves from 23 to 31. Excluding its ten flagged tasks from every model also gives rank 31 among those 51. The comparison with TimesFM 3 reverses between groups of tasks. TimesFM 3 retains the better overall rank even before imputation.

### Accuracy on the two groups of tasks

The first table gives the percentage reduction in scaled quantile loss (SQL) for TimesFM 2.5 relative to each comparator, before imputation. Positive numbers favour TimesFM 2.5. The reduction is 100 times one minus the geometric mean of the task loss ratios. Each task receives equal weight. The estimates use the same reported task, horizon, number of windows, cutoffs, target, seasonal period and probability levels. Dataset fingerprints differ across submissions, including all 100 comparisons of TimesFM 2.5 against TimesFM 3. Chronos-2 and TimesFM 2.5 have matching fingerprints on all 100 tasks and show a reversal of comparable size.

| Comparator | Ten flagged tasks [95% interval] | Remaining 90 [95% interval] | Wins on flagged / remaining |
|---|---:|---:|---:|
| TimesFM 3 | 36.9 [9.4, 60.4] | −10.6 [−16.0, −7.1] | 6 / 13 |
| Chronos-2 | 42.1 [10.1, 65.4] | −7.6 [−12.7, −4.6] | 9 / 24 |
| Chronos-3 Large | 24.9 [−2.5, 54.1] | −20.2 [−27.5, −15.4] | 6 / 4 |
| Timestral 209M | 34.8 [8.5, 59.3] | −13.6 [−19.8, −9.5] | 8 / 9 |
| TiRex 2 | 47.0 [16.6, 69.4] | −4.7 [−9.7, −1.3] | 10 / 35 |

The intervals use 4,999 draws of positive exponential weights, shared by all tasks in each of 34 source families. The ten flagged tasks represent five families. The intervals describe sensitivity to the sampled sources. They exclude uncertainty about the training corpus and do not adjust for model selection. TimesFM 2.5 leads on flagged tasks and trails on the rest in 36 of the 39 comparisons. In 27 of these, both marginal intervals exclude zero. None of the other six models has such a pair with two estimable intervals. We omit intervals for the flagged group when it contains only one family.

The second table shows why different normalisations cannot supply independent evidence of a reversal. Each entry is percentage skill relative to the indicated baseline. When two models share the tasks and denominator, the denominator cancels in their geometric mean ratio.

| Model | Flagged vs seasonal naive | Remaining vs seasonal naive | Flagged vs LightGBM | Remaining vs LightGBM |
|---|---:|---:|---:|---:|
| TimesFM 2.5 | 70.9 | 43.0 | 62.5 | 28.0 |
| TimesFM 3 | 53.8 | 48.4 | 40.6 | 34.9 |
| Chronos-2 | 49.6 | 47.0 | 35.2 | 33.1 |
| Chronos-3 Large | 61.2 | 52.6 | 50.1 | 40.1 |

The pattern depends on the sources. Against TimesFM 3, the reductions for the five flagged families were 82.0% on KDD, 58.6% on ProEnFo, 16.6% on FRED, −1.4% on M5 and −5.1% on Favorita. Omitting each family in turn leaves a reduction of 24.3–44.4%. Omitting both KDD and ProEnFo leaves 3.85% across six flagged tasks, with wins on two. Against Chronos-3 Large the corresponding reduction changes sign to −5.66%. The 46 tasks outside every family with any flagged task show a 14.5% disadvantage for TimesFM 2.5 against TimesFM 3. The same comparison using mean absolute scaled error on the initial split gives a 38.4% reduction on flagged tasks and a 9.7% disadvantage on the rest. The [TimesFM 3 model card](https://huggingface.co/google/timesfm-3.0-pytorch) reports exclusion of fev-bench overlap from the GIFT-Eval pretraining data. The [TimesFM 2.5 benchmark implementation](https://github.com/autogluon/fev/blob/6bd73527501b18701b3410dde9064b0e10e96375/models/timesfm-2.5/model.py#L10-L21) lists the flagged sources.

## Matched hospital and Portuguese electricity forecasts

The original numerical comparison mixed two experiments. The older [hospital table](../../../../results/papers/hospital_forecasting_ncomms/table2_scores.tex) reported 8.57% for Chronos-3 Large, 10.20% for LightGBM with calendar information and 11.94% for LEAR. That table used 239,703 readings on 69 dates at 77 sites, a denominator based on scored import, 13 or 103 quantiles, and a historical panel with a duplicated meter. The [model selection analysis](../../icml_2027/model_comparison.py) used 636 complete days at 55 sites in 14 trusts, a scale estimated from earlier data and nine quantiles. Its fourth exposure score of 10.35% also exceeds 10.20% numerically. A direct claim of beating the historical benchmark at that dose would fail even before correction for incompatible cases.

We reissued eight released models and fitted four comparisons at two origins on the exact development windows. The SENSE cases span 308 dates from 31 May 2024 to 30 May 2025. Of these 636 site days, 307 precede 27 November 2024, the day after the [public release of Chronos-Bolt](https://github.com/amazon-science/chronos-forecasting#news). The private licence and source provenance support exclusion of original SENSE exposure. The date alone cannot establish this for all targets. The [UCI ElectricityLoadDiagrams20112014 data](https://doi.org/10.24432/C58C86) yield 820 cases at 64 customers over 280 dates from 1 January to 30 December 2013. We averaged pairs of quarter-hour readings. The [Chronos author clarification](https://github.com/amazon-science/chronos-forecasting/issues/245) and [Table 3 of the paper](https://arxiv.org/pdf/2403.07815#page=31) support source overlap for Bolt at 15-minute, hourly and weekly resolution. They provide no record of the specific half-hour transforms or crops. No assumption about private training sources of other models enters the comparison.

The early origin uses 336 history slots through 16:30 on the preceding day and skips 15 half hours. The later origin adds those 15 slots and forecasts from midnight. Both cover the identical 48 targets. At each step we evaluate the empirical CRPS of 20 values that place probability 0.15 on each endpoint decile and 0.10 on each interior decile. We divide the daily mean by prior mean demand, average across cases within series and then average series equally. This reproduces the original frozen Bolt Tiny means and paired interval endpoints to within 1e−8. The table gives scaled CRPS multiplied by 100. Lower scores indicate greater accuracy.

| Model | SENSE early | SENSE late | UCI early | UCI late |
|---|---:|---:|---:|---:|
| Weekly persistence | 24.15 | 24.15 | 13.33 | 13.33 |
| Calibrated weekly persistence | 20.73 | 20.73 | 10.69 | 10.69 |
| Autoregression with LASSO | 15.39 | 14.45 | 8.86 | 8.24 |
| LightGBM | 15.74 | 14.78 | 7.71 | 7.45 |
| Chronos-Bolt Tiny | 17.35 | 15.52 | 8.81 | 8.14 |
| Chronos-Bolt Mini | 17.35 | 16.02 | 8.85 | 8.26 |
| Chronos-2 | 15.24 | 13.97 | 7.62 | 6.82 |
| Chronos-3 Base | 12.46 | 11.43 | 6.86 | 6.37 |
| Chronos-3 Large | 12.36 | 11.27 | 6.87 | 6.30 |
| TimesFM 2.5 | 16.32 | 15.62 | 8.64 | 8.04 |
| TimesFM 3 | 14.60 | 13.74 | 7.89 | 7.50 |
| Timestral 209M | 16.02 | 14.99 | 8.30 | 7.73 |

At the early origin, Bolt Tiny had 40.4% higher CRPS than Chronos-3 Large on SENSE [21.9%, 69.0%] and 28.3% higher on UCI [16.2%, 49.0%]. LightGBM reduced CRPS relative to Bolt Tiny by 9.3% [−15.6%, 25.6%] and 12.5% [1.7%, 23.4%], respectively. TimesFM 2.5 had 11.8% higher CRPS than TimesFM 3 on SENSE [6.6%, 19.2%] and 9.6% higher on UCI [5.1%, 15.7%]. Across all 66 procedure pairs at each origin, no reversal between the sources had both paired intervals on opposite sides of zero. The result is descriptive. These panels differ in consumption patterns and measurement quality.

The regression baselines use up to 280 earlier calendar days for estimation and 56 subsequent days for residual calibration. The last calibration target ends before the first evaluation origin. We fitted one pooled LightGBM regression per source and origin, and one pooled LASSO per half hour. Inputs include previous profiles and weekdays. LightGBM also uses a series index and recent summaries. The calibration step blends the residual deciles for each series and slot with 10% weight on the pooled slot estimate, with complete pooling below 14 available days. Missing values are interpolated within the available history for these models and for TimesFM and Timestral. The Chronos models use native masks. The 95% intervals use 3,999 paired draws of exponential weights shared within trusts or customers and within 14-day periods. Additional tables restrict the estimates to complete histories or to dates after public release of Bolt.

## The same KDD readings can reverse the ranking

The [benchmark maintainers identified the unusual TimesFM 2.5 errors on KDD and ProEnFo in October 2025](https://github.com/autogluon/fev/issues/55). The public comparison above recovers this result. A different question is whether a change of input representation alone can produce much of the advantage. We therefore held the available readings, target intervals and forecast origins fixed. No time, frequency, wind, turbine identifier or other metadata entered the univariate models.

In the [fev dataset archive](https://huggingface.co/datasets/autogluon/fev_datasets/tree/d3e7e720f4158eab03ebcb021f1cce779cd92acc/kdd_cup_2022) the 30-minute series contains means of three consecutive 10-minute readings, with missing readings excluded. Across the entire panel the missingness indicators match exactly and the largest discrepancy is 0.000123 or less. The first target of the official 10-minute task is 13 August 2020 at 00:00 in the file, whereas the first target of the 30-minute task is 12 August at 23:30. These labels define different forecast windows. We therefore used the ten 30-minute origins for both frequencies, with 48 hours per forecast. Scores on the two official tasks alone cannot isolate the effect of frequency.

At each origin and each of the 134 turbines, the primary comparison takes the same 768 half-hourly readings over 16 days and predicts the same 96 half-hourly means. Previous values fill missing inputs, with zero before the first observation. For the second forecast we repeat every available input three times and request 288 steps. We average the three predicted values at each common probability level to obtain a distribution for the 30-minute mean. This choice assumes a common rank within each triple. Mean absolute error (MAE) uses the average of the three predicted medians and provides a check independent of the joint rank assumption. An additional forecast uses the actual 10-minute history over the same period.

Of the 128,640 potential target slots, 127,933 have three observed readings. The table gives average errors on these identical slots in the original active power units. All methods use the same seven interior deciles and two outer deciles as in the electricity comparison.

| Model | Input | CRPS | MAE |
|---|---|---:|---:|
| TimesFM 2.5 | Native 30 minutes | 203.11 | 271.98 |
| TimesFM 2.5 | Same readings repeated three times | 31.62 | 38.41 |
| TimesFM 2.5 | Original 10 minutes | 30.52 | 36.02 |
| TimesFM 3 | Native 30 minutes | 172.05 | 232.19 |
| TimesFM 3 | Same readings repeated three times | 191.35 | 269.06 |
| TimesFM 3 | Original 10 minutes | 174.34 | 241.53 |

Repeated inputs reduced CRPS by **84.43% [81.24%, 87.11%]** for TimesFM 2.5 and increased it by 11.22% [−3.57%, 41.50%] for TimesFM 3. TimesFM 2.5 had higher CRPS than TimesFM 3 on native half hours by 18.05% [4.45%, 50.68%] and lower CRPS after both models received repeated inputs by 83.47% [80.92%, 85.96%]. For TimesFM 2.5, the reduction relative to native input held at each of the 134 turbines and all ten forecast origins. When each origin was omitted in turn, the reduction ranged from 83.07% to 85.29%. The corresponding MAE reduction was 85.88% [82.88%, 88.49%]. The CRPS intervals are percentiles of 9,999 paired exponential reweightings of five four-day blocks, with the entire wind farm kept together. Five blocks and a single farm limit generalisation.

### Frequency, issue time and context length

In the initial random sample of 16 turbines, each forecast of a half-hourly mean used the same 30-minute context and the same 15,272 complete targets. The next table shows the result for repetition factors of one through four. Only a factor of three places the input at the temporal scale of the flagged 10-minute source. The large change is specific to this factor and to TimesFM 2.5.

| Model | One | Two | Three | Four |
|---|---:|---:|---:|---:|
| TimesFM 2.5 | 203.11 | 198.01 | 30.39 | 189.43 |
| TimesFM 3 | 174.10 | 193.53 | 195.04 | 190.13 |

A further sensitivity check evaluates the 10-minute targets directly. Here we scale the mean CRPS by the historical 24-hour seasonal absolute error of each turbine and average across turbine windows. With 16 days of original history, TimesFM 2.5 scored 0.0828. Moving the issue 30 minutes earlier while retaining the same target gave 0.0831. Moving both issue and target 30 minutes later, which corresponds to the official 10-minute windows, also gave 0.0831. Shortening history to two days raised the score to 0.3856. Replacing the complete 10-minute history with repeated 30-minute means gave 0.0855. The corresponding scores for TimesFM 3 were 0.4474, 0.4405, 0.4485, 0.5528 and 0.4924. The complete census reproduced the pilot CRPS exactly for all shared cases and configurations.

For the matched electricity panels, we also repeated the 336 half-hourly readings and stretched the 15-step gap and 48-step horizon by the same factor. Repetition increased CRPS for TimesFM 2.5 by 11.36% [3.96%, 18.09%] on SENSE and 7.55% [2.06%, 15.40%] on UCI. TimesFM 3 had increases of 11.01% [5.27%, 18.35%] and 3.13% [−2.93%, 9.76%]. The two input formats were run together for this control with automatic patch padding and high matrix multiplication precision. This accounts for small differences from the separate model comparison. Both domains have different behaviour from the KDD panel.

The KDD result identifies sensitivity to how the same data enter the model. Repetition changes the number of input and output tokens, the duration per step and the relation between the signal and the model architecture. The sensitivity is consistent with prior exposure to a frequency-specific source. Neither the result nor the public flag can establish exposure of a specific forecast window, the mechanism of recognition or the magnitude of pretraining bias on other datasets.

## Repetition on electricity sources with hourly data

We repeated the comparison on the three ProEnFo sources with reported hourly overlap for TimesFM 2.5. Two other tasks, ENTSO-E and ERCOT, have no flags for either TimesFM version at hourly resolution. We used the [same public archive](https://huggingface.co/datasets/autogluon/fev_datasets/tree/d3e7e720f4158eab03ebcb021f1cce779cd92acc) and the [benchmark windows](https://github.com/autogluon/fev/blob/6bd73527501b18701b3410dde9064b0e10e96375/benchmarks/fev_bench/tasks.yaml). Each forecast uses 16 days of history at a weekly origin and covers the next seven days. The three ProEnFo tasks supply 110, 20 and 160 cases, respectively. ENTSO-E supplies 120 and ERCOT supplies 160. The five sources together contribute 570 series windows and 31,920 three-hour targets.

The forecast uses the mean of each consecutive triple of historical hourly readings. This converts 384 readings into 128 values. We either pass those values directly to the forecaster or repeat each value two, three or four times. We group the resulting forecasts at the corresponding repetition factor and score the same 56 three-hour means. The extra hourly comparison uses all 384 original readings and therefore contains more information. All inputs are univariate. The table shows percentage reductions relative to the direct forecast with 128 values. Intervals use 9,999 paired exponential reweightings of consecutive two-week blocks, which keep all series in the same week together.

| Source | Model | Factor two, CRPS | Factor three, CRPS [95% interval] | Factor four, CRPS | Factor three, MAE | Full hourly history, CRPS |
|---|---|---:|---:|---:|---:|---:|
| ProEnFo 2012 | TimesFM 2.5 | 2.9 | 13.3 [3.2, 19.8] | −21.7 | 10.4 | 43.7 |
| ProEnFo 2012 | TimesFM 3 | 0.6 | −1.5 [−10.0, 9.1] | −21.2 | −0.4 | −1.4 |
| ProEnFo 2014 | TimesFM 2.5 | −1.7 | 33.2 [21.7, 42.3] | −54.4 | 30.0 | 54.8 |
| ProEnFo 2014 | TimesFM 3 | −6.0 | 26.0 [15.3, 34.9] | −219.4 | 22.1 | 26.4 |
| ProEnFo 2017 | TimesFM 2.5 | −1.6 | 19.9 [15.6, 24.2] | −22.6 | 17.1 | 40.5 |
| ProEnFo 2017 | TimesFM 3 | −1.7 | 17.2 [11.6, 22.4] | −55.8 | 17.6 | 19.3 |
| ENTSO-E | TimesFM 2.5 | 4.1 | 32.5 [22.2, 41.9] | 16.3 | 35.1 | −17.9 |
| ENTSO-E | TimesFM 3 | 3.1 | 31.1 [14.8, 43.2] | −29.9 | 33.6 | 31.5 |
| ERCOT | TimesFM 2.5 | −2.7 | −0.1 [−4.9, 3.7] | −14.3 | −1.0 | −22.1 |
| ERCOT | TimesFM 3 | −1.2 | 7.2 [4.0, 10.5] | −40.7 | 6.2 | 6.1 |

The gain with a repetition factor of three is insufficient to identify training exposure. For example, on ENTSO-E the two models improve by similar amounts. On ProEnFo, TimesFM 2.5 has lower error with the complete hourly profile than with repeated inputs. TimesFM 3 changes little between those two inputs. The comparison with KDD therefore supports a narrower finding. A fixed amount of observed information can yield different forecast rankings under different representations. Evidence for the mechanism will require controlled changes to the training data.

## Reproduction and local outputs

[Local aggregate tables](../../../../results/experiments/icml_comparison/observed/) include `fev_pairs.csv`, `fev_skill.csv`, `fev_ranks.csv`, `timesfm_exclusions.csv`, `rank_sensitivity.csv`, `electricity.csv`, `electricity_pairs.csv`, `kdd_coarse.csv`, `kdd_pairs.csv`, `kdd_factors.csv`, `repeat_controls.csv` and `proenfo.csv`. The two columns of the private model loss arrays follow the early and late origin order. The arrays contain scaled losses and remain local. The public KDD and hourly loss tables contain no SENSE cases. Factor 0 in the hourly table denotes the original hourly history.

The public scores use the unmodified benchmark submissions in a local archive created with the following command, where FEV is the path to the public repository. All commands start at the project root and assume the model weights and environments are already present.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
d=code/scripts/icml_comparison/observed
out=results/experiments/icml_comparison/observed
umask 077
mkdir -p "$out"
git -C "$FEV" archive --format=tar.gz 6bd73527501b18701b3410dde9064b0e10e96375 benchmarks/fev_bench/models.yaml benchmarks/fev_bench/results > "$out/fev-6bd7352.tar.gz"
python -B "$d/leaderboard.py"
python -B "$d/sensitivity.py"
python -B "$d/benchmarks.py"
python -B "$d/forecast_released.py" bolt-tiny bolt-mini
export CUDA_VISIBLE_DEVICES=0
PYTHONPATH="$HOME/.cache/uv/git-v0/checkouts/0c0a38ed9ae0c32d/a534bdb/src" "$HOME/fm-envs/chronos3/bin/python" -B "$d/forecast_released.py" chronos3-base chronos3-large chronos2 timestral-209m
tf="$HOME/fm-envs/timesfm3/bin/python"
"$tf" -B "$d/forecast_released.py" timesfm-3 timesfm-2.5
python -B "$d/matched.py"
"$tf" -B "$d/kdd.py"
"$tf" -B "$d/kdd.py" --n 134 --primary
python -B "$d/kdd_report.py"
"$tf" -B "$d/repeat_controls.py"
"$tf" -B "$d/factors.py"
"$tf" -B "$d/proenfo.py"
python -B -m pytest -q -p no:cacheprovider "$d/test_observed.py"
```
