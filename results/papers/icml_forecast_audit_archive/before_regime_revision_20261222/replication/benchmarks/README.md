# Comparing two TimesFM versions on the same observations

Run the following command here to verify the reported comparisons. It uses only NumPy, pandas and the three included CSV files. No model weights, network, GPU or hospital data are required.

~~~bash
nice -n 15 env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 python -B check.py
~~~

## What the estimates mean

The table gives the percentage reduction in CRPS for TimesFM 2.5 relative to TimesFM 3. Positive values favour version 2.5. Both models receive the same histories and forecast the same targets. We pool observed target values within each task and take the geometric mean of task ratios. The reversal count measures how often the version with lower CRPS changed after we repeated each observation three times. The final column requires the ratio of the higher score to the lower score to exceed 1.05 in both presentations. This threshold describes the margins without testing statistical significance.

| Sample | Tasks | Original input | Three copies | Reversals | Ratio above 1.05 twice |
| --- | ---: | ---: | ---: | ---: | ---: |
| fev-bench | 100 | −1.0% | −1.3% | 35 | 10 |
| With training flag for TimesFM 2.5 | 10 | 27.4% | −4.0% | 7 | 5 |
| Remaining tasks | 90 | −4.7% | −1.0% | 28 | 5 |
| GIFT-Eval | 97 | −6.3% | −11.4% | 30 | 4 |
| GIFT-Eval short horizons | 55 | −2.4% | −3.7% | 26 | 1 |
| GIFT-Eval medium and long horizons | 42 | −11.6% | −22.4% | 4 | 3 |
| Same short horizons with continuous quantile head | 55 | −2.7% | −2.7% | 21 | 2 |

On fev-bench, we split the scheduled windows after the first half, rounded down, and required at least one sampled forecast in each half. All cases at a given window index had to share a start time and those times had to increase with the index. Thirteen of 86 eligible tasks showed the same reversal in both halves. None exceeded the 1.05 margin in all four comparisons. The halves can share series and observations in their histories.

A separate calculation compares the proportional change in the CRPS ratio after repetition on flagged versus remaining tasks. The relative change was 48.5%. The central 95% of 4,999 draws of exponential weights, one per source family shared across tasks, models and presentations, spanned 18.9% to 87.8%. Five families supply all ten flags. The flags describe the submission at a given frequency and cannot establish whether a model saw an individual observation. We assign no flags to GIFT-Eval.

## Data and methods

- `fev_tasks.csv` gives the task definitions and training flags in the order of the [TimesFM 2.5 submission](https://github.com/autogluon/fev/blob/6bd73527501b18701b3410dde9064b0e10e96375/benchmarks/fev_bench/results/timesfm-2_5.csv). We sampled up to 256 cases per task from the [time series](https://huggingface.co/datasets/autogluon/fev_datasets/tree/d3e7e720f4158eab03ebcb021f1cce779cd92acc). The 19,934 cases contain 1,385,251 observed target values.
- `gift_tasks.csv` gives the tasks in sampling order, [window definitions](https://github.com/SalesforceAIResearch/gift-eval/blob/ba660bb5c2a51e4a823b1fce8ac4b413224f4c55/src/gift_eval/data.py) and checksums for the [GIFT-Eval data](https://huggingface.co/datasets/Salesforce/GiftEval/tree/30841734ac5cfddbd0c3bad6d09d2b6b32becbb0). We sampled up to 64 cases per task. The 5,139 cases contain 1,417,353 observed target values.
- `windows.py` draws a random permutation of combinations of series, target and window within each task. The seeds combine the row number starting at zero with 83109 for fev-bench and 482017 for GIFT-Eval. We retain at most 512 past observations and require a finite value on each side of the forecast origin. We skip fev-bench histories shorter than two steps. The latest observation replaces missing historical values, with zero before the first observation. Missing targets do not enter the score.
- `predict.py` requests three times as many forecast steps after repetition and averages corresponding quantiles within triples. This assumes a common rank over the three steps. Repetition changes both the model input and the treatment of the outputs. The discrete CRPS assigns probability 0.15 to each outer decile and 0.10 to each interior decile. The experiment samples cases and uses its own common score, so it does not reproduce leaderboard scores.
- `scores.csv` contains aggregate CRPS, case counts and target counts. Columns ending in `_25` and `_3` refer to TimesFM 2.5 and 3. The four input columns per model correspond to the original input, three copies, two copies and only the most recent quarter of the history. The `head` column applies to TimesFM 2.5. Its continuous quantile head supports at most 1,024 steps. We used it on fev-bench. For GIFT-Eval we used the standard head on every task because repetition requires up to 2,700 steps. We also used the continuous head for the 55 tasks that fit within its limit. Both calculations use the same TimesFM 3 scores.

## Optional reproduction from public data

The original run used Python 3.13, PyTorch 2.5.1 with CUDA 12.1, timesfm 3.0.1, NumPy 2.5.3, pandas 2.3.3, PyArrow 25.0.1, requests 2.34.2 and huggingface-hub 1.30.0. The timesfm package includes both interfaces. In a separate environment with the appropriate PyTorch build, download the pinned data and checkpoints into the standard Hugging Face cache or set `HF_HUB_CACHE` to an alternative cache root.

~~~bash
hf download autogluon/fev_datasets --repo-type dataset --revision d3e7e720f4158eab03ebcb021f1cce779cd92acc --include '*.parquet'
hf download google/timesfm-2.5-200m-pytorch config.json model.safetensors --revision 1d952420fba87f3c6dee4f240de0f1a0fbc790e3
hf download google/timesfm-3.0-pytorch config.json model.safetensors --revision 297aa8f81ab7e152fa70c00de64e2da596d50572
~~~

The following commands reproduce the original hardware allocation. The main calculation used GPU 0 for fev-bench and for 190 of 194 standard GIFT-Eval comparisons of a task and model. The extra calculation used CPUs for the last four GIFT-Eval tasks of TimesFM 3 and the continuous head of TimesFM 2.5. To use only CPUs, replace the three Python calls with `nice -n 15 env CUDA_VISIBLE_DEVICES='' python -B predict.py`. Each pass streams the 55 GIFT data files through temporary storage unless you supply `--gift-root PATH` to a local copy of the snapshot. Numerical differences across devices can change close rankings.

~~~bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
nice -n 15 env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python -B predict.py --device cuda --part main
nice -n 15 env CUDA_VISIBLE_DEVICES='' python -B predict.py --device cpu --part extra
nice -n 15 env CUDA_VISIBLE_DEVICES='' python -B predict.py --part combine
~~~

The final command writes `new/scores.csv` and prints the estimates. To repeat the calculation without loading models, run `python -B check.py --scores new/scores.csv`. This checks the sample and consistency across periods without requiring the same numerical estimates.
