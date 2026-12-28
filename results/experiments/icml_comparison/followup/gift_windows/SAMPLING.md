# Forecast windows from GIFT-Eval

We sampled 5,139 forecasts across the 97 tasks in [the public comparison](../gift/public_tasks.csv). These forecasts contain 1,417,353 observed target values. For 71 tasks we drew 64 forecasts. For the other 26 we retained every forecast, including two tasks with just two forecasts each. An average that weights tasks equally gives those tasks as much weight as a task with 64 forecasts. Tasks can also use the same series at different resolutions and horizons.

## Task definitions

We used the [GIFT-Eval data](https://huggingface.co/datasets/Salesforce/GiftEval/tree/30841734ac5cfddbd0c3bad6d09d2b6b32becbb0) and the [benchmark definitions for forecast horizons and windows](https://github.com/SalesforceAIResearch/gift-eval/blob/ba660bb5c2a51e4a823b1fce8ac4b413224f4c55/src/gift_eval/data.py). The [index](index.csv) lists the series count, number of target variables, minimum series length, forecast horizon, number of evaluation windows and number of sampled cases for each task. The six M4 frequencies count as a single dataset in the dataset column.

For a forecast horizon of H steps and a shortest series of L steps, GIFT-Eval takes the ceiling of 0.1 L / H, with a minimum of one window and a maximum of 20. M4 uses one window. Each series ends with that number of consecutive windows, each H steps long. For a series with multiple variables we considered each target variable separately, which gave 371,330 combinations of series, variable and forecast window across all tasks. We did not use covariates.

## Sampling and missing observations

We drew combinations without replacement within each task. The random order used the task index and the seed 482017. We took the most recent 512 historical readings or the complete available history, whichever was shorter. We skipped 33 candidates for which the retained history or the target window had no observed value. After each exclusion we advanced to the next randomly selected combination until we reached 64 cases or exhausted the task.

We replaced a missing value in the history by the last available observation within that input. Values before the first observation became zero. We left missing target values unfilled. Each compressed file contains a single task. The file name uses the numeric task identifier with three digits. For example, 031.npz contains the hourly ETT1 forecasts at 720 steps. The array x uses leading NaNs only for padding to 512 positions. The array y contains the following H readings. The fields row, column and window start at zero. The field end is the index of the first target time in the original series.

## Checks and reproduction

We verified the shapes, padding, window counts, number of valid observations and uniqueness of sampled combinations for all 97 tasks. We also compared the 113 retained forecasts for hourly ETT1 against the GluonTS test generator that GIFT-Eval uses. The histories and targets agreed exactly for all three horizons. Additional tests use series of different lengths with missing values. These checks cover the sampled cases and the forecast windows. They do not establish equivalence to a leaderboard score that uses the full set of cases or different scoring rules.

Run these commands from the repository root. The [sampler](../../../../../code/scripts/icml_comparison/followup/gift_windows/sample.py) reads the task list above. A fresh run streams 55 public data files through temporary storage, with up to three files in progress. The combined size of those files is 1.18 GB. The sample and metadata occupy about 7.2 MiB. The sampler reuses completed samples in subsequent runs. The [ETT1 comparison](../../../../../code/scripts/icml_comparison/followup/gift_windows/verify_ett.py) accepts a local path to the hourly ETT1 Arrow file as an optional argument and otherwise fetches the public file.

~~~bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
folder=code/scripts/icml_comparison/followup/gift_windows
nice -n 15 .venv/bin/python -B "$folder/sample.py"
nice -n 15 .venv/bin/python -B -m pytest -q -p no:cacheprovider "$folder/test_gift_windows.py"
nice -n 15 .venv/bin/python -B "$folder/verify_ett.py"
~~~
