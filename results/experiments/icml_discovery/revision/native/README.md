# PathFM forecasts for weekly electricity demand

We used the [PathFM release from AutoGluon](https://github.com/autogluon/PathFM/tree/8a3a42c05ce84981bc0fa292d5503b3f2ea22a8b) and the [PathFM-125M checkpoint](https://huggingface.co/autogluon/pathfm-125m) for local noncommercial research. The release and checkpoint specify CC BY-NC 4.0. This directory contains our analysis scripts and aggregate statistics. It excludes third party weights and individual demand records.

## Forecast specification

Each forecast uses 672 past hourly values in the original units. The sampler produces 112 trajectories for the subsequent 168 hours in one call. We used the default parallel sampler with stratified noise, one Euler step, no external covariates and no cross learning. Independent univariate inputs share a batch of at most 16 cases. The loaded checkpoint accepts up to 8,192 past observations and 480 future hours. We separately checked that the model received all 672 input values on a synthetic batch. In the first batch of each task and period, we verified that all outputs repeated exactly and that a change to all the other histories left every sample for the first history unchanged.

The source of randomness has seed 42. A separate stream index depends on the panel, period and batch offset. The order of the panels in the TASKS constant therefore matters. The raw sample files retain negative draws. The score for native PathFM uses nonnegative paths after truncation at zero and divides each path by the arithmetic mean of the same 672 historical values. The panel calculations concern forecasts that use the archived data as available at their historical issue times. Revisions and overlap of public data with pretraining remain possible.

## Reproduce the seven public panels

Use the replication package for the original forecasts from Chronos-2. Follow its guides for the five fev-bench panels, Great Britain and the 14 European countries. The three forecast scripts can write into a common directory ARCHIVES. Set REP to the root of the replication package. Set FEV, NESO and EUROPE to their respective source folders, PATHFM to a checkout of the linked commit, MODEL to a local directory with config.json and model.safetensors, and WORK to a fresh private directory. CAP points to the companion directory with study.py. Run the following in this directory.

~~~sh
umask 077
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PATHFM/src"
python -B prepare.py "$REP" "$WORK" "$FEV" "$NESO" "$EUROPE"
python -B sample_paths.py "$MODEL" "$WORK" "$WORK" --device cuda
python -B score_native.py "$REP" "$WORK" "$ARCHIVES" "$WORK" "$WORK/public.csv" --per-case "$WORK"
python -B revise_native.py "$REP" "$WORK" "$ARCHIVES" "$WORK" "$CAP" "$WORK/revisions" "$WORK/revised" --jobs 4
~~~

The reference run used a single NVIDIA A100, automatic mixed precision, Python 3.13, torch 2.5.1+cu121, chronos-forecasting 2.3.1, transformers 5.16.1, safetensors 0.8.0, huggingface-hub 1.30.0, numpy 2.5.3, pandas 2.3.3, pyarrow 25.0.1, numba 0.68.1 and scipy 1.18.1. The source checkout was on PYTHONPATH. A CPU check of the sampler used the 20 GEFCom 2014 test cases. Hardware and precision affect the draws. The sampling script verifies both checkpoint files by SHA-256. The preparation and scoring scripts verify the hashes of the original public targets and forecasts. For a short test, append `--tasks proenfo_gfc14` to the last three commands.

Ontario and Brazil use context files from the companion transfer directory. For each panel, pass its context directory as the second argument to sample_paths.py and specify either `--tasks ontario` or `--tasks brazil`. The output stays in WORK. The fingerprints script accepts WORK, an output CSV filename, and the two directories via `--ontario` and `--brazil`. It records the SHA-256 digests of the public arrays in row order before and after the float32 input conversion and after inference. The reported digests were generated after inference.

## Additional weekly forecasts

The clinical panels require authorised access to SENSE. The Portuguese panels use the [ElectricityLoadDiagrams20112014 archive](https://doi.org/10.24432/C58C86) and the meter selection from the original Portuguese analysis. Both require the original weekly Chronos-2 arrays. The additional 258 Portuguese meters use exactly the same fit as the 64 original meters. The reconstruction retains each original row index and checks every normalised observed value against the archived response array. The forecasts use only the historical values for these same rows.

~~~sh
python -B prepare_weekly.py "$WORK" --clinical "$SENSE_CACHE" "$PANEL" --portugal "$PT_CACHE" "$PUBLIC" "$UCI_ZIP" "$ONLINE"
python -B sample_paths.py "$MODEL" "$WORK" "$WORK" --device cuda --tasks sites portugal_original portugal_additional
python -B score_native.py "$REP" "$WORK" "$SENSE_CACHE" "$WORK" "$WORK/sites.csv" --core --tasks sites
python -B score_native.py "$REP" "$WORK" "$PT_CACHE" "$WORK" "$WORK/portugal_original.csv" --core --tasks portugal_original
python -B score_native.py "$REP" "$WORK" "$PT_CACHE" "$WORK" "$WORK/portugal_additional.csv" --core --tasks portugal_additional
~~~

Here PANEL contains the retrospective clinical histories and measurements. PUBLIC holds the prepared Portuguese data for the first 64 meters and ONLINE contains extra_portugal.py from the original analysis. Keep all source files, contexts and forecasts in authorised private storage.

## Interpretation

In the aggregate files the reference is the Chronos-2 distribution with historical error ranks. The pathfm28 comparison uses the first 28 members of the 112 original draws. For transfer and transfer28 the ranks of the raw PathFM draws determine the order of the 28 marginal values from Chronos-2. Each marginal value appears four times for 112 trajectories and once for 28 trajectories. The code checks equality of the empirical marginal distributions and hourly CRPS. The public block calculations use the same hypothetical 332 schedules as the replication package.

CRPS uses the empirical forecast distribution with equal probability on each member. The weekly targets comprise peak demand, the largest absolute difference between consecutive forecast hours, mean demand and the lowest feasible peak with perfect foresight. The latter uses a power limit of 0.2 and an energy budget of 0.4 in units of mean historical demand and one hour. All scores and biases use a multiplier of 100. The short columns report the percentage of observations strictly above the indicated empirical quantile and the loss columns report the mean quantile loss. The reference gives each series equal weight. The 95% paired intervals use 3,999 draws of independent exponential weights on calendar blocks and series, with one common series weight per trust for the clinical analysis.

The optional experiment in revised/ fits a mixture of eight revisions to the native paths. The original, four smoothing levels and three other reorderings form the candidates. Reordering takes place within each of four fixed groups of 28 members for computational speed. Each candidate uses all 112 members for estimation and scoring. One vector of mixture weights minimises the CRPS of the maximum ramp in the earlier sample. The constrained assignment retains all readings at or above the lowest feasible peak of each trajectory. Every revised trajectory retains its original peak and lowest feasible peak under this assignment. The unconstrained assignment removes this restriction. Additional comparisons fit the average of the two scaled CRPS values. Files with the suffix paired report differences conditional on the fitted weights.
