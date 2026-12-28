# Forecast updates across applications

This comparison uses three pretrained models on eight datasets. The public tasks use [NOAA](https://registry.opendata.aws/noaa-ghcnh/) and five collections in [AutoGluon fev_datasets](https://huggingface.co/datasets/autogluon/fev_datasets/tree/d3e7e720f4158eab03ebcb021f1cce779cd92acc). The design and chronological periods are specific to this experiment. No official fev-bench scores are claimed. The two original electricity datasets use the existing authorised local file for SENSE and the original selection of Portuguese series. The study also depends on the local NOAA manifest. See the input files in panels.py and the matching code in the sibling folders families, transfer_views and recall.

## Running on the research machine

Use the repository Python environment described in ../families/README.md. The new programs use the existing caches. Neither the data nor the model weights are part of the aggregate report. All dates in the traffic and weekly tasks are on the clocks supplied with the data. Keep per-record outputs local.

The following commands assume the environment is active, the working directory is code/scripts/icml_comparison/domains, and one free A100 with sufficient memory is assigned per command. Use the same offline package paths and memory settings as the model-family experiment. Either device can process any of these commands. Model workers can restart from completed fold files. Use the original reference fits for TimesFM 3.0 and T0 gamma on SENSE and Portugal, produced by ../families/fit.py. There are 160 such fits. The following programs add 800 more.

```bash
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
umask 077
nice -n 5 python -Bu checks.py
nice -n 5 env CUDA_VISIBLE_DEVICES=0 python -Bu bolt.py sense uci noaa seattle redset favorita cases admissions
nice -n 5 env CUDA_VISIBLE_DEVICES=1 python -Bu cross.py t3
nice -n 5 env CUDA_VISIBLE_DEVICES=0 python -Bu cross.py t0
nice -n 5 env CUDA_VISIBLE_DEVICES=0 python -Bu weekly.py t3
nice -n 5 env CUDA_VISIBLE_DEVICES=1 python -Bu weekly.py t0
nice -n 5 env CUDA_VISIBLE_DEVICES=0 python -Bu cloud.py t3
nice -n 5 env CUDA_VISIBLE_DEVICES=1 python -Bu cloud.py t0
nice -n 5 python -Bu domain_scores.py
nice -n 5 python -Bu checks.py all
nice -n 5 python -Bu figures.py
nice -n 5 python -Bu summaries.py
```

By default cloud.py runs every repetition and every fold. It also accepts repetition indices after the model name and a list of folds separated by commas in CLOUD_FOLDS. Use these options to split work if required. The weekly and cloud scripts store temporary weight copies on the device. No weights are saved to disk. The programs use the fixed snapshots in ../families/models.py and the previous Chronos-Bolt Tiny weights. The local numerical adjustment for differentiating TimesFM through zero variance is documented in ../families/README.md. Model forward checks compare output from the original interfaces with the custom training code. Annual electricity comparisons with Chronos-Bolt also verify the earlier fixed-epoch estimates.

## Sampling and timing

- Electricity uses the original SENSE and Portugal data with targets at 16:30 on the preceding day and midnight, for a full day. NOAA uses the previous issue_weather.py selection of 2025 hourly series, the two days from midnight and the previous 09:00 comparison. For all three, the evaluation periods are unchanged. The fixed learning rate, checkpoint grid and alternating schedule in this extension differ from the main paper.
- The five-minute Seattle task uses 64 of 323 detectors chosen by a fixed random sample before reading outcomes. Earlier targets fall on weekdays at 06:00, in pairs 14 days apart, repeating every four weeks. The index of the detector determines the weekday. The later evaluation uses all weekdays in October to December 2015. The public redset task uses the five-minute workload series supplied by fev. Target start is 12:00. Earlier pairs use one weekday per series, seven days apart, in March and April 2024. The later period uses all complete May targets on eligible series. These times are illustrative decisions on the supplied clock. In both tasks the early forecast precedes the block by 75 minutes.
- All daily series use a Monday to Sunday target. Compare a forecast issued a week in advance with one at the start of the week. Histories have 56 and 63 daily readings. The first later Monday is 15 August 2016 for Favorita, 23 August 2021 for UK case counts and 25 September 2023 for admissions. We step back in 70-day increments with the phase staggered by series. Retain complete pairs. Consecutive earlier records share no readings within each series. The later targets never overlap. Adjacent later histories may overlap. The data are historical records and do not reconstruct real publication delays or revisions.

Each target receives one training presentation per epoch. Validation uses the mean scaled CRPS at the two times and compares the initial weights with epochs 1, 2, 4, 8 and 16. In one schedule the issue time stays early. In the other half of the training records start at the early time and half at the update. Each record then changes time every epoch. The shared-epoch sensitivity check selects a single epoch per fold by mean validation CRPS over both schedules and both times. Training, validation and withheld sets use the same paired records for every model. Four fresh split and optimisation seeds accompany five folds. A record enters training in three fits, validation in one and evaluation in one per repetition. Repetitions and folds are not additional targets.

The score is the CRPS of a discrete distribution at the ordered deciles. Outer deciles carry mass 0.15 each and the remaining seven carry 0.10 each. Temperature and speed retain native score units. For the other datasets, scores are divided by a fixed earlier scale per series and multiplied by 100. The electricity scales follow the manuscript. Daily and cloud scales use the earlier mean absolute reading. Earlier scale estimates are used for scoring alone. Percentages compare means of scaled scores. All models use their standard input transformations. Training uses the native Chronos-Bolt masked quantile loss or a quantile loss scaled by the history standard deviation for the other two models.

Paired percentile intervals use 3,999 draws with independent mean-one exponential weights on series (trusts in SENSE) and 14-day blocks, and resample the four repetitions. The dates-only check fixes the relative weights of series within a time block and retains the resampling of repetitions. These are pointwise intervals within each experiment. They do not establish population frequencies or coverage jointly across 24 comparisons. The admissions data and the short observation period for cloud workloads limit precision.

The manuscript and earlier report folders remain independent of this extension. Outputs under results/papers/icml_forecast_domains contain no individual series or weights.

## Split by training origin, and two further schedules (22 December 2026)

`halves.py` splits the in-sample gap of the saved fits by the origin at which each target was trained first. Its output is in the paper (appendix on the eight datasets, the figure and the table on targets by first origin).

`arms.py` adds two schedules that a review asked for. **They have not been run.** `later` trains every target at the later origin only. `windows` draws a new origin per target and epoch and scores the whole window that follows. Splits, seeds, order of targets, optimiser and checkpoint rule equal those of the saved fits. Run on one free card, in this order, from this directory:

```bash
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
python -m pytest -q test_arms.py                  # CPU: batches and loss equal the saved schedules
for m in bolt t0 t3; do python -u arms.py $m --check && python -u arms.py $m; done
python arms_summary.py --dest ../../../../results/experiments/icml_comparison/domains_extra/arms.csv
```

The fits resume by file in `results/experiments/icml_comparison/domains_extra/`. Expect about 15 minutes for Chronos-Bolt Tiny, two hours for T0 gamma and two and a half for TimesFM 3.0. The quantities to report are fixed in the docstring of `arms_summary.py`.
