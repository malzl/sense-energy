# Forecast updates across eight datasets

## Rebuild the results in the paper

Figures 2 and 14 and Tables 34, 35 and 37 use the supplied aggregate results. Table 36 gives the bias after each number of passes. Figure 13 and Table 36 use the same fits, split by the origin at which each target was trained first. From this directory run the following in the environment in the parent README. Both commands work without any private data, model downloads or training.

```bash
nice -n 10 python -B paper_tables.py
nice -n 10 python -B draw.py
```

The first command compares Tables 34, 35 and 37 with the manuscript and checks the principal numerical statements. The second rebuilds Figures 2 and 14 and checks comparisons.csv against estimates.csv. In the parent directory, `python -B origin_split.py` rebuilds Figures 9 and 13 and, with `--tables`, prints Table 36, and `python -B practice/figures.py training` rebuilds Figure 7. The default destination for figures is the figures directory alongside main.tex. Set AUDIT_FIGURES to specify another directory.

## Interpret the results

The eight datasets use a common full fine-tuning procedure for Chronos-Bolt Tiny, TimesFM 3.0 and T0 gamma. Under the fixed schedule the model trains only at the earlier origin. Under the alternating schedule half of the training targets start at each origin and each target switches origin at every pass. The experiments in Appendices E and H use separate training procedures on some of the same observations. Counts of fits and comparisons across these studies should not be pooled.

- [comparisons.csv](tables/comparisons.csv) gives the benefit of updating in-sample (`training`) and held out (`withheld`) after training at the earlier origin. The gap is the held-out benefit minus the in-sample benefit, in percentage points. The paper reports the bias instead, which is in `../practice/tables/factors.csv`. The last two estimates compare the schedules on later targets at the earlier origin and at the update. A positive value favours alternating.
- [estimates.csv](tables/estimates.csv) reports all contrasts. The column stage distinguishes the number of passes chosen by validation for each schedule (selected), the common number of passes (shared), selection from the early loss alone (early_selection), fixed passes and later dates. In code and column names, midnight refers to the update even in tasks with a different origin. The keys bolt, t3 and t0 correspond to the three models in the order above. Each row gives the pooled estimate, the pointwise interval and the range over four repetitions.
- [sensitivity.csv](tables/sensitivity.csv) gives the results with and without separate series weights. The quantity abs_narrowing compares absolute gaps. The quantity narrowing compares signed gaps.
- [samples.csv](tables/samples.csv) counts targets, series, groups and dates. [validation.csv](tables/validation.csv) contains one row per fit. [epochs.csv](tables/epochs.csv) summarises the differences at each training duration.
- [halves.csv](tables/halves.csv) splits the gap and the optimism at each origin by the origin at which a target was trained first (`first_early`, `first_update`), with all targets (`all`) and the difference between the halves (`contrast`). `halves.py` computes it from the saved fits and checks the pooled rows against estimates.csv.

## Reproduce the seven public datasets

Use the parent environment with timesfm 3.0.1 and tfc-t0 0.6.1 (torch extra) for the additional models. Run the following from this directory. The installation and download commands require network access. The fev command requests the five specific files needed for the custom forecast windows in Table 34. Use the default Hugging Face cache or set HF_HUB_CACHE before downloading. The [TimesFM](https://huggingface.co/google/timesfm-3.0-pytorch) and [T0 gamma](https://huggingface.co/theforecastingcompany/t0-gamma) revisions below match backends.py.

```bash
python -m pip install 'timesfm==3.0.1' 'tfc-t0[torch]==0.6.1'
nice -n 10 python -B ../inputs.py --download --only uci bolt
nice -n 10 python -B ../noaa.py --fetch
hf download autogluon/fev_datasets --repo-type dataset --revision d3e7e720f4158eab03ebcb021f1cce779cd92acc --include 'LOOP_SEATTLE/5T/*.parquet' 'redset/5T/*.parquet' 'favorita_transactions/1D/*.parquet' 'uk_covid_utla/1D/*.parquet' 'hospital_admissions/1D/*.parquet'
hf download google/timesfm-3.0-pytorch config.json model.safetensors --revision 297aa8f81ab7e152fa70c00de64e2da596d50572
hf download theforecastingcompany/t0-gamma config.json model.safetensors --revision fef67abad3eed4f227c7b536a6e8ee4e9ab1080d
```

Run the following offline. Use one visible CUDA device per training command. The reference runs used a 40 GB A100. Assign UPDATE_RUNS to a new directory to repeat training. The programs resume from existing completed fits. Each of the 21 public combinations has 40 fits across two schedules, five folds and four repetitions. No SENSE data enter these commands.

```bash
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export UPDATE_RUNS="$PWD/../outputs/domains"
export CUDA_VISIBLE_DEVICES=0
nice -n 10 python -B test_methods.py
nice -n 10 python -B checks.py
nice -n 10 python -Bu bolt.py
for model in t3 t0
do
  nice -n 10 python -Bu fit.py "$model" --datasets uci
  nice -n 10 python -Bu cross.py "$model"
  nice -n 10 python -Bu weekly.py "$model"
  nice -n 10 python -Bu cloud.py "$model"
done
nice -n 10 python -Bu domain_scores.py
nice -n 10 python -Bu halves.py --dest "$UPDATE_RUNS/aggregates/tables/halves.csv"
nice -n 10 python -B checks.py all
```

The output under UPDATE_RUNS/aggregates/tables contains public estimates only. Compare these with the corresponding rows in tables after excluding source sense. The command checks.py all independently calculates 2,940 point estimates for the seven datasets from saved fold scores. It checks these against the local recomputation, which can vary across hardware.

The public data sources are listed in Table 34 and Appendix J. We used custom windows and excluded incomplete records. The fev snapshot supplies the field target for Seattle, Redset and admissions, transactions for Favorita and new_cases for the UK series. We treat the admissions data as a benchmark of uncertain provenance. The reporting delays and later revisions in public counts are unknown.

The model code differentiates the public predictions. For TimesFM the derivative at zero standard deviation is set to zero with a safe denominator for empty patches. For T0 gamma the context boundary is supplied to the patcher. The training code checks the forward values against the public interfaces. test_methods.py also checks the gradient convention and the equivalence of the CRPS calculation to its direct weighted form. All scripts save losses and fold assignments locally. The package contains only aggregate SENSE results.
