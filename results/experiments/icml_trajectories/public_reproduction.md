# PathFM as a public trajectory comparator

## Evaluation design

We used [PathFM-125M, Yao et al.](https://arxiv.org/abs/2610.22358) in local CPU inference. Public model source at [revision 8a3a42c](https://github.com/autogluon/PathFM/tree/8a3a42c05ce84981bc0fa292d5503b3f2ea22a8b) and [weights at revision 18038c9](https://huggingface.co/autogluon/pathfm-125m/tree/18038c93c5188de3323c036c902821102d9e4179) were fetched from the official repositories. We validated the SHA-256 digest of the weights (69ad3b4b9ed31677e09b54c5acde2a1fb3e6c2e4021ecd4fd6f36905970c01d2) and configuration before inference. No weights or third-party source files accompany these results. Refer to the model repository for the non-commercial terms.

* Redset includes all 1,866 test days across 63 database instances. The holdout has 30 distinct dates, which span only three 14-day resampling blocks.
* Electricity includes 1,280 observations across 64 meters and 350 dates. We selected one observation from each of 20 consecutive chronological strata per meter. The strata split eligible records into groups of as nearly equal size as possible. NumPy generator seed 413 fixes the draw before scoring.
* Both domains use 28 consecutive calendar days ending two days before the target, with no exogenous covariates. We generated 96 half-hours and scored only the final 48 slots. The 28 simulated paths used a single parallel sampling step with stratified source samples. We called the default sampler with inference seed 42 and a different stream key for each batch of 20 observations, equal to the zero-based row offset. We processed records in series and date order.
* No input was missing for Redset. The electricity panel excludes clock-change days. When one appeared among the 28 calendar days (203 of 1,280 histories), each missing value was replaced with its counterpart exactly one week earlier. The historical benchmark instead uses the previous 28 complete days and can therefore reach further back.
* The [PathFM paper, Appendix B.2](https://arxiv.org/pdf/2610.22358#page=17) lists Electricity among training sources and reports exclusion of fev-bench datasets and GIFT-Eval test periods. The electricity evaluation used a separately chosen 2014 period, so overlap with pretraining cannot be ruled out. Redset is a fev-bench dataset.
* Each public evaluation ran on four CPU threads on a shared machine. Inference took approximately four minutes for Electricity and five and a half minutes for Redset, excluding model loading and data preparation.

## Reading the results

Tables `redset.csv` and `electricity.csv` contain aggregate scores on matched samples. All methods use the same evaluation records within a table. Point estimates give equal weight to each time series. The `diff` column subtracts the named reference from the named method. Positive values favour the named method for simulated reduction and favour the reference for CRPS. Resampling pairs whole series and 14-day calendar blocks across all approaches. Intervals use 3,999 sets of exponential weights and condition on model fits, selected series and dates. The estimates remain exploratory.

* `nested_three_half` corresponds to `nested_mix` in the main study. For each of three training seeds, the historical and learned distributions are averaged before scoring. The output averages the resulting scores across model fits. `nested_three` omits this historical mixture. `nested` and `nested_half` use the first fit only (seed 413).
* `whole_day` uses the subset of the last 28 complete days that matches the target day type (weekday or weekend). It samples 28 profiles at equal intervals from this chronological list, with repeats. `levels` uses all of the last 28 complete days. The suffix `_half` indicates an equal mixture with `whole_day`.
* `pathfm` uses native PathFM scenarios with negative values clipped to zero. Clipping affected 7,374 of 1,720,320 values (0.43%) for Electricity and 74,735 of 2,507,904 values (2.98%) for Redset. `pathfm_ranks` uses the trajectory ranks before clipping to reorder each half-hour of `whole_day`. The latter comparison fixes every marginal value and varies only temporal dependence. These two alternatives and their mixtures are evaluated on the same realised data.
* `duration` reports the CRPS in hours for the smallest interval containing all near-maximum readings, averaged across four bands. Durations above six hours share a final category of 6.5 hours. `duration_first` uses only the first margin band. `gap` is CRPS on the shared discretisation of the four-hour gap with an upper bound at 20% of historical mean demand. `gap_exact` uses the ordinary unrounded empirical distribution for path methods and the band distribution for learned methods and their mixtures. `four` is the percentage of nominal capacity reflected in a lower maximum for a four-hour interval and capacity of 10% of historical mean demand. `nine` averages over all nine combinations of durations and capacities.
* All interventions are ideal mathematical transformations. A query count is not a measure of computational cost. The reduction in the transformed maximum does not establish achievable reductions in electricity imports or workload.

## Reproduction without clinical records

Use the directory layout `icml_trajectories/`, `icml_spans/` and `icml_public/` under one parent. First run the public panel and model preparation instructions for both public datasets in the sibling directories. These comparisons use the existing three fitted nested models and test inputs. The required trajectory scripts are `public_inference.py`, `public_score.py`, and `trajectory_metrics.py`. Clinical scripts are unnecessary.

The study used Python 3.13.13, PyTorch 2.5.1+cu121 on CPU, chronos-forecasting 2.3.1, Transformers 5.16.1, safetensors 0.8.0, einops 0.8.2, NumPy 2.5.3, pandas 2.3.3 and SciPy 1.18.1. We imported the unmodified model code directly from the pinned source. Some local versions differ from those in the upstream packaging metadata.

Run from the study root, with the Python environment activated, and adjust P to the trajectory folder if necessary.

```bash
export P=results/experiments/icml_trajectories
export D="$(mktemp -d)"
mkdir -p "$D/model"
git clone https://github.com/autogluon/PathFM.git "$D/PathFM"
git -C "$D/PathFM" checkout --detach 8a3a42c05ce84981bc0fa292d5503b3f2ea22a8b
model_url=https://huggingface.co/autogluon/pathfm-125m/resolve/18038c93c5188de3323c036c902821102d9e4179
for filename in config.json SHA256SUMS model.safetensors
do
  curl --fail --location --output "$D/model/$filename" "$model_url/$filename"
done
(cd "$D/model" && sha256sum --check --ignore-missing SHA256SUMS)
export PYTHONPATH="$D/PathFM/src"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for domain in redset electricity
do
  python -Bu "$P/public_inference.py" "$domain"
  python -Bu "$P/public_score.py" "$domain"
done
```

The inference script resumes complete batches when the same temporary directory is reused. Start a new temporary directory for a different panel or model.

