# NHS comparisons against trajectory forecasts

## Interpretation

The sample of 1,540 site-days contains one random day from each of 20 chronological strata within each of 77 clinical sites. The strata split eligible records into consecutive groups of as nearly equal size as possible. NumPy generator seed 413 fixes the draw before scoring. The sample covers 306 distinct dates. Clinical records are restricted. Only aggregate comparisons appear here.

We evaluated the public [PathFM-125M model of Yao et al.](https://arxiv.org/abs/2610.22358) in two ways. The native forecast uses meter history alone. A second forecast uses the ranks of the simulated trajectories at each half-hour to permute the same marginal values from Chronos-3 Large that the historical methods use. The rank comparison controls the marginal forecast. Native model results reflect differences in context length and weather inputs as well as dependence. The neural model has also learned from earlier observations at the same sites. Neither the native comparison nor the rank comparison measures zero-shot transfer across sites.

The model takes the last 1,344 archived context readings up to the study cutoff for the 16:30 forecast. The context includes the existing study treatment of missing readings. All selected input arrays were finite. At each origin we used 28 stratified forecast paths with one parallel sampling step. We generated 63 half-hours, discarded the 15 intervals before the target day and retained all 48 target half-hours. The native forecast clips negative values at zero, which affected 1,371 out of 2,069,760 values. We use ranks before clipping for the rank transfer. The inference seed is 42 with stream key 20 times the zero-based site index. Two batches of 20 days gave identical arrays on rerun. CPU inference over all 1,540 examples took 254 wall-clock seconds on a shared machine with four threads, excluding model loading and data preparation. No timing comparison with other methods is intended.

## Reading the aggregate tables

`pathfm.csv` contains the subset and `dependence.csv` the full 21,240 site-days. Each method uses matched cases within its own table. Differences subtract the named reference. Intervals use 3,999 paired sets of exponential weights over trusts and common 14-day blocks, with equal weight per site in the point estimates. Inference is exploratory, unadjusted for multiple comparisons, and conditional on the trained forecasts and chosen subset.

* `nested_three_half` averages scores across seeds 413, 103 and 1709. Each fit contributes an equal mixture of the nested forecast and historical error ranks. This is the `nested_mix` result in the main analysis. `nested_half` uses only seed 413. The unsuffixed names `nested_three` and `nested` omit the historical mixture.
* `whole_day` is the Chronos-3 Large forecast with calendar and temperature, rearranged by the same-site error ranks from 28 earlier days. `levels` uses the rank of the earlier metered imports. `weekday` uses the last 28 complete days of the same type (weekday or weekend), with the latest possible donor two days before the target. Holidays follow their actual day of the week. `gaussian` estimates a rolling Gaussian copula from midpoint normal scores of the error ranks. For each of 28 paths a vector of 28 independent standard normal variables multiplies the 48 by 28 normal-score matrix. Ranking the resulting 28 draws at each time preserves exactly the original marginal values. A single fixed draw is used. `independent` permutes the same values separately within each time slot.
* `pathfm` denotes native PathFM scenarios, `pathfm_ranks` their ranks on the Chronos-3 margins. The suffix `_half` always means an equal mixture with `whole_day` before evaluation or selection.
* `duration` is the CRPS in hours for the shortest contiguous interval containing all near-peak readings, averaged over four margin bands. Durations above six hours are grouped into a final category of 6.5 hours. `duration_first` uses only the first band. `gap` is the shared binned CRPS for the four-hour gap with an upper bound at 20% of historical mean demand. `gap_exact` uses the unrounded empirical distribution for path methods and the learned band distribution for neural methods, including mixtures with a neural method. `four` and `nine` give the percentage of nominal capacity that reduced the simulated maximum for the four-hour, 10% setting and averaged equally across all nine settings.
* `positive` counts series with a positive method-minus-reference contrast. For a CRPS this means that the forecast had a higher loss. For a simulated reduction it denotes a larger achieved fraction.

## Reproduction

The following commands assume the authorised study checkout with the private panel and the three nested checkpoints produced by the sibling `icml_spans` scripts. Run them from the repository root. All sample arrays remain in the private temporary directory. Place neither those arrays nor the external model weights in a public release.

The run used Python 3.13.13, PyTorch 2.5.1+cu121 on CPU, chronos-forecasting 2.3.1, Transformers 5.16.1, safetensors 0.8.0, einops 0.8.2, NumPy 2.5.3 and pandas 2.3.3. These local versions differ from some of the constraints in the PathFM packaging metadata. We imported the unmodified source from its pinned revision. The [repository](https://github.com/autogluon/PathFM/tree/8a3a42c05ce84981bc0fa292d5503b3f2ea22a8b) provides the code and [Hugging Face](https://huggingface.co/autogluon/pathfm-125m/tree/18038c93c5188de3323c036c902821102d9e4179) the model, under the posted non-commercial research terms. The model weights passed the published SHA-256 check.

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
.venv/bin/python -Bu "$P/pathfm_inference.py"
.venv/bin/python -Bu "$P/score_paths.py" pathfm
.venv/bin/python -Bu "$P/score_paths.py" full
```

