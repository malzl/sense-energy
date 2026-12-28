# Path forecast controls

The pilot uses 7,075 selected cases across 31 public tasks and 2,048 SENSE site days. The latter span 77 sites in 18 trusts. These are local comparisons on a subset of the benchmark. The models receive univariate histories. The scores do not reproduce the full benchmark with the original adapters or covariates.

## Reproduce the controls

Run the following commands at the repository root after `forecast.py` has produced the quantiles. The controls only use the CPU.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -B -m pytest -q -p no:cacheprovider code/scripts/icml_path_pilots/baselines_test.py
.venv/bin/python -B code/scripts/icml_path_pilots/baselines_run.py
```

Use `--models base` or `--tasks sense` for a subset, `--wait 1200` to allow time for each incoming forecast, and `--force` to repeat the run after a change to the code. Without `--force`, the script reuses outputs newer than the forecast file. The arrays under `results/experiments/icml_path_pilots/controls/{model}/{source}.npz` contain individual forecasts for local scoring. Do not release SENSE arrays.

For each source, `panel.inputs` defines the case order. The script checks IDs, horizon and issue gap against the forecast file. In SENSE the issue time is 16:30. The sample includes cases with at least 64 completed prior days for the same site, as required by a separate comparator. The AR controls do not fit residuals on those days. They use the full available context, up to 8,192 steps. Both model queries omit the 15 steps between the issue and the target day from the returned forecast. The first signed difference within that day ends at the second step. Accordingly, the sampler discards the first difference prediction. No observation in the gap enters either query.

## Comparisons

These are reimplementations. The two versions of each control distinguish a change in temporal dependence from a change in marginal samples.

| Output | Dependence | How each step receives its values |
|---|---|---|
| `baron` | Gaussian AR(1) from the context | Independent paths with an incremental quantile function and exponential tails |
| `asktwice` | Calibrated chain from the level and difference forecasts, with a shared scale within each path | Independent paths with quantiles interpolated in normal scores |
| `baron_rank` | Same latent chain as `baron` | Assign 32 fixed marginal values by rank |
| `asktwice_rank` | Same latent chain and scale as `asktwice` | Assign the same 32 fixed marginal values by rank |
| `daily_extrema` | Gaussian AR(1) with coefficient 0.9 | Rescale each path to match the forecast maximum and minimum over the horizon |

For the first two rows, both samplers receive the 21 quantiles at 0.01, 0.05, 0.10, …, 0.95 and 0.99. We interpolate and extrapolate in normal scores and sort crossings. The interval for clipping level quantiles and generated values extends three observed ranges beyond each end of the context, as specified in [Ask Twice, Appendix B](https://arxiv.org/html/2612.23306v1). We do not apply the level range to signed differences. The sampler imposes no zero floor. The input SENSE level and aggregate quantiles already have a zero floor in `forecast.py`.

For the rank comparisons, we interpolate sorted native quantiles in probability at the midpoints of 32 equal probability intervals and hold endpoint values constant outside the grid. Both methods have identical empirical marginal distributions at every step. The runner checks this equality after conversion to float32. These variants help isolate the effect of dependence when 32 independent paths give a noisy approximation to each marginal.

### History and difference queries

The [history copula of Baron et al.](https://arxiv.org/html/2510.02224v1) uses the Pearson correlation of adjacent, finite pairs in the raw context. We set the correlation to zero when either vector has zero variance or there are too few pairs. For the independent paths we interpolate inside the grid in probability and use the two extreme knots at each end to fit the exponential tails of [Park et al.](https://arxiv.org/pdf/2111.06581). We use two unconstrained tails. This choice differs from implementations that force a lower bound of zero on positive series.

For [Ask Twice](https://arxiv.org/html/2612.23306v1), the three symmetric quantile ranges with upper probabilities 0.75, 0.90 and 0.95 each give a scale estimate after division by the corresponding standard normal range. Their mean estimates the scale of each level or increment. For each adjacent pair we divide the two level scales and the increment scale by the largest of the three. If all three vanish we retain zeros. For rescaled values `a, b, d`, the target correlation equals `(a² + b² − d²) / (2ab + 10⁻⁹)` clipped to [−0.99, 0.999].

To map this correlation to the latent Gaussian chain we use 64 quadrature nodes and a Hermite expansion through degree 12. We bound the target by the attainable endpoint correlations before 20 bisection steps on the appropriate side of zero. For a constant marginal we retain the target as the latent correlation. Each path shares one independent chi-square variate with eight degrees of freedom across its steps. We divide the Gaussian chain by the square root of that variate divided by eight and apply the Student CDF. The calibration applies to the Gaussian chain. The final Student copula can change the realised correlation.

### Aggregate controls

Only Chronos-3 Base supplies native aggregate quantiles here. For `daily_extrema` we first construct paths by rank. We then assign the forecast maxima and minima by their respective ranks across paths. When an assigned minimum exceeds its maximum, we cap it at that maximum. A linear transformation preserves the relative heights in each path. The range denominator has a floor of 10⁻⁹ and a constant path maps to the lower endpoint. This control can change individual step distributions.

The CPU function also implements `implied_ar`. For each case it tests 12 coefficients in `AR_GRID`, reuses the same innovations, and minimises the sum of squared distances between sorted sample and forecast quantiles across supplied windows. The statistics are the window mean, maximum and minimum. Both sums are divided by window length before comparison. The caller must omit any windows withheld for evaluation.

## Additional controls and full SENSE comparison

The following commands reproduce the additional controls. The forecast command uses local weights on physical GPU 0 with a maximum batch of 32. The other three commands use the CPU.

```sh
.venv/bin/python -B code/scripts/icml_path_pilots/baselines_extra.py pilot
.venv/bin/python -B code/scripts/icml_path_pilots/baselines_extra.py shuffle
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 /home/malzn/fm-envs/chronos3/bin/python -B code/scripts/icml_path_pilots/baselines_full.py forecast
.venv/bin/python -B code/scripts/icml_path_pilots/baselines_full.py controls
```

The pilot command produces `implied/base/{source}.npy` for Chronos-3 Base using all pilot masks. The shuffle command produces `implied/shuffle/{source}.npy` for SENSE only. For each forecast, we retain the 64 most recent complete days at the same site that ended by the issue time. We interpolate the probability integral transform of each half-hourly import under its historical forecast, clamp to the outermost probabilities, and add independent uniform jitter between zero and 10⁻⁶ to break ties. We draw 32 whole historical days without replacement from the 64 and use their ranks to assign the 32 native midpoint quantiles. The draw uses the seed `[729, 64, 32]`. The pilot and full comparison share the same donors on common dates.

The full comparison includes 18,535 site days. The pilot forms a subset of these cases. We use the cached level and aggregate quantiles for Chronos-3 Base. The new queries take the signed and absolute first differences of the history, respectively. Their horizon also includes the 15 intervening steps. In `base/sense_full.npz`, `qd` and `q_abs` refer to the 48 signed and absolute change forecasts for the target day at 103 levels. We query the maximum absolute change across the 47 intervals within that day (`abs_max`, 103 levels). Each singleton query, which we also supply to the projection experiment, corresponds to one such interval (`inc`, 25 levels). The first change, from the day before, is excluded from all 47 intervals.

The CPU command reads the existing aggregate cache in parts. It fits `implied_ar` on 221 masks after excluding all 48 masks whose kind starts with `held`. The pilot and full fits use different mask sets. The full command saves the six controls in `controls/base/sense_full.npz`. Independent draws have the same seed convention as in the pilot, with source `sense_full` and batch offsets within the selected cases. A batch ends after 64 cases or at the end of the current cache file.

On the 2,048 common cases, identifiers, observations, scales and thresholds agree exactly. Forecast arrays differ slightly across runs. For each array we divided the mean absolute difference by the mean absolute pilot quantile. The ratio was 0.168% for cached levels, 0.000077% for signed differences, 0.000056% for adjacent singleton maxima and 0.087% for the maximum absolute change over a day. The last comparison uses the 25 levels common to both runs. Compare methods within the same run to hold forecasts and case selection fixed.

## Interface and checks

`baselines.paths(ctx, q, qd, levels, agg=None, masks=None, agg_levels=None, *, n=32, seed=0, methods=None)` returns a dictionary with arrays of shape `(case, member, horizon)`. The context has shape `(case, history)`, and levels and signed differences have shape `(case, horizon, probability)`. If present, `agg` has shape `(case, mask, statistic, probability)` with sum, maximum and minimum in that order. Masks have shape `(mask, horizon)`. The runner draws common innovations for the same source and case batch across models. Its NumPy seed consists of 729, the first four bytes of the SHA-256 digest of the source name as a little endian integer, and the offset of the current batch of 64 cases.

Ten synthetic tests check the random walk limit, independent scalar inversion for skew marginals, constant margins, missing observations, IQF tails, the probability integral transform with ties, the Student scale, rank equality, extrema and exhaustive AR search at horizons 5, 48 and 288. The search tests include noncontiguous windows. The runner additionally checks for finite values in every output.

Run `baselines_check.py` after the pilot and additional controls. Use `baselines_check.py --full` after both full commands. The checks independently reconstruct the marginal quantiles from the original probabilities, verify the rank controls and report pilot to full discrepancies on overlapping forecasts. Separate simulated series use `synthetic_controls.py` after the synthetic model queries. This command handles only `base/synthetic.npz` and uses the same sampling procedure as the pilot.
