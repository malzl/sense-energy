# Reproducing the numerical results

The manuscript contains all proofs, figures and tables. This optional code archive provides a reference implementation and checks. It contains no meter observations, site identifiers or model weights.

## Local checks

Use Python with NumPy, pandas, SciPy and Matplotlib. The interval assignment implementation and its basic tests need only NumPy. Run the following commands at the root of the extracted archive.

```sh
python reproduction/checks.py
python reproduction/synthetic.py
python analysis/verify.py
python analysis/figures.py
python analysis/tables.py
```

- `interval_assignment.py` accepts forecast paths of shape (members, times) and quantiles of shape (times, probabilities). Additional leading batch dimensions are optional. The function `from_grid` accepts the evaluated midpoints and boundaries directly.
- `checks.py` tests feasibility, tie handling and optimality for fixed labels. `synthetic.py` recomputes the Gaussian scores in Figure 2 and the common level experiment in Appendix I.
- `verify.py` reconstructs public estimates and paired intervals from task averages. It compares all shared contrasts from two runs of the clinical experiments. Both runs use the same cases and random seeds. Only aggregate clinical results are included. Those comparisons check numerical agreement and cannot validate the original meter observations.
- `figures.py` produces the five vector figures from synthetic paths and aggregate scores. `tables.py` prints numerical rows for the ensemble size, sensitivity, thinning and temperature tables.

## Fixed duration experiment

Install PyArrow as well. Set `FEV_DATA` to the root of the local [fev datasets](https://huggingface.co/datasets/autogluon/fev_datasets/tree/d3e7e720f4158eab03ebcb021f1cce779cd92acc) snapshot. The required folders are `jena_weather/10T`, `ETT/15T`, `solar_with_weather/15T` and `kdd_cup_2022/10T`.

```sh
python reproduction/public_profiles.py
```

This independently computes the central rate comparisons at all five frequencies for eight paths and at the finest frequency for 16 and 32 paths. It checks all 140 means against the supplied tables. It does not download the data or save individual forecasts.

## Score files

The primary public files have prefix `expanded_envelopes`. The two main clinical comparisons have prefix `clinical_bands`. The suffix `extra` denotes the dates outside the initial clinical sample. The files with suffix `_raw` contain public task means only. Files with suffix `_scores` report percentage reductions relative to the method in the reference column. The columns `low` and `high` contain paired interval endpoints. The fields `step`, `increment`, `ramp`, `peak`, `average` and `displacement` denote individual values, signed changes, the largest absolute change, the maximum, the mean and absolute endpoint displacement.

The PathFM reference is `native`. The fixed values at probability k/(m+1) are `ecc`, and the fixed midpoints are `rank`. The proposed method is `interval_envelope` on public cases, `base_alt_interval_envelope` and `weather_alt_interval_envelope` for clinical cases, and `proposed` in the initial sensitivity analysis and Gaussian study. The `interval` method stops before the final projection.

The package supports checks of the primary calculations without access to foundation model weights. It omits the original model inference pipelines, the licensed clinical panel and the private archives required to repeat those forecasts.
