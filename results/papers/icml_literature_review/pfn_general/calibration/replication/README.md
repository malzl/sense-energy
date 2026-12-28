# Forecast resolution on observed weather and energy profiles

[Data selection](sources.csv) · [Series scores](raw.csv) · [Comparisons](results.csv) · [Ten draws of the path subset](repeats.csv) · [Implementation](profiles.py) · [Checks](checks.py)

A finer time grid increased the error of rank matching for the largest change even when the forecast always covered the same 24 hours. The effect was largest for atmospheric pressure. With eight paths, the ratio of CRPS under conventional ensemble copula coupling (ECC-Q) to the expected CRPS of a random subset rose from 1.14 at six-hour intervals to 19.61 at ten-minute intervals. For solar generation the corresponding ratios were 0.95 and 1.04. A common time grid across targets would conceal this difference.

## Design

We used [public fev datasets](https://huggingface.co/datasets/autogluon/fev_datasets/tree/d3e7e720f4158eab03ebcb021f1cce779cd92acc). This is a custom rolling comparison. The forecast consists of historical profiles. No model was trained, and no forecast from the foundation models enters the analysis.

Table 1 identifies all nine series. The times refer to labels in the public files. They need no conversion to a physical time zone. The KDD competition records in particular use an index of days. Their dates in the processed files provide ordering only. The last 100 eligible starts in each series yield 900 series and start combinations. This count includes multiple series on the same day.

| Target | Public dataset and column | Series | Interval | Cases |
|---|---|---|---:|---:|
| Atmospheric pressure | jena_weather/10T, target_0 | item_0 | 10 min | 100 |
| Air temperature | jena_weather/10T, target_1 | item_0 | 10 min | 100 |
| Transformer oil temperature | ETT/15T, OT | ETTm1 and ETTm2 | 15 min | 200 |
| Wind turbine active power | kdd_cup_2022/10T, Patv | 1, 45, 90 and 134 | 10 min | 400 |
| Solar generation | solar_with_weather/15T, target | 0 | 15 min | 100 |

The public metadata link to [GIFT-Eval for Jena](https://huggingface.co/datasets/Salesforce/GiftEval/tree/main/jena_weather), [the transformer dataset](https://github.com/zhouhaoyi/ETDataset), [the wind forecasting competition](https://arxiv.org/abs/2208.04360) and [the solar dataset](https://www.kaggle.com/datasets/samanemami/renewable-energy-and-weather-conditions). Jena column names are generic in the public cache. The [field descriptions](https://carlahq.eu/datasets/jena-weather-1h/) for the hourly version identify the first two columns as pressure in hPa and air temperature in degrees Celsius. We checked these labels on the ten-minute data. The approximation \((T+273.15)(1000/p)^{0.286}\) reproduced the third column, potential temperature, within 0.021 K on all 52,695 rows with three finite values.

1. For each series, form all 24-hour profiles from noon to the next noon, including both endpoints. Exclude a profile if any value is missing on the original grid. At each start, take the latest 64 complete profiles whose end strictly precedes that start. No observations of the profile under assessment enter its forecast. We use 100 starts per series because some turbines have fewer than 120 eligible complete profiles. The four turbine identifiers span the range of identifiers.
2. Select \(m=4,8,16,32\) profiles without replacement from the 64. Use prefixes of the same random permutation at each start. The 64 profiles supply an empirical distribution for each time, so the selected paths and the target marginal distributions share the same source. The question is whether replacing the individual values to represent these marginal distributions better distorts changes along the paths.
3. Keep the same profiles, endpoints and random permutation for all time grids. Take observations at \(N=4,12,24,48\) equal intervals and at the original 96 or 144 intervals. Each grid has \(N+1\) observations. We subsample the original series without interpolation or averaging.
4. Calculate CRPS for each individual time, the absolute displacement between the first and last observations, and the maximum absolute rate \(R=N\max_{1\le j\le N}|y_j-y_{j-1}|\) per day. Within each grid, the CRPS ratio for the rate is identical to that for the largest absolute change since both scores scale by \(N\). Average losses across the 100 starts and across series of the same target before taking ratios.
5. Separately, compare a forecast CDF \(G\) to the empirical CDF \(F\) of all 64 profiles on each quantity. The columns ending in “excess” give \(\int(G-F)^2\,dx\). This is the expected excess CRPS if the source distribution is correct. The forecasts of actual outcomes do not require this assumption.

## Assignment methods

The baseline called “native” in the files keeps the selected profiles unchanged. The separate column named “native” in [series scores](raw.csv) gives the number of intervals on the original measurement grid. Conventional [ECC-Q](https://arxiv.org/pdf/1302.7149) uses quantiles at \(j/(m+1)\), \(1\le j\le m\). Midpoint matching uses \((j-1/2)/m\). We average the two adjacent order statistics at an exact empirical CDF boundary and otherwise use the inverse empirical CDF. Ties in the path ranks use the random order of the selected profiles, shared across times. Fixed assignment uses six column sweeps and two sweeps over pairs of paths with penalty four. Interval assignment starts from this solution and adds six column sweeps with one value per probability interval, as in the [finite resolution study](../resolution.md). Projection alone uses the closest value within each interval given the original ranks. The Gaussian filter smooths midpoint corrections with standard deviation 1.5 time steps.

Whole path selection uses all 64 trajectories and selects a subset deterministically. At step \(k+1\) it chooses the remaining profile \(v\) that minimises the sum of squared marginal CDF distances to the full empirical distribution after admission of that profile. Let \(d\) denote the sum of absolute differences over time, \(x_i\) the 64 profiles, and \(A_k\) the set of selected profiles. The terms that vary with the candidate are proportional to
\[
  \frac1{64}\sum_i d(v,x_i)-\frac1{k+1}\sum_{a\in A_k}d(v,a).
\]
This follows by expanding the absolute-distance representation of expected CRPS. The procedure can outperform an assignment when all source paths remain available, although it cannot ensure one value per marginal interval. The fixed, interval and filter procedures only use the selected profiles and supplied marginal quantiles.

## Expected CRPS of a random subset

Consider a scalar summary of each of \(B\) fixed profiles. Let \(z_i\) denote its value, \(F_B\) the equally weighted empirical distribution and \(y\) the observation. Define
\[
  A=\frac1B\sum_i |z_i-y|,\qquad
  D=\frac1{2B^2}\sum_{i,j}|z_i-z_j| .
\]
Then \(\operatorname{CRPS}(F_B,y)=A-D\). Draw \(m\) distinct indices uniformly without replacement, and let \(F_m\) denote the empirical distribution of their values. Each index enters with probability \(m/B\), so the expected first term is \(A\). Each ordered pair of distinct indices enters with probability \(m(m-1)/(B(B-1))\). Equal indices contribute zero. After division by \(2m^2\), the expected second term is \(B(m-1)D/(m(B-1))\). Thus
\[
 E[\operatorname{CRPS}(F_m,y)\mid z_1,\ldots,z_B,y]
 =\operatorname{CRPS}(F_B,y)+\frac{B-m}{m(B-1)}D.
\]
We use \(B=64\). This expression integrates over the choice of profiles conditional on the available histories and observed outcome. It also applies separately to each lead. Enumeration for \(B=6\) and \(m=1,2,4,6\) verifies the formula. We use the ordinary empirical CRPS for the delivered forecast, including equal indices in the denominator.

## Results

Table 2 compares rate CRPS at eight paths. Each numerator averages over ten random permutations per case, and each denominator is the exact expected score above. Whole path selection is deterministic. A ratio above one indicates a higher error than the expected error of the original subset. The second column uses four intervals. All remaining columns use the original measurement frequency.

| Target | ECC-Q at 6 h | ECC-Q | Midpoints | Fixed assignment | Interval assignment | Gaussian filter | Whole path selection |
|---|---:|---:|---:|---:|---:|---:|---:|
| Atmospheric pressure | 1.14 | 19.61 | 26.68 | 15.07 | 4.28 | 5.62 | 0.99 |
| Air temperature | 0.94 | 6.93 | 9.06 | 4.74 | 1.54 | 1.54 | 0.98 |
| Transformer oil temperature | 0.99 | 3.58 | 4.69 | 2.46 | 1.18 | 1.20 | 0.97 |
| Wind turbine active power | 0.98 | 1.33 | 1.74 | 1.08 | 0.98 | 0.99 | 0.90 |
| Solar generation | 0.95 | 1.04 | 1.14 | 1.01 | 1.00 | 0.99 | 0.95 |

The error at individual times moved in the opposite direction. For the first random permutation and the original grids, ECC-Q reduced mean marginal CRPS by 2.37% to 8.66% across the five targets relative to the selected profiles. For atmospheric pressure the actual largest ten-minute change averaged 0.287 hPa. The mean predicted value was 0.262 hPa for the original profiles, 2.497 hPa for ECC-Q, 3.337 hPa for midpoint matching and 0.851 hPa for interval assignment. Fixed quantiles can impose abrupt changes when neighbouring profiles exchange ranks. The bound for a uniform distribution in the [theoretical example](../resolution.md) does not give a lower bound for these nonuniform, time-varying distributions.

The [single permutation results](results.csv) give percentage reductions relative to that permutation of the subset. The [repeat results](repeats.csv) report percentage reductions relative to each named reference, including the exact expectation. Convert a gain to a score ratio by \(1-\text{gain}/100\). The 95% intervals use 2,999 sets of exponential weights shared within 14-day blocks of the recorded dates. All series within a target share block weights. The blocks number eight or ten. Forecasts in different blocks can use some of the same 64 historical profiles. These intervals describe sensitivity to time blocks and cannot establish independence across them.

The sample is deliberately small in the number of physical systems, and the forecasts ignore covariates and recent conditions. The solar and wind profiles include all finite measurements as supplied, with no attempt to remove equipment outages. The grids, ensemble sizes and permutations reuse the same 900 outcomes. The evidence supports a time resolution effect under this empirical forecast and differs from an assessment of general forecasting skill.

## Reproduction

From this directory with the cached public files and the project environment, run the following commands. The programs use two CPU workers. The checks include agreement of the prescribed quantiles with a separate calculation, unchanged endpoint scores under grid thinning for ordinary rank forecasts, feasibility of all interval values, and direct enumeration of the subset expectation.

~~~bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
V="$PWD/../../../../../../.venv/bin/python"
"$V" -B profiles.py
"$V" -B checks.py
~~~
