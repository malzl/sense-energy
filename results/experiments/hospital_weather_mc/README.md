# Temperature scenarios and hospital electricity demand

[Two-page report](results.pdf) · [Scores](scores.csv) · [Paired changes](paired.csv) · [Direct Chronos-3 experiment](chronos/README.md)

## Interpretation

On this sample, the 51 calibrated temperature trajectories were sufficient to estimate the predictive distribution of electricity imports under the fitted response model. For daily peaks, the reduction in scaled CRPS from 9,996 draws relative to 51 standard quantiles was 0.00061 percentage points. Moving those 51 quantiles to the centres of equal probability intervals reduced the difference to 0.00006 points. The existing Chronos-3 forecast with issued temperature remained more accurate than the experimental regression on the same cases.

The separate [peak analysis](tigge/chronos_spread_pairs.csv) supports recalibration of the existing peak forecasts on earlier electricity data. A term that changes with daily ensemble spread gave no clear gain over a fixed term. These findings are exploratory. We compared several variants on a previously examined test period. A later period would be needed to confirm the improvement.

## Data and forecast timing

* The study uses the eligible day-ahead cases in the hospital forecast archive. The forecast issue is 16:30 local time for the next local day. We omit days when the clocks change, retain observed half-hours for the marginal forecasts and require all 48 imports for daily maxima. A peak is the maximum half-hourly import in kWh.
* The primary weather input is ECMWF IFS ENS at 00 UTC, with 51 members including the control. We assume the forecast was available at issue. Archived runs do not establish original publication times. We interpolate steps 18, 24, 30, 36, 42 and 48 hours in UTC onto local half-hours, then form four six-hour means. The direct Chronos-3 comparison uses step 12 as well for the interval before midnight.
* Gaussian EMOS fits the mean as an affine function of the member mean and the variance as a positive intercept plus a nonnegative multiple of the sample variance. For each distinct site history and forecast time we minimise Gaussian CRPS over the 30 run dates ending seven days before the current run. At least 23 dates must be valid. We use ERA5 air temperature at 2 m as a proxy for local observations. This assumes historical reanalysis values were available with that lag. It does not reconstruct the original ERA5 releases.
* The 51-member data miss 20 dates with incomplete temperature inputs and 10 with insufficient history. The parallel 11-member ECMWF sample in TIGGE covers all 340 dates. Grid resolution and member count both differ. The weather scores in scores.csv compare empirical ensembles of equal size on the matched electricity cases at steps 24 through 48. The input checks also contain Gaussian scores on other samples.
* The experiment covers temperature for one lead. It does not compare AIFS with IFS, model wind or cloud cover, or test a Schaake shuffle. Ensemble copula coupling (ECC) preserves the ranks across forecast times within each batch. Ties are broken at random. No joint score for the portfolio was computed.

## Forecasts and evaluation

For each site we regress errors of the archived Chronos-3 Large calendar forecast on the previous week of issued temperature and the four forecast periods. The features include the daily mean, heating and cooling departures below 15.5 °C and above 18 °C, and their daily means and maxima. For historical fits we substitute ERA5 for future temperature. We fit robust ridge regressions to the mean error within each period and to the error of the maximum of the forecast medians. A period needs eight readings. The archived medians retain the within-period profile. The model predicts the daily peak directly.

The first fit uses cases from June 2024. We refit every 28 days from 1 December 2024 with a seven-day lag. We estimate calibration parameters from predictions up to 25 May 2025 and freeze the demand regressions for 1 June 2025 through 8 May 2026. Weather calibration continues on a rolling basis. See [training windows](windows.csv) and [sample sizes](sample.json).

The table below gives the names used in the score files. For an ensemble of size M, the index i ranges from 1 to M.

| Name | Temperature input |
|---|---|
| control, mean, raw | IFS control, ensemble mean or all original members |
| emos_mean | Fitted mean at each forecast time |
| ecc_q | EMOS quantiles at i/(M+1) with original ranks |
| ecc_mid | EMOS quantiles at (i−0.5)/M with original ranks |
| ecc_r51, ecc_r510, ecc_r9996 | 1, 10 or 196 batches of 51 normal draws at each time with original ranks restored within each batch. Smaller sets use the first batches of the larger one. For TIGGE the counts are 11, 110 and 9,999. |
| ecc_repeat, break_ranks | A second random seed for the largest sample, or an independent permutation of the standard quantiles at each time |
| raw_location, mean_spread | Mean response to original members without their dispersion, or response to the mean temperature with daily temperature spread as a predictor of dispersion |

Let m and v denote the mean and standard deviation of the predicted imports across scenarios. Let u denote the width of the central 80% calendar interval divided by 2.5631, bounded between 0.04 and 1 in units of average site import from June 2023 to May 2024. For a peak we take the width at the time of the highest median. We use normal quantiles with location m + a u and standard deviation sqrt((b u)² + (c v)²). We truncate negative quantile values at zero.

* For **conditional** forecasts we estimate a and b from earlier demand errors conditional on ERA5, with c fixed at one when we introduce forecast weather. For **calibrated** forecasts we estimate a, b and c separately for each input using earlier forecasts. Both fits minimise Gaussian CRPS and weight sites equally. A fitted c can reflect omitted sources of variation in demand. It cannot be interpreted as a physical measure of weather sensitivity.
* For **mixture** forecasts we combine every predicted peak with each of 51 quantiles of the earlier standardised residuals conditional on ERA5. We extract the quantiles of all pairwise sums. This preserves the distribution of predicted responses beyond the first two moments. The **weather_only** comparison omits residual demand uncertainty and is a diagnostic.
* Scores integrate the quantile function at the same 13 probabilities as the study, with linear interpolation and constant tails. We scale electricity CRPS by 100 divided by the fixed training mean of half-hourly imports at each site. A negative paired change favours the method over its reference. We resample calendar blocks jointly across sites with 7, 14 and 28 days per block. The intervals condition on the fitted models and available cases. We omit replicates and individual block exclusions that would remove an entire site. The files list valid replicate counts. The high spread subset uses the upper quintile threshold estimated before the test period.

## Comparisons with existing forecasts

[Matched daily peaks](peak_reference/scores.csv) require 28 earlier complete days for the historical ranks. We construct these histories before we restrict dates to those with complete ensemble forecasts. The original paper sample, the direct regression sample and their intersection are separate rows. Only the intersection permits direct comparison.

For [recalibration](chronos_spread.csv), let Q be a quantile of the existing Chronos-3 temperature forecast, h its median and u its central 80% width divided by 2.5631, with a lower limit of 0.04 in units of the fixed training mean. We minimise the integrated CRPS over earlier cases for the adjusted quantile h + a u + (b + c z/u)(Q − h), with b at least 0.05 and c nonnegative. Scored quantiles have a lower bound of zero. The same form applies separately to half-hours and peaks.

The additional variable z is zero, a constant, the average spread at that site, daily temperature spread or the standard deviation of the predicted imports across trajectories. Daily temperature spread is the square root of the mean of the six ensemble variances. The constant equals its earlier sample mean, so the fitted term needs no daily ensemble data. The variants ending in cap limit z/u to 5. The [full sample](tigge/chronos_spread.csv) uses the 11-member archive. The comparison of a single control with the ensemble mean inside the transformer is documented [separately](chronos/README.md). We did not run thousands of transformer forecasts per case.

## Reproduction

The archive contains aggregate results and the experiment scripts. From an extracted archive with NumPy and pandas available, run the following check on the supplied tables.

    python code/scripts/hospital_weather_mc/verify.py

Regeneration requires the original project, private electricity data, weather archives, saved hospital forecasts, the project Python environment and the historical rank code in results/papers/clinical_forecasting. The archive excludes case arrays, meter data, model weights and site identifiers. To regenerate in a fresh project output directory, run the following from the repository root. The final check also requires the [separate GPU experiment](chronos/README.md).

    S=code/scripts/hospital_weather_mc
    PY=.venv/bin/python
    "$PY" "$S/inputs.py"
    "$PY" "$S/response.py"
    "$PY" "$S/simulate.py"
    "$PY" "$S/simulate.py" --mixture
    "$PY" "$S/evaluate.py"
    "$PY" "$S/peak_reference.py"
    "$PY" "$S/chronos_spread.py"
    "$PY" "$S/tigge.py"
    "$PY" "$S/simulate.py" --tigge
    "$PY" "$S/evaluate.py" --tigge
    "$PY" "$S/chronos_spread.py" --tigge

The EMOS formulation follows [Gneiting et al. (2005)](https://doi.org/10.1175/MWR2904.1). For the rank procedure and repeated batches see [Schefzik (2016), section 2](https://doi.org/10.1175/MWR-D-15-0227.1). The comparison of weather inputs for demand forecasts draws on [Ludwig, Arora and Taylor (2023)](https://doi.org/10.1080/01605682.2022.2115411).
