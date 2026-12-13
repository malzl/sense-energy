# Contributions to the day-ahead LightGBM median

## Results

The strongest individual predictor was the median import at the same half-hour on the previous four corresponding weekdays. Its mean absolute contribution was 11.35% of the site's estimation-period mean import, followed by the latest available daily lag at that half-hour (6.38%) and the median over 52 weeks (4.21%).

| Predictor group | Overall mean absolute contribution (%) | Sampling standard error |
|---|---:|---:|
| Meter history | 25.51 | 0.30 |
| Clock and weekday | 3.71 | 0.07 |
| Temperature | 2.19 | 0.03 |
| Earlier holiday imports | 0.87 | 0.02 |
| Holiday indicators | 0.58 | 0.01 |

On the seven bank holidays, the three holiday indicators together contributed a signed mean of −13.72%. The mean absolute contribution of temperature was 6.89% on cold days, 1.66% on intermediate days and 2.56% on hot days. The corresponding signed means were +6.85%, −0.34% and +0.21%. On hot days, contributions of opposite signs largely cancelled in the mean.

## What the estimates describe

We used TreeSHAP to explain the median regression in the once-fitted LightGBM model with issued temperature forecasts (`lgb_long_temp`). The 37 predictors enter the model with imports scaled by the mean over the previous 336 half-hours, subject to the 0.1 kWh floor. We used the fitted trees' training path counts as the reference distribution (LightGBM `pred_contrib=True`). We multiplied the reference value and each contribution by that case's weekly import scale to restore kWh. This rescaling itself carries information about recent demand. The contribution assigned to meter predictors within the trees omits this separate dependence.

Within each half-hour we summed signed feature contributions for each group before taking the absolute value. We expressed both signed and absolute contributions as percentages of the site's mean half-hourly import during estimation, from 1 June 2023 to 30 March 2025. We estimated each site's mean across scored half-hours, then averaged across sites. The signed contributions plus the rescaled reference value reconstruct the fitted median before quantile sorting and flooring at zero. Absolute magnitudes cannot be added to recover the forecast.

The five groups distinguish 20 meter-history predictors, five clock and weekday terms, three bank holiday indicators, one summary of earlier holiday imports and eight temperature predictors. The lead in half-hours encodes time of day at a fixed issue time. We grouped it with the clock terms. The earlier holiday profile combines meter history with calendar information and is shown separately. Temperature predictors include the preceding week's mean forecast. These summaries describe a model's predictions. They cannot establish causal effects or changes in CRPS. Correlated predictors can share contributions.

## Sampling and checks

We drew up to four half-hours uniformly without replacement in each of 2,743 non-empty strata defined by site, day type, temperature category and six-hour band. Day types were ordinary weekday, weekend and bank holiday. Temperature categories used each site's 10th and 90th percentiles of daily mean forecasts over the same 727 earlier dates as the weather analysis. The draw covered 10,959 of 1,199,016 scored half-hours, 5,722 site-days, all 77 sites and all 340 dates. A sampled half-hour represented the number of scored half-hours in its stratum divided by the number sampled there. The standard errors describe only this random draw, with a finite population correction within each stratum. They exclude uncertainty from fitting the model, selecting sites and observing a single test period.

The original v2 feature builder and case order supplied 2,434,498 estimation rows and 203,933 validation rows. We repeated the one-day quantile fit at probability 0.5 with the archived parameters, six CPU threads, seed 413 and the original early stopping rule. We checked the selected iteration, validation loss, each feature's split gain and the predictions against the seven fitted quantile levels stored among the 13 archived levels. The archive sorts forecasts and sets negative values to zero.

The repeat fit selected the same 2,782 trees and reproduced the validation loss of 0.06905915 and all feature gains. The fitted median was negative in 696 of 1,218,096 test forecasts. After flooring and conversion to the archive's single precision, all 1,218,096 values matched one of the seven stored fitted quantiles. Sorting changed the median in 67,034 of 1,199,016 scored half-hours (5.59%). The attribution therefore concerns the fitted 0.5 regression before post-processing.

The model reference value was 0.989763 times the case's weekly mean after applying the floor. The maximum difference between the fitted median and the sum of the reference value and all 37 contributions was 1.37 × 10⁻¹¹ kWh or less in the sample.

## Reproduction

Run from the repository root with access to the v2 inputs and forecast archive.

```bash
.venv/bin/python -B results/papers/clinical_forecasting/robustness/shap/explain.py
```

- [Grouped contributions](groups.csv) and [individual predictors](features.csv) include signed and absolute estimates and sampling standard errors. Sample and population counts distinguish the two denominators.
- [Combined indicators](combined.csv) gives overlapping summaries for calendar terms and earlier holiday information. These are alternative groupings.
- [Signed decomposition](decomposition.csv) includes the rescaled reference value. Each row represents a mean over slots and sites.
- [Numerical checks](checks.json) reports prediction and attribution agreement. The script reads `trees_d01.json`, `forecasts/d01/lgb_long_temp.npy` and the panel and weather inputs under `results/experiments/hospital_forecast_v2`. The fitted trees and individual contributions remain in memory.

The method follows [Lundberg et al. (2020)](https://doi.org/10.1038/s42256-019-0138-9).
