# Published models for the daily peak

We adapted two published models to the 16:30 local forecast origin. Both predict the maximum half-hourly import directly. All comparisons use the same 21,240 complete site days at 77 sites on 311 dates as the historical rank forecasts. The models differ in the information they use, model form and estimation across sites. The differences in scores therefore compare whole forecasts.

| Forecast | Scaled CRPS | Difference from historical ranks (95% interval) | Coverage of central 80% interval | Scaled width |
|---|---:|---:|---:|---:|
| Chronos-3 with temperature and historical ranks | 13.33 | Reference | 69.9% | 43.59 |
| Gilbert et al., issue date so far | 19.35 | 6.01 (5.09 to 7.11) | 78.2% | 79.69 |
| Gilbert et al., last complete date | 19.90 | 6.57 (5.54 to 7.77) | 78.1% | 82.51 |
| Gilbert et al., issue date so far, refit every 28 days | 18.41 | 5.08 (4.18 to 6.14) | 80.9% | 80.26 |
| Amara-Ouali et al., daily Gaussian model with temperature | 19.85 | 6.52 (5.61 to 7.60) | 76.1% | 75.96 |

Among these four adaptations, the refitted Gilbert model gave the lowest CRPS. The forecast with historical ranks achieved a 27.6% lower score (95% interval 24.1% to 31.4%) and a lower score at 75 of 77 sites. Its narrower intervals failed to cover the nominal proportion of observations. At the 11 acute hospitals, the two scores were 28.41 and 21.77, respectively, and coverage was 81.9% and 74.9%.

## Adaptations

[Gilbert, Browell and Stephen (2023), section 4.2, equations 9 and 10](https://doi.org/10.1016/j.segan.2023.100998) describe a Gaussian model for aggregated loads. We fit this model to each site with a cyclic cubic spline for annual variation, weekday or weekend indicator, peak seven days earlier, recent peak and recent standard deviation. We model the log standard deviation as a function of day type and recent standard deviation with a lower limit of 0.0001 times the training median peak. The spline has eight basis functions before constraints and the model estimates its smoothness by restricted maximum likelihood. This comparison concerns the intensity model only. It does not evaluate forecast fusion or the timing model.

The complete peak and standard deviation of the preceding date are unavailable at 16:30. The primary adaptation uses the first 33 half-hours on that date. A separate version takes these two features from two days before the target, the last full date at issue. Both use the causal meter history of the forecasting study to fill gaps in predictors. A third version estimates the primary adaptation again every 28 days with all eligible complete targets available at the first forecast origin in each block. This version includes outcomes from earlier test dates as they become available.

[Amara-Ouali et al., Table 2 and equation 9](https://arxiv.org/pdf/2112.04492) specify a daily model for peak level. We use its Gaussian version with an indicator for the day of the week, smooth terms for the time of year, recent peak magnitude and time, and the minima and maxima of raw and exponentially smoothed temperature forecasts. We take the first time of an equal peak in the first 33 half-hours of the issue date. We use ten basis functions for each smooth, or fewer if fewer peak times occur in the training data. The paper uses up to twenty. We estimate a constant residual variance for each site. This model differs from the multiple resolution and neural models in the same article.

The weather inputs are ECMWF IFS control forecasts from the TIGGE archive. We chain the issued day-ahead forecasts and smooth them in chronological order with 0.95 weight on the previous smoothed forecast. The code verifies that the target values in this series match the forecasts available at each issue. Neither model uses realised future temperature. Both approaches are adaptations to hospital meters.

## Evaluation and files

Fixed models use eligible complete daily targets in the training and validation samples through 30 May 2025, with 233 to 725 observations per site. The common scorer evaluates the same 13 quantiles for all methods, with linear interpolation and constant tails. We censor negative quantiles at zero. CRPS and width are percentages of the site mean half-hourly import in the training period. We average across dates within sites and give each site equal weight. Paired 95% intervals resample 14-day calendar blocks together across sites in 3,999 draws. The 7-day and 28-day checks retain the same direction of all four comparisons.

The project environment supplies Python packages and the machine supplies R 4.2.3 with mgcv 1.8-42. The Gilbert fits generated 31 numerical step warnings during optimisation. All final outer optimisation checks reported convergence and the largest relative gradient at a warning was below 0.00000023. All 13 quantiles were finite and ordered for every case and model.

Run from the repository root after generation of `../direct/forecasts.npz` by the companion benchmark.

```sh
.venv/bin/python results/experiments/clinical_review/published/daily.py
```

- `daily.py` constructs predictors and checks dates and case identifiers. `fit.R` estimates the models using the supplied matrix in memory.
- `forecasts.npz` contains the common case index, the 13 probabilities and four arrays of quantiles in kWh. Each model cache records fitting diagnostics. Set `REBUILD_MODEL` to the corresponding model name to repeat that fit.
- `scores.csv` reports scores on the full sample, `services.csv` separates the three groups of sites and `pairs.csv` gives paired comparisons. The companion directory supplies the other forecast arrays and the common scorer. The final model estimates use the complete chain of issued temperature forecasts, as in `chained.log`. Earlier diagnostics in `run.log` initialise smoothing at 16:30 on the preceding day and omit the final 15 forecasts of that date. The difference in the score of the Amara-Ouali model was 0.0054 points.
