# Local and common temperature forecasts

This exploratory comparison measures how much the geographical variation in an issued temperature forecast adds to the variation over time. We used the pooled ridge regression with local meter inputs in the [comparison of nearby sites](../peers/README.md). Each variant used the same 52,678 complete profiles for estimation and 1,199,016 original readings at 77 sites on 340 test dates from 1 June 2025 to 8 May 2026.

## Inputs and comparison

At each half-hour we used the issued ECMWF control forecast for the site, the unweighted mean of the same forecast across the 77 sites, or the forecast assigned by one fixed random permutation of sites. The mean gives each site equal weight even where sites share a forecast grid cell. We excluded assignments to the same postcode centroid in the permutation (seed 413). In the comparison without temperature we supplied a constant field, so the standardised temperature predictors were zero. All four models included the calendar, seasonal terms and local meter history.

We applied each transformation to the full temperature series before we formed the four six-hour means, temperature thresholds, recent history and interactions with the meter profile. We refitted the same ridge specification and recalculated quantiles from earlier errors for each variant. All training outcomes had occurred by the first test issue. We used the same 16:30 cutoff, scaling, rolling estimates of forecast errors and eligibility criteria as in the original comparison. The script checks the archived temperature inputs, the equality of all nonweather predictors and the original local score.

## Results

Table 1 shows how much forecast accuracy improved with the local temperature series relative to each alternative. We express mean continuous ranked probability score (CRPS) as a percentage of mean imports during estimation, with equal weight per site. The reductions are differences in percentage points before rounding. The intervals use 3,999 paired resamples of 14-day calendar blocks shared across sites.

| Temperature input | CRPS (%) | Reduction with local temperature [95% interval] | Sites where local CRPS was lower |
|---|---:|---:|---:|
| None | 10.81352 | 0.06479 [0.03310, 0.09698] | 52 |
| Mean across 77 sites | 10.75912 | 0.01039 [0.00525, 0.01575] | 51 |
| Permuted locations | 10.76819 | 0.01946 [0.01238, 0.02711] | 49 |
| Local | 10.74873 | Reference | — |

The local forecast reduced mean CRPS by 0.097% relative to the common series. The corresponding interval for the reduction in percentage points was [0.00431, 0.01674] with seven-day blocks and [0.00436, 0.01635] with 28-day blocks. The difference is small and applies to this ridge specification. It does not estimate the geographical contribution for Chronos-3 or LightGBM. The intervals condition on the fitted models and the chosen permutation. They exclude uncertainty from the choice of comparisons.

## Reproduction

From the repository root with access to the project inputs, run the following command.

~~~sh
.venv/bin/python -B results/papers/clinical_forecasting/proximity/local_weather/compare.py
~~~

The [aggregate results](comparison.csv) give the score of the model minus the score of the reference. Negative values favour the model in the first column. No site identifiers or individual forecasts are exported.
