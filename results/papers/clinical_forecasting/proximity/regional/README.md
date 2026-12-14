# Geographical variation in the calibration of daily peaks

We tested whether the relationship between the forecast profile and errors in the forecast of the daily peak varied with location. The reference fits separate intercepts at 77 sites and common slopes for five features of the forecast. We retain the same 28 profiles, calibration of location and spread, scaling of CRPS and equal weights for sites as in [the main analysis](../README.md). All forecasts use Chronos-3 Large with the calendar and issued temperature.

We calculated a Matérn covariance of smoothness 3/2 and length 60 km from distances between the original postcode centroids. We centred the covariance across sites and retained the four eigenvectors with the largest eigenvalues. We multiplied each eigenvector by the square root of its eigenvalue and formed its products with the five standardised profile predictors. This adds 20 coefficients to each regression. We penalised squared coefficients of these products at 0.01, ten times the penalty on common slopes. The implementation divides the additional predictors by the square root of ten and uses the original penalty.

The model and penalty were fixed for this exploratory comparison. For each of 19 controls, we randomly reassigned the rows of the spatial predictors to sites before forming the products and refitted the entire model. This preserves the distribution of locations and the number of parameters. The control mean averages scores across fits. We fitted all models to 23,640 site-days from June 2024 to May 2025 and assessed each on the same 21,240 site-days over 311 dates from June 2025 to May 2026.

## Results

The original mean CRPS was 13.3338% and the reference with common slopes and local intercepts gave 13.0947%. Allowing the slopes to vary geographically gave 13.0936%, a difference of −0.0011 percentage points [95% interval −0.0165, 0.0133] relative to the reference and −0.2402 [−0.3032, −0.1810] relative to the original forecast. Compared with common slopes, 39 of 77 sites improved. Both calibrations covered 78.0% of daily peaks with central 80% intervals.

Of 19 fits with permuted coordinates, 12 gave lower mean CRPS than the geographical fit. The difference between the geographical score and the mean of the control scores was +0.0038 points [−0.0029, 0.0107]. The comparisons do not support additional accuracy from the geographical variation in slopes tested here.

## Reproduction

From the repository root, run `.venv/bin/python -B results/papers/clinical_forecasting/proximity/regional/compare.py` with access to the archived forecasts and restricted inputs. The script checks the reference scores, intervals and sample counts against [the original calculations](../conditional_peaks.csv) and writes [scores](scores.csv) and [paired differences](contrasts.csv). The intervals use common calendar blocks with 3,999 paired draws for 14 days. Results for 7 and 28 days are also available. Each interval conditions on the fitted models and the same 19 control assignments. The comparisons use the existing test period and do not provide independent validation of the research hypothesis.
