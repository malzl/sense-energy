# Do recent meter readings at other sites improve forecasts for the following day?

All models share coefficients across the 77 sites. The comparison tests whether recent readings at other sites provide additional information beyond the local history, calendar and issued temperature forecasts. It does not compare separate local models with pooled estimation.

From the repository root, with the original v2 panel, case and temperature files and the restricted postcode centroids available, run

```bash
folder=results/papers/clinical_forecasting/proximity/peers
.venv/bin/python -B "$folder/check_inputs.py"
.venv/bin/python -B "$folder/transfer.py"
```

The check compares issued temperatures with the archived case inputs and perturbs readings after four forecast times. The analysis writes only aggregate comparisons to `comparison.csv`.

## Forecasts

- A pooled ridge regression predicts the 48 departures from the median profile of the preceding four matching weekdays. Inputs include local imports up to 16:30 on the issue date, recent daily profiles, weekday and holiday indicators, seasonal terms, and issued temperatures. We scale by mean imports over the week up to issue and fit the same ridge penalty in all comparisons.
- At each site we calculate departures from the corresponding four-week reference for 00:00–06:00, 06:00–10:00, 10:00–14:00 and 14:00–16:30 on the issue date. We divide by the mean reference profile, truncate to [−1, 1], then standardise within site and time period. All models include the local departures.
- Other sites contribute their mean departure, a simple kriging estimate (Matérn 3/2, 60 km, nugget 0.35), or a conditional linear prediction from historical covariance across sites (35% shrinkage towards the identity). The latter measures similarity in observed departures. Missing bands receive their historical mean for the two covariance calculations. The external comparison excludes sites in the same trust or at the same postcode centroid.
- The estimation sample contains 52,678 complete eligible profiles from 1 June 2023 to 30 May 2025. The 31 May profile had not ended at the first test issue. Earlier records initialise the lagged inputs and covariance estimates. We estimate the standardisation and covariance from completed dates before each 28-day training period and freeze the estimates and fitted regression at the first test issue. We use the original v2 panel and its fixed meter selection and quality checks.
- For each site and half-hour we add the 13 empirical quantiles of scaled errors on the latest 28 completed eligible days, then restore units and truncate negative forecasts at zero. Three earlier 28-day forecast periods initialise the errors, each with a fresh fit to earlier completed dates. The 134 cases with fewer than 14 usable profiles use pooled errors from those earlier forecasts through 30 May. During testing only the histories and empirical errors update.

## Findings

The reference mean scaled CRPS was 10.74873% on 1,199,016 original readings. Changes are alternative minus reference in percentage points. Negative values favour the additional inputs. Intervals use 3,999 paired resamples of the same 14-day calendar blocks across all sites. The v2 scorer integrates the 13 quantiles and gives sites equal weight.

| Additional inputs | Change | 95% interval | Sites with lower CRPS |
|---|---:|---:|---:|
| Mean across other sites | +0.00141 | [−0.00719, 0.01036] | 35 |
| Geographical kriging | +0.00059 | [−0.00292, 0.00397] | 37 |
| Historical covariance | +0.00100 | [−0.00502, 0.00672] | 43 |
| Both estimates | +0.00330 | [−0.00423, 0.01033] | 39 |
| Both estimates with external sites only | +0.00056 | [−0.00662, 0.00738] | 44 |

None of these additions reduced mean CRPS relative to the local inputs in this model. The extra contrasts in the CSV are exploratory and the intervals are unadjusted for multiple comparisons.
