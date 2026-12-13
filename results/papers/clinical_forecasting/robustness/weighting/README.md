# Sensitivity of paired half-hourly CRPS comparisons

Each entry gives the first forecast’s scaled CRPS minus the second’s, in percentage points. Negative values favour the first forecast. Comparisons use Chronos-3 Large unless labelled LightGBM. LightGBM used up to 52 weeks of predictors and was fitted once unless labelled refitted (every 28 days). Daily and typical refer to temperatures in both the history and the forecast period. Calendar comparisons span all 340 scored dates.

| Forecasts compared | Lead (days) | Equal site | Equal trust | Import | ERIC subset | Seven quantiles |
|---|---:|---:|---:|---:|---:|---:|
| History − refitted LightGBM | 1 | −0.977 | −1.030 | −1.511 | −0.976 | −0.955 |
| History − refitted LightGBM | 14 | −0.883 | −0.962 | −1.218 | −0.832 | −0.843 |
| Calendar − history | 1 | −0.110 | −0.138 | −0.067 | −0.091 | −0.106 |
| Daily − calendar | 1 | −0.545 | −0.621 | −0.564 | −0.503 | −0.556 |
| Daily − typical | 1 | −0.500 | −0.569 | −0.495 | −0.454 | −0.502 |
| LightGBM daily − calendar | 1 | −0.119 | −0.111 | +0.038 | −0.085 | −0.119 |
| LightGBM daily − typical | 1 | −0.175 | −0.177 | −0.128 | −0.140 | −0.175 |
| Daily − LightGBM daily | 1 | −1.661 | −1.879 | −2.513 | −1.619 | −1.647 |

## What changed

The 11 acute sites received 71.9% of the import weight and 14.3% of the equal-site weight. Five sites accounted for 50.1% of the import weight. For history versus refitted LightGBM at one day, import weighting increased the advantage of Chronos by 0.534 points (95% interval 0.309 to 0.775). For daily versus typical temperatures in Chronos, the shift was +0.005 (−0.104 to +0.102). With import weights, the interval for calendar versus history included zero (−0.160 to +0.006).

For LightGBM, daily versus calendar changed from −0.119 (−0.193 to −0.050) to +0.038 (−0.068 to +0.141), a paired shift of +0.158 (+0.070 to +0.257). The import-weighted estimate ranged from −0.086 to +0.095 when omitting one trust at a time. The equal-site change was +0.061 at 11 acute sites and −0.150 at the remaining 66, a difference of +0.211 (+0.085 to +0.350). These exploratory contrasts do not establish that daily temperature forecasts worsen accuracy at acute sites. With typical temperatures as the comparator, the import-weighted change remained negative, −0.128 (−0.216 to −0.038).

## Checks and interpretation

The 77 sites belonged to 18 trusts. All forecasts at each lead shared the same original readings between 1 June 2025 and 8 May 2026. There were 1,199,016 half-hours on 25,206 site-days at one day and 1,197,453 on 25,205 site-days at 14 days. Each site’s score was 100 times mean half-hourly CRPS in kWh divided by mean half-hourly import during estimation (1 June 2023 to 30 March 2025). Trust weighting averaged sites within trusts, then trusts equally. Import weighting gave 100 times the sum of site mean CRPS values divided by the sum of estimation means. This still scores marginal forecasts at individual sites. The ERIC column weights equally the 48 sites passing the existing consumption and coverage screen.

The 95% percentile intervals use 3,999 paired resamples of consecutive non-overlapping 14-day calendar blocks including the short final block. Sites and forecasts shared each draw, including for contrasts between weighting schemes. Intervals describe date variation conditional on these sites and forecasts. All eight equal-site intervals remained below zero with 7- and 28-day blocks. All equal-site estimates remained negative when omitting any one trust and renormalising the weights without refitting.

Independent integration of the squared CDF error for linearly interpolated quantiles with constant tails reproduced all eight primary estimates and interval endpoints to within 0.0000001 points. Retaining just the shared probabilities 0.05, 0.10, 0.25, 0.50, 0.75, 0.90 and 0.95 changed the equal-site estimates by at most 0.040 points.

Run `.venv/bin/python -B results/papers/clinical_forecasting/robustness/weighting/weighting.py` from the repository root. [Comparisons](comparisons.csv) contains the intervals, denominators and trust omission ranges. [Shifts](shifts.csv) reports paired differences. [Weights](weights.csv) and [summary](summary.csv) give the aggregate weights and estimates.
