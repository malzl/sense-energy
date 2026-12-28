# When to commit to an electricity volume

[Figure](timing.pdf) · [Issue times](volumes.csv) · [Simulated costs](decisions.csv) · [Sample](sample.csv)

In SENSE, the forecast at 21:00 captured 78% of the reduction in absolute imbalance that the midnight forecast achieved relative to 16:30. The corresponding share was 76% in Portugal. A single model in each panel forecast the same next-day electricity volume every half hour. This makes the improvement with additional information measurable on common dates. The exercise assumes immediate access to the meter readings and the option to commit as late as midnight.

![Accuracy, fee and stopping comparisons](timing.png)

## Accuracy and value

We take the median forecast as the volume commitment. The simulated cost of a shortfall or surplus is proportional to the absolute imbalance, with the same price per unit of energy in both directions. We express cost in units equal to the price of an imbalance of 1% of historical mean daily volume at each site. A reduction in absolute error of 0.83 units therefore pays for a total waiting fee up to that amount. This calculation uses no observed procurement prices, imbalance settlement terms or NHS tariff information.

| Comparison with 16:30 | SENSE | Portugal |
| --- | ---: | ---: |
| CRPS reduction at 21:00 (%) | 7.14 [4.62, 9.68] | 7.03 [5.73, 8.37] |
| CRPS reduction at midnight (%) | 9.10 [6.01, 11.82] | 9.35 [7.46, 11.21] |
| Reduction in absolute imbalance at midnight (%) | 9.18 [6.35, 11.59] | 9.66 [7.93, 11.37] |
| Total fee that exhausts the 21:00 gain (units) | 0.649 [0.429, 0.935] | 0.469 [0.368, 0.584] |
| Total fee that exhausts the midnight gain (units) | 0.830 [0.560, 1.130] | 0.618 [0.490, 0.778] |

For example, one unit at a site with a historical mean of 100 MWh per day equals the cost of a 1 MWh imbalance. With the average SENSE reduction, the total break-even fee for midnight would equal the cost of 0.830 MWh. The last three hours account for only 0.181 MWh in this illustration. These figures describe the pooled comparison, and the same gain need not hold at any particular site.

Figure a compares the CRPS of the daily volume forecasts. Figure b gives the total fee at which either issue time has the same average cost as 16:30. Each case contributes equally after scaling by the historical mean for its series. Figure c tests whether the decision can improve on a fixed time chosen from earlier dates. The labels 24:00 in the CSV and 00:00 in the figure refer to the same instant at the start of the target day.

## Total fees and hourly fees

An hourly fee changes the comparison because intermediate issue times are available. For example, 0.830 units spread over 7.5 hours gives 0.111 units per hour for the SENSE comparison of midnight with 16:30. When all 16 times compete, midnight minimises average cost on the scoring dates only up to 0.050 units per hour in SENSE and 0.026 in Portugal. At an hourly fee of 0.10 units, the lowest average costs on those dates occurred at 21:00 and 20:00. These [fee ranges](fee_ranges.csv) use the observed score at each time plus the hourly fee multiplied by hours since 16:30. They describe the dates retrospectively. The comparison below chooses a time on earlier dates.

## Choosing the issue time

For each hourly fee we selected one of the 16 issue times by average simulated cost during a 90-day policy estimation period. We compared it with a rule that decides every half hour whether to commit or wait. We fit the rule backwards from midnight. At each time a ridge regression predicts the cost of immediate commitment minus the cost of following the subsequent rule. Inputs include the current forecast, observed levels and changes in imports, weekday and season. We commit when this predicted difference is zero or negative. Coefficients and the fixed time remain unchanged throughout the evaluation period.

| Hourly fee (units) | Selected time, SENSE | Cost reduction with learned rule (%) | Selected time, Portugal | Cost reduction with learned rule (%) |
| ---: | --- | ---: | --- | ---: |
| 0 | 00:00 | −0.79 [−1.56, −0.21] | 00:00 | −2.97 [−4.37, −1.69] |
| 0.05 | 23:00 | 0.59 [−0.39, 1.42] | 22:30 | −0.36 [−1.38, 0.53] |
| 0.10 | 21:00 | 0.76 [−0.41, 2.10] | 19:00 | 1.26 [0.39, 2.24] |

With no waiting fee, the learned rule stopped too soon on average in both panels. At 0.10 units per hour it lowered cost in Portugal, one of 12 comparisons across six fees and two panels. All intervals are pointwise. The results support an application study of information and timing, with little evidence so far for a general learning method. Unlike the reused-date experiment, the question concerns accuracy on later dates. The volume model receives every issue time for every training date. It does not estimate the effect of training assignments or of specific operational interventions.

## Sample, dates and checks

The chronological evaluation uses exactly the cases in Appendix D of the existing study. SENSE covers 77 clinical sites in 18 trusts between 1 June 2025 and 8 May 2026. The Portuguese sample uses the [UCI ElectricityLoadDiagrams20112014 data](https://doi.org/10.24432/C58C86) for 80 customers in 2014. The restricted SENSE data remain local. The Portuguese inputs are half-hourly mean power, which is proportional to volume on the complete days used here.

| Dates across series | SENSE | Portugal |
| --- | ---: | ---: |
| Potential evaluation cases | 26,334 | 29,200 |
| Eligible under the existing panel filters | 23,467 | 29,040 |
| All inputs and targets complete | 19,950 | 27,760 |
| Earlier cases used for model training | 43,680 | 41,040 |
| Subsequent cases used for calibration | 6,366 | 7,200 |
| Subsequent cases used for the timing rule | 4,730 | 6,480 |

The existing panel requires a complete target on a day without a clock change, at least 80% of the preceding week observed at 16:30 and at least one observation in the preceding 24 hours. We also require all 399 half hours from seven days before the early issue through the target day. This excludes 3,517 additional SENSE cases and 1,280 Portuguese cases with incomplete windows, including windows across clock changes. The common sample uses availability after the early forecast for retrospectively matching cases. No forecast or timing rule receives the subsequent readings before they become available. Performance with missing readings remains untested.

We fit one LightGBM median model per panel with 140 trees and 31 leaves. The inputs describe calendar time, issue time, recent demand, variability and daily and weekly changes. For issue number k from 0 to 15, the forecaster receives 336 + k observations and the forecast gap is 15 − k half hours. The target always covers the same 48 half hours. We use 90 calendar days after training to estimate residual deciles separately at each issue time, then 90 for the timing rule. We leave one unused target day at each boundary, so all preceding targets finish before the next early issue. The scaling factors use only data from the training period. Reuse of these historical panels in earlier work makes this a retrospective comparison.

We compute CRPS for the discrete distribution with mass 0.15 on each outside decile and 0.10 on each interior decile. The nominal 80% interval covered 86.4% of SENSE and 84.4% of Portuguese daily volumes at midnight. The intervals were therefore wider than the nominal coverage required on average. Brackets and shading show the 2.5th and 97.5th percentiles over 3,999 paired draws with independent exponential weights on trusts or customers and 14-day periods. They condition on the trained model, residual calibration and timing rules. The cost file also reports results with 28-day periods.

## Reproduction

Run from the repository root, using the existing panel and chronological case files.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
folder=code/scripts/icml_comparison/followup/waiting
nice -n 15 .venv/bin/python -B "$folder/waiting.py"
nice -n 15 .venv/bin/python -B "$folder/curve.py"
nice -n 15 .venv/bin/python -B "$folder/fees.py"
nice -n 15 .venv/bin/python -B -m pytest -q -p no:cacheprovider "$folder/test_waiting.py"
```
