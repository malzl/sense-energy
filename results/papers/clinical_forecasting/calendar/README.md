# Calendar forecasts scored by CRPS

[Holiday dates](fig3a_holiday_dates.pdf) · [Working week](fig3d_working_week.pdf) · [Paired contrasts](calendar_contrasts.csv) · [Control dates](calendar_controls.csv)

The [original protocol](../../../experiments/hospital_forecast_v2/protocol.html) specified weighted interval score. These results retain its forecasts, dates, scales and resampling units and replace the outcome with CRPS. The seven later dates informed the comparison. Treat the 22 earlier dates as a retrospective assessment.

| Sample | Dates | Periods | Site-days | Baseline | Calendar | Calendar minus baseline [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Earlier holidays | 22 | 15 | 1,625 | 16.26 | 8.39 | −7.87 [−10.10, −5.26] |
| First working day back | 17 | 15 | 1,245 | 11.04 | 9.99 | −1.05 [−1.34, −0.75] |
| Same weekday a week before | 18 | 13 | 1,347 | 8.59 | 8.31 | −0.28 [−0.83, −0.01] |
| Later holidays | 7 | 4 | 516 | 12.67 | 7.71 | −4.96 [−8.33, −2.52] |

The long-history calendar improved CRPS on 21 earlier holidays and 14 of 15 periods (exact two-sided sign test, P = 0.00098). Omitting each period in turn gave reductions of 7.43–8.92 points. Median forecast bias fell from +15.91% to +3.08% of site mean imports. All seven later dates improved. The earlier week-before comparison improved on 9 of 18 dates, with a large contribution from 29 April 2024 (−4.08 points).

[History checks](calendar_history.csv) show a 7.66-point earlier improvement when scaling by up to 12 weeks of pre-issue readings. On [Good Friday 2023](calendar_good_friday.csv), CRPS rose 37.39 points at 32 sites with no previous holiday in context and fell 5.65 points at the other 42. On the [333 ordinary test dates](calendar_everyday.csv), the change was −0.011 [−0.032, +0.005]. Across 340 test dates the baseline scored 8.603, the calendar 8.494 and the holiday-only switch 8.505.

## Working week

A 10-point larger weekend reduction was associated with a further 3.21-point improvement [2.41, 4.01]. The [line](calendar_regression.csv) fits all 2,140 usable site-days, one fewer than the holiday comparison. The [77 points](fig3d_working_week_data.csv) are site means. Both axes average over each site's usable holiday cases. Spearman correlation for signed change was −0.874. The predictor uses original 08:00–18:00 imports in the preceding 12 weeks, excluding holidays, with at least 40 weekend and 100 weekday observations.

[Holding out trusts](calendar_transfer.csv) reduced mean squared error for predicting the improvement by 23.5% at equal trust weight, with 15 of 18 trusts improving when donors included the same dates. Training only on earlier holidays and evaluating later ones gave 3.2% and 9 of 18. [Omitting Easter 2026](calendar_transfer_omit.csv) turned the latter into a 27.4% increase. Transfer across time remains uncertain.

## Reproduction

[The scorer](calendar_scores.py) calls [crps13](../../../../code/scripts/hospital_forecast_v2/score.py#L21-L35) on all original half-hours, integrating the linear quantile function through 13 levels with constant tails. Event losses average first within site-day, then over sites, then dates, scaled by the site's June 2023–March 2025 training mean. Period resampling keeps Easter and Christmas–New Year together within each occasion. The dense test comparison instead averages over slots within each site and resamples 14-day blocks. Intervals use 3,999 paired draws, seed 413.

```bash
cd results/papers/clinical_forecasting/calendar
../../../../.venv/bin/python calendar_scores.py
../../../../.venv/bin/python fig3a_holiday_dates.py
../../../../.venv/bin/python fig3d_working_week.py
```
