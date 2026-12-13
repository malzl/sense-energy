# Does a good probability interval make a good warning?

**A secondary test on the existing predictions.** For the partial portfolios of 12 NHS trusts, the directly forecast peak and peaks derived from site trajectories both achieved close to 82% coverage of a nominal 80% interval. Yet the trajectories implied many more high-import warnings. Calibrating the probabilities on earlier dates removed most of that gap. This is a reason to verify the quantity that informs the decision. It does not show that an NHS trust should act at a particular threshold.

## What was measured

I used the [archived forecast of the maximum](../../../code/scripts/hospital_forecast/chronos3_large_trust.py) and [512-member ensembles](../../../code/scripts/hospital_forecast/probabilistic_hierarchy.py) for the same 433 complete trust-days on 69 dates. The peak is the maximum over half-hours of the simultaneous sum of import at participating sites. The unit is kWh in the peak half-hour. Multiply by two for mean kW in that half-hour. A maximum across meters taken at different times is a different quantity. A trust portfolio is geographically dispersed. Treat a warning as a prompt for portfolio review, never a limit on a physical connection.

I used each portfolio's 90th percentile of daily peaks on its complete 48-slot training days (228–656 days from June 2023 to March 2025). The event is **strict exceedance** of that fixed threshold on the forecast day. There were 41 events in 433 cases, across only 18 dates and 10 trusts. The event rate was 9.47% pooled and 10.42% when trusts count equally. In the decision illustration, a review costs 0.2 units every time a warning is issued. An unreviewed exceedance costs one unit. That simple loss calls for review when forecast probability is at least 0.2. This is a hypothetical trade-off. No action, avoided energy use, contract breach or cost saving was observed.

| Method | Mean probability | Brier | Alerts | Events missed | False alerts | Mean loss |
|---|---:|---:|---:|---:|---:|---:|
| Training frequency | 10.0% | .0933 | 0 | 41 | 0 | .1042 |
| Last 12 complete matching weekdays | 10.8% | .0941 | 78 | 24 | 61 | .1073 |
| Peak from independent historical days per site | 25.8% | .0801 | 262 | 1 | 222 | .1142 |
| Same paths, recalibrated probabilities | 12.1% | .0522 | 60 | 12 | 31 | .0642 |
| Direct half-hour forecasts with identical ranks across time | 7.8% | .0520 | 41 | 14 | 14 | .0598 |
| Same identical ranks, recalibrated probabilities | 10.2% | .0484 | 56 | 10 | 25 | .0576 |
| Direct daily maximum | 11.4% | .0472 | 60 | 8 | 27 | .0539 |
| Direct daily maximum, recalibrated probabilities | 10.7% | .0476 | 62 | 8 | 27 | .0553 |

Counts pool decisions. Rates, Brier scores and loss average each trust's own mean equally. Brier is mean squared probability error. Lower is better for both loss measures. More alerts can buy fewer misses. The identical-rank comparator puts every half-hour of a trust at the same percentile within a scenario. Its peak quantile is the largest of the half-hour quantiles at that level. This is one extreme dependence assumption, not a general formula.

[Reproduction code](recheck.py) · [Scores for 0.05, 0.10, 0.20 and 0.40 review costs](peak_alerts.csv) · [Paired uncertainty](peak_paired.csv) · [Sensitivity to omitting any one portfolio](peak_omissions.csv)

**Why the apparent advantage shrinks.** With [independent draws across meters and time](../../experiments/hospital_forecast/main/chronos3/large/hierarchy/probabilistic/trust_scores.csv), 80% intervals covered 86.6% of half-hourly totals and just 36.9% of peaks. Independent draws produce too many opportunities for a high outlier. Retaining each site's historical daily pattern brought peak coverage to 82.2%, with a mean width of 430.1 kWh. The direct maximum gave 81.8% at 226.9 kWh width. The associated CRPS values were 66.46 and 48.88 kWh. Dependence and calibration both matter. The direct and bottom-up methods also differ in level of input, training objective and marginal forecasts. Only comparisons that shuffle the same marginal samples isolate dependence.

**How recalibration worked.** At every date, I pooled earlier trust-days whose targets had ended before the current issue. For each such case I computed the forecast probability of strictly exceeding its own realised peak. At forecast probability p, I counted previous ranks less than p and used (count + 20p)/(n + 20), shrinking the empirical rank distribution towards uniformity. This is an exploratory choice of 20 pseudo-observations. Ties use a fixed strict convention. A prospective analysis should randomise or interval-check ranks at atoms, compare shrinkage on validation data and keep calibration availability identical across methods. Recalibration changes the warning probability only. No path or interval has been recalibrated in this table.

Direct minus raw site-path Brier was −.0329 (paired 95% block interval −.0430 to −.0238). Relative to recalibrated paths it was −.0051 (−.0107 to +.0001). Using 28-day blocks instead gave −.0089 to −.0010. Against the recalibrated identical-rank control it was −.0013 (−.0067 to +.0032 with 14-day blocks). The direct method's edge over simple calibrated controls is uncertain. Across omissions of one trust, direct Brier ranged from .0421 to .0514 and raw site paths from .0744 to .0865. These are portfolio sensitivities, **not** tests of transfer. The 3,999 paired resamples use non-overlapping calendar blocks jointly across trusts, conditional on the realised prequential forecast sequence. They do not rerun fitting, recalibration or method selection and cannot account for selection on this same test set.

## Check the internal consistency of two outputs

For a path X and M = max over t of X(t), M is at least X(t) for every t. Thus, for every probability p, any joint law must satisfy **Q(M,p) ≥ max over t of Q(X(t),p)**. I compared the two direct Chronos-3 Large outputs on identical input histories and target indices. The saved forecasts violate this necessary bound at one or more of 103 levels on **271 of 433** trust-days. The problem concentrates at high quantiles.

| Quantile | Cases below the bound | More than 1% below | Largest relative shortfall |
|---|---:|---:|---:|
| .50 | 2 | 1 | 1.61% |
| .90 | 6 | 0 | 0.48% |
| .95 | 42 | 6 | 3.71% |
| .99 | 190 | 113 | 7.36% |

[All levels](peak_consistency.csv). This is a consistency test of the **two archived outputs**. The [pipeline](https://github.com/amazon-science/chronos-forecasting/blob/v3.0.0/src/chronos/chronos3/pipeline.py) can use sign averaging for the half-hours while disabling it for aggregation. Repeat with identical explicit transforms before attributing the result to the architecture. A pointwise floor at the bound changed peak CRPS from 48.885 to 48.875 kWh and left the 0.20 warnings unchanged. It cannot establish full joint coherence. In particular, check the other side too. Peak exceedance probability must lie between the largest marginal exceedance probability and the smaller of one and their sum. Test a constrained joint distribution only if consistent trajectories are required.

## What would turn this into a paper result

1. Reconstruct the local days and fixed portfolio membership first. The historical data retain the duplicate supply, original zero policy, wrong summer clock, five-day sampling and complete-case selection. Only 433 of 828 possible trust-dates are represented. Missingness may be especially consequential for maxima. Show the count and peak exposure of excluded portfolios, and exclude the affected trust as a sensitivity after refitting.
2. Get an actual review time, unit, threshold, intervention window and tolerable false-alert rate from estates staff. For connection headroom, switch to a verified site or supply and its native contract unit, with evidence of which supplies sum. If no such action exists, present the threshold as a statistical illustration only.
3. For each information set used in the paper, forecast the same functional on the same days. Include a direct seasonal or quantile tree peak baseline, the direct maximum with and without the known calendar, identical ranks and paired trajectories. Apply identical prequential calibration opportunities. Evaluate full-sample CRPS, threshold probability and workload at a fixed budget. Confirm any chosen budget and threshold on later data.
4. Keep spatial reconciliation in a supplement unless dispatch timing is central. For paths include a variogram score, peak-time evaluation allowing ties and a preselected aggregation of practical interest. For peak size alone, a direct forecast competes on peak scores. It has no path score.

This exercise does **not** measure the value of visits for peak forecasts. The visits and trust-peak panels cover different years. See [the audit](README.md) for a design that keeps these questions separate.
