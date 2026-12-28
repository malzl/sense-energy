# Score optimisation and hourly load forecasts

**A lower multivariate score can coincide with a much worse forecast of the largest hourly change.** On ERCOT, score-optimised copula coupling (SOCC) reduced the energy and variogram scores by 0.79% and 1.15% relative to the historical error ranks. The continuous ranked probability score (CRPS) for the largest absolute hourly change rose from 1.571 to 8.498. Each forecast had exactly the same 28 values for every hour. The difference concerns how the forecasts combine these values across the week.

## Method and scope

We implemented [Lakatos, arXiv:2610.24591v2, sections 3 and 4, Algorithm 1 and Table 1](https://arxiv.org/pdf/2610.24591) on CPU. The algorithm estimates a single array of ranks. Each proposal chooses one coordinate uniformly and swaps two distinct member positions. The procedure accepts a swap if it lowers the mean of two ratios. The first is the training energy score divided by the energy score of the starting template. The second uses the order-one variogram score in the same way, with equal weights for all pairs. We allow 50,000 proposals. Positive constants in each score cancel in these ratios.

This is an adaptation to temporal electricity demand. Lakatos used 50 historical observations and spatial forecasts, including experiments with marginal calibration by EMOS. We use 28 Chronos-2 quantiles per hour, 168 hours per forecast and the 28 most recent complete training weeks to initialise the ranks. We rank observed loads separately for each hour, with stable ties. Each load profile is divided by its own preceding 28-day mean. The data are the five weekly FEV tasks in [the project Chronos-2 analysis](../neural_load/chronos_control.py). There are 34 series, 570 test forecasts, 10 or 20 nonoverlapping test weeks per series and 28–52 weeks of training cases per series.

We compare the following variants and keep all forecast marginals fixed.

- The historical comparison uses the ranks of previous forecast errors. The starting shuffle uses the observed training paths as above.
- Static SOCC fits one template per series on all available training weeks. Rolling SOCC starts there and applies 100 proposals before each test week, with up to 60 previous completed weeks and equal score weights. At each update, the current template supplies both score denominators. A pooled alternative fits one static template per task over the same training cases as the protected mixture.
- A sensitivity analysis gives positive variogram weight only to adjacent hours. This changes the published objective. The energy term is unchanged. The reported test variogram still uses all pairs.
- The [protected mixture](../preserved/repair.py) fits a convex combination of nine rearrangements by training CRPS for mean load and largest absolute hourly change. Each component of this forecast preserves every peak after a fixed discharge of up to 20% of the historical mean in each hour. For the main comparison this method starts from the historical error ensemble. We also fit it to static SOCC below.

## Test results

The table gives CRPS for the largest absolute change between consecutive hours within each week. A lower value is better. Units are percentage points of mean demand in the preceding 28 days. The unmodified shuffle shows how much the optimisation changes its own starting point. The final column applies the protected mixture to the historical error ranks.

| Task | Historical errors | Starting shuffle | Static SOCC | Rolling SOCC | Static, adjacent pairs | Protected historical errors |
|---|---:|---:|---:|---:|---:|---:|
| GEFCom 2012 | 5.260 | 5.331 | 11.718 | 11.664 | 6.344 | 4.130 |
| GEFCom 2014 | 0.866 | 0.907 | 4.365 | 4.223 | 3.403 | 0.615 |
| GEFCom 2017 | 1.576 | 1.430 | 7.017 | 7.467 | 5.164 | 1.052 |
| ENTSO-E | 1.696 | 1.575 | 3.314 | 3.340 | 2.610 | 1.388 |
| ERCOT | 1.571 | 1.302 | 8.498 | 8.622 | 2.255 | 1.003 |

The protected historical error forecast gave lower ramp CRPS than static, rolling and pooled SOCC for all 34 series. It also improved on the initial shuffle for 32 of 34 series. The 95% intervals for the difference between static SOCC and the protected historical forecast excluded zero in each task. SOCC optimises different scores and preserves no peak constraint. This comparison therefore tests the consequences of the objective and the ordering method together. The results describe these adaptations to weekly load and do not test the original spatial weather application.

On ERCOT the differences between static SOCC and historical errors were −0.0505 for energy (95% interval −0.0812 to −0.0222) and −0.0103 for the variogram (−0.0206 to −0.0027). Ramp CRPS increased by 6.927 (5.293 to 8.858). Peak CRPS fell by 0.635 (−1.801 to 0.197). Only 167 of 14,028 unordered time pairs are adjacent. In the [ERCOT check](ercot_mechanism.csv), use of adjacent pairs alone in the variogram term improved the score for those pairs from 0.02170 to 0.02029 relative to history. Yet ramp CRPS was 2.255. The observed mean of the largest changes was 9.39 percentage points. Historical errors implied 12.03, static SOCC 21.29, the adjacent variant 12.97 and the protected historical forecast 10.77. A second seed for static SOCC gave 21.25.

To check the consequences for a decision, we evaluate every possible two-hour reduction at 20% and four-hour reduction at 10% of historical mean demand. Each forecast selects the schedule with the largest expected peak reduction. Static SOCC changed the historical choice in 78.75–95% of cases across tasks. Every interval for the difference in realised reduction included zero. A change of schedule therefore provides no evidence here of a systematic loss from the new decision.

## Applying the same mixture to SOCC

To separate the effect of the starting forecast, we fitted the same nine-component mixture to each static SOCC ensemble. We first fitted SOCC separately by series, then fitted the mixture on the same historical cases pooled by task. These are fitted SOCC predictions in the second training stage. Neither stage used the test weeks. Both training scores are divided by their respective scores under the unmodified SOCC ensemble. The unrestricted method uses the same objective and proposals without any protected readings.

The table reports ramp CRPS under different constraints. The 20% and 5% limits preserve all residual peak forecasts up to those discharge powers. The peak-only variant preserves the original maximum and every time at which it occurs. The unrestricted fit may change both.

| Task | Historical errors | Static SOCC | 20% protected | 5% protected | Peak only | Unrestricted |
|---|---:|---:|---:|---:|---:|---:|
| GEFCom 2012 | 5.260 | 11.718 | 5.572 | 4.912 | 4.837 | 4.481 |
| GEFCom 2014 | 0.866 | 4.365 | 2.023 | 0.909 | 0.796 | 0.575 |
| GEFCom 2017 | 1.576 | 7.017 | 2.823 | 1.417 | 1.311 | 0.974 |
| ENTSO-E | 1.696 | 3.314 | 1.677 | 1.420 | 1.417 | 1.348 |
| ERCOT | 1.571 | 8.498 | 4.344 | 1.732 | 1.433 | 0.824 |

Protecting 20% reduced SOCC ramp CRPS by 48.9–59.8% and retained the original SOCC estimate for every start at both durations. All 34 series improved relative to static SOCC, with intervals below zero in all five tasks. Relative to historical errors it improved only ENTSO-E (1.1%). The 5% variant improved on static SOCC by 57.2–79.8% and on historical errors in three tasks. The 5% guarantee does not cover the decisions at 10% and 20%.

ERCOT was the only task on which static SOCC had lower peak CRPS than historical errors. Its point estimate fell from 5.930 to 5.295. Protecting 20% retained that peak forecast and reduced ramp CRPS from 8.498 to 4.344. Protecting 5% reduced it further to 1.732, still above 1.571 for historical errors. The unrestricted mixture gave ramp CRPS of 0.824 but peak CRPS of 7.015.

The peak-only constraint reduced ramp CRPS by 8.0–16.8% relative to historical errors across the five tasks. Only the GEFCom 2017 interval excluded zero. On ERCOT it retained the SOCC peak gain and gave ramp CRPS of 1.433. Relative to history the ramp difference was −0.138 (−0.481 to 0.233). Both the peak and ramp intervals included zero. This version changed 52.5% of the SOCC schedules on ERCOT. Simultaneous gains in these point estimates leave open whether the change is advantageous for a real discharge decision.

## Verification and files

The search updates the distances from the two affected members and the variogram contributions of the affected pairs. Two small random searches produced the same final permutations as full recalculation of both scores at every proposal. Every static or pooled fit was also checked against a separate final score calculation. Marginal preservation is checked at every hour. All historical and protected reference scores agree with the archived comparisons. On ERCOT we independently recomputed ramp CRPS from all pairs of ensemble members. For the protected SOCC fit at 20%, we checked the value of every candidate action in every component and member against its starting ensemble.

- [Main summary](summary.csv) compares the methods with historical errors and their protected mixture. Files ending in `_comparisons.csv` give all paired contrasts. Files ending in `_diagnostics.csv` give mean accepted proposal counts, ratios to the initial training scores and numbers of cases. The suffix `_adjacent` marks the altered training objective.
- [SOCC followed by the mixture](downstream_summary.csv) compares limits and includes intervals for the change in ramp CRPS. Files ending in `_stacked.csv` give all contrasts and `_stacked_weights.csv` gives the fitted task weights. Schedule changes and remaining peak scores use the initial SOCC schedule in this analysis. The initial historical schedule is the reference in the first analysis.
- CRPS, energy and variogram columns use the project conventions. Energy divides Euclidean distance by the square root of the number of hours. The variogram takes the mean over unordered pairs. Scores are then multiplied by 100. The field `total` is CRPS of mean load over the week, which gives the same relative improvements as a fixed multiple. Positive skill is a reduction in score. Intervals describe raw differences, with equal weight per series and 3,999 paired exponential reweightings of series and shared 14-day blocks. They condition on fitted forecasts, include only 5–10 test blocks per task and have no multiplicity correction.

To reproduce the results, set `RUN_CACHE` to the existing private directory containing the Chronos-2 train and test arrays and metadata created by [the upstream script](../preserved/repair.py). The existing aggregate reference tables are also required. Run the following in this folder with the project environment active. No forecast arrays or identifiers are exported.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B compare.py
python -B compare.py --adjacent
python -B mechanism.py
python -B summary.py
python -B downstream.py
python -B downstream_summary.py
```
