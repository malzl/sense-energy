# Choosing a target for daily peak reduction

In SENSE, a schedule which covered the 16 highest forecast periods reached a five-point reduction on 79.58% of days. Updating ranks after each observation raised attainment to 81.38% (difference 1.80 percentage points, 95% interval 0.73 to 2.90). The original continuous controller reached 59.04%. Most of the gain came from the choice of objective, which reduced mean benefit from 6.96 to 4.31 points.

## Decision and interpretation

One point equals 1% of historical mean demand. Two, five and ten points are illustrative targets. We kept the [original budget and observations](README.md).

If the original peak is $M$ and the target $g$, success requires $M\geq g$ and a command of at least $(Y_i-M+g)_+$ in each period. This bound never exceeds $g$. Run any original policy on gross demand, cap its commands at $g$ and retain the surplus to preserve success on every profile. We also reallocate the surplus using the same fractions of remaining energy, which can only increase the capped commands.

The rank rule allocates $g$ when the current forecast lies among the highest $\lfloor b/g \rfloor$ remaining values, with remaining energy $b$ in half-hour units. Ties favour earlier periods. Forecast updates use the most recent error. This rule won validation among 204 controls per target. The fixed rule separately selects the forecast mean or median.

One network accepts four objectives, sampled uniformly in training. For each target it maximises a sigmoid of reduction minus target, with scale decreasing from 1.2 to 0.2 points, a smooth maximum at 0.1 points, and commands capped at target plus 0.5 points. We selected the epoch with highest average validation attainment and averaged commands across three refits before exact scoring.

## Success and delivery uncertainty

Table 1 reports five-point attainment in percent. Capping the earlier network requires no new training. Each series has equal weight.

| Sample | Days | Original network | Capped | Conditional network | Fixed | Updated |
|---|---:|---:|---:|---:|---:|---:|
| NHS | 21,240 | 57.50 | 70.98 | 75.69 | 79.58 | 81.38 |
| Acute subset | 3,043 | 68.20 | 76.89 | 79.04 | 80.08 | 82.26 |
| Portugal | 23,232 | 58.94 | 65.68 | 69.62 | 75.68 | 76.45 |
| Redset | 1,866 | 53.11 | 61.11 | 62.62 | 74.98 | 76.52 |

The conditional network gained 18.19 percentage points [15.78, 20.54] over the original in SENSE but trailed updated ranks by 5.69 [4.18, 7.11].

Updated ranks deliver exactly the target on successful days. Any proportional loss without compensation would prevent success. With a known 5% loss, reserving 5/0.95 points for 15 periods restored NHS attainment to 79.40% compared with 57.82% for continuous reallocation (difference 21.58 [18.82, 24.28]).

## Reserving part of the budget

Each step reserves full target commands on the highest forecasts. We apply continuous reallocation to the residual forecast under the remaining power and energy limits. We issue only the current combined command, debit two balances separately and update both forecasts. The endpoints reproduce continuous reallocation and updated ranks.

We chose $w$ to give both endpoints equal validation value under $U=m+w p$, with mean reduction $m$ in points and attainment $p$ in percent. We selected the number of reserved periods that maximised validation value. These weights describe the trade-off and have no stated economic interpretation.

Table 2 compares partial reservation with a random choice between the two complete policies at five points. We fixed the daily probability of choosing ranks to match validation attainment. Intervals that include zero do not establish equivalence.

| Sample | Periods reserved | Mean | Attainment (%) | Mean difference | Attainment difference (percentage points) |
|---|---:|---:|---:|---:|---:|
| NHS | 12 | 6.32 | 73.80 | 1.13 [1.00, 1.28] | −0.19 [−1.43, 1.17] |
| Acute subset | 12 | 6.92 | 76.84 | 1.43 [1.20, 1.66] | −0.56 [−1.81, 0.51] |
| Portugal | 10 | 7.02 | 66.86 | 1.23 [0.99, 1.50] | −0.11 [−1.25, 1.07] |
| Redset | 13 | 8.84 | 74.13 | 4.20 [3.18, 5.27] | 0.67 [−0.37, 1.60] |

On SENSE at five points, partial reservation exceeded continuous reallocation in value by 1.22 [0.88, 1.62] and ranking by 1.05 [0.70, 1.39]. Any fixed random mixture has value between these endpoints. At 73.80% attainment, interpolation between the test endpoints gives a mean near 5.21, compared with 6.32 for partial reservation. This descriptive comparison does not imply dominance of either endpoint on both metrics.

## Comparisons with other allocations

We tuned 101 convex combinations of commands, with a virtual balance for each policy, and 6,120 continuous alternatives on the same utility. These cross 34 forecast updates, 18 power caps and five scales for the projected budget. One version stops at the minimum attainable peak. A second redistributes spare energy. All enforce the same physical limits.

Table 3 reports gains in test value. At five points, partial reservation improved attainment over tuned continuous reallocation by 14.65 percentage points [12.33, 17.44] in SENSE at a cost of 0.70 points [0.60, 0.83] of mean reduction. The SENSE blend selected full ranking. Numerical ties can select either endpoint.

| Sample | Target | Gain over blended commands | Gain over continuous controller |
|---|---:|---:|---:|
| NHS | 2 | 2.78 [2.30, 3.36] | 2.18 [1.54, 2.89] |
| NHS | 5 | 1.05 [0.70, 1.39] | 1.14 [0.80, 1.51] |
| NHS | 10 | 0.84 [0.58, 1.07] | 0.74 [0.50, 0.96] |
| Acute subset | 2 | 3.67 [2.69, 4.51] | 1.02 [0.43, 1.73] |
| Acute subset | 5 | 1.83 [1.32, 2.35] | 0.40 [−0.03, 0.90] |
| Acute subset | 10 | −0.03 [−0.47, 0.48] | 0.00 [−0.41, 0.51] |
| Portugal | 2 | 2.81 [1.89, 3.73] | 2.27 [1.39, 3.16] |
| Portugal | 5 | 1.23 [0.91, 1.58] | 0.93 [0.65, 1.22] |
| Portugal | 10 | 0.76 [0.52, 1.06] | 0.48 [0.31, 0.64] |
| Redset | 2 | 5.97 [4.65, 7.50] | 4.06 [2.44, 6.08] |
| Redset | 5 | 4.18 [2.82, 5.57] | 3.54 [2.07, 5.49] |
| Redset | 10 | 3.66 [2.52, 5.11] | 1.54 [0.50, 2.99] |

Continuous reallocation tuned for the five-point objective also achieved 7.02 points of mean reduction in SENSE compared with 7.03 for the original network. On Redset the corresponding means were 10.52 and 9.58.

## Scope and reproduction

These exploratory simulations reuse previously examined panels with original chronological validation. The 3,999 paired replicates reweight common 14-day blocks and trusts or public series. Intervals omit variability in selection, fitting and utility weights, with no adjustment for multiple comparisons. Redset measures queries and has three test blocks. Charging, rebound, cost, degradation and clinical constraints are absent.

After [the original runs](README.md), execute the following here without existing target results. Omit nhs for public data only.

~~~sh
for panel in nhs electricity redset
do
  python -B success_controls.py "$panel"
  python -B success_policy.py "$panel"
  python -B success_test.py "$panel"
  python -B success_margin.py "$panel"
  python -B hybrid.py "$panel" validation
  python -B hybrid.py "$panel" test
  python -B alternatives.py "$panel" validation
  python -B alternatives.py "$panel" test
done
python -B check_targets.py nhs electricity redset
~~~

The fixed_ranks rows in success_test hold the forecast profile constant. The fixed rows in success_margin select it separately, as in Table 1. Tests check inaccessible readings, reproduce 1,000 continuous actions by bisection and 12 hybrid trajectories by a separate implementation, and compare aggregates across files. No case data or model parameters are exported.

[The delivery experiment](DELIVERY.md) measures the sensitivity to exact target attainment and transfers the settings to 259 additional Portuguese meters and six national loads.
