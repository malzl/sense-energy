# Peak reduction under uncertain delivery

**Partial reservation improves the trade-off at the specified target for individual meters.** The result depends on the target and the value assigned to reliability. It does not imply higher mean reduction. Applying the same rule to national load gave worse results at five and ten points.

## Dependence on the exact threshold

In SENSE, the [original rule](TARGETS.md) placed 19.29% of reductions within 0.01 points of five. We introduced independent random delivery between 90% and 100% in every half-hour. This illustrative distribution describes no measured equipment. We debit the full command, observe gross demand through the preceding period and disclose the delivery distribution to all policies. We also evaluate the original policy unchanged to measure its sensitivity to delivery loss.

Table 1 reports expected attainment of the five-point target in percent. The last column reports probability mass within 0.01 points of five under the revised rule. The country exercise combines consecutive pairs of 15-minute observations and forecast periods and models a hypothetical, centrally controlled resource.

| Sample | Series | Series-days | Original, full delivery | Original, uncertain delivery | Revised, uncertain delivery | Revised within 0.01 |
|---|---:|---:|---:|---:|---:|---:|
| NHS | 77 | 21,240 | 73.80 | 52.95 | 70.51 | 0.044 |
| Acute subset | 11 | 3,043 | 76.84 | 64.36 | 74.45 | 0.086 |
| Portugal | 64 | 23,232 | 66.86 | 55.67 | 65.82 | 0.083 |
| Additional Portuguese meters | 259 | 94,017 | 62.69 | 51.60 | 61.37 | 0.095 |
| ENTSO-E countries | 6 | 120 | 54.17 | 52.78 | 46.44 | 0.893 |

A point is 1% of historical mean demand. With a budget of 80 points summed across 48 periods, 14 full commands of 5.71 points can each deliver five points even at 90% output. Validation favoured reserving 11 commands in SENSE and 10 in Portugal. The remainder minimises the forecast peak under 95% delivery and a power limit of 20 points. Each step updates both allocations. Commands never depend on realised delivery or on current or future demand.

## Comparisons with informed controls

We fixed the [previous weights](TARGETS.md) on attainment before introducing losses. We retuned the rank and continuous forecasts, the number of reserved periods, 101 convex combinations of commands and 7,140 continuous alternatives under the delivery distribution on the same chronological validation data. We chose these settings using earlier observations from the original meters. Table 2 reports differences from the continuous controller which maximised validation value. Value is mean reduction plus a weight times attainment in percent. The five-point weight is 0.126 in SENSE and 0.168 in Portugal. Each estimate has a paired 95% interval.

| Sample | Attainment difference at 5 (percentage points) | Mean difference at 5 | Value difference at 5 |
|---|---:|---:|---:|
| NHS | 13.06 [11.01, 15.48] | −0.67 [−0.79, −0.57] | 0.97 [0.66, 1.30] |
| Acute subset | 8.29 [5.15, 11.17] | −0.75 [−1.11, −0.52] | 0.29 [−0.14, 0.73] |
| Portugal | 9.06 [7.82, 10.39] | −0.70 [−0.95, −0.50] | 0.82 [0.52, 1.12] |
| Additional Portuguese meters | 8.53 [7.82, 9.29] | −0.56 [−0.69, −0.44] | 0.88 [0.69, 1.07] |
| ENTSO-E countries | −5.86 [−11.56, 0.10] | −0.38 [−0.63, −0.03] | −1.37 [−2.46, −0.17] |

The SENSE mean exceeded that of a random choice between the two complete policies by 0.90 [0.79, 1.03] points at matched validation attainment. The test attainment difference was −0.07 percentage points [−0.95, 0.89]. Partial reservation also exceeded the tuned blend of commands in value by 0.72 [0.46, 1.00]. The acute subset alone gives an uncertain value difference from the tuned continuous controller at five and ten points.

The gains remain sensitive to the requested service. If the threshold rises to 5.25 after scheduling, the observed value differences from the tuned continuous controller are 0.58 in SENSE, 0.52 in Portugal and 0.60 for the additional meters. At 5.50 they reverse to −0.46, −0.37 and −0.27. These descriptive comparisons leave all commands and weights fixed.

## Scope of transfer

The original UCI panel covered the first 64 of 323 eligible clients, ordered by an identifier hash. We transferred every setting from the 64 clients to the remaining 259 and to ENTSO-E. The extra meters provide a check across clients within the same country and year. Client type is unknown. We reused the [source transformations](../../icml_public/sources.md), including the Portuguese history cutoff two days before each target and profiles of matching day type from the prior 28 complete days on the ENTSO-E task. ENTSO-E has only 20 dates and two time blocks, and differs in scale and forecast inputs. Redset has no role in this exercise.

To attain the target, every period strictly above the original peak minus the target must receive some power. At five points this requires on average 3.82 periods in SENSE, 4.77 in Portugal, 4.60 on additional meters and 10.77 on national loads. At ten points, seven full commands suffice to cover all such periods on only 1.67% of national profiles even with hindsight, compared with 69.33% of SENSE profiles. This limit concerns full reservation. Partial reservation can also allocate free energy to other periods.

## Calculation and checks

Let $M$ be the original peak, $Y_i$ gross demand, $a_i$ the command and $D_i$ the independent uniform delivery fraction. The reduction is the smaller of $M$ and the minimum over periods of $M-Y_i+D_i a_i$. For a threshold at most $M$, the chance of success is the product over periods of the probabilities that $D_i a_i$ covers $Y_i-M$ plus the threshold. This formula applies because observed gross demand and the command sequence do not depend on delivery. The survival function is piecewise polynomial. Gauss–Legendre integration of sufficient order on each interval yields the expected reduction without Monte Carlo noise. An independent quadrature check includes ties, zero loads and a target above the peak.

The 3,999 paired replicates reweight common 14-day blocks and trusts or individual public series. They condition on policy selection and expected outcomes under the assumed distribution. Intervals exclude variability in selection and uncertainty in the delivery model. These exploratory simulations provide no estimate of real equipment performance, economic returns or clinical feasibility.

After [the target runs](TARGETS.md), provide the original [UCI ZIP](https://doi.org/10.24432/C58C86) in UCI_ZIP. The source loader verifies the archive, reproduces the selected panel checksum and checks for overlap. In a fresh copy without delivery outputs run

~~~sh
python -B extra_portugal.py
for panel in nhs electricity
do
  python -B derating.py "$panel"
  python -B robust.py "$panel" validation
done
for panel in nhs electricity additional entsoe
do
  python -B robust.py "$panel" test
done
python -B coverage_limits.py
python -B check_derating.py nhs electricity additional entsoe
~~~
