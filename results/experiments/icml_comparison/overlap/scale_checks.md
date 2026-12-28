# Sensitivity of Bolt Tiny to repetition

The audit compares two forecasts for each of the 16 consecutive 90-minute
means on the target day. Each forecast uses 112 observed 90-minute means
from the previous seven days. The direct forecast uses those 112 values
once and skips five forecast steps. The repeated forecast uses three copies
of each value, skips 15 steps and averages corresponding quantiles across
each group of three forecasts. The comparison therefore changes both the
input representation and the temporal readout. It adds no observations.

We reconstructed each condition from the two complementary training folds,
three training seeds and two periods. For each date we averaged the loss
over seeds. Each series contributed its mean over eligible dates, and the
reported score averages over series with equal weights. A trust contributes
a win when its average over sites is lower for repetition. The 19,964 SENSE
cases include 77 sites in 18 trusts. The 27,760 Portuguese cases cover
80 customers. Both samples require a complete week of observed history.

The table gives CRPS scaled by 100 divided by the historical mean for each
series. The last two columns compare disjoint training with the frozen
model and use paired estimates. A positive gain indicates lower CRPS.

| Forecast | SENSE | Portugal | Disjoint gain in SENSE (%) | Disjoint gain in Portugal (%) |
|---|---:|---:|---:|---:|
| Weekly persistence | 17.32 | 11.59 | | |
| Seven observations at the same clock time | 13.35 | 8.42 | | |
| Frozen direct | 18.39 | 11.78 | | |
| Frozen repeated | 13.69 | 8.27 | | |
| Disjoint direct | 18.85 | 11.57 | −2.50 | 1.81 |
| Disjoint repeated | 9.65 | 7.36 | 29.53 | 11.04 |

Weekly persistence assigns unit mass to the observation from the same
90-minute slot seven days earlier. The second benchmark assigns equal
mass to all seven previous observations at that time of day. The seven
days end at the forecast origin, 16:30 on the preceding day. For late
slots the latest available observation therefore comes from two days
before the target. Both benchmarks use only the 112 original means.
The repeated forecast after disjoint training improves on the empirical
distribution by 27.75% in SENSE (95% interval 22.11 to 33.54%) and
12.68% in Portugal (7.26 to 18.37%). The corresponding gains before
training are −2.52% (−6.57 to 1.44%) and 1.84% (−1.96 to 5.54%).

For the uncertainty intervals we drew paired exponential weights for
trusts or customers and calendar periods, with 3,999 draws. The original
14-day intervals for the gain from repetition reproduce to within 0.00000001
percentage points in all five conditions. The repetition gain increased
by 23.26 percentage points after disjoint training in SENSE (19.39 to
26.79) and by 6.60 points in Portugal (3.04 to 10.63). Varying the
relative weights of the three training seeds as well gave intervals of
19.31 to 26.89 points and 2.46 to 10.87 points. This last analysis checks
sensitivity to the three available seeds.

Run `.venv/bin/python -B code/scripts/icml_comparison/overlap/scale_checks.py`.
The file `scale_checks_counts.csv` includes win counts, cluster deletion
ranges, equal case weights and the restriction to at least 28 eligible
days per series. The file `scale_checks_effects.csv` contains paired changes,
benchmark scores and intervals with 14-day and 28-day periods.
