# Coincident peaks across clinical sites

We tested whether dependence across sites explains uncertainty in the
maximum of their simultaneous imports. The comparison preserves every
trajectory at each site. Only the pairing of sites changes. We evaluated
the sum of the clinical sites in the roster. A trust may operate additional
facilities outside this sample.

## Cohort and forecasts

The analysis includes 1,497 complete trust-days from 12 trusts with two or
more sites, which cover 71 sites. Each site must have a forecast on the
same day and all 48 outcomes. We require 64 earlier days with simultaneous
observations and forecasts for all sites in the trust. Each earlier day
ends by the current forecast origin. The number of eligible days varies
from 28 to 254 per trust. Six single-site trusts cannot inform this test.

For each historical site-day we summed the differences between observed
imports and the half-hourly medians from Chronos-3 Base. We drew 32
distinct dates from the 64 most recent complete days. The joint pairing
assigns each path to a date by the rank of the daily total at each site
and the rank of the historical error for that date. Independent pairing
permutes the 32 ranks separately at each site. We used the same random
draws across methods and averaged the scores of eight repetitions.

For each member we added site imports at each half hour and retained the
largest of the 48 sums. We computed empirical CRPS against the observed
coincident peak. Each score is multiplied by 100 and divided by the sum of
the site scales in the roster. We averaged over days within each trust
and then across trusts with equal weights. The intervals in the table
are percentiles from 10,000 paired resamples of the 12 trusts, with
seed 729. They describe variation across trusts and hold dates fixed.

## Results

The table gives selected scores from the 15 methods. A positive gain
indicates that joint pairing reduced CRPS relative to independent pairing.

| Site paths | Independent | Joint | Gain in % (95% interval) |
|---|---:|---:|---:|
| Historical rank shuffle | 12.933 | 12.942 | −0.07 (−0.29, 0.23) |
| AskTwice with rank matching | 12.495 | 12.474 | 0.16 (−0.03, 0.50) |
| PathFM-300M | 12.168 | 12.123 | 0.38 (−0.03, 1.21) |
| Daily extrema | 11.933 | 11.901 | 0.27 (−0.04, 0.96) |
| Aggregate reconciliation | 11.854 | 11.849 | 0.04 (−0.18, 0.45) |
| Reconciliation with increments | 11.818 | 11.807 | 0.09 (−0.20, 0.64) |
| Reconciliation with learned forecasts | 11.859 | 11.847 | 0.10 (−0.14, 0.59) |

Across all 15 methods the gain from joint pairing ranged from −0.30% to
0.53%. With joint pairing fixed, reconciliation with increments reduced
CRPS by 2.60% relative to PathFM (95% interval −0.06 to 4.00%) and by
0.79% relative to daily extrema (−0.20 to 1.62%). These are exploratory
comparisons on the same panel and use unadjusted intervals. This check
only tests dependence in daily total errors. It cannot exclude a benefit
from dependence in the timing of short events.

## Reproduction

Run from the repository root after generation of all full-panel paths.
Files in `results/experiments/icml_path_pilots/trust/` include one summary
and one table of paired scores per method. Rows have the same trust order
across methods. For any paired comparison, compute one minus the ratio
of the two mean scores after resampling the same row indices in each file.
Keep all results local.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B code/scripts/icml_path_pilots/trust.py --groups pathfm shuffle controls projection rank alternatives
```
