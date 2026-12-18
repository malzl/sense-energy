# First recorded M5 price cuts of at least 10%

This exploratory pilot predicts total sales of an item at one store from Saturday to Friday, conditional on the published price for that week. The snapshot does not establish that the price was available before Saturday. These are conditional forecasts. A price drop need not be a promotion and the comparison cannot identify a causal effect.

## Reproduce locally

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -B code/scripts/icml_scout/price_events.py
```

The script uses CPU and reads the local AutoGluon FEV snapshot `d3e7e720f4158eab03ebcb021f1cce779cd92acc`. Set `FEV_DATA` to the snapshot root if it is outside the default Hugging Face cache. The script checks the Parquet SHA-256 and writes only `results/experiments/icml_scout/transfer/m5_prices.csv`. The run used NumPy 2.5.3, pandas 2.3.3, PyArrow 25.0.1 and scikit-learn 1.9.0.

## Population and timing

The panel has 3,049 items × 10 stores and 47,649,940 daily values, spanning January 2011 to June 2016. Converting prices to cents gives 17,041 declines of at least 10% relative to the preceding day, across 9,263 item–store pairs. Only the first such decline per pair can qualify. We require 56 preceding days, positive sales on at least eight of them and a complete event week. This leaves 5,459 events.

A query needs at least one completed qualifying first cut for that same item at another store. Same-week events are excluded. There are 1,617 eligible queries in the 2011–13 development period and 1,376 from 2014 onward across 712 items and 126 Saturdays. Evaluation rolls forward. Completed test weeks can inform subsequent forecasts. The filters and split were chosen after checking support, with no tuning on development scores.

## Forecasts and scoring

Each event uses the mean sales total of its eight preceding weeks as its scale. A donor contributes its event total divided by its own scale, converted to target units with the target scale. We score in normalized units. CRPS is multiplied by 100, averaged within item and then averaged equally over items. Lower scores are better. Gain is the percentage reduction in this average relative to the reference. The paired ranges use the 2.5th and 97.5th percentiles from 2,000 draws of independent exponential weights for items and consecutive 28-day blocks starting 1 January 2014. Each case takes the product of those weights times its original item weight. These descriptive ranges condition on fitted forecasts, omit store clustering and have no multiplicity correction.

- `local` uses the last eight weekly totals as an empirical distribution. `unrelated` uses every qualifying earlier event for other items, including those at the same store. The follow-up control `unrelated_k` averages the score over uniform samples without replacement of the same size as the same-item pool.
- `same_item` weights all qualifying earlier stores equally. `equal_dates` weights dates equally, then stores within dates equally. `residual` subtracts the prior two-week average of each donor from its event total in normalized units, adds the normalized two-week average of the target and clips at zero.
- `forest` refits 64 extremely randomized trees before the first query of each month on all qualifying, completed earlier events. It splits on log-one-plus normalized outcomes using price, cut depth, relative price, recent sales, season, year, department and store. Each tree contributes a uniform distribution over the original normalized outcomes in the leaf that contains the query. `forest_peers` adds historical same-item counts, sales ratios, recency and differences in cut depth computed separately at each training or query origin. Both forests can train on earlier cuts for the same item.

## Findings

The pooled forest scored 43.58 versus 56.80 for local history, a 23.28% gain [17.49, 28.95]. Adding peer features yielded 43.24, a 0.78% gain [−0.96, 2.54] over the forest. The empirical same-item score was 77.97, compared with 51.76 for the full other-item pool. Aligning recent residuals scored 80.23. In 548 cases only one same-item donor existed, leaving no empirical spread. Against equally small random other-item samples (85.12), same-item donors gained 8.39% [−2.07, 18.02].

For 224 queries, an earlier cut date had multiple donor stores and another cut date was available. We average scores over a uniform qualifying multi-store date and a uniform store on it, then add a second store from either that date or a uniformly chosen different date. Two stores from different dates gained −2.69% [−13.54, 10.57] over two from the same date. Requiring both dates to have multiple stores equalizes marginal donor selection but leaves only 46 queries, giving +2.78% [−1.43, 10.93]. Adding a second store on the same date improves expected empirical CRPS mechanically whenever donors disagree. Neither comparison establishes a benefit from more distinct event dates.
