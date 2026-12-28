# Forecasts from the hourly traffic archives

Changing the model step reduced the error of Chronos-Bolt Tiny at all three recorded intervals in both cities. The model received identical observations under Direct and all eleven candidate representations. [The study design](README.md) specifies how we aggregated the hourly archive and selected a representation from earlier scores. The procedure selected the same factor at every one of the 48 later origins. Both cities favoured 24 model positions per day for three-hour and five-hour observations, and 48 for seven-hour observations. A choice between these two time scales gave the same predictions as the full search.

Table 1 gives the percentage reduction in average CRPS relative to Direct. Intervals use 3,999 paired draws with six blocks of eight consecutive origins. The final column counts series at which the dependence bounds alone suffice to establish lower CRPS. The bounds establish lower average CRPS over a panel in five of the six comparisons. They leave the comparison for the seven-hour Seattle data unresolved.

**Table 1. Choice of model time step and CRPS on 48 later forecast origins**

| City | Interval | Selected factor | Reduction vs Direct (%) | Series with lower CRPS | Series with separated bounds |
|---|---:|---:|---:|---:|---:|
| Madrid | 3 h | 3 | 47.23 [41.31, 52.28] | 30/30 | 23/30 |
| Madrid | 5 h | 5 | 56.36 [53.25, 59.31] | 30/30 | 28/30 |
| Madrid | 7 h | 14 | 46.37 [43.76, 49.10] | 30/30 | 27/30 |
| Seattle | 3 h | 3 | 35.99 [34.02, 38.43] | 323/323 | 142/323 |
| Seattle | 5 h | 5 | 39.05 [35.40, 43.21] | 319/323 | 167/323 |
| Seattle | 7 h | 14 | 20.83 [13.60, 27.27] | 286/323 | 80/323 |

The size of the gain depends on the comparator. Table 2 first gives each recording interval equal weight within a city, then calculates the reduction in mean scaled CRPS. Positive values favour the selected factor. The intervals condition on the earlier choices. A fixed rule of 24 positions per day achieved similar accuracy in Seattle. The pooled ridge regression, which uses previous coarse forecasts and observations to estimate its residual distribution, had lower mean CRPS than the selected factor across intervals in both cities.

**Table 2. Percentage reduction relative to each comparator, with equal weight per grid**

| Reference | Madrid | Seattle |
|---|---:|---:|
| Direct | 50.62 [47.07, 53.86] | 32.32 [28.13, 36.61] |
| 24 positions per day | 8.40 [6.97, 9.88] | 0.41 [−1.88, 2.43] |
| 48 positions per day | 8.60 [4.45, 12.16] | 6.52 [5.52, 7.28] |
| Seasonal empirical distribution | 30.39 [26.10, 35.49] | 5.13 [−2.88, 10.55] |
| Pooled ridge regression | −11.98 [−19.34, −3.96] | −19.46 [−21.46, −17.60] |

The forecast that receives all hourly readings also had lower mean CRPS at each recording interval. These results identify a dependence on the model step for a frozen checkpoint. The two urban traffic archives were selected after exploratory analysis, and each covers one calendar year in this comparison. The runs do not establish that the same factors transfer to other domains or model families.
