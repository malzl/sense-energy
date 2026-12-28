# Reanalysis of the forecast comparisons

The three scripts check wind power, weekly electricity forecasts and controlled training. All three use only aggregate scores. They run independently of one another.

## Wind power

Run `python wind.py` from this directory with Python 3.9 or later and NumPy 1.21 or later. The script runs on a CPU, reads three local CSV files and prints the results. It requires no network connection, model weights or raw readings.

The script recomputes scores, model rankings, paired intervals, comparisons under unknown dependence and retrospective selection from aggregate losses. The aggregates do not contain the individual marginal forecasts. Repeating model inference, changing the quantile grid or testing a new coupling requires the original inputs and model outputs.

## Data and forecasts

The public [SDWPF wind data](https://www.nature.com/articles/s41597-024-03427-5) cover 134 turbines. The experiment used the [KDD Cup 2022 series in the benchmark archive](https://huggingface.co/datasets/autogluon/fev_datasets/tree/d3e7e720f4158eab03ebcb021f1cce779cd92acc/kdd_cup_2022). Each forecast uses 16 days of history. Ten successive 48-hour windows share the half-hour forecast origins across methods. Each score concerns one turbine and one half hour with all three ten-minute observations available. The analysis retains 127,933 of 128,640 potential targets.

Direct uses the observed half-hour means. Repeated copies each mean two, three or four times and multiplies the number of forecast steps by the same factor. Original uses the actual ten-minute readings. Unless a factor is specified, Repeated refers to three copies. Original enters the comparison of information content only and is excluded from selection because it uses additional observations.

The forecasts supply deciles. For CRPS, the calculation sorts the nine values and assigns probability 0.15 to each outer value and 0.10 to each interior value. The common rank forecast averages values at the same rank within each half hour. MAE uses the average of the reported medians. All scores are in kW and lower scores indicate greater accuracy.

## Aggregate files

- `wind_windows.csv` contains one row per window, model and input representation. The columns `crps_sum`, `mae_sum`, `lower_sum` and `upper_sum` are sums over `targets`. The script divides the pooled sums by the pooled count. The bounds apply to CRPS with fixed marginal distributions and arbitrary dependence within each half hour. They coincide with CRPS for Direct. For TimesFM at factors two and four only CRPS was retained. Blank entries mean unavailable.
- `wind_turbines.csv` contains one row per turbine without identifiers. The first three contrasts sum the differences in CRPS for TimesFM 2.5 minus TimesFM 3 over all ten windows. The fourth sums the upper bound for TimesFM 2.5 minus the lower bound for TimesFM 3 with three copies. Dividing by each row count gives the individual turbine differences. The script checks their totals against the independent sums by window.

## Interpretation

The 95% intervals describe variation across the observed periods. Each of 9,999 draws assigns one independent exponential weight of mean one to each of five consecutive four-day blocks. The same weights apply to all turbines and models. The script reports the 2.5th and 97.5th percentiles of the paired percentage reductions. A negative reduction denotes higher error. When the dependence bounds separate, the pairwise ranking holds under every coupling of the given marginals. Overlapping bounds leave the comparison unresolved.

TimesFM 2.5 ranks fifth with one position per half hour and first with three. With three, its upper bound of 54.14 kW falls below the smallest competing lower bound of 125.34 kW. The retrospective selection uses windows 1–5 to choose a model and factor, then evaluates that choice on windows 6–10. The two selected forecasts score 159.22 kW for Direct alone and 37.02 kW when all four factors are available.

The separate analysis of continued training is documented in `training_notes.md` and runs with `python training_summary.py`.


## Sensitivity to gaps in the wind history

The file `wind_fill.csv` gives alternative sums of CRPS by forecast window for the two TimesFM models with the original ten-minute history. Gaps within a half hour are filled with its recorded mean, or with the last available half-hour mean if the entire interval is missing. This check affects only Original.

## Hourly electricity sources

Run `python electricity.py` with the same dependencies as for wind. The file `electricity_weeks.csv` gives the mean score by week, model, input representation and source. The program recalculates both components of the gain relative to Direct and the intervals from 9,999 paired draws of weights on two-week blocks. For each model and source it selects the best factor from the first half of the weeks and applies that choice to the second half.

## Score bounds

Run `python test_coupling.py` to check the bounds in Theorem 3.2 against an explicit pairwise absolute difference calculation and 2,400 alternative rank permutations. The function `measures(q, y)` in `coupling.py` takes the deciles of each fine step, with axes for case, target block, step within the block and quantile. The array `y` contains one realised mean per case and target block. The function returns the lower bound, common rank score, upper bound and absolute error of the predictive mean. Direct has one step and needs no dependence assumption. Its reported interval is set equal to the exact score.
