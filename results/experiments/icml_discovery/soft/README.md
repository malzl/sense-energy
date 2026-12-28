# Penalties for changes to the weekly peak forecast

The [seven-panel comparison](results.md) asks whether ordinary forecast scores can substitute for exact preservation of the peak distribution. All seven panels use frozen Chronos-2 quantiles and historical error ranks from the [weekly fev experiment](../neural_load/README.md) and [additional public series](../extended/README.md). Together they contain 2,699 series-weeks. The final 40 British weeks overlap the full British period and are excluded from cross-panel summaries.

## Main finding

A higher weight on peak CRPS can improve both the peak score and the ramp score. At weight 25 both point scores improved in six of seven panels. Median reductions in peak and ramp CRPS were 1.57% and 16.34%, respectively. The selected schedule changed in a median of 40.0% of cases. At weight 5 on the 14-country European panel, peak CRPS fell 0.77% and ramp CRPS fell 13.66%. Both paired intervals for the score differences excluded zero. The same forecast changed 42.57% of schedules, of which 29.46 percentage points had lower expected reduction under the original forecast than the original schedule.

A direct penalty on changes to the peak distribution reduced the distance to the initial forecast. Even at weight 100 the new forecast changed 12.50–21.82% of schedules across panels. The exact restriction at 20% preserved all original schedules and reduced ramp CRPS by a median of 28.96% relative to the historical ranks. A different schedule alone does not establish a loss in realised performance. All paired intervals for realised changes on the full British and European panels included zero. The short fev tasks gave mixed evidence.

## Methods

We use the nine proposals from [the protected experiment](../preserved/repair.py). In the unrestricted fits each permutation may use every member of an hourly ensemble. Let P, M and R denote the peak, weekly mean and maximum absolute change between adjacent hours. Each loss is the exact CRPS of the empirical mixture for one of these quantities, divided by its training mean under the historical ranks. Each series has equal weight. The static mixture weights minimise one of the following training losses on the probability simplex.

- The unrestricted reference uses M + R.
- The peak score objective uses M + R + λP.
- The distance objective uses M + R + λD. D integrates the squared difference between the mixture and original peak CDFs over load, then divides by the same training scale as P.
- The peak-only objective uses P alone.
- The protected reference uses M + R with the original constraints at 20% of mean load over the previous four weeks.

We divide each objective by the sum of its coefficients before optimisation. The weights λ = 1, 5, 25 and 100 were fixed for the sensitivity analysis. No test score selected a penalty. All inputs, proposal seeds, training periods and uncertainty estimates match the protected experiment. The script confirms agreement of the original, unrestricted and protected results with the earlier schedule experiment.

The [schedule rule](../preserved/windows.py) maximises expected peak reduction over all starts for two hours at 20% or four hours at 10% of historical mean demand. Ties within 10⁻¹² favour the shorter duration and then the earlier start. A strict change loses more than 10⁻¹⁰ in expected reduction under the original law. Peak distance is the first Wasserstein distance between the original and new peak distributions. We count a distribution as changed if that distance exceeds 10⁻¹⁰ in normalised units. The squared CDF integral used for the penalty is also checked by direct integration. Only the exact constraint gives a guarantee for all bounded schedules. The reported frequencies for soft penalties are empirical.

## Files and reproduction

Run `python -B soft.py` and `python -B report.py` in this directory with the original local datasets and cached Chronos-2 checkpoint. Set `RUN_CACHE` to an existing directory of verified weekly forecasts for faster execution. Without a cache the code regenerates the weekly forecasts on CPU. Only aggregate outputs are written here.

[Scores by panel](scores.csv) and [medians](medians.csv) give the main comparisons. Files ending in `_paired.csv` give all score differences and 95% paired intervals conditional on the fitted models. Files ending in `_weights.csv` give fitted mixture weights. The column `total` refers to weekly mean load, which is proportional to the weekly total. Load scores and distances are multiplied by 100 after normalisation by the mean load over the previous four weeks. Intervals do not adjust for multiple comparisons, and the five fev panels have only five or ten shared two-week blocks each.
