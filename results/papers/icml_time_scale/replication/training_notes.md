# Controlled training and exposure to evaluation records

Run `python training_summary.py` with Python 3.9 or later. The script uses the standard library and reads six local CSV files. It recalculates the comparisons from aggregate scores and checks that the counts agree across tables. The files omit individual records, forecasts and resampling draws. They support arithmetic checks. They cannot reproduce model fitting, inference, individual scores or resampling.

## Study population and scores

The Portugal panel covers 27,760 customer days from 80 customers. The SENSE panel covers 19,964 site days from 77 clinical sites in 18 trusts. Each unit is a customer or site. Each group is a customer or trust. The two panels have separate estimates.

Each forecast uses seven days of observations to predict 16 means of demand over consecutive 90-minute periods. Direct uses one position per observed mean. Repeated assigns the same mean to three positions. Original uses the three observed half hours. At three positions, the primary calculation averages the forecasts at each common quantile rank. The daily CRPS is the mean over target periods, divided by historical mean demand for that unit and multiplied by 100. The panel score gives each unit equal weight after averaging over eligible days and training seeds. Lower scores indicate more accurate forecasts.

## Training interval

The two matched fits use the same historical windows from the opposite fold, with three seeds. In `30min_63` each window has 63 half-hour labels. In `90min_21` the same labels form 21 means. A third fit, `30min_64`, provides a check against the separate exposure experiment.

- `training_summary.csv` supplies CRPS and bounds for each forecast. The bounds allow any dependence between the predicted values within a target period, with their marginal distributions fixed. The column `mae` gives scaled mean absolute error for the marginal median or the average of the marginal medians.
- `training_pairs.csv` compares the alternative with Direct under the reference training condition. For scores A (Direct) and B (alternative), the percentage reduction is 100 × (1 − B/A). The reverse comparison uses B as denominator. The lower and upper limits on the reduction use the upper and lower bounds on B, respectively.
- `training_shifts.csv` gives the change in the Direct minus Repeated score difference from the reference to the alternative training condition. The script recomputes this change in score units (`shift_points`) and the change in relative reduction in percentage points (`shift_pp`). A switch means that Direct had lower CRPS before the change and Repeated had lower CRPS afterwards. Counts labelled `bounded` require the same ordering for every admissible coupling.
- `training_factors.csv` compares one to four positions per observed mean. All four forecasts cover the same first eleven target periods, the longest common horizon. The percentage reduction compares the score at three with the geometric mean of the scores at two and four. The lowest mean score determines the best factor. The counts give the number of units for which that factor or factor three had the lowest score.

## Access to evaluation records

The exposure experiment uses 64 half-hour labels per training window. The unchanged checkpoint is `frozen`. The other four conditions vary both the fold and the last permissible label.

| Training series | First forecast issue | End of evaluation period |
| --- | --- | --- |
| Opposite fold | disjoint | contemporary |
| Target fold | prefix | full |

The last column describes retrospective experiments. `training_exposure.csv` gives the three scores and the percentage reduction from Direct to Repeated. `training_exposure_shifts.csv` gives differences in this reduction in percentage points. The interaction subtracts the period difference on the opposite fold from the period difference on the target fold. The comparison of full with disjoint changes both the period and the fold.

## Uncertainty

The suffixes `_lo` and `_hi` denote supplied 95% percentile limits from 3,999 paired draws with exponential weights on groups and 14-day periods. The fields labelled `28d` use 28-day periods. All intervals condition on the fitted models. The seed range gives the lowest and highest reductions across fits. The bounds across couplings describe the scores compatible with fixed marginals in the observed sample. They have no confidence level.
