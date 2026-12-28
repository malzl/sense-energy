# Reweighting the original trajectories

For each forecast issue, this comparator assigns probabilities to the original 112 trajectories. It uses exactly the capacity and ramp distributions returned by `joint.recalibrate`, before any adjustment to enforce feasibility. The training period determines the two recalibration functions. For each test issue the optimisation uses only the original forecasts and these two target distributions.

## Reproduction

The Python environment, normalisation, forecast files and task names are the same as for `joint.py`. The program runs on CPU and requires `transport.py` and `joint.py` alongside it. Use a private directory for case-level data. These files are unnecessary for reading the aggregate tables.

```
python joint.py --data DATA --paths PATHS --work PRIVATE --output JOINT_OUTPUT TASK
python reweight.py --data DATA --paths PATHS --work PRIVATE --output OUTPUT TASK
```

For Ontario and Brazil, add `--contexts DATA` to both commands. For the Portuguese panels supply the original fit and both test files in DATA. The names are `portugal_original` and `portugal_additional`. The clinical task `sites` requires authorised access. The two commands must use the same member count, row order and model. The program checks original capacity losses against the joint run before it writes results.

## Objective and numerical accuracy

For each quantity, order the native values and evaluate the target CDF at those values. On each interval between successive values, the fitted CDF is the cumulative weight in this order. The integral of the squared CDF difference is the sum of squared differences times interval widths. This formula is exact because each target is supported on the native values. Ties give intervals of zero length. We minimise the sum of the two integrals with equal coefficients over the probability simplex.

The solver uses accelerated projected gradient with adaptive restart and a uniform initial distribution. The step size is the reciprocal of an upper bound on the gradient Lipschitz constant on the simplex. Each interval of width d after rank k contributes 2 d k (n − k) / n to this bound, the trace of the corresponding Hessian restricted to directions of zero sum. If both forecasts are constant the initial weights already attain zero objective.

Every 20 iterations the solver evaluates the feasible objective f and its gradient g at weights w. The tangent plane implies a lower bound of f − wᵀg + min(g). We retain the largest lower bound, including zero, and the smallest attained objective. The solver stops when their difference is at most 10⁻⁹ in normalised units or after 6,000 iterations. The difference bounds the residual error in the optimisation objective. It does not bound the difference in forecast scores or identify a unique weight vector.

## Tables

* `*_fit.csv` reports the uniform and fitted discrepancy, the mean and worst upper bounds on residual error, iterations, effective number of members (the reciprocal of the sum of squared weights) and probability moved from the initial distribution as a percentage (half the sum of absolute changes times 100). Objective values and bounds are multiplied by 100, as are demand scores. Some cases reach the iteration limit before the tolerance.
* `*_paired.csv` reports the original, reweighted and jointly corrected forecasts. Limit, ramp, peak and hour are exact empirical CRPS for required capacity, largest absolute ramp, peak and the mean of the hourly marginal scores. The suffix above90 denotes strict exceedance of the 90th percentile in percent. The suffix loss90 denotes the corresponding pinball loss. Differences are joint minus reweighted. The same 3,999 paired block and cluster weights as in the main experiment give the 95% intervals. Each series has equal weight within a panel.
