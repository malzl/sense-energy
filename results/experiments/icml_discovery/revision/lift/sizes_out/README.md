# Number of forecast trajectories

This sensitivity analysis uses the same PathFM forecasts and chronological split as the joint and reweighting experiments. It changes the number of available trajectories for every training and test forecast. The set of cases, horizons and outcomes stays fixed. All computations use CPU. The script writes aggregate tables only.

## Reproduction

Use the Python environment for `joint.py` and `reweight.py`. Run these commands from their directory. Each input path refers to the same directory used in the original comparison. The sites command requires the restricted clinical inputs. The optional `--check` argument verifies the complete ensemble against the existing paired scores and fit diagnostics. Omit that argument if those aggregate tables are unavailable.

```
python sizes.py --data SITES --paths PATHS --output RESULTS --check reweight_out sites
python sizes.py --data BRAZIL --contexts BRAZIL --paths PATHS --output RESULTS --check reweight_out brazil
python sizes.py --data ONTARIO --contexts ONTARIO --paths PATHS --output RESULTS --check reweight_out ontario
```

NumPy SeedSequence(413) provides independent streams in the fixed order sites, Brazil and Ontario. Within each panel every training case and then every test case receives a fresh uniform permutation of the 112 members. The first 14, 28, 56 and 112 entries define nested samples without replacement. Selected members retain their original order to keep the rule for ties unchanged.

For each size the program fits the rank maps for capacity and ramp on the corresponding training subsamples. Both methods then use the same recalibrated marginal distributions. The joint adjustment retains the reductions for every feasible schedule. The comparator retains the original trajectories and fits probability weights on the simplex. The objective, solver and tolerance are the same as in `reweight.py`. The current run computes the complete ensemble again.

## Tables

* `*_paired.csv` gives the original, reweighted and jointly adjusted forecasts. Limit, ramp, peak and hour are empirical CRPS for required capacity, largest absolute ramp, peak and the mean of the hourly marginal scores. The suffix above90 denotes strict exceedance of the 90th percentile in percent. The suffix loss90 denotes the corresponding pinball loss. The rows cdf_limit and cdf_ramp give the integrated squared distance to each recalibrated CDF before feasibility constraints. Their sum is cdf_sum. These discrepancies measure agreement with the proposed distributions. Forecast scores measure agreement with observations.
* The paired columns give the named differences with 95% intervals. The column difference_vs_112 gives the joint score minus the reweighted score at the selected size, less the same difference with all 112 members. Negative values for CRPS mean a larger relative advantage for the joint adjustment at the selected size. Each series has equal weight within a panel. The same 3,999 paired block and cluster weights apply to all sizes and methods. The intervals condition on the single nested sample per forecast and do not estimate the variation over repeated subsampling.
* `*_fit.csv` gives the initial, reweighted and joint summed CDF discrepancies. The residual percentage is the ratio of the reweighted to the initial panel discrepancy times 100. The effective number of members is the reciprocal of the sum of squared member probabilities, reported as a mean and as a percentage of the nominal ensemble size. Mass moved is half the sum of absolute changes from uniform weights times 100. The field joint_clipped_pct counts the percentage of paths whose achieved ramp differs from the original recalibration target by more than 10⁻⁸. Gap and max_gap are the mean and worst upper bounds on remaining optimisation error. Missed_tolerance counts cases above the requested solver tolerance.

Scores, discrepancies and solver bounds use 100 times the normalised demand units. Checks compare the independent CDF integral with the simplex objective, verify nonnegative weights of total mass one, and verify the adjusted capacity, ramp, distance and discharge vector for every member.
