# Comparators for overlapping sums and maxima

All three methods receive the same number of draws, the same masks and the same available forecast columns. The inputs have one block for individual values, one for sums and one for maxima. Each method returns only the individual values. Recompute every sum and maximum separately for each returned draw. Exact coherence of these summaries does not imply that individual quantiles should add up.

## Unscented Kalman update

The function `reconcile` implements [Biswas et al. (2026), Section 3.2 and Algorithm 1](https://arxiv.org/html/2604.26668v3#S3.SS2). It assumes independent Gaussian forecast distributions for the vector of individual values and the vector of aggregates. Within each vector, we estimate a covariance from the centred ensemble, with off-diagonal correlations shrunk towards zero by the Schäfer–Strimmer rule. If the draws are ordered quantiles, this covariance describes the ensemble. It can differ from a covariance estimated on past forecast errors.

For m individual values we propagate 2m + 1 sigma points through all available sums and maxima. We condition the resulting Gaussian approximation on the aggregate forecasts, with measurement covariance given by their estimated forecast covariance. The posterior covariance is computed in a form that avoids subtracting two nearly equal matrices. A diagonal term of 10⁻¹⁰ times the largest variance stabilises matrix solves and factorisations.

We follow the covariance matching requirement in the paper. We use λ = 1, α = 0.001 and β = 2 as in the [reference implementation](https://github.com/ijfpnlr-svg/ijf_sub/blob/main/reconc/reconc_nl_ukf.py). We use a sigma point radius of √(m + 1). The reference code fixes this radius at 3, which matches the input covariance only when m = 8. For the small ensembles here we choose Gaussian midpoint quantiles and permute the ranks independently in each coordinate before the Cholesky transformation. Setting `sampling="iid"` instead draws ordinary Gaussian samples. This is an adaptation of the UKF method to the available inputs and sample budget. With maxima the unscented transform is approximate, and the factorisation can make the result sensitive to the order of the variables.

## Paired adjustment

The function `paired` is an additional comparator. Let x denote the vector of individual forecasts, f(x) its implied aggregates, u the separate aggregate forecasts and g = f(x) − u the discrepancy. In each draw we subtract Cov(x, g) Var(g)⁻¹ g from x. We estimate the covariances from the paired ensemble. We shrink the joint empirical covariance of (x, f(x), u) towards a block diagonal target that retains the joint covariance of x and f(x), sets aggregate forecast correlations to zero and treats u as independent of the first two blocks. The shrinkage intensity comes from the same Schäfer–Strimmer rule on (x, u). Already coherent draws have zero discrepancy and remain unchanged.

## Weighted projection

The function `project` minimises the [diagonal weighted distance of Biswas et al., Section 3.1](https://arxiv.org/html/2604.26668v3#S3.SS1) approximately for each draw. We use ensemble variances plus a regulariser equal to 0.001 times the average variance per component, multiplied by the number of components for a sum. For a completely deterministic forecast the regulariser uses a unit average. We initialise with the better of the original individual forecasts and the weighted least squares solution based on sums alone. We then take eight local steps. A diagonal bound on curvature applies within each region where the maximising component stays fixed. At ties we divide the gradient equally across maxima. We reject updates that increase the objective and halve the step length for that draw. The search has no guarantee of reaching a global minimum for overlapping maxima. With only sums it returns the closed-form weighted projection.

## Numerical checks

Run `check_nonlinear_ref.py` with the project Python. For a linear example with overlapping constraints, the largest absolute differences from the analytic Gaussian update were 1.1 × 10⁻¹⁰ or less for the mean and 2.3 × 10⁻¹⁰ or less for the covariance. Independent explicit matrix calculations reproduced the paired adjustment. Tests also cover missing aggregates, ties, perfectly dependent series, scale changes and ensembles with fewer members than dimensions. The weighted objective never increased from the initial choice in the test. The tests include up to 96 individual values and 37 groups. They assess numerical behaviour only.
