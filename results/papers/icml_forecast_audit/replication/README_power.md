# Power and detection under random assignment

The comparison uses the one-sided level `0.05/512` for each test. The additional mean tests provide a descriptive comparison at the same nominal level as the main experiment. They carry no new simultaneous coverage claim. Detection counts describe the fitted models. We study power separately under specified alternatives.

## Replication

Run from the replication directory with the environment in [README.md](README.md). These calculations use the CPU. The first two commands require only NumPy, pandas, SciPy and pytest. The last three read predictions from the public replication in `AUDIT_OUTPUTS` (default `outputs/`).

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q power_test.py
python power_simulation.py
python power.py
python power_tail.py
python power_bounds.py
python power_bounds.py
```

Files appear in `AUDIT_OUTPUTS`. The reference tables in `tables/` include aggregate results for the restricted hospital panel. Public replication recreates the rows for Portugal and US weather. This analysis uses no additional model fits. If `scores.csv` exists in the output directory, `power.py` checks alignment with every entry and verifies that the threshold test rejects exactly when the bound is positive.

## Empirical comparison

Under the sharp null the whole vector of contrasts is fixed across assignments. Independent fair sign reversals thus give a reference distribution for the sample mean even when forecast errors are correlated. The same test applies if the vector is jointly independent of assignment. For each comparison, `power.py` counts the simulated signed sums that reach or exceed the observed sum. The Monte Carlo p value is this count plus one divided by the number of draws plus one. The script reuses the same 2,097,151 random sign vectors for comparisons of equal size. The threshold test retains the conservative boundary in the paper. It considers each tied group together and skips zeros.

Table 1 gives the number of detections among the 18 primary fits in `tables/power_empirical.csv` (fixed assignment, Tiny or Mini, training pairs). Both tests detect all 18 from pass 16 onwards. Neither detects an effect in any of the 108 corresponding comparisons on reserved pairs. Across all models and designs, which include the background examples and TinyTimeMixer, neither rejects on any of the 128 reserved sets or the 22 initial training sets.

| Training passes | Threshold | Mean |
| --- | ---: | ---: |
| 0 | 0 | 0 |
| 1 | 3 | 4 |
| 4 | 18 | 16 |
| 16 | 18 | 18 |
| 32 | 18 | 18 |
| 64 | 18 | 18 |

Two 99% Clopper–Pearson intervals for Monte Carlo error contain the cutoff. The separate numerical check in `power_tail.py` estimates those probabilities with 1,048,576 independent draws per case. For absolute contrasts w and observed signed sum s, solve sum(w tanh(tw)) = s. Draw positive signs with probabilities (1 + tanh(tw))/2. A simulated signed sum S that reaches s contributes exp(sum(log cosh(tw)) − tS). Other draws contribute zero. This change of measure gives an unbiased estimate of the fair sign probability. The results in `tables/power_tail.csv` give 0.00011161 (Monte Carlo standard error 0.00000020) for hospital issue time after four passes and 0.00009354 (0.00000018) for Portugal scale after one pass. The latter falls just below the cutoff of 0.00009766. Thus the mean count at one pass changes from four to five if the refined estimates determine the decision. Table 1 retains the original Monte Carlo test.

A deterministic check in `power_bounds.py` resolves both comparisons without simulation. Divide absolute contrasts by their Euclidean norm and round them to a grid with spacing 0.00001. The absolute error of any signed sum cannot exceed the sum of absolute rounding errors. The script computes the distribution of the rounded sum by polynomial convolution. Moving the original normalised cutoff up and down by the error bound gives lower and upper probabilities, subject to numerical precision. The intervals in `tables/power_bounds.csv` are [0.00010961, 0.00011357] for hospital issue time and [0.00009268, 0.00009471] for Portugal scale. Both agree with the independent check.

## Conditional power at equal size

Each experiment has 712 nonzero contrasts. We fix magnitudes and draw signs independently. Under the null each sign is positive with probability 0.5. Every alternative has an expected positive fraction of 0.575. The alternatives describe hypothetical patterns of alignment, with no attempt to estimate this distribution from the fitted models.

For the mean, the total positive weight is a monotone function of the signed sum. For each weight, the recursion splits each probability between the current total and that total plus the weight. For the threshold test, a second recursion tracks the probability of each count of positive signs among paths that have yet to reach a specified height. It removes paths that reach the height at the end of each group of equal magnitudes. Both tests spend the exact nominal level in this comparison. At the boundary the rejection probability is the difference between the nominal level and the strict null tail, divided by the probability of equality. This randomisation applies only to the power calculation.

Table 2 reports exact conditional rejection probabilities from `tables/power_simulation.csv`. The default magnitudes are 712 through 1 and the default probability of a positive sign is 0.575. The same table records a separate check with 100,000 simulations per row. The rank order explains why the threshold test retains its power when a few magnitudes increase. The mean is more powerful when positive signs concentrate among large magnitudes.

| Scenario | Change from default | Threshold | Mean |
| --- | --- | ---: | ---: |
| Diffuse | None | 59.58% | 40.15% |
| Largest quarter | Probability 0.8 for the largest quarter and 0.5 elsewhere | 90.40% | 99.54% |
| Smallest three quarters | Probability 0.5 for the largest quarter and 0.6 elsewhere | 58.40% | 13.05% |
| Skewed magnitudes | Multiply the largest 22 magnitudes by ten | 59.58% | 2.63% |
| Four groups | Magnitudes 4, 3, 2 and 1, each repeated 178 times | 61.07% | 47.51% |
| One group | All magnitudes equal to one | 61.29% | 61.29% |
