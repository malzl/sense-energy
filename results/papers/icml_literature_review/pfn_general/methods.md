# Experimental details and reproduction

[Research assessment](README.md) · [Initial design](design.md) · [Numerical verification](verify.py)

## What the reconciliation experiments established

**Multiple totals.** We trained a model on simulated hierarchies. It learns a regularised linear projection from previous errors. The [linear experiment](linear/README.md) covers 826 forecast origins in six public datasets, including Australian tourism and M5, and 1,875 SENSE trust-days across 12 trusts. The reduction in CRPS on public data was 1.51% relative to bottom-up [0.60, 2.33], 0.76% relative to MinT with shrinkage [0.01, 1.74] and 0.49% relative to a fixed penalty [−0.05, 1.39]. The model increased CRPS by 0.40% relative to bottom-up at the trusts. The analysis varies the number of earlier errors and removes selected totals. The public forecasters are regularised autoregressions. No claim follows about the best reconciliation of arbitrary foundation models.

**Overlapping sums and peaks.** For each issue time we forecast the individual periods and the sums and maxima over overlapping intervals. We reassemble draws using the ranks of previous forecast errors on the probability scale, paired by date. The primary comparison uses eight previous completed forecasts. Every method that produces paths recomputes all summaries from those paths. The combined score averages three CRPS terms with equal weights, for individual periods averaged over time, the total divided by the number of periods, and the maximum. This score measures these three types of quantities. It does not distinguish every pair of joint distributions.

Table 1 compares the combined score relative to bottom-up, set to 100. Lower scores are better. The test includes all 2,222 public targets and 21,240 SENSE site-days, before the smaller PathFM comparison. The direct forecast evaluates the three types of quantity separately. It may have no common distribution of paths.

| Method | Public | SENSE |
|---|---:|---:|
| Bottom-up with historical ranks | 100.00 | 100.00 |
| Weighted least squares for sums | 99.41 | 99.56 |
| Ridge on forecast discrepancies | 108.41 | 113.88 |
| Unscented Kalman update | 109.76 | 107.71 |
| Projection on overlapping summaries | 97.51 | 96.45 |
| Model trained on simulated errors | 99.70 | 99.37 |
| Adjust each path to match the full mean and peak | 97.13 | 96.11 |
| Direct forecast at eight points | 95.38 | 94.17 |

[Public scores](Public_results.csv) and [SENSE scores](SENSE_results.csv) report percentage reductions for the learned model against the method named in each row. Relative to bottom-up these are 0.30% [−1.12, 1.43] and 0.63% [−0.40, 2.73]. Against the adjustment to the full mean and maximum, they are −2.65% [−6.19, −0.15] and −3.39% [−4.59, −2.59]. With the full mean and peak withheld the gains over bottom-up were 0.21% and 0.47%. With about half of the aggregate forecasts absent the gains were 0.12% and 0.43%. The results also cover four and sixteen earlier errors, 28 in SENSE, unpaired inputs, single types of aggregate and alternative hospital forecasts. The [nonlinear comparisons](nonlinear_ref.md) document adaptations of published methods. The ridge rule uses paired simulated discrepancies. It is distinct from a regression trained on a long archive of realised forecast errors.

The [network](path_model.py) processes the discrepancy of each forecast from the corresponding path summary. Attention over the individual periods informs the weights on six analytic corrections and the original draw. Additional terms alter location, dispersion and asymmetry. The model learns from 168,000 simulated problems per seed, with different horizons from the real evaluation. We averaged outputs of three seeds. This is a restricted estimator trained under a synthetic prior. It has no guarantee of optimal Bayesian inference. Its loss averages over all supplied scales during training. In the [simulation test](synthetic.csv) its advantage over projection ranged from 8.92% to 13.38% across three horizons under the original mechanism. The simulated draws add historical errors to a current forecast. Applying this same error construction to SENSE did not restore the gains. The [additive model](additive.csv) increased combined CRPS by 13.66% [12.04, 15.68] against the original Chronos quantiles at eight points.

**Hindsight and prospective use.** We estimated CRPS for convex mixtures of predictive distributions by a quadratic programme. Candidate forecasts included historical ranks, weighted least squares, two ridge penalties, a paired update, projection, the unscented Kalman update and the adjustment to the full mean and peak. The second comparison added direct forecasts. For each task or site we found the best constant weights in hindsight. These are optimistic results for those methods on the observed period. With direct forecasts included, the peak gain on SENSE was 10.90% against bottom-up and 1.41% against direct forecasts at eight points. The gain fell to 0.48% against direct forecasts at 64 midpoints interpolated from the same 25 quantiles. The public gains were 12.26%, 5.47% and 4.78%. A rolling comparison for SENSE fitted weights every fortnight using 28 to 84 earlier completed forecasts. Across 18,248 eligible site-days its peak score was 0.68% worse than the direct forecast at 64 points. See the [public comparison](Public_pools.csv) and [hospital comparison](SENSE_pools.csv). The later [matched comparison](SENSE_pool_transfer.csv) adds PathFM and the new corrections, changes the ensemble size and uses only 20 outcomes per site.

## Which observations enter the analysis

* The [public sample](fresh.py) uses cached [public series](https://huggingface.co/datasets/autogluon/fev_datasets) and official forecast origins. At most 128 cases enter each task. Horizons are 4, 8, 12, 24 or 28 periods. No covariates enter the public comparison. These tasks were outside the earlier 31-task pilot. We did not audit the pretraining corpora of the forecasters. Many public totals, such as sums of temperatures, are algebraic checks without a physical interpretation.
* The licensed SENSE archive covers 77 clinical sites in England, with test dates from 1 June 2025 to 8 May 2026. A site may comprise several meters. Forecasts issued at 16:30 cover the next local day. We excluded incomplete outcomes and clock changes. The final observation on any donor day must be available by the issue time. We required 28 such days to compare methods over identical dates. The nine intervals are the full day, three overlapping 12-hour periods and five four-hour periods.
* The [PathFM subset](../../../experiments/icml_trajectories/reproduction.md) uses one random day from each of 20 chronological groups per site and covers 306 dates. The input comprises the last 1,344 observations, followed by a forecast of 63 half-hours, of which the final 48 enter the study. We verified case indices against the existing sampling code. Chronos-3 Base uses 8,192 previous observations. In the supplier comparison, Chronos-2 and Chronos-3 Large with meter history use 8,192 steps. The calendar and issued temperature models use up to 32,768 steps. The LightGBM model with issued temperature is refitted every 28 days. Inputs differ between models, so the comparisons are conditional on the supplied forecasts.
* For hospital paths, imports below zero are set to zero before scoring. Ordinary rank matching and penalised assignment use the same raw PathFM ranks before this adjustment. The smooth correction starts from nonnegative PathFM in the original comparison. The additional 64-draw run clips final paths and has a separate sensitivity with no clipping. It uses every other matched date at each site and at most 64 public cases per task. It changes both sample size and forecast draws, which limits comparisons between runs.

## How to interpret the experiments

We compute exact empirical CRPS by sorting each set of draws. Draws from quantile forecasts use equally spaced midpoint probabilities with linear interpolation and constant tails. Our scores describe the predictive distributions actually delivered, so sample count matters. Losses are averaged within a task or site. We exponentiate the equally weighted mean log score ratio and subtract it from one for a relative reduction. For each paired comparison we share independent exponential weights across each source family or trust and across common 14-day periods in SENSE. The new path comparisons use 3,999 draws of weights. The initial nonlinear comparisons use 1,999. Intervals describe conditional variation at those levels. They omit uncertainty from selecting the method, the tasks and the targets.

The assignment experiment concerns scores for forecast paths. Every row of a file whose name ends in `_transfer.csv` gives the percentage reduction in CRPS for `method` relative to `reference`. The two bounds give the 2.5th and 97.5th percentiles. Table 2 links to the outputs and specifies what each comparison changes.

| Comparison | Public | SENSE | What varies |
|---|---|---|---|
| Matched methods | [Scores](Public_transfer.csv) | [Scores](SENSE_transfer.csv) | Alternative corrections and controls |
| Changes over one or two steps | [Scores](Public_stress_transfer.csv) | [Scores](SENSE_stress_transfer.csv) | Penalty, analogue forecasts and Gaussian copulas |
| Marginal forecast | [Scores](Public_suppliers_transfer.csv) | [Scores](SENSE_suppliers_transfer.csv) | Quantile range and source |
| High thresholds | [Scores](Public_tails_transfer.csv) | [Scores](SENSE_tails_transfer.csv) | CRPS of excess above the 90th percentile of 16 previous complete horizons |
| Larger ensemble | [Scores](Public_extended_transfer.csv) | [Scores](SENSE_extended_transfer.csv) | 64 paths on subsets |
| Mixture | [Scores](Public_pool_transfer.csv) | [Scores](SENSE_pool_transfer.csv) | Weights fitted on public data and in hindsight |

For timing we used the first maximum. Ties occur on 2,965 of the 21,240 site-days and 176 of the 2,222 public targets. The exploratory count near the peak uses the minimum plus 90% of the range. Earlier studies sometimes used 90% of the maximum instead. For dual rank adjustment we applied the symmetric square root of the correlation matrix of recent forecast percentiles to the correction, then imposed the target quantiles again by rank. This is an adaptation of [dual coupling](https://arxiv.org/abs/1511.05877). The original estimate of historical error correlation was unavailable for PathFM. We did not reproduce the original method exactly.

The smooth correction alternates rank assignment and a local update for individual values, sums and maxima. A first difference penalty smooths each update. It uses eight iterations with step size 0.65 and penalty 4. It does not impose exact marginal distributions. A second comparator simply smooths the correction with a Gaussian filter of standard deviation 1.5 periods. After capping the tails, the estimated advantage of penalised assignment over that filter on the largest change was 0.34% [−2.11, 2.54] publicly and 2.32% [−0.85, 4.75] in SENSE. The filter can change individual quantiles. The fixed-marginal requirement is central to the case for the new method.

The [public mixture](transfer_pool.py) fits separate weights for each target after normalising task losses by native PathFM CRPS. The [weights](public_weights.csv) for the largest change place 17.2% on PathFM, 21.2% on historical paths adjusted to the mean and peak, 24.0% on penalised assignment with capped tails and 37.5% on smooth correction with capped tails. A mixture retains the support of multiple forecasts. The separate comparison labelled `Mixture equal` in the matched methods table computes expected CRPS for uniform half-samples from each of two methods. This controls the number of delivered paths. It does not constrain the computation needed to generate them.

We drew on [score optimisation](https://www.sciencedirect.com/science/article/abs/pii/S0377221722006087) and [nonlinear reconciliation](https://arxiv.org/abs/2604.26668). An end-to-end implementation of [Rangapuram et al.](https://proceedings.mlr.press/v139/rangapuram21a.html), the [conditioning approach of Zambon et al.](https://arxiv.org/abs/2210.02286), labour data and complete matched runs of AskTwice and other recent models remain outside this study. The principal comparison here is conditional assignment, given two existing forecasts.

## Reproduction

Run in this directory with the authorised project checkout. The project environment, cached public datasets, pinned model files and private SENSE archives are required. The earlier [PathFM instructions](../../../experiments/icml_trajectories/reproduction.md) describe the local model and samples. Set `PATHFM_ROOT` to that directory. The supplied synthetic checkpoints remove the need to repeat training. No hospital trajectories or identifiers are included here.

~~~bash
export V="$PWD/../../../../.venv/bin/python"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
"$V" -B fresh.py
# For missing public forecast caches only. The first command requires the local Chronos environment.
CUDA_VISIBLE_DEVICES=0 "$HOME/fm-envs/chronos3/bin/python" -B base_forecasts.py
"$V" -B joint_public.py
# Optional synthetic retraining
"$V" -B path_model.py
# CPU evaluation
for script in check_synthetic check_nonlinear_ref combination experiments additive combine_paths stress suppliers extremes transfer_pool
do
    "$V" -B "$script.py"
done
for source in Public SENSE
do
    "$V" -B resolution.py "$source"
    EXTENDED=1 "$V" -B resolution.py "$source"
done
"$V" -B verify.py
"$V" -B evidence.py
~~~

The Chronos script creates a fresh public cache and refuses to overwrite an existing one. Set `PFN_PUBLIC` for an alternative location. Scripts in [linear](linear/README.md) and [flow](flow/README.md) have separate instructions. The small [verification script](verify.py) needs only the supplied aggregate tables and project libraries.
