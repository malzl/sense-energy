# Reconciling forecasts of marginal distributions and adjacent extrema

The numerical implementation of projection **increased the combined continuous ranked probability score (CRPS) by 11.52%** relative to the original interpolated Chronos-3 Base forecasts on 23,537 SENSE site days. Discretisation accounts for the deterioration. Projection then reduced the score by just **0.035%** compared with those same discretised forecasts. This small reduction has a mathematical guarantee. A separate calculation shows why the distribution of large changes remains uncertain even with exact forecasts for sums, maxima and minima.

## Empirical size of the gain

The forecasts for each site day cover 48 half hours. The last observation precedes the first target by 16 half hours. All 23,537 complete cases at 77 sites in 18 trusts contribute to the main comparison, which includes 1,106,239 adjacent pairs. A second comparison uses 18,535 cases for which at least 64 earlier complete days at the same site had ended by the forecast origin. This permits comparison with methods that need past errors. The projection uses only the quantile forecasts.

For each case, the two forecasts use the same grid of 33 support values. The combined score assigns equal weight to all 48 step distributions, 47 adjacent maxima and 47 adjacent minima. For each site, we divide the scores by the fixed scale in the SENSE site register, multiply by 100 and average across days. Each site receives equal weight. The table shows relative reductions in the resulting score. The intervals are the 2.5th and 97.5th percentiles over 3,999 paired sets of exponential weights, with one weight per trust multiplied by one per 14 day period. They describe variation over this retrospective sample.

| Model and observations | Target | Before | After | Reduction in % [95% interval] |
|---|---|---:|---:|---:|
| Base, all | Combined | 9.93505 | 9.93157 | 0.0350 [0.0322, 0.0378] |
| Base, all | Half hour | 10.03583 | 10.02580 | 0.0999 [0.0484, 0.1528] |
| Base, all | Adjacent maximum | 10.32029 | 10.32223 | −0.0188 [−0.0456, 0.0050] |
| Base, all | Adjacent minimum | 9.44688 | 9.44468 | 0.0233 [−0.0053, 0.0509] |
| Large, all | Combined | 9.92099 | 9.91716 | 0.0386 [0.0333, 0.0492] |
| Base, 64 previous days available | Combined | 9.91469 | 9.91119 | 0.0353 [0.0318, 0.0384] |
| Large, 64 previous days available | Combined | 9.87785 | 9.87422 | 0.0367 [0.0321, 0.0418] |

No complete case had a higher combined score after projection for either model. Nevertheless, for Base the adjacent maximum score rose on 14,555 days. The mathematical guarantee therefore has limited relevance to a user who cares only about a peak. On the common subset of 2,048 site days, doubling the number of grid intervals from 32 to 64 changed the reduction from 0.0349% to 0.0379% for Base and from 0.0362% to 0.0389% for Large.

The original quantile forecasts provide a more relevant benchmark for the numerical implementation. We evaluated their CRPS by exact integration of twice the quantile loss over each segment of the interpolated quantile function. For Base the original score was 8.90549, compared with 9.93505 after discretisation and 9.93157 after projection. For Large, the corresponding values were 8.90400, 9.92099 and 9.91716. Even with 64 intervals the projected scores exceeded the original scores by 3.60% for Base and 3.56% for Large on the subset. This limitation concerns the common grid used in the pilot. It does not bound the accuracy of other numerical implementations.

On 7,075 public cases, we scale the same score by the seasonal error supplied for each series, average within each forecast window and then average windows within each task. Across 31 tasks, the mean reduction with Base was 0.0313% and the median was 0.0298%. This measure differs from the benchmark path score. The results here concern the distributions before finite sampling. Scores of the sampled paths require a separate comparison.

## Which forecasts can arise from one trajectory law?

Let a common ordered grid contain K values. Each forecast is a cumulative distribution function (CDF) that is constant between grid values. For adjacent steps X and Y, write x, y, m and s for the CDFs of X, Y, max(X,Y) and min(X,Y) at the same threshold. The following conditions at every threshold and every edge are necessary and sufficient for one joint law on the whole chain.

1. All entries lie in [0,1], increase weakly with threshold and end at one.
2. The same step has one CDF across both neighbouring pairs.
3. At each edge, x + y = m + s, m ≤ x and m ≤ y.

Necessity follows from the indicator identities for a union and an intersection. To prove sufficiency, scan each edge from the smallest to the largest grid value k. Let A, B and R denote the new probability masses of X, Y and the maximum. Just before k, let U = x − m and V = y − m denote the unresolved masses of earlier X and earlier Y. Assign a to X < k and Y = k, b to X = k and Y < k, and c to X = Y = k. The constraints on these allocations are

    max(0, R − A) ≤ a ≤ min(U, B)
    max(0, R − B) ≤ b ≤ min(V, A)
    c = R − a − b ≥ 0.

The bounds m ≤ x and m ≤ y at k imply R ≤ U + A and R ≤ V + B. Monotonicity of s implies R ≤ A + B. The two intervals are thus nonempty and the lower bounds sum to at most R. Draw a and b from the corresponding earlier unresolved masses. Add A − b − c and B − a − c to the unresolved masses at k. At the final grid value both balances equal zero. This constructs a joint probability table at each edge. Dividing each table by the row masses gives transitions that extend the tables to a Markov law on the whole chain, with arbitrary transitions on rows of zero probability. This argument covers adjacent extrema. Longer windows, sums and cycles need additional restrictions.

## Score guarantee and numerical check

For each case we use the smallest and largest available quantiles over all steps and adjacent extrema as the grid limits. The quantile functions interpolate linearly with constant tails. We invert them at interval midpoints and use those probabilities throughout each interval. Observations retain their original values, including values beyond the grid. The comparison is between two discrete forecasts on that grid. Discretisation itself has no guarantee relative to the original quantile functions.

Let F be the initial vector of CDF values and let P be its orthogonal projection onto the feasible set above. Use the squared norm weighted by interval length and divided by the number of CDFs. For a realised grid trajectory with indicator vector b, the reduction in mean CRPS satisfies

    ‖F − b‖² − ‖P − b‖² ≥ ‖F − P‖².

Indeed, b belongs to the convex set and the projection inequality gives ⟨F − P, b − P⟩ ≤ 0. For continuous observations, integrate over the common fractional position within each grid interval. At any fixed fraction, the threshold indicators coincide with those of a grid trajectory obtained by monotone rounding, which commutes with the minimum and maximum. The scores have identical contributions outside the grid. The inequality therefore holds for every realised trajectory. Other positive weights on the CDFs permit the same argument if the projection uses those weights.

For the actual numerical solution G, define D = ‖F − G‖² and e = 2 max over b of ⟨F − G, b − G⟩. The exact worst case reduction is D − e. In addition, e bounds the excess of D over the optimal squared distance by convexity. A dynamic programme computes the maximum in O(HK) time for H steps. Suffix sums of the residuals give the value of each step and each extremum at every grid point. For each possible next value, prefix and suffix maxima over the previous value cover the two orders of the pair.

The implementation uses cyclic Dykstra projections for the edge constraints and bounded isotonic regression for the CDFs. At each check it keeps the step CDFs, clips the implied maximum to the feasible range given the previous extrema and recovers the minimum by equality. It evaluates the bound directly for this feasible candidate. On the complete SENSE data, the maximum constraint residual was below 1e−15 and e/D was below 1e−4 for both models. The average guaranteed improvement for Base was 0.003465 score units, close to the observed 0.003473.

## What do sums and extrema reveal about changes?

Consider two steps on K equally spaced levels labelled 0,…,K−1. Assume we know the **entire** distributions of both steps, their sum, their maximum and their minimum. For K ≥ 4, precisely K−4 independent coordinates of the absolute change distribution can still vary in the linear space of perturbations. At an interior joint law all these directions permit sufficiently small changes of either sign. Boundary distributions may allow fewer.

To see this, write the perturbation of the law of (minimum, maximum) as the polynomial

    Q(x,y) = Σ_{0 ≤ i ≤ j < K} δᵢⱼ xⁱ yʲ.

Preserving the minimum, maximum and sum imposes Q(x,1) = Q(1,y) = Q(t,t) = 0. Thus Q has the factor (x−1)(y−1)(x−y). The quotient has degree at most K−3 in each coordinate and support restricted to j−i ≥ 2. Indeed the factor has a unique term at its lowest lag −2, namely −x², so the lowest lag of any nonzero quotient cannot cancel. Conversely every such quotient yields a valid perturbation of the three laws. There are (K−4)(K−3)/2 coefficients. Each unordered perturbation can be split symmetrically between the two orders, with diagonal entries unchanged, to preserve both labelled marginals. This follows because the changes in the minimum and maximum marginals are each zero.

Preserving the absolute change adds Q(1/t,t) = 0 and hence the factor xy−1. Multiplication by this factor preserves the lowest lag, since the nonzero part of a polynomial at that lag cannot vanish upon multiplication. The bound on each degree of the quotient decreases by one. The remaining dimension is (K−5)(K−4)/2 for K ≥ 5 and zero for K = 4. Subtracting these dimensions gives K−4. For K below four the absolute change distribution is already identified.

The four independent linear summaries fixed for K ≥ 4 are the total probability, the mean, the second moment and the probability of an odd change. In particular, if M is the maximum, m is the minimum, S is the sum and D is the absolute change, then D = M − m, D² = 2(M² + m²) − S², and D and S have the same parity. The parity result requires the equally spaced lattice. The statement concerns exact distributions. It does not imply that noisy forecasts of changes are redundant.

For ordered pairs, the additional antisymmetric perturbations have zero row and column sums. Their polynomial is antisymmetric and has the same three factors, with a symmetric quotient of degree at most K−3 in each coordinate. This gives another (K−2)(K−1)/2 dimensions. Absolute changes leave these untouched. Signed changes impose the factor xy−1 separately on the symmetric and antisymmetric parts, leaving (K−3)(K−2)/2 antisymmetric dimensions for K ≥ 3. Exact integer matrix rank calculations for K from 2 to 10 verify all counts.

## Bounds from complete distributions on a small grid

A five level example starts uniformly and advances one level modulo five with probability 0.8. Otherwise it draws a fresh uniform level. With two steps, the probability of an absolute change of at least three has sharp bounds **[0.200, 0.384]** given the five exact distributions above. The generating law assigns probability 0.208. Thus large changes can remain uncertain even when the first two moments are known exactly.

For four steps, the next table reports sharp bounds for expectations over all 625 possible paths. Each linear programme constrains the probabilities to reproduce every specified CDF and sums them to one. The first column fixes all marginal distributions and all contiguous interval sums, maxima and minima. The second adds the distributions of the three absolute changes. We check primal feasibility, dual feasibility and the gap in the objective for both endpoints. Errors were below 1e−10.

| Target | Intervals alone | With absolute changes | Generating law |
|---|---:|---:|---:|
| Largest absolute change | [2.4604, 2.9405] | [2.4868, 2.8800] | 2.6968 |
| First time of the maximum | [2.0375, 2.7292] | [2.0375, 2.7264] | 2.6278 |
| Count at least 90% of maximum | [1.0823, 1.2638] | [1.0823, 1.2286] | 1.1244 |
| First time at least two | [1.6286, 1.6286] | [1.6286, 1.6286] | 1.6286 |
| Lowest achievable peak after discharge | [2.6555, 2.6866] | [2.6555, 2.6746] | 2.6565 |

Time indices start at one and a path that never reaches two has passage time five. Prefix maxima identify the distribution of that passage time directly. Discharge assumes perfect foresight, unit time intervals, power one, energy two and no recharge. Its bounds describe achievable peak levels over possible laws, without a claim about a forecast policy. The individual changes narrow the interval for the expected largest change by 18.1%. Its remaining uncertainty reflects the dependence among the changes.

In a separate experiment, we generated four step paths on four levels under a switching process, a noisy sawtooth, independent spikes and a persistent latent level. For each law and each of 16 repetitions, every query received an independent empirical distribution from 32 paths. We projected five nested sets of forecasts onto their exact finite convex hulls and checked the score bound for all 256 outcomes in each of the 320 fits. The average reduction in expected combined CRPS across repetitions ranged from 0.96% to 1.58% across laws for adjacent extrema and from 1.68% to 2.12% for all intervals. The scores cover different target sets and the independent estimation noise is artificial. These results validate the mechanism under controlled errors.

## Reproduction and trajectory generation

The CPU scripts write to [the local results directory](../../../results/experiments/icml_path_pilots/projection/). Run from the repository root with the project environment active, one BLAS thread and the cached forecasts available.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
d=code/scripts/icml_path_pilots
python -B -m pytest -q -p no:cacheprovider "$d/projection_test.py"
python -B "$d/projection_synthetic.py"
python -B "$d/projection_rank.py"
python -B "$d/projection_report.py" --target base large
python -B "$d/projection_report.py" --target base large --bins 64 --small
python -B "$d/projection_reference.py"
python -B "$d/projection_paths.py"
python -B "$d/projection_full.py"
python -B "$d/projection_paths.py" --restore sense sense_full
python -B "$d/projection_paths.py" --synthetic
```

The clinical tables are in `sense_{base,large}_{32,64}.csv`. The 64 interval run uses the 2,048 case subset. The public table is in `public_32.csv`. The finite examples and exact rank checks are in `five_level.csv`, `exact_ranks.csv`, `synthetic.csv`, `synthetic_repeats.csv` and `synthetic_bounds.csv`. The arrays of individual paths are restricted local inputs to the separate path evaluation.

The following interface takes quantiles ordered by probability and masks that include every adjacent pair. The axis of length three in the aggregate forecasts is ordered as sum, maximum and minimum. The increment forecasts must correspond to the H−1 adjacent edges in chronological order.

```python
from projection import project, sample_paths, score

r = project(q, agg, masks, levels, agg_levels, bins=32)
step_cdf = r["fit"][:, :H]
max_cdf = r["fit"][:, H : 2 * H - 1]
min_cdf = r["fit"][:, 2 * H - 1 :]
support = r["grid"]
ensemble = sample_paths(r, n=32, seed=18)
with_changes = sample_paths(r, n=32, seed=18, inc_q=inc, inc_levels=agg_levels)
losses = score(r, observations)
```

For the first ensemble we choose the midpoint of the feasible interval of diagonal mass, then the midpoint of the feasible split between a and b. Earlier masses contribute proportionately. For the second ensemble each edge admits this solution plus four alternatives that combine each extreme diagonal mass with the earliest or latest feasible matches. A convex mixture uses up to 12 line searches per edge to reduce the squared distance to a separate forecast of the absolute change. This forecast comes from a query of the maximum over a single step in the absolute difference series. The mixture preserves the fitted CDFs in the underlying law. It need not match the change forecast exactly. Both ensembles use stratified draws from the Markov transitions. The 32 sampled paths approximate the underlying law and carry no guarantee for their empirical CRPS, for longer windows or for decision losses.

To assess how much the discrete grid affects path scores, the SENSE rank variant restores the 32 midpoint quantiles of each original step forecast to the ranks of the incremental ensemble. A seeded independent uniform variate breaks each tie. This preserves the same empirical marginal distributions as the other rank based comparisons. It can change the adjacent extrema and forfeits the score guarantee. The file `discretisation.csv` records the exact CRPS comparisons above. The separate simulation experiment in `synthetic.py` uses 1,536 cases with 48 steps. Its discrete score diagnostics are in `simulated_32.csv`.
