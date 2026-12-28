# What marginal calibration implies for forecasts of changes

[Separate result on computational hardness and a strict price relaxation gap](assignment.md)

The largest single change in demand is \(R(Y)=\max_{t<T}|Y_{t+1}-Y_t|\) over \(T\geq2\) periods. We ask how far new marginal forecasts alone require an existing CDF for \(R\) to change. The answer depends both on the information supplied at each time and on whether the forecast must describe all thresholds through one joint law.

## What happens in the data

The following experiment retains native PathFM forecasts for \(R\) whenever they meet the marginal constraints at every individual threshold. Otherwise it clips the CDF to the sharp lower and upper bounds at each threshold. Positive reductions in the continuous ranked probability score (CRPS) favour this adjustment. Table 1 shows how rarely the quantile constraints alone force a change. The last three rows replace the quantiles by equally weighted values at a grid of midpoint probabilities, which imposes a particular distribution at each time.

| Marginal information | Source | Mean fraction of cases adjusted | CRPS reduction against PathFM [95% interval] |
|---|---|---:|---:|
| Chronos-3 Base, 19 quantile constraints | Public | 1.92% | 0.22% [0.05, 0.60] |
| Chronos-3 Base, 19 quantile constraints | SENSE | 0.78% | 0.07% [−0.25, 0.37] |
| Chronos-3 Large, calendar and issued temperature, 13 quantile constraints | SENSE | 1.36% | 0.18% [−0.21, 0.92] |
| Chronos-3 Base, 16 values | Public | 16.36% | 0.71% [−0.07, 1.42] |
| Chronos-3 Base, 28 values | SENSE | 5.84% | 0.10% [−0.36, 0.49] |
| Chronos-3 Large, calendar and issued temperature, 28 values | SENSE | 24.03% | 1.56% [0.41, 3.65] |

The public analysis uses 2,222 targets from 24 tasks and the SENSE analysis uses 1,540 site-days at 77 sites. We average fractions across tasks or sites with equal weights. We report the reduction in the geometric mean of ratios of mean scores. Paired 95% intervals use weights on 18 public source families or NHS trusts with common 14-day periods. The [parent comparison](../../methods.md) details the forecasts and sampling. The empirical comparison concerns the target CDF alone. It leaves the original paths unchanged. These results do not establish that a common joint forecast exists, even on days when no adjustment was necessary. The estimated marginal quantiles can also be wrong.

## A counterexample with continuous, exact conditional forecasts

Let two observations be independent and uniform on \([0,1]\). Before either observation, a new signal \(S\) reports 0 if both lie below \(1/2\), 1 if both exceed \(1/2\), and a fair random bit otherwise. This specifies a joint law and thus a valid experiment in which the signal is revealed first. Given the signal, each marginal has density \(3/2\) on the indicated half and \(1/2\) on the other half. The squared CDF difference between this conditional forecast and the unconditional uniform distribution integrates to \(1/48\). Hence access to the exact marginal update reduces the expected marginal CRPS from \(1/6\) to \(7/48\), a reduction of 12.5%.

Reflection about \(1/2\) exchanges the two possible signals while preserving the absolute change. Its true conditional CDF therefore remains \(2r-r^2\) on \(0\leq r\leq1\). Population rank matching applies separate monotone transforms to independent draws, so it retains independence. The updated forecast then gives probability \(5/8\) to both observations lying in the same half. The correct probability is \(1/2\). Given that both are in the same half, the change has CDF \(A(r)=4r(1-r)\) up to \(1/2\) and 1 thereafter. In opposite halves it has CDF \(B(r)=2r^2\) up to \(1/2\) and \(1-2(1-r)^2\) thereafter. Both statements hold for the true and transformed laws.

The CDF error under rank matching is \((A-B)/8\). The squared error integrates to \(1/384\). The absolute-change CRPS thus increases from \(2/15\) by 1.95%, even as both conditional marginal forecasts become exact. Neither sampling noise nor ties enter this example.

## What can be guaranteed under correct conditional margins

Fix the information available at forecast time. Let \(F_0\) be an original forecast CDF for a scalar path quantity, \(H\) its true conditional CDF and \(K\) a nonempty closed convex set of candidate CDFs that contains \(H\). Assume finite first moments and use the squared distance \(d^2(F,G)=\int (F-G)^2\,dr\). Distances can equivalently be computed in the Hilbert space of differences from a fixed CDF. Let \(F_*\) minimise \(d^2(F,F_0)\) over \(K\).

**Proposition 1.** The expected CRPS reduction of \(F_*\) over \(F_0\) is at least \(d^2(F_*,F_0)\) for every \(H\in K\). If \(F_*\) is an admissible true CDF, this lower bound equals the largest worst-case reduction over all possible forecasts.

**Proof.** Expected CRPS differences equal differences in squared distance to \(H\). The first-order projection condition gives \(\langle F_0-F_*,H-F_*\rangle\leq0\). Expand \(d^2(F_0,H)-d^2(F_*,H)\) to obtain the bound. Taking \(H=F_*\) gives equality and proves that no forecast can improve the worst-case reduction further. If the best approximation to \(H\) in \(K\) is at distance \(\epsilon\), the same expansion gives the weaker lower bound \(d^2(F_*,F_0)-2\epsilon d(F_*,F_0)\). This last term matters if input forecasts are inaccurate.

There are two distinct choices of \(K\). For discrete fixed marginals, the set of entire CDFs from common path laws is a compact convex polytope if the analyst may split probability mass. The full projection has the minimax property above. The restriction to equally weighted permutations need not be convex. Alternatively, pointwise lower and upper CDF envelopes \(L,U\) define a larger convex set of CDFs between the envelopes. The projection of \(F_0\) onto that set is \(F_*=\min(U,\max(L,F_0))\), since the clipped function is nondecreasing. This cheaper rule retains the lower bound on expected gain when \(H\) lies inside the band. It need not be minimax over actual path laws. These statements require conditional correctness of the supplied constraints. Marginal coverage over a collection of days is insufficient.

For example, give the two times equally weighted values \((0,1)\) and \((0,2)\). The possible change distributions are mixtures of equal masses on \(\{0,1\}\) and \(\{1,2\}\). An original change forecast with equal masses on \(\{0,2\}\) lies within both pointwise bands, although no coupling produces it. Its full projection has masses \(1/4,1/2,1/4\) on \(0,1,2\). Its guaranteed reduction is \(1/8\).

## Sharp bounds for each threshold

Represent the marginal information at every time by \(n\) ordered cells of mass \(1/n\). Each cell permits an observation in a closed interval with lower and upper endpoints \(\ell_{ti},u_{ti}\). Both endpoints are nondecreasing in the cell index \(i\). A point mass is a degenerate cell. If an \(\alpha\)-quantile \(q\) is specified, use the standard weak quantile constraints \(P(Y<q)\leq\alpha\leq P(Y\leq q)\). The adjacent quantile intervals are valid cells. Split each interval into identical copies when its mass is a multiple of \(1/n\). Atoms on the boundaries may be split. This representation allows all marginal laws satisfying the constraints by assigning a uniform marginal rank and randomising ranks within atoms. Conversely any allocation of the specified cell masses gives a law satisfying the quantile constraints. We use 20 cells and the 19 interior multiples of 5% for Base or all 13 supplied probabilities for the Large model. The outer cells have unrestricted tails subject to nonnegative hospital imports.

**Proposition 2.** For any fixed \(r\geq0\), the upper bound for \(P(R\leq r)\) equals \(k/n\), where \(k\) is the maximum number of disjoint sequences of cells, one per time, that can admit changes of at most \(r\). The lower bound equals \(1-\min(n,m)/n\), where \(m\) is the maximum size of a matching across adjacent cells that allow a change greater than \(r\). Both extrema are attained.

**Proof of the upper bound.** First consider point masses. Every successful trajectory contributes flow through one vertex at each time. Each vertex has capacity \(1/n\). Edges connect permitted transitions. Conversely any such flow splits into successful paths. Fill all unused marginal mass arbitrarily. Rescaling by \(n\) gives integer capacities, so maximum flow can be attained by disjoint paths.

For interval cells, consider all surviving trajectory mass. The marginal quantiles of two consecutive times within that mass differ by at most \(r\), since each variable is bounded by the other plus \(r\). Pairing surviving quantiles at a common rank therefore preserves survival. Sort the cell assignments of that mass at each time as well. The corresponding values still fit the sorted cells, since their lower and upper endpoints are ordered and bound the values before sorting. Thus survival mass can always be represented by ordered trajectories, even when it is fractional.

The smallest feasible sequence of available cells can be found greedily. Start at the smallest unused cell of each time. The smallest \(r\)-Lipschitz sequence above their lower endpoints is \(v_t=\max_s(\ell_s-r|s-t|)\), computable by a forward and a backward pass. If any \(v_t>u_t\), every candidate with the current or a higher cell at each time must skip the current cell at \(t\). Continue until a sequence is feasible or a time has no remaining cell. This procedure yields a componentwise smallest feasible sequence. Unbounded empty lower constraints can be met by any sufficiently small finite value for a common path.

Take up to \(1/n\) mass from the first ordered survival trajectories. Replace it by a full \(1/n\) on the smallest feasible sequence. The remaining survival trajectories use none of the chosen cells, since each chosen index is no larger than the first surviving index and its total capacity is \(1/n\). Repeat on the remaining cells. This gives at least as much surviving mass as any fractional candidate. The unused marginal mass can be filled arbitrarily. This proves sharpness and justifies the greedy algorithm.

**Proof of the lower bound.** Each failing trajectory can mark one edge witnessing a violation. An edge between adjacent cells \(i,j\) is available if \(\max(u_i-\ell_j,u_j-\ell_i)>r\). The marked edges form a fractional matching after multiplication by \(n\). The graph is bipartite by time parity, so an integral maximum matching attains the maximum fractional size. Conversely allocate each of up to \(n\) matched edges to a distinct trajectory with mass \(1/n\). Choose permitted values that violate the threshold on the matched edge. Complete every other time from the unused cells. No cell is required twice. This attains the bound. The proof uses a strict violation because the CDF includes equality.

## Interpretation and checks

The geometric projection argument is related to [Predd et al. on coherence and proper scores](https://arxiv.org/abs/0710.3183). Bounds under fixed marginal information belong to the wider [optimal transport literature on dependence uncertainty](https://arxiv.org/abs/1709.00641). The reduction to greedy ordered trajectories and matching for the maximum absolute change requires a separate priority check before a novelty claim.

[check.py](check.py) compares both pointwise bounds with exhaustive permutations on 200 small instances and with linear programming on a subset. Its full CDF oracle enumerates paths and solves a convex quadratic programme. It checks the projection inequality against the entire feasible polytope with a linear programme. [check_intervals.py](check_intervals.py) verifies the interval version against independent linear programmes over all quantile-cell sequences on 40 instances. For full projection at larger dimensions one may augment each state by the maximum change so far, impose conservation of flow between states and enforce the marginal constraints at every time. Final flow gives the CDF. A small grid of thresholds reduces the state space but requires explicit discretisation error analysis.

Run the four Python scripts below from this directory using the project environment. A C++17 compiler is required. The C++ code for the [empirical](bounds.cpp) and [interval](intervals.cpp) cases compiles into a temporary directory. The two evaluation scripts also require the local forecast archives described in the [parent study](../../methods.md).

~~~bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for script in check check_intervals pilot quantile_bounds
do
    ../../../../../../.venv/bin/python -B "$script.py"
done
~~~

[Public empirical comparisons](Public_transfer.csv) · [Hospital empirical comparisons](SENSE_transfer.csv) · [Public quantile constraints](Public_bands_transfer.csv) · [Hospital quantile constraints](SENSE_bands_transfer.csv)

For an empirical grid of values the implementation inverts each envelope on the finite set of adjacent differences. For quantile intervals the code inverts the envelopes by bisection and computes exact weighted empirical CRPS up to floating point error. Diagnostic files report the fraction of cases affected and of probability mass moved. The public file also retains task-level averages. No hospital trajectories or identifiers are written.
