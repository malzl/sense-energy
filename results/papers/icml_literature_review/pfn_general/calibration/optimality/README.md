# How closely does the assignment approach its minimum?

[Problem and hardness proof](../related.md) · [Basic bounds](diagnostic.csv) · [Tighter bounds](tightening.csv) · [Exact small cases](tiny.csv) · [Public CRPS](Public_transfer.csv) · [Hospital CRPS](SENSE_transfer.csv)

The original experiment used six sweeps through the columns with penalty 4. We then selected two paths at a time and solved exactly for the best subset of times at which to exchange their values. Two sweeps through all unordered pairs reduced the objective on 2,004 of 2,222 public cases and all 1,540 SENSE site-days. The median reductions were 4.18% and 12.25%. Every column retained all its original values.

Table 1 shows what we can establish about the remaining error in the objective. For candidate cost \(J\), minimum \(J_*\) and lower bound \(L\), the largest possible further reduction as a proportion of the candidate cost is \(1-J_*/J\), at most \(1-L/J\). The first two rows use bounds, which can be loose. The last two use exact minima on smaller ensembles at the same origins.

| Sample and measure | Six column sweeps | After two pair sweeps |
|---|---:|---:|
| Public, 16 members, median upper bound | 21.78% | 13.14% |
| SENSE, 28 members, median upper bound | 24.97% | 11.79% |
| Public, four members, median actual reduction available | 4.93% | 0.007% |
| SENSE, four members, median actual reduction available | 6.16% | 1.03% |

For four members we sampled a fixed subset of four source paths and recomputed the marginal values at the four midpoint probabilities. We enumerated all 24 permutations at each time and found the cheapest sequence by dynamic programming. For the larger ensembles we used the better of two lower bounds for each case. The results are numerical checks with double precision and no correction for rounding.

## Effect on forecasts

The two extra sweeps improved CRPS of the largest change over the original six sweeps by 3.43% [1.24, 5.52] across the 24 public tasks and 5.36% [2.79, 10.12] across the 77 sites. After capping the marginal values at the 5th and 95th percentiles, these improvements changed to −0.14% [−0.59, 0.43] and 0.60% [0.09, 2.01]. We used the original exploratory sample and paired interval procedure from the [first study](../../methods.md).

Relative to unadjusted PathFM, the final improvements with full marginal forecasts were 2.03% [−0.35, 3.88] publicly and 3.10% [−1.10, 6.06] on SENSE. Initialising the pair sweeps directly with rank matching gave similar point estimates of 2.53% and 3.10%. A smaller discrepancy from the template need not yield more accurate forecasts.

## Algorithms

**Two-row updates.** For a chosen pair and each time there are only two states, keep or swap. Each state carries the squared corrections for those rows and each transition carries the squared difference of corrections multiplied by the penalty. A two-state dynamic programme finds the best choice across the horizon. We accept an update only when its cost decreases. One complete sweep costs \(O(Tn^2)\) for \(n\) members and \(T\) times. The result can depend on the order of the pairs. Reversing the row order gave changes in CRPS relative to PathFM of 2.01% and 3.15% with the full grid.

**A bound by sorting.** For source paths \(X\), assignment \(Y\), corrections \(C=Y-X\) and first-difference operator \(D\), write \(J(Y)=\|C\|_F^2+\lambda\|DC\|_F^2\). For any array \(U\) of the same size as \(DC\),
\[
 J_*\ \geq\ \min_Y\{\|C\|_F^2+2\lambda\langle U,DC\rangle-\lambda\|U\|_F^2\}.
\]
The bound follows by subtracting \(\lambda\|DC-U\|_F^2\) before minimisation. For each column sort the supplied values according to \(X-\lambda D^\top U\). This gives the minimising assignment in \(O(Tn\log n)\). If that assignment is the candidate and \(U\) equals its correction increments, the bound is sharp. Setting \(U=0\) gives the ordinary squared-distance bound.

To improve the bound, mix assignments, write \(A\) for the mean squared displacement cost of the mixture and \(U\) for its mean correction increments. The convex objective \(A+\lambda\|U\|_F^2\) has the sorting rule above as its linear minimisation step. Starting from the pair solution, we used 64 Frank–Wolfe steps with exact line search and kept the best lower bound. The median upper bounds on further cost reduction were 27.35% and 26.55%.

**A bound by assignment prices.** For each prescribed value \(q_{tj}\) give its use a price \(p_{tj}\). Let \(J_i(j_1,\ldots,j_T)\) be the cost of assigning those indices to source row \(i\). For every choice of prices,
\[
 J_*\ \geq\ \sum_{t,j}p_{tj}+\sum_i \min_{j_1,\ldots,j_T}\left[J_i(j_1,\ldots,j_T)-\sum_t p_{t,j_t}\right].
\]
In a feasible assignment each value is used once, so prices cancel. The relaxation lets each row choose its own sequence. For each row and each fixed value at one time, compute its minimum cost over the other times via forward and backward dynamic programming. For the resulting matrix of conditional costs, the optimal prices at that time are dual variables of a linear assignment. We use a Hungarian solver, average the dual prices from the matrix and its transpose, then move to the next time. We start with zero prices and alternate forward and reverse sweeps 12 times. Each sweep costs \(O(Tn^3)\). This strengthens the sorting bound on 2,111 public cases and 1,534 SENSE cases. A related use of [Lagrangian relaxation in multidimensional tracking](https://doi.org/10.1137/0803027) predates this study.

## Checks and reproduction

Run in this directory with the project Python, a C++17 compiler and the cached inputs described in the first study. The code creates a temporary shared library. The numerical tests enumerate all assignments on 480 simulated examples and check both lower bounds and the exact dynamic programme. They verify the pairwise minimum for 160 cases with two members, the reduction in the hardness proof, and a strict local minimum.

~~~bash
V="$PWD/../../../../../../.venv/bin/python"
"$V" -B check.py
"$V" -B run.py
"$V" -B tighten.py
"$V" -B tiny.py
"$V" -B sensitivity.py
~~~

Cases, forecasts and private identifiers remain in memory. All stored results are aggregate statistics.
