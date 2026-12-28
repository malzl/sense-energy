# A score guarantee for overlapping forecast updates

Exploratory derivation, 25 December 2026. [Research decision](icml_routes.md) · [Implementation and checks](../../code/scripts/icml_routes/updates.py)

A model can say today that a later event has probability 0.1. Suppose it assigns probability 0.6 to a particular next reading. Given that reading it would update the event probability to 0.3. That branch alone accounts for 0.18 of current probability. No forecast on any remaining branch can bring the total down to 0.1. We can detect the conflict by asking about **one possible next reading**. The question is whether we can use this observation to reduce loss for every possible sequence that follows.

## Setting and claim

Take a frozen deterministic forecast rule, a fixed finite alphabet $0,\ldots,C$ and unit-spaced categories. The ranked probability score (RPS) is the sum of squared errors in the first $C$ cumulative probabilities. Omit the identically one terminal coordinate. Use equal weight on every forecast and every lead.

* $X$ is the next reading. Its reported CDF vector is $q$ and its category masses are $p_x$.
* $Y$ contains the next $H-1$ readings after $X$. Vector $a$ stacks their currently reported marginal CDFs.
* For hypothetical next reading $x$, $k_x$ stacks the model's CDFs for those **same** later readings when next issued. Each $k_x$ must use exactly the history update, information and model that will be used in the replay. The model's newly added last lead is left alone.
* $e_x$ and $e_Y$ denote the corresponding vectors of cumulative outcome indicators. Write $\mathcal C$ for the product of the valid CDF sets for $Y$.

Consider the sum of the three losses for $q,a,k_X$. We can change the first two reports now and the third after $X$ arrives. We require a strictly positive uniform reduction across all outcomes and all possible values of unqueried reports. There are no additional constraints relating the later targets.

**Criterion for one adjacent pair.** Given a queried set $S$, write $r=1-\sum_{x\in S}p_x$. Such a reduction exists exactly when

$$
a\notin \mathcal M_S=\sum_{x\in S} p_x k_x + r\mathcal C .
$$

To see necessity, membership supplies a coherent completion. On each unknown branch use the same remaining CDF vector, obtained by dividing the residual by $r$ when $r>0$. If $r=0$ the unknown branches carry no probability. Draw $X$ from $p$, then draw the components of $Y$ independently given $X$ using the completed marginal reports. This construction makes all three reports optimal in expectation under squared loss. Uniform strict improvement would contradict that optimality. Independence here only constructs one possible law.

An equivalent test in **category masses** is that for at least one later target and category, the queried branches already contribute more probability than forecast now. Otherwise the nonnegative leftover masses always sum to $r$ per target. This also gives an offline lower bound on query cost. For each target and category, sort the contributions $p_x P_{k_x}(Y_j=y)$ in descending order. The shortest prefix exceeding the current mass, minimised over targets and categories, is the smallest possible witness size with full knowledge of the table. This is an oracle calculation. An adaptive algorithm has to discover the entries it needs. In the worst case every branch is necessary. For uniform $p$ and a binary later target, let the current success probability be $1/2$ and every branch report $1/2+\epsilon$. For $m\ge 2$ branches and $0<\epsilon<1/[2(m-1)]$, any $m-1$ observed branches admit a coherent completion.

## Constructive sufficiency

For a trial direction $u$ put $s_x=k_x^\top u$ on queried branches and $s_x=\max_{k\in\mathcal C}k^\top u$ elsewhere. The latter is a sum of per-lead maximum suffix sums including the empty suffix. Let $w_i=s_i-s_{i+1}$ for $i=0,\ldots,C-1$. Then $e_x^\top w=s_x-s_C$ and $q^\top w=\sum_x p_xs_x-s_C$.

Change the reports to $q+\eta w,\ a-\eta u,\ k_X+\eta u$. For $\eta\ge 0$, expanding the squares cancels the later outcome terms. The reduction before enforcing valid CDFs is

$$
2\eta\left(a^\top u-\sum_x p_xs_x+s_X-k_X^\top u\right)
-\eta^2\left(2\|u\|^2+\|w\|^2\right).
$$

The last two terms inside the parentheses sum to a nonnegative amount. Set $u=a-\Pi_{\mathcal M_S}(a)$ by bounded isotonic regression on each residual CDF. By Euclidean projection the margin $a^\top u-\sum_xp_xs_x$ is exactly $\|u\|^2$. If this is nonzero choose $\eta=\|u\|^2/(2\|u\|^2+\|w\|^2)$. The gain is at least $\eta\|u\|^2$. Otherwise leave the reports alone. Clipping and sorting each updated CDF can only decrease its squared distance to any ordered outcome vector, by the rearrangement inequality. This proves sufficiency. It gives a valid correction without requiring the final sequence to satisfy all conditional identities exactly.

## Full table and rolling composition

With every branch known, stack $D_{i,:}=(k_i-k_{i+1})^\top$ and write $\delta=a-\sum_xp_x k_x$. Absorb $\eta$ into $u$. The exact pre-sorting reduction becomes $2\delta^\top u-2\|u\|^2-\|Du\|^2$. The best shift in this linear family is

$$
u=(2I+D^\top D)^{-1}\delta,\qquad
\text{gain}=\delta^\top u .
$$

The code solves the smaller $C$-dimensional system for $Du$. The witness of strict improvement and the best **amount** guaranteed under a finite query budget are different problems. The limited-query rule optimises only along its chosen direction. More queries need not improve its particular bound.

For rolling use, carry the adjusted next report into the next step. At that step compare it to raw hypothetical reports one issue further out. Each step changes just two adjacent issues of a running forecast table. For a fixed realised path, summing the differences telescopes from the raw table to the issued table, even though intermediate reports are changed twice. Finalise the last carried report without a further correction. Score the entire stated schedule. Dropping later issues, missing labels, switching weights or scoring just lead one can destroy the guarantee. The pilot measures the lower bound in **absolute** RPS units. Dividing by the raw realised score to present percentages is retrospective.

## Comparing to the best possible correction

For one later target and a fixed query set, maximise a common lower bound on gain subject to one inequality per outcome pair. Every inequality bounds the sum of squared errors in the new reports by the original sum minus that gain. On a branch that has not been queried, copying the later report guarantees zero incremental loss there. This is sharp because the unobserved report can be a point mass on the realised target. Its contribution can therefore be omitted from both sides of that constraint. Allowing unconstrained report vectors in the optimisation is harmless because sorting and clipping can only improve the guarantee.

The [numerical check](../../code/scripts/icml_routes/optimum.py) computes the smallest realised gain over all outcome pairs for the solver's reports. To upper-bound the optimum, turn the nonnegative constraint multipliers into a distribution on those pairs. The expected gain of using that distribution's marginal and conditional CDFs is an upper bound on the best worst-case gain. We evaluate this bound directly. The resulting [gaps](../experiments/icml_routes/optimum.txt) are below $3\times10^{-8}$ over 700 solves on 300 randomly generated systems. Each report's masses are sampled independently and uniformly on the simplex. Near-coherent models could behave differently. The comparison measures the solution for a given set of queries, leaving optimal query selection open.

## Limits on a novelty claim

[Schervish, Seidenfeld and Kadane](https://www.cmu.edu/dietrich/philosophy/docs/seidenfeld/Proper%20Scoring%20Rules.pdf) already establish conditional score dominance. [Consistency checks for language model forecasters](https://arxiv.org/abs/2412.18544) include conditional questions and arbitrage. [Measuring Coherence in Predictive Models](https://arxiv.org/abs/2611.20325) tests updates using a model's own predictions. [Cho and Lee](https://arxiv.org/abs/2612.26212) repair a predictive resampling law. The candidate contribution is a computable gain under partial branch access, accumulated across overlapping time series forecasts, with a matching account of the number of queries needed. This is a working derivation, pending independent proof review and a broader search for equivalent results.
