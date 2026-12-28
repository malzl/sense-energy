# Compatibility of a ramp forecast with protected peaks

Consider the largest absolute change in demand between consecutive periods,

$$
D(x)=\max_{1\le i<T}|x_{i+1}-x_i|,
$$

with $D=0$ for one period. The time marginals and the law of the protected peaks are fixed. We ask how much probability can lie below a ramp threshold, whether the entire ramp distribution can be stochastically no larger than a proposed distribution, and whether it can equal that distribution. All three questions admit exact finite linear programmes. They allow arbitrary randomisation, so they do not require a single permutation of a finite ensemble.

## Inputs

Use the [coordinate characterisation](../preserved/compatibility.md) to specify the admissible paths. Each period $i$ has a marginal law $\mu_i$ with finite support $S_i$. Each envelope $h$ has mass $\nu_h$ and allowed values $A_{hi}\subseteq S_i$ at time $i$. Conditional on $h$, **every** combination from the sets $A_{hi}$ must be admissible. For a common positive power cap, with or without a positive total budget, $m$ is the smallest attainable residual peak at $h$. Then $A_{hi}$ contains only $h_i$ when $h_i>m$, and otherwise contains the values at most $m$. If the original ensemble must also retain all ties, use separate rows for its original binding sets. Fix each binding value and allow only values strictly below the ceiling elsewhere.

## A group with a common upper bound

Partition each envelope into groups $g$ of unknown mass $q_g$. Each group has allowed values $A_{gi}\subseteq A_{hi}$ and a ramp limit $r_g$, which can be infinite. Let $p_{gi}(v)$ be the unconditional mass assigned to value $v$ at time $i$ in that group. All variables are nonnegative, with $p_{gi}(v)=0$ outside $A_{gi}$. Write $G_{gi}(s)=\sum_{v\le s}p_{gi}(v)$. Require

$$
\sum_{g:h(g)=h}q_g=\nu_h,\qquad
\sum_v p_{gi}(v)=q_g,\qquad
\sum_g p_{gi}(v)=\mu_i(\{v\}).
$$

For each adjacent pair in a group with finite limit $r_g$, impose

$$
G_{gi}(s)\le G_{g,i+1}(s+r_g),\qquad
G_{g,i+1}(s)\le G_{gi}(s+r_g).
$$

Each inequality need only be checked at the atoms of its left side. These constraints are necessary and sufficient for a joint law in which every group respects its limit.

**Proof.** The bound on a jump implies that $X_i\le s$ entails $X_{i+1}\le s+r_g$ within the group. Reversing the periods gives the second inequality. Conversely, in each group of positive mass, draw one rank uniformly on $(0,q_g)$ and use the inverse of $G_{gi}$ at this same rank for every $i$. If the quantile at $i$ equals $s$, the first inequality puts the quantile at $i+1$ at most $r_g$ above it. The reverse inequality bounds the decrease. Thus every adjacent pair satisfies the bound simultaneously, and the coordinate restrictions preserve the envelope. Mixing these group laws with masses $q_g$ recovers the requested marginals. This proof includes atoms and ties.

## Three choices of groups

1. **One threshold.** For each $h$, use one group with limit $r$ and one without a limit. Maximise the total mass in the bounded groups. Any compatible law partitions into the events $D\le r$ and $D>r$, so the optimum is at least the largest attainable CDF at $r$. Conversely the construction above gives a law with at least the objective mass in $D\le r$. Hence the two optima agree. The complement gives the smallest possible probability of exceeding $r$.
2. **Stochastic order for the full distribution.** Let the target law $\rho$ have finite nonnegative support. Use one group for each pair $(h,r)$ and require $\sum_h q_{hr}=\rho(\{r\})$. This is feasible exactly when some compatible law has $F_D(s)\ge F_\rho(s)$ for all $s$. A feasible solution couples the ramp with a variable $R$ of law $\rho$ such that $D\le R$. Conversely, the CDF order admits this coupling by the one-dimensional version of Strassen's theorem. Explicitly, draw the same uniform rank for both quantiles, then draw the original trajectory and envelope conditional on that ramp. Group the resulting law by $(h,R)$.
3. **Equality of the full distribution.** For each $r>0$, split each $(h,r)$ group by a witness $(i,v,w)$, where $v\in A_{hi}$, $w\in A_{h,i+1}$ and $|w-v|=r$. Fix these two coordinates at $v,w$ in that group. Sum the masses of all groups at $r$ to $\rho(\{r\})$. For $r=0$ the ordinary bound suffices. Every constructed trajectory has $D=r$, since the witness attains the upper bound. Conversely, each trajectory of positive ramp can be assigned to its first maximising pair, so ties require no extra mass.

The implementation stores CDF prefixes as variables and obtains atom masses by subtraction. For each group at most $O(\sum_i |S_i|)$ variables and nonzero constraint coefficients suffice. The first formulation has two groups per envelope, the second has one per envelope and target atom, and the third can require many more groups. For each positive atom at most two values $w$ can accompany each $v$ at an edge. The exact law test can therefore be much larger, although it still avoids enumeration of all trajectories.

## Why individual thresholds do not suffice

Take power limit 1 and a fixed envelope $(9,8,8)$. Demand in the first period is 9. The next two marginals put equal probabilities on $\{7,8\}$ and $\{4,5\}$, respectively. Matching equal ranks gives ramp 3 with probability one. Reversing the ranks gives ramps 2 and 4 with equal probabilities. Any coupling is a mixture of these two.

The target $\tfrac12\delta_2+\tfrac12\delta_3$ passes every separate upper bound on the CDF. Yet attaining $F_D(3)=1$ requires equal ranks, which gives $F_D(2)=0$. Thus the full stochastic order test fails. A target concentrated at 4 passes the order test, but fails the exact law test.

## Numerical checks

Run `python verify.py` with NumPy and SciPy installed. [The implementation](ramp_lp.py) returns a compatible joint law when feasible. [The check](verify.py) independently enumerates every complete trajectory on each grid, evaluates its envelope directly, and solves for one probability per trajectory. It compares all three formulations and verifies each reconstructed law against the requested marginals, envelope and ramp criterion.

[The results](checks.csv) cover 80 synthetic panels with one to four periods, six weighted input paths, integer values from 0 to 4, and a unit power limit. Half the panels also impose a unit total budget. All 400 CDF maxima agreed within $3.4\times10^{-16}$. All 240 stochastic order and 240 exact law feasibility decisions agreed. All 645 feasible solutions yielded valid joint laws at tolerance $10^{-8}$. The linear programmes are exact as mathematical formulations. The solver uses floating point arithmetic, and exact support comparisons in the code favour integer measurement units.
