# Can the scalar distribution of the largest ramp come from the same forecast?

An electricity forecast can give an accurate distribution for a ramp and still disagree with its forecasts for other quantities. Here the consistency requirement concerns the full time marginals and the separate distributions of residual peaks for all admissible schedules. A single vector of hourly medians would impose different restrictions.

## Necessary conditions

Let $x$ be nonnegative load on a finite grid. Define $A(x)=\max_i|x_{i+1}-x_i|$. With a common power limit $C>0$ and optional positive energy budget $B$, let $m$ be the lowest achievable residual peak on path $x$. The [peak theorem](../preserved/guarantee.md) recovers the joint law of $H_i=\max(x_i,m)$ from the residual peak distributions. Raising low readings to the same floor is 1-Lipschitz. Therefore $A(H)\le A(x)$ for every compatible path. This gives a first upper bound on the cumulative distribution function of $A$ without any restrictions on the time marginals.

The following test also uses the empirical time marginals. The [compatibility condition](../preserved/compatibility.md) requires $x_i=H_i$ if $H_i>m$. At all other times any nonnegative $x_i\le m$ is allowed. The test only fixes strict exceedances. It does not impose the extra constraints on tied values used in the forecast algorithm. For each of the 28 original rows calculate the required values, remove their copies from each time marginal and let each remaining row draw only from the free copies which satisfy its upper bound. Duplicated values can be relabelled without changing a trajectory.

For row $h$, period $i$ and permitted atom $v$, let $L_i(h,v)$ denote the least possible largest absolute change from period 1 through $i$ conditional on $x_i=v$. This calculation considers one row at a time. Set the initial cost to zero for permitted values and all forbidden costs to infinity. The recurrence is

$$
L_i(h,v)=\min_w\max\{L_{i-1}(h,w),|w-v|\}.
$$

Apply the same recurrence backwards. Taking the maximum of the two costs gives the smallest possible ramp on a complete path through $v$. Both optimal halves meet at that value.

For a proposed threshold $r$ form a bipartite graph at each period. Its left vertices are the original rows and its right vertices are the 28 copies of the marginal values. Join a row to a value if the complete path cost is at most $r$. Write $K_i(r)$ for the maximum cardinality of a matching. Then every compatible trajectory distribution satisfies

$$
P(A\le r)\ \le\ U(r)=\min_i K_i(r)/28.
$$

To prove this, restrict any joint forecast to the paths with $A\le r$. Their mass at each time gives a fractional matching after multiplication by 28. Each endpoint has capacity one, and all occupied edges pass the path test. A maximum bipartite matching has the same value as its fractional relaxation. This argument also applies to randomised mixtures with arbitrarily many paths. It does not require the forecast itself to have 28 equally weighted trajectories. The reference distributions of the rows and hourly values must have those weights. Ties and repeated rows can be split among copies. The code relaxes equality checks by a numerical tolerance, so it only enlarges the feasible set.

## What the results establish

The [calculation](check.py) takes the maximum of $F(r)-U(r+\delta)$ over the knots of the selected scalar forecast $F$. A positive result is a lower bound on the discrepancy in cumulative probabilities, in the indicated direction. At positive $\delta$ it grants the compatible forecast extra room to represent larger ramps. The four tolerances are 0, 0.25, 0.5 and 1 percentage point of the mean load used to normalise each forecast. Gaps above $10^{-7}$ in probability count as violations. Outputs distinguish the simple floor bound, individual path feasibility and matching. Counts are unweighted and percentages give equal weight to each series. An unflagged case is unresolved. The [linear programmes](../compatibility_lp/README.md) characterise the exact problems on finite supports, including simultaneous feasibility across thresholds. Only the faster necessary tests were applied to the full empirical panels.

The [additional check](witness.py) evaluates the unrestricted fitted mixture and the scalar forecast at common thresholds. The unrestricted mixture is itself a joint forecast with the prescribed time marginals. Consequently an incompatibility for this mixture establishes a restriction due to the protected peak distributions. For each threshold we also compute the largest CDF value attained by any one of the nine unrestricted components or their fitted mixture. When both this value and the scalar CDF exceed the upper bound, a joint forecast with the same time marginals can put at least the indicated excess mass below the threshold if it may change the peaks. This does not show simultaneous attainability of the scalar CDF at all thresholds. The test also checks that the fitted protected forecast never violates the budget bounds.

## Checks and replication

The test compares 300 matchings with independent linear assignments and verifies the forward and backward costs against every permitted path in 80 small examples. It checks every original empirical CDF at all thresholds considered. The scalar inputs are rebuilt from [paired.py](../budget_controls/paired.py) for the public panels and [clinical.py](clinical.py) for SENSE. Both integrations verify scalar CRPS against the original control. In a project environment with the evaluation arrays and the private temporary directory set, run the following commands.

    SAVE_SCALAR=1 python ../budget_controls/paired.py
    python check.py
    python witness.py
    python clinical.py trusts sites nhs

Only aggregate statistics leave the private directory. The methods do not establish that the initial peak forecasts are accurate or that a user who needs only the largest ramp should impose these constraints.
