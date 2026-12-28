# Can the time marginals and the peak forecasts come from one trajectory law?

The [response identity](guarantee.md) tells us which parts of an existing forecast can change. There is also a test for whether two separately supplied sets of forecasts can belong to any common distribution. This test assumes that the law of the response curve is itself feasible. It does not repair inconsistent forecasts for the individual actions.

## The compatibility condition

Let $U\subset\mathbb R^T$ be compact and the closure of its interior, and let $R_u(x)=\max(0,\max_i(x_i-u_i))$ on nonnegative paths. Let $H_i(x)=\min_{u\in U}(R_u(x)+u_i)$. A candidate response law is given as a distribution $\nu$ of vectors $h$ with $H(h)=h$. Let $\mu_i$ denote the proposed marginal law of demand in period $i$.

Call index $i$ necessary at $h$ if, for some $u\in U$, $h_i-u_i$ is strictly positive and strictly greater than all other coordinates of $h-u$. Write $\lambda_i(A)=\nu\{h:i\text{ is necessary at }h,\ h_i\in A\}$. This is a subprobability measure. For each period write $\nu_i$ for the marginal distribution of $h_i$.

**A joint demand law with time marginals $\mu_i$ and envelope law $\nu$ exists if and only if both conditions below hold at each time.**

1. $\mu_i(A)\ge\lambda_i(A)$ for every measurable set $A$.
2. $F_{\mu_i}(s)\ge F_{\nu_i}(s)$ for every real $s$.

The first condition requires enough probability at the exact values that must be present. The second requires that the proposed demand never assigns too much probability above a given level. Neither condition alone suffices. For a common positive power cap $C$ and a positive energy budget, the necessary indices are exactly those with $h_i>m_U(h)$. The same statement holds without the energy budget. With just these nonnegative downward closed limits, the separate residual peak distributions determine $\nu$.

## Proof

Fix $h=H(h)$. Then $H(x)=h$ implies $0\le x\le h$. At any necessary index the same response is possible only if $x_i=h_i$. Conversely suppose these coordinate requirements hold. Outside the finite set of hyperplanes where two coordinates of $h-u$ are equal or one equals zero, the response is either zero or attained at a unique necessary index. In the first case $x\le h$ suffices. In the second the value at that index is fixed. These schedules are dense in $U$ since $U$ is the closure of its interior. Continuity gives the same response at every schedule, hence $H(x)=h$. Necessity of an index is measurable since one can test strict inequalities on a countable dense subset.

For the nonnegative limits stated above, $h_i>m_U(h)$ implies that setting the reduction at $i$ to zero in a schedule attaining $m_U(h)$ makes $i$ uniquely maximal. If $h_i=m_U(h)$ and this index were strictly positive and uniquely maximal at some schedule, adding an arbitrarily small reduction there would lower the peak below its minimum. More precisely, mix that schedule with any feasible strictly positive reduction vector. Convexity ensures feasibility and a small mixture preserves strict inequalities. This contradiction proves the description.

The coordinate requirements imply both measure conditions. To prove sufficiency first draw $h\sim\nu$. At necessary indices set $x_i=h_i$. Elsewhere the remaining laws for $x_i$ and $h_i$ are $\mu_i-\lambda_i$ and $\nu_i-\lambda_i$. They have equal mass, and subtracting the same submeasure retains the CDF order. When that mass is positive, normalise both laws. Within the free group draw a rank uniformly between the left and right CDF limits at the given $h_i$ under the normalised remaining law of $h_i$. For a continuous part use its CDF value. Evaluate the remaining quantile function of $x_i$ at that rank. The rank is uniform conditionally on being in the free group, so $x_i$ has the required free marginal. The CDF order gives $x_i\le h_i$ almost surely. One can draw the auxiliary uniforms independently across periods given $h$. The coordinate argument then gives $H(x)=h$ almost surely. No assumption of continuous marginals is necessary.

## What this implies for finite forecasts

For equally weighted rows, remove the required readings from each proposed column as a multiset. If any is missing, compatibility fails. Sort the remaining values and remaining bounds in the same direction. Compatibility is equivalent to each value being no larger than its corresponding bound. This proves an exact finite assignment exists even if arbitrary randomisation was allowed in the original problem.

The experiment imposes a stronger requirement. It retains all ties, even when a value would never be uniquely maximal. For any compact **finite or continuous** menu, retain all old entries with $x_i=H_i(x)$, and use strict inequalities at the other entries. This version applies to a known ensemble with its binding sets. The distributions of the responses alone need not reveal those sets. The [test](compatibility.py) compares both finite assignment rules with exhaustive enumeration.

The distinction has practical consequences. For example, take the two-period box with $C=1$ and an original deterministic path $(2,0)$. Its envelope is $(2,1)$. Proposed deterministic marginals $(1.5,0)$ satisfy the upper bounds but miss the mandatory value 2. Marginals $(2,1.5)$ retain that value but breach the second bound. Marginals $(2,1)$ satisfy both and preserve all residual peaks. They add a tie under the action $(1,0)$, so they fail the stronger rule that would preserve the entire set of maximisers.
