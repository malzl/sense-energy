# Which parts of a trajectory must stay fixed?

Take a nonnegative vector of loads $x$ on a common time grid. A fixed schedule $u$ requests a nonnegative reduction in each period. Write $R_u(x)=\max_i(x_i-u_i)_+$ for the remaining peak. The statements below concern this subtraction model. They require no observations under an intervention. A policy which reads the realised trajectory and chooses later actions can react to changes below the peak, so the statements do not generally cover such a policy.

## An exact test with power limits

Let $0\le u_i\le C_i$ for finite, possibly unequal limits $C_i$. Define

$$
m(x)=\max_i (x_i-C_i)_+,\qquad Z_i(x)=\max\{x_i,m(x)\}.
$$

With common limit $C$, this raises every load below $\max\{0,\max_i x_i-C\}$ to that level. For any two trajectories $x,y$,

$$
\sup_{0\le u\le C}|R_u(x)-R_u(y)|=\|Z(x)-Z(y)\|_\infty.
$$

To see this, every feasible schedule leaves a peak of at least $m(x)$. Replacing a lower reading by $m(x)$ cannot raise that peak. Thus $R_u(x)=R_u(Z(x))$ and the Lipschitz bound gives one inequality. For the other, apply the full limits everywhere except coordinate $i$, where the reduction is zero. The remaining peak equals $Z_i(x)$. Taking the largest coordinate difference proves equality. This argument also covers zero limits, equal peaks and schedules which would bring demand below zero.

There is an exact distributional version. For probability laws $P,Q$ of the load trajectory, let $F_P$ and $F_Q$ be the joint CDFs of the corresponding vectors $Z$. Then

$$
\sup_{0\le u\le C,\ t\ge0}|P(R_u\le t)-Q(R_u\le t)|
=\sup_{v\ge0}|F_P(v)-F_Q(v)|.
$$

In one direction, the event $R_u\le t$ is $Z\le t\mathbf{1}+u$. In the other, fix $v\ge0$, let $t=\min_i v_i$ and put $u_i=\min(C_i,v_i-t)$. The event $Z\le v$ requires $x_i\le v_i$ and $x_i\le t+C_i$ for every $i$. These are exactly the inequalities $x_i\le t+u_i$. Thus both sides take the supremum over the same events, including atoms. **Knowing the separate distributions of the remaining peak for every schedule in the box identifies the joint law of the whole response curve.** This does not follow from a finite menu or from equality of expected peaks.

## An additional limit on energy

For any compact, nonempty, downward closed set $U$ of nonnegative schedules, define $m_U(x)=\min_{u\in U}R_u(x)$ and $Z^U_i(x)=\max\{x_i,m_U(x)\}$. Again $R_u(x)=R_u(Z^U(x))$ for every admissible schedule. For each coordinate,

$$
Z^U_i(x)=\min_{u\in U,\ u_i=0}R_u(x).
$$

Take an optimal schedule in $U$ and set its $i$th component to zero. This change is feasible by downward closure and the remaining peak equals $\max(x_i,m_U(x))$. No schedule with $u_i=0$ can do better. The same sup-norm equality as for the box follows because taking a minimum over a fixed set of indices is 1-Lipschitz in the sup norm.

**The separate distributions of the remaining peak determine the joint law of the whole response curve.** Consider any finite list of schedules $u^1,\ldots,u^k$ in $U$ and thresholds $t_1,\ldots,t_k\ge0$. Put $t=\min_j t_j$ and $w_i=\min_j(t_j+u^j_i)-t$. If $j^*$ attains the smallest threshold, then $0\le w\le u^{j^*}$. Downward closure implies $w\in U$. Thus

$$
\bigcap_{j=1}^k\{R_{u^j}\le t_j\}=\{R_w\le t\}.
$$

Every finite joint CDF is a single one-dimensional CDF in the original family. Each response curve is 1-Lipschitz in the schedule. Evaluations on a countable dense subset of compact $U$ therefore determine its law as a continuous function. The coordinate minima above recover $Z^U$ continuously from this function. Conversely $Z^U$ determines the function. Atoms and tied peaks require no continuity assumptions on the trajectory law.

The same argument equates the supremum of discrepancies of finite joint CDFs of the **responses** with the supremum of discrepancies of single response CDFs. The joint CDF of **the vector $Z^U$** can have a larger discrepancy outside a box. For example, take $U=\{u\ge0\colon\sum_i u_i\le1\}$ in three periods. Let $P$ put equal probabilities on $(0,1,0),(0,0,1)$, and $Q$ on $(0,1,1),(1,0,0)$. At $v=(0,1,1)$ the two probabilities of $Z^U\le v$ are 1 and 0, since $m_U(0,1,1)=1/2$. Every single response event is a lower orthant in $x$. If it contains both points of $P$, it contains the first point of $Q$. If it contains both points of $Q$, it contains both points of $P$. The largest discrepancy for a single response is therefore $1/2$, attained at $u=(0,1,0),\,t=0$.

For a common power limit $C$ and $\sum_i u_i\le B$, write $x_{(1)}\ge\dots\ge x_{(T)}$ for sorted loads. Then

$$
m_U(x)=\max\left(0,\ x_{(1)}-C,\ \max_{1\le k\le T}\frac{\sum_{j=1}^k x_{(j)}-B}{k}\right).
$$

A level $a\ge0$ is feasible exactly when every required reduction $(x_i-a)_+$ is at most $C$ and their sum is at most $B$. The sum equals the largest of the prefix sums of $x_{(j)}-a$, including the empty prefix. Solving these inequalities gives the formula. When the input is mean power per interval, $B$ is energy divided by interval length. In the numerical check $C=0.20$ of recent mean demand and energy is two hours at this power. That makes $B=0.40$ for hourly loads and $0.80$ at half-hourly resolution.

## Predetermined schedules with recharge

Let $U$ now be any nonempty compact set of real schedules, including negative entries that increase grid demand. For any path define the vector

$$
H_i(x)=\min_{u\in U}\{R_u(x)+u_i\}.
$$

For every $u$, $x\le H(x)\le R_u(x)\mathbf1+u$. The two inequalities imply $R_u(H(x))=R_u(x)$. Thus $H(x)$ is the greatest path in coordinate order which gives the same responses. Each component of $H$ is a minimum of shifted responses, so the two Lipschitz bounds give

$$
\sup_{u\in U}|R_u(x)-R_u(y)|=\|H(x)-H(y)\|_\infty.
$$

For downward closed nonnegative sets the earlier coordinate formula shows $H=Z^U$. In general, $H$ identifies the joint response curve path by path. The smaller class of schedules need not identify the joint law from separate response distributions. For example, with $U=\{(0,2),(2,0)\}$ on binary loads the two responses are the two coordinates. Their marginal laws do not identify their dependence.

The condition $x_i=H_i(x)$ holds exactly when $x_i-u_i$ reaches the residual peak for some admissible schedule. The minimum is attained by compactness. Retain these entries and allow every other entry to change to any nonnegative value strictly below $H_i(x)$. Every formerly binding entry stays fixed, and each modified entry stays strictly below the original response of every schedule. Thus all responses and all ties remain identical, including the case in which the zero bound is active. Conversely, preserving all binding sets and responses requires each such equality and strict inequality. Without the requirement to retain ties, more assignments can be feasible. The [numerical experiment](../schedules/menu.py) includes no action in both menus.

## Reordering a finite forecast

Start from an equally weighted ensemble. Retain all values at or above the floor of their original trajectory and assign the remaining values within each time column only to rows where the value lies strictly below the floor. Every time marginal is then identical. All values that can reach or exceed the floor remain unchanged. For the budget formula, if the original minimum is positive then the binding power or sum inequality is unchanged. For a zero floor all values are fixed. Thus this construction also preserves the minimum itself. Fixing equalities preserves ties for the original peak and its timing. To retain ties after any allowed action, note that a changed value stays strictly below the lower bound on the residual peak.

To approximate desired values in a column in squared error, process the free values from largest to smallest. Give each value to the unused feasible row with the largest requested value. A feasible assignment exists initially. In any feasible assignment that gives the current value to another row, swap it with the no-larger value of the preferred row. The former recipient accepts the smaller value, and the change in squared error is nonpositive by the rearrangement inequality. Induction proves optimality of the assignment in that column.

For a smooth trajectory, request the mean of the immediate neighbours in the row. At an endpoint use the single neighbour. With a penalty $\lambda$ for squared deviations from the original entries, the numerator becomes the sum of neighbours plus $\lambda$ times the original entry, and the denominator is the number of neighbours plus $\lambda$. The denominator is common to a column. Each update therefore minimises that column contribution to total squared first differences plus the penalty. Alternating even and odd columns cannot increase this objective. This is a coordinatewise statement. The algorithm need not find a global optimum, and the noisy or common-rank proposals have no such smoothness guarantee.

The same preservation statements hold for a mixture of these ensembles. Draw one component for the entire trajectory with weights that can depend on the issued forecast. Within the component, each original row must retain the same probability. For each row, all its revised versions share the original peak response curve. Consequently every expected utility based on that curve, every chance constraint on those peaks, and every comparison of fixed schedules with given costs are unchanged. Variation in ramp rates, totals, other losses, or decisions based on the revised readings remains possible.

## Verification and scope

[verify.py](verify.py) checks exhaustive assignments, CDF identities, trajectories with ties, capped windows, random schedules and coordinate descent. [budgeted.py](budgeted.py) and [check_budget.py](check_budget.py) check the finite-energy version. [windows.py](windows.py) compares a two-hour reduction at 20% and a four-hour reduction at 10% at every possible start. Its deterministic tie rule gives precedence to the first option and then the earliest start. Each protected outcome is checked member by member. A mixture is evaluated from its complete discrete CDF, without resampling.

The claim is about compatibility with an existing forecast. An original forecast can be wrong. If correcting its peak is also a goal, freezing it can prevent an improvement. The argument does not estimate a causal effect of a battery, simulate an equipment controller or model behavioural responses.
