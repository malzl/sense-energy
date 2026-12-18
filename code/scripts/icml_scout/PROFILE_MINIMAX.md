# When does matching a pre-event profile improve a first-event forecast?

Research note, 18 December 2026. This is a model for a controlled follow-up to the [event transfer pilot](EVENT_TRANSFER.md). The pilot used changing groups of nearest neighbours and a frozen forecaster. The results here concern empirical distributions in fixed profile groups.

**Main claim.** Compare using only donors with the profile of the target against pooling all profiles. Matching wins exactly when the squared separation of the population distributions exceeds the sampling variance of their estimated contrasts. Even with infinitely many units, too few independent dates can reverse the ranking. The relevant date variation is variation in *differences between profiles*.

## Experiment and loss

* Form a finite set of groups $g$ using ordinary pre-event observations. Fix the grouping rule and the target group probabilities $p_g>0$ in advance, with $\sum_g p_g=1$. The target group is observed. No local outcome from an event is available.
* Observe $m$ units per group on the same $D$ completed event dates. Pair the units across groups by a fixed indexing chosen independently of outcomes. Thus row $i$ contains one unit per group. Let $Y_{gie}$ be a vector of $L$ readings, each in $[0,1]$. The same bounds scale by the width of any fixed bounded interval.
* Assume $Y_{gie}=f_g(S_i,T_e,E_{ie})$, where the rows $S_i$, dates $T_e$, and cell variables $E_{ie}$ are three mutually independent collections, each i.i.d. within its collection. In the independent-unit model, $S_i$ and $E_{ie}$ each have independent components across groups, and $f_g$ uses only component $g$ of each plus the shared $T_e$. We also consider the extension in which the units in a row share a latent variable. The functions can be nonlinear and the readings within a day can be arbitrarily dependent.
* Draw the target group according to $p$, independently of the training panel. The target unit, date and cell variables are fresh draws. Only the group and donor panel inform the forecast. This models prediction at both a new unit and a new date. Date features that predict the new shock, time trends and changes in profile membership require separate treatment.

Use the mean marginal CRPS across the $L$ horizons, with smaller scores better. For a vector of functions $x$ indexed by group and horizon, write

$$
\|x\|^2=\sum_g p_g\frac1L\sum_{\ell=1}^L\int_0^1 x_{g\ell}(t)^2\,dt,
\qquad (Px)_g=\sum_h p_h x_h,\qquad C=I-P.
$$

Here $P$ projects onto functions common to all groups. Define $X_{ie,g\ell}(t)=\mathbf 1\{Y_{gie,\ell}\le t\}$, $F=\mathbb E X_{ie}$ and $\widehat F=(mD)^{-1}\sum_{i,e}X_{ie}$. For CDF forecasts $Q$ supported on $[0,1]$, independence of the target and the squared-error definition of CRPS give

$$
\mathcal R(Q)-\mathcal R(F)=\mathbb E\|Q-F\|^2 .
$$

The risk averages over the donor panel and target. Clipping any forecast distribution to the outcome interval cannot increase CRPS. Averaging the marginal scores does not evaluate the joint distribution of a trajectory.

## Exact gain and the date threshold

Write $H_{ie}=CX_{ie}$, $\Delta=CF$, $\bar H=C\widehat F$, $B=\|\Delta\|^2$ and $V=\mathbb E\|\bar H-\Delta\|^2$. The prediction for each group is the corresponding component of

$$
Q_w=P\widehat F+w\bar H=(1-w)P\widehat F+w\widehat F,\qquad 0\le w\le1 .
$$

Thus $Q_0$ pools with target weights, $Q_1$ matches the group, and intermediate weights give valid CDFs. Even for a weight chosen from the panel, orthogonality gives a pointwise identity

$$
\|Q_w-F\|^2=\|P(\widehat F-F)\|^2+\|w\bar H-\Delta\|^2.
$$

For **fixed** $w$ the expected second term is $(1-w)^2 B+w^2 V$. Consequently

$$
\mathcal R(Q_0)-\mathcal R(Q_w)=2wB-w^2(B+V),\qquad
w_*=\frac{B}{B+V},\qquad
\mathcal R(Q_1)-\mathcal R(Q_{w_*})=\frac{V^2}{B+V}.
$$

If $B+V=0$ all weights tie and we take $w_*=0$ and zero regret. The oracle selects a single weight knowing the law before observing the panel. It does not choose a different weight in hindsight for each target.

To evaluate $V$, decompose the *centered indicators*

$$
H_{ie}=\Delta+a_i+b_e+r_{ie},\qquad
a_i=\mathbb E[H_{ie}\mid S_i]-\Delta,\qquad
b_e=\mathbb E[H_{ie}\mid T_e]-\Delta .
$$

Let $U,J,W$ be the expected squared norms of $a_i,b_e,r_{ie}$ respectively. The residual has conditional mean zero given either latent variable. Distinct residuals sharing a row are conditionally independent given that row, and likewise for a shared date. Disjoint cells are independent. These facts give zero cross terms and hence

$$
V=\frac{U}{m}+\frac{J}{D}+\frac{W}{mD},\qquad
U+J+W=\mathbb E\|C(X_{ie}-F)\|^2\le\frac14 .
$$

The inequality uses orthogonal projection and the variance bound for an indicator. A date component common to every group **on the CDF scale** vanishes under $C$. An additive shift in raw readings need not vanish because the groups can have different underlying shapes.

Full matching beats pooling if and only if $B>V$. If $B\le U/m$ it cannot win. Otherwise it wins precisely for

$$
D > \frac{J+W/m}{B-U/m}.
$$

For $B>0$ and arbitrarily many units the limiting threshold is $J/B$. The corresponding experiment should vary the number of independent dates while holding the marginal group distributions fixed. A simple example below produces an exact reversal.

## Estimating the weight from the same donor panel

For $m,D\ge2$ set $A=\|\bar H\|^2$ and

$$
\widehat B=\frac{\sum_{i\ne j,\ e\ne f}\langle H_{ie},H_{jf}\rangle}
 {m(m-1)D(D-1)},\qquad
\widehat w=\operatorname{clip}_{[0,1]}(\widehat B/A).
$$

Set $\widehat w=0$ when $A=0$. Each ordered pair in the sum uses disjoint rows and dates, so $\mathbb E\widehat B=B$ and $\mathbb E A=B+V$. Using different rows on the *same* date instead gives $B+J$ in expectation. Using the same row on different dates gives $B+U$. The mean squared cell norm estimates $B+U+J+W$. Subtracting these moments yields unbiased estimates of the individual components, which can be negative in finite samples. The clipped ratio is data-dependent, so the fixed-weight formula alone does not establish its risk.

For a direct bound, let $s_i=\bar H_{i\cdot}-\bar H$, $t_e=\bar H_{\cdot e}-\bar H$ and $z_{ie}=H_{ie}-\bar H-s_i-t_e$, where a dot denotes averaging. Write $S_s,S_t,S_z$ for the means of their squared norms over $m,D,mD$ terms respectively. Expanding the pair sum gives

$$
A-\widehat B=\frac{S_s}{m-1}+\frac{S_t}{D-1}
             -\frac{S_z}{(m-1)(D-1)} .
$$

Indeed, averaging over a different row multiplies a centered row effect by $-1/(m-1)$. Averaging over a different date contributes $-1/(D-1)$ for a centered date effect. Both factors apply to the doubly centered residual, and the four sample components are orthogonal. This identity avoids enumerating all pairs.

Clipping gives $A(1-\widehat w)^2\le (A-\widehat B)_+\le S_s/(m-1)+S_t/(D-1)$. The expected first term on the right is $(U+W/D)/m$, since row averaging leaves the shared date mean, which cancels on centering, and uncorrelated row deviations of variance $U+W/D$. The second has expectation $(J+W/m)/D$ by exchanging the axes. Their sum is at most $2V$. Applying the triangle inequality in mean square gives

$$
\mathcal R(Q_{\widehat w})-\mathcal R(Q_{w_*})
\le \mathbb E\|\widehat w\bar H-\Delta\|^2
\le (\sqrt V+\sqrt{2V})^2 .
$$

This is a rate guarantee. Full matching already has the smaller worst-case upper bound $V$. An empirical comparison must determine whether estimating the weight improves typical performance.

## Minimax regret

Take two equally likely groups $g\in\{-1,+1\}$. Let $\mathcal P$ contain all the bounded panel laws above with independent unit variables across groups, allowing arbitrary shared date effects. For a class $\mathcal A$ of forecasting rules let

$$
\mathfrak M(\mathcal A)=
\inf_{Q\in\mathcal A}\sup_{\nu\in\mathcal P}
\left[\mathcal R_\nu(Q)-\min_{0\le w\le1}\mathcal R_\nu(Q_w)\right].
$$

The constrained class $\mathcal A_{\rm mix}$ permits one data-dependent weight shared across the groups. The unrestricted class $\mathcal A_{\rm all}$ permits any predictive CDFs given the panel and target group. For $D\ge4,\ m\ge2$,

$$
\max\left\{\frac1{400D},\frac1{800m}\right\}
\le \mathfrak M(\mathcal A_{\rm mix})
\le \frac1{4\min(m,D)} .
$$

The upper bound follows from full matching and the bound on $U+J+W$. The date lower bound applies even to $\mathcal A_{\rm all}$, giving order $1/D$ for all rules when $m\ge D$. The unit lower bound for unrestricted rules needs an extra argument given below. All lower bounds hold against the easier comparator consisting of just the better of pooling and matching. Constants are conservative.

### A two-point calculation

Suppose the data reveal only $n\ge4$ independent signs with mean $\theta$. Let $K$ be any estimator of $\theta$. For at least one of $\theta=0$ and $\theta=2/\sqrt n$,

$$
\frac14\left(\mathbb E_\theta(K-\theta)^2-
       \min\left\{\theta^2,\frac{1-\theta^2}{n}\right\}\right)
\ge\frac1{400n}.
$$

If $\mathbb E_0K^2\ge 0.01/n$, take zero. Otherwise the likelihood ratio against zero is $\Lambda=\prod_j(1+\theta Z_j)$ with $\mathbb E_0\Lambda^2=(1+\theta^2)^n\le\exp(4)$ at the second point. Cauchy–Schwarz gives $\mathbb E_\theta K\le0.1\exp(2)/\sqrt n$. The squared bias is at least $(2-0.1\exp(2))^2/n>1.01/n$, while the sample mean has risk at most $1/n$. This proves the claim.

### Too few dates, even with arbitrarily many units

Let $Z_e$ be the date signs and $Y_{gie}=(1+gZ_e)/2$ for every unit, repeating the outcome across the horizons. The entire training panel reveals just $n=D$ signs. The probability of one for a new unit in group $g$ is $(1+g\theta)/2$. Pooling predicts $1/2$ and matching predicts $(1+g\bar Z)/2$. Their excess risks over the true CDF are $\theta^2/4$ and $(1-\theta^2)/(4D)$ respectively. Matching wins if and only if $\theta^2>1/(D+1)$.

For any forecast let $q_g$ be its exceedance probability averaged over thresholds in $(0,1)$ and over horizons. For binary outcomes, the Jensen inequality bounds the excess CRPS below by the mean squared error of these two probabilities. Decomposing that error into the pooled mean and contrast gives at least $\mathbb E_\theta(K-\theta)^2/4$ for $K=q_+-q_-$. The two-point calculation proves the unrestricted date lower bound.

### Too few units with independent groups

Give each unit its own independent sign $Z_{gi}$ of mean $\theta$ and repeat $Y_{gie}=(1+gZ_{gi})/2$ on every date. There are $n=2m$ signs. The matched contrast equals their grand mean and the pooled contrast is zero. Every rule in $\mathcal A_{\rm mix}$ preserves the empirical pooled probability. Its error in estimating the population pooled probability $1/2$ is thus identical to that of both endpoints and cancels in regret. The contrast loss is exactly $(K-\theta)^2/4$ and the two-point calculation gives $1/(800m)$.

If a shared latent variable within each paired row is allowed, take $Z_{+i}=Z_{-i}=Z_i$. The pooled probability is then exactly $1/2$. Swapping dates and rows in the date proof gives $1/(400m)$ for unrestricted rules when $m\ge4$ under this enlarged model.

### Unrestricted rules with independent groups

An unrestricted rule can improve on the noisy pooled mean in the independent-sign example. To allow for this, introduce an unknown common probability $u$. Put $n=2m\ge6666$. At each fixed $u\in[0,1]$, units are independent Bernoulli draws with probabilities

$$
\pi_g^{(0)}=u,\qquad
\pi_g^{(1)}=u+g\,h(u)/\sqrt n,\qquad h(u)=4u(1-u).
$$

We repeat the draw for each unit on every date. Both alternatives give valid probabilities. Average risks over a uniform prior on $u$ separately for the null and alternative, writing $\mathbb E_0,\mathbb E_1$ for these averages. The prior only averages parameter-specific risks to lower-bound a supremum.

Write $M=(q_++q_-)/2$ and $k=(q_+-q_-)/2$. Under the null the excess CRPS is at least $\mathbb E_0[(M-u)^2+k^2]$. If $s$ successes occur, the posterior mean is $(s+1)/(n+2)$ from the beta posterior, with posterior variance $(s+1)(n-s+1)/[(n+2)^2(n+3)]$. Averaging over the uniform count $s=0,\ldots,n$ gives minimum mean squared error $1/[6(n+2)]$. Empirical pooling has mean squared error $1/(6n)$. Thus if $\mathbb E_0 k^2\ge10^{-4}/n$, average regret against pooling is at least

$$
\frac{10^{-4}}n-\frac1{3n(n+2)}\ge\frac1{20000n}.
$$

Otherwise use the joint likelihood ratio for $u$ and the observations. At each interior $u$ its conditional second moment under the null is

$$
\left(1+\frac{h(u)^2}{n u(1-u)}\right)^n\le\exp(4).
$$

Hence $\mathbb E_1 k\le0.01\exp(2)/\sqrt n$. Since the prior mean of $h$ is $2/3$, the alternative excess risk is at least

$$
\mathbb E_1(k-h(u)/\sqrt n)^2
\ge \frac{(2/3-0.01\exp(2))^2}{n}.
$$

The matched forecast has average excess risk $\mathbb E_1[u(1-u)-h(u)^2/n]/m\le1/(3n)$. The difference exceeds $1/(20000n)$. In either case some fixed $u$ gives at least that much regret against the better endpoint. This proves an unrestricted unit lower bound $1/(40000m)$ for $m\ge3333$. The large cutoff simplifies the constants. Together with the date bound it gives asymptotic order $1/\min(m,D)$ even with independent groups.

## Choosing a fixed number of cells from a finite donor panel

This comparison holds the donor pool fixed and changes how examples are grouped. It differs from deciding whether to restrict the pool to the profile of the target. Condition on the realised donor trajectories $x_a$ and any target trajectory $y$. Index the $N$ cells by $a$. Set $d(x,z)=L^{-1}\sum_\ell |x_\ell-z_\ell|$. The following identities require finite readings, with no distributional assumptions or unit-interval restriction.

### Arbitrary designs and a uniform baseline

A design draws a set $S$ of $k$ distinct cells, $1\le k\le N$. Let $\pi_a$ and $\pi_{ab}$ be the inclusion probabilities for one cell and for a pair. With equal probability $1/k$ on each selected trajectory, the expected mean marginal CRPS is

$$
R_\pi(y)=\frac1k\sum_a\pi_a d(x_a,y)
       -\frac1{k^2}\sum_{a<b}\pi_{ab}d(x_a,x_b).
$$

This follows by expanding the empirical score as the mean distance to the observation minus half the mean distance of two independent draws from the forecast, including possible ties. The pair sum here is unordered. For a uniform sample without replacement, $\pi_a^0=k/N$ and $\pi_{ab}^0=k(k-1)/[N(N-1)]$ when $N>1$.

More generally two designs with identical first-order inclusion probabilities have the same expected CDF. Their **absolute expected score difference is independent of the target outcome**. In particular, if $\pi_a=k/N$ for every cell and $k\ge2$, write $d_\pi$ for the expected mean distance over unordered pairs in the sample and $d_0$ for the mean over all distinct donor pairs. Then

$$
R_0(y)-R_\pi(y)
=\frac1{k^2}\sum_{a<b}(\pi_{ab}-\pi_{ab}^0)d(x_a,x_b)
=\frac{k-1}{2k}(d_\pi-d_0).
$$

Positive gain means lower CRPS for the proposed design. For $k=1$ all equal-marginal designs tie. If $R_{\rm full}$ uses all cells, $R_0-R_{\rm full}=(N-k)d_0/(2kN)$ for $N>1$. In fact $R_\pi-R_{\rm full}$ is the expected squared CDF distance to the full empirical forecast for every uniform-marginal design, by expansion around its mean. A lower score at fixed $k$ can therefore reflect more accurate approximation of the same donor distribution even when that distribution poorly predicts the target.

### Balancing units and dates

Suppose the finite pool is a complete $m$-by-$D$ grid with $m,D\ge2$. Call the mean pair distances $d_r$ for the same unit on different dates, $d_c$ for different units on the same date and $d_b$ for pairs differing on both axes. Counts of neighbours of each cell give

$$
d_0=\alpha_0 d_r+\beta_0 d_c+(1-\alpha_0-\beta_0)d_b,\qquad
\alpha_0=\frac{D-1}{mD-1},\qquad \beta_0=\frac{m-1}{mD-1}.
$$

Take any fixed pattern of $k\ge2$ cells and independently permute its row and date labels uniformly. This gives uniform cell marginals. If the pattern occupies $n_i$ cells in row $i$ and $l_e$ on date $e$, the probabilities that a random distinct pair shares a row or date are

$$
\alpha=\frac{\sum_i n_i(n_i-1)}{k(k-1)},\qquad
\beta=\frac{\sum_e l_e(l_e-1)}{k(k-1)}.
$$

Relabeling makes each pair uniform within its relation. Substituting these fractions into the distance formula gives

$$
R_0-R_\pi=\frac{k-1}{2k}
\left[(\alpha_0-\alpha)(d_b-d_r)+(\beta_0-\beta)(d_b-d_c)\right].
$$

For random patterns independent of the relabeling, use the expected fractions. A uniformly chosen rectangle of $u$ rows and $v$ dates has $k=uv$, $\alpha=(v-1)/(k-1)$ and $\beta=(u-1)/(k-1)$.

To balance both axes, choose row totals differing by at most one, and likewise for date totals. Such a set exists for all $k\le mD$. Allocate each successive row its prescribed number of slots from a single cyclic list of dates, continuing where the preceding row ended. No row needs more than $D$ slots. Randomly relabel both axes as above. Moving one count from a larger total to a smaller one whenever the difference exceeds one strictly reduces the sum of squared counts. Thus this pattern simultaneously minimises $\alpha$ and $\beta$ among all sets, making both coefficients $\alpha_0-\alpha,\beta_0-\beta$ nonnegative.

If $k\le\min(m,D)$, each selected unit and date occurs once, so $\alpha=\beta=0$. On a $k$-by-$k$ grid the gain simplifies to

$$
R_0-R_{\rm balanced}=\frac{k-1}{2k(k+1)}(2d_b-d_r-d_c).
$$

The sign depends on the panel. In the binary grid with rows $(0,1)$ and $(1,0)$, $d_r=d_c=1$ and $d_b=0$. For $k=2$ balancing **raises** expected CRPS by $1/6$ for every target. In contrast, if both $d_b-d_r$ and $d_b-d_c$ are nonnegative, balancing minimises the expected score among uniformly relabeled patterns. On an incomplete grid, or with a design that favours particular pairs within a relation, use the inclusion-probability formula directly.

Under the earlier crossed model within one fixed group, the two differences are nonnegative **in population expectation**. For this calculation apply the unit and date projections to the raw CDF indicators within that group, before any centering across profiles. Denote the expected squared norms of these projections by $U_x,J_x$. The squared distance of two indicator functions integrated over thresholds equals the absolute difference in readings. A shared unit contributes covariance $U_x$ and a shared date contributes $J_x$, so $\mathbb E(d_b-d_r)=2U_x$ and $\mathbb E(d_b-d_c)=2J_x$. Reducing repeated rows or dates gives strictly positive expected gain if at least one reduced fraction has a positive corresponding variance component. Either sign can occur on an observed grid.

### Repartitioning examples and nonlinear forecasts

In [the layout experiment](profile_layout.py), each partition uses all $k^2$ cells once across $k$ groups of size $k$. Averaging the empirical scores across groups gives inclusion probabilities $1/k$ for a uniformly chosen group, even conditional on the realised partition. The target term cancels exactly between partitions. For that realised comparison use the **observed** mean within-group distances for each partition. The displayed square-grid formula averages over random row and date labels and a uniform random partition for the baseline. A single random partition need not attain that expectation. Pooling the empirical CDFs first gives exactly the same full-grid forecast in every layout.

For arbitrary forecast CDFs $Q_j$ from the $k$ groups and their mean $\bar Q$, expansion gives

$$
\frac1k\sum_j \operatorname{CRPS}(Q_j,y)
=\operatorname{CRPS}(\bar Q,y)+\frac1k\sum_j\|Q_j-\bar Q\|^2 .
$$

The norm here averages over horizons and integrates over all thresholds. Chronos processes each group jointly, so a change of layout can change $\bar Q$ despite identical donor counts. Its mean individual score and the score of its combined forecast measure different quantities. Only the dispersion term is automatically independent of the outcome for fixed forecasts. The empirical cancellation also need not hold for different donor marginals, unequal weights that change the mean CDF, or group-specific transformations. It applies to absolute score differences for a given pool and scale. Percentage gains can depend on the target through their denominator, and different target histories can change the eligible pool.

## Interpretation and prior work

The squared-CDF risk identity and distributional nearest-neighbour estimation are established in [Pic et al.](https://arxiv.org/abs/2205.04360). The structure of relative error and reliability coefficients has a classical counterpart in [generalizability theory](https://doi.org/10.1111/bmsp.70026). [Gao and Owen](https://arxiv.org/abs/1602.00346) study crossed variance components and shrinkage, and [Le Minh et al.](https://arxiv.org/abs/2308.14518) develop projections for statistics of row-column exchangeable data. [Prior work on partially exchangeable ensembles](https://doi.org/10.1080/16000870.2019.1697165) derives optimal CRPS weights. The likelihood-ratio proof uses the [Brown–Low constrained risk argument](https://doi.org/10.1214/aos/1032181166).

The candidate contribution is applying these ideas to a specific decision for a first event, with a threshold, a donor-only estimator and matching regret rates against an oracle that can choose to ignore profiles. Establishing priority would require a wider search. A useful empirical test would estimate the threshold on past donors and compare predicted and observed ranking reversals on disjoint units and dates. The minimax model requires balanced complete panels and independent dates. The pilot has few distinct holidays, missing cells and potentially dependent units within trusts or road networks. The theorem gives neither a guarantee for that design nor identification of a causal intervention effect.
