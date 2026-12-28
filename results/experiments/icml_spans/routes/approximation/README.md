# Approximate forecasts for peak reduction

This is a technical note on the sampling theorem in the ICML appendix. All claims concern one forecast origin and one conditional profile law. No model is fitted here.

**The inverse square rate describes the number of independent observations. It also gives a lower bound for a forecast made of expectations of fixed features, when enough actions are available. It cannot describe the minimum size of an adaptive forecast in general.** An adaptive forecast can approximate every expected reduction with fewer coordinates, even if the encoder and decoder must be continuous.

## Setting and claims

Let $D>0$ denote maximum capacity, $T$ the number of periods, $1\le H<T$ the maximum duration and $N=TH-H(H-1)/2$. For a profile $Y$, write $M=\max_t Y_t$ and $G_W=M-\max_{t\notin W} Y_t$. We normalise all values, costs and regret by $D$. Write $v(W,d)=\mathbb E[\min(d,G_W)]/D$. Choose $S$ uniformly on $(0,D]$ independently of $Y$. Let $L,R$ be the first and last indices with $Y_t>M-S$. As in Theorem B.2,

$$
v([i,j],d)=\Pr(T+1-L\le T+1-i,\ R\le j,\ S/D\le d/D).
$$

On a grid $0=d_0<\cdots<d_B=D$ the third coordinate can be the index of the band that contains $S$. We require uniform absolute error at most $\varepsilon$ for the values. The same orders apply to regret for all action costs and free abstention, subject to the distinctions below.

| Information or representation | Lower bound | Upper bound |
|---|---|---|
| Independent profiles needed to attain expected regret $\varepsilon$ | $\Omega(\varepsilon^{-2})$ | $O(\varepsilon^{-2})$, Theorem B.2 |
| Real coordinates affine under mixtures, arbitrary decoder | $\Omega(\min\{N,\varepsilon^{-2}\})$ up to an additive constant | $\min\{BN,O(\varepsilon^{-2}\log^7(2TB))\}$ on a grid |
| Continuous real coordinates, possibly nonlinear | $\Omega(\min\{N,\varepsilon^{-1}\})$ | $O(\varepsilon^{-1}\log^4(2/\varepsilon))$ |
| Nonnegative weighted triples used directly to compute probabilities | $\Omega(\varepsilon^{-1}\log(1/\varepsilon))$ for sufficiently large $T,H,B$ | $O(\varepsilon^{-1}\log^{5/2}(2/\varepsilon))$, even with equal weights |

The lower bounds are worst case over profile laws. They need no assumptions on a training procedure. No row implies a lower bound on the number of neural network parameters. The bounds in the last three rows need not be tight in the logarithms or in all regimes of $B,N$. In particular, without a ceiling on $T$ the affine representation does not admit a dimension bound in terms of $\varepsilon$ alone.

### Sample size and representation size

A two-point experiment gives the sample lower bound when the cost can isolate a single action. Choose a flat zero profile or a profile with one isolated peak of height $D$, so the normalised payoff for that action is Bernoulli. Set its cost to $1/2$. For $n$ independent profiles compare probabilities $1/2\pm 1/(8\sqrt n)$. The KL divergence between the two sample laws is at most $1/6$, by $\log(1+x)\le x$. Pinsker's inequality bounds total variation by $1/\sqrt{12}$. With equal prior weights the average probability of a wrong choice is at least $(1-1/\sqrt{12})/2$, and each mistake costs $1/(8\sqrt n)$. This gives the inverse square sample requirement at fixed forecast information. It places no restriction on the size of a stored forecast calculated from a known distribution.

### Why changing costs matter

A decoder with uniform value error $\delta$ attains regret at most $2\delta$ by maximising predicted value less known cost. Conversely, if two laws have the same encoded forecast and differ by $\Delta$ in one value, set the cost of that action halfway between the two values and set all other costs above one. A deterministic decoder has regret at least $\Delta/2$ for one law. A randomised decoder has worst expected regret at least $\Delta/4$. Thus on each fibre of a deterministic encoder with all-cost regret $\varepsilon$, the coordinatewise midpoint of the value ranges recovers every value to $\varepsilon$ for deterministic decisions, or $2\varepsilon$ for randomised decisions. The decoder need not be continuous for this implication.

For a forecast that directly maximises estimated values minus costs, a stronger identity holds. Write $e_a=\hat v_a-v_a$, with $e_0=0$ for abstention. The supremum over nonnegative costs of the regret is $\max_a e_a-\min_a e_a$ when $\hat v_a\in[0,1]$. Comparing the estimated payoffs of the chosen and optimal actions gives the upper bound. For the reverse bound, if the largest error is positive, set the corresponding cost just below its estimate. Set all other costs to their estimates. If the largest error is zero, set all costs just above their estimates so that the rule abstains. Let the perturbation tend to zero. This also transfers the weighted triple lower bound to rules that use the triple scores directly. A single fixed menu without future changes in cost can instead be served by its best action index alone if discontinuity is permitted.

## Affine forecasts require many coordinates

Consider $N$ deterministic profiles, one for each ordinary interval $u$, equal to $D$ on $u$ and zero elsewhere. Under mixture weights $p$, the value at capacity $D$ is $\sum_{u\subseteq W}p_u$. The four-term difference over endpoints in the exact representation theorem recovers each $p_u$. Therefore an estimate of all values to $\varepsilon$ recovers every mass to $\eta=4\varepsilon$. This restriction already uses a single positive capacity.

Suppose a $k$-coordinate forecast is affine in $p$. On the simplex it is $Ap$ for a fixed matrix $A$, since an intercept is absorbed into each column. Append a row of ones to form $C$. For nonzero $z\in\ker C$, the positive and negative parts each have total mass $\|z\|_1/2$. After normalisation they yield two probability laws with equal forecasts. Their masses differ coordinatewise by at most $2\eta$, so $\|z\|_\infty\le\eta\|z\|_1$.

For each coordinate $i$, extend the functional $z\mapsto z_i$ on $\ker C$ to the whole space with the same $\ell_1$ operator norm, by Hahn–Banach. Its coefficient vector $w_i$ satisfies $\|w_i\|_\infty\le\eta$ and $e_i-w_i$ belongs to the row space of $C$, where $e_i$ is the $i$th standard basis vector. Stack those differences as the rows of $Q$. Since $|\operatorname{tr} Q|\le \sqrt{\operatorname{rank}Q}\|Q\|_F$, for $\eta<1$ we obtain

$$
 k+1\ \ge\ \operatorname{rank}Q\ \ge\
 \frac{N(1-\eta)^2}{(1+\eta)^2+(N-1)\eta^2}.
$$

This proves the stated order for $\eta\le1/4$. It allows a nonlinear decoder. For fixed $\eta<1/2$, the rows of $Q$ have norm at most $1+\eta$ in $\ell_\infty$ and mutual distances at least $1-2\eta$. Packing disjoint balls of radius $(1-2\eta)/2$ around them in their common subspace gives $N\le[1+2(1+\eta)/(1-2\eta)]^{k+1}$. This explains why $T$ cannot disappear from the affine upper bound.

For an upper bound, partition each of the three coordinate axes into dyadic intervals after padding to powers of two. Use one feature per dyadic box. A point activates all boxes that contain it. A query activates a disjoint dyadic decomposition of its lower orthant. The inner product is the exact indicator. Each vector has squared norm at most
$K=(1+\lceil\log_2 T\rceil)^2(1+\lceil\log_2 B\rceil)$.
Apply a [Johnson–Lindenstrauss projection](https://doi.org/10.1002/rsa.10073) to all sums and differences of point and query vectors, together with the origin. There are polynomially many in $TB$. Relative squared norm error $\varepsilon/K$ gives additive inner product error at most $\varepsilon$ by polarisation. Fix one such projection of dimension $O(K^2\varepsilon^{-2}\log(2TB))$. The forecast reports the expectation of the projected point vector. Taking its inner product with each projected query gives the bound.

## Continuous nonlinear forecasts can be smaller

For the lower bound choose $m\le N$ ordinary intervals and a constant profile, which always gives overflow. Suppose there are fewer than $m$ continuous coordinates on this mixture simplex. The [topological Radon theorem](https://doi.org/10.1007/s00454-009-9153-7) gives two disjointly supported probability laws with identical forecasts. Equivalently, on the sphere $\sum z_i=0,\ \|z\|_1=2$ in $m+1$ coordinates, apply Borsuk–Ulam to the forecast at the positive part of $z$. Its antipode gives the negative part. At least one of the two laws gives no mass to overflow, so one ordinary mass differs by at least $1/m$. Four-term inversion forces a value difference of at least $1/(4m)$. Thus $m$ coordinates are necessary when $\varepsilon<1/(8m)$.

Here is an explicit continuous upper bound. Continuity means continuity in the mixture weights on every finite support, as in the exact theorem. Write $A_1=T+1-L$, $A_2=R$, $Z=S/D$. For a finite integer-valued variable $A$, use the following $q$ continuous summaries of its law. With quantile function $F_A^{-1}$, report

$$
 Q_j=q\int_{(j-1)/q}^{j/q}F_A^{-1}(u)\,du,\qquad 1\le j\le q.
$$

These integrals are continuous because they are sums of interval overlap lengths times fixed integers. The mean of $\operatorname{clip}(a+1-Q_j,0,1)$ estimates $\Pr(A\le a)$ to $1/q$. Only the bin that straddles the probability cut can contribute error. Differencing two such estimates approximates the probability of any integer interval to $2/q$.

1. Choose $m$ to be the smallest power of two at least $10/\varepsilon$. Encode both endpoint marginals using $q=m$. For each endpoint replace its realised value by a uniform rank $U_i$ on $(F_i(A_i^-),F_i(A_i)]$ with independent auxiliary random variables. The ranks are marginally uniform. An endpoint query $A_i\le a$ is equivalent almost surely to $U_i\le F_i(a)$. The joint CDF of $(U_1,U_2,Z)$ is 1-Lipschitz in the sum of absolute changes in thresholds because each marginal is uniform.
2. Partition each rank axis into $m$ bins. At each pair of dyadic levels, label the two containing cells by indices $i,j$ starting at zero. Let $J$ be the number of second-axis cells at that level. Encode the integer $m(iJ+j)+\lceil m Z\rceil$ with the quantile summaries above. There are $K=(1+\log_2 m)^2$ level pairs. Use $q=\lceil4K/\varepsilon\rceil$ per pair. The cell probabilities vary continuously with mixture weights. For positive marginal atoms the rank overlaps are continuous, and any vanishing atom contributes at most its probability. Within each profile the probability of each endpoint pair and level bin is fixed before mixing.
3. At any grid corner with spacing $1/m$, decompose the first two prefixes into dyadic cells. At most $K$ product cells are needed. For each the third prefix is a single interval of the corresponding integer codes. The sum has error at most $2K/q$. Interpolate the corner estimates trilinearly, using the two estimated endpoint CDFs and the exact capacity fraction. Interpolation of the true CDF adds at most $3/m$, and the two marginal errors add at most $2/m$. Thus the total is at most $\varepsilon$.

The encoder uses $2m+Kq=O(\varepsilon^{-1}\log^4(2/\varepsilon))$ continuous coordinates. The decoder is continuous for each query. This is an existence argument with large constants. A finite version can round each reported quantile mean to the nearest integer, which preserves the same error argument for bins wholly on one side of each cut. Rounding sacrifices continuity.

## How many triples suffice

The proof of Theorem B.2 bounds the expected uniform error of the empirical triples before it integrates out $S$ for each profile. Hence there exists an equally weighted set of $O(\varepsilon^{-2})$ triples with the desired accuracy. This step uses the proof, since a bound for profiles alone would not give the reverse implication.

A sharper bound follows from [Aistleitner, Bilyk and Nikolov, Theorem 1 and Proposition 2](https://www-users.cse.umn.edu/~dbilyk/papers/Tusnady-ABN.pdf) and the [box discrepancy bound of Nikolov](https://arxiv.org/abs/1701.05532). Start with an equally weighted representative multiset of $2^r n$ actual triples whose error is at most $1/n$, which exists for large enough $r$. For $s$ current points the three-dimensional box colouring bound gives absolute signed count at most $C\log^{5/2}(2s)$ on every lower orthant. Equal coordinates can first be given distinct ranks because the old prefixes remain prefixes. Balance the two colours exactly by flipping at most half the full-set imbalance. This at most doubles the bound. Keeping one colour changes the normalised mass of every orthant by $O(\log^{5/2}(2s)/s)$. The sum of the errors over successive halvings down to $n$ is $O(\log^{5/2}(2n)/n)$. Every retained triple is from the original support. This approximation need not correspond to a coherent joint law of nested trajectories or have an exactly uniform level marginal.

For the converse, choose $T>H\ge 2m$, equal capacity bands and a flat peak of height $D$ on $[L,R]$, zero elsewhere. Draw $L$ uniformly on $1,\ldots,m$ and $R$ independently on $m+1,\ldots,2m$. Then

$$
 v([m+1-a,m+b],cD/B)=(a/m)(b/m)(c/B)
$$

for $0\le a,b\le m$ and $0\le c\le B$, with an empty query assigned zero. Express each candidate triple as $((m+1-L)/m,(R-m)/m,S/D)$. Even if some coordinates lie outside the unit cube, the weighted orthant counts agree with the forecast at all these grid corners. Monotonicity for nonnegative weights extends the grid error bound to $\varepsilon+2/m+1/B$ on the whole cube.

For completeness, [Roth's orthogonal function argument](https://www-users.cse.umn.edu/~dbilyk/papers/bilyk-chapter1024.pdf) gives a lower bound $c_0\log(2n)/n$ even with arbitrary atom weights. Choose $r=\lceil\log_2(2n)\rceil$. For each triple of nonnegative dyadic depths summing to $r$, at least half the $2^r$ boxes have no atom in their interior. On each empty box of volume $V=2^{-r}$ the coefficient of the weighted CDF against its $L^2$-normalised tensor Haar function is zero, because each atom contributes a constant in at least one coordinate. The absolute coefficient of $xyz$ is $V^{3/2}/64$ by direct integration. All such Haar functions are orthonormal. Summing squared coefficients over at least $2^{r-1}\binom{r+2}{2}$ empty boxes and taking a square root proves the claim. With $m,B\ge1/\varepsilon$ this implies the lower bound in the table.

### Words and bits

On the finite grid, an ordinary interval index or overflow and a band index cost at most $\lceil\log_2(N+1)\rceil+\lceil\log_2 B\rceil$ bits per equal-weight triple. For an arbitrary encoder, choose a uniform mixture on any $k$ distinct ordinary intervals. Different choices differ by $1/k$ in one ordinary mass and hence by at least $1/(4k)$ in a value. If $\varepsilon<1/(8k)$, distinct messages are necessary. This costs at least $\log_2\binom Nk$ bits, even for deterministic all-cost decisions. An unlimited-precision real coordinate with no continuity requirement could encode a whole finite vector by digit interleaving. A bound on the number of coordinates alone therefore needs a stated encoding class.

## A practical exact representation for a finite forecast ensemble

For any given profile, successive distinct ordinary spans form a chain, and each strict change increases its length. There are at most $H$ such spans. Store each as $(L_j,R_j,s_j)$ with upper level $s_j$ and lower level $s_{j-1}$, initially zero. Its contribution to the realised reduction for $(W,d)$ is
$\mathbf 1\{[L_j,R_j]\subseteq W\}\max(0,\min(d,s_j)-s_{j-1})$.
Sum these terms and average over trajectories. With $p$ equal-weight trajectories there are at most $pH$ triples plus trajectory boundaries. This works at every capacity, including those outside the original grid up to $D$.

**Exact dimension for a finite ensemble.** Fix $p$ equally weighted, indexed trajectories. Here continuity is in the readings of the trajectories, a separate assumption from continuity in mixture weights. Write $k$ for the minimum number of continuous real coordinates for exact values on the capacity grid. Then

$$
L_*=\sum_{j=1}^H \min\{p,B(T-j+1)\}
\ \le\ k\ \le\
\sum_{j=1}^H \min\{2p,B(T-j+1)\}\ \le\ 2L_*.
$$

Consequently $k=\Theta(\min\{pH,BN\})$. Indeed $L_*\ge \min(p,BT)N/T$ and $N/T\ge H/2$. For all continuous capacities the corresponding bounds are $pH$ and $2pH$, by restricting to a grid with $B\ge p$ for the lower bound. The same dimension bounds hold for exact decisions for all action costs with abstention.

For the lower bound, assign the first $\min(p,TB)$ trajectories distinct pairs $(a,b)$ in lexicographic order, with start $a=1,\ldots,T$ and band $b=1,\ldots,B$. Use constant profiles for any remaining trajectories. For each assigned pair let $J_a=\min(H,T-a+1)$ and choose $J_a$ free gaps

$$
d_{b-1}<g_1<\cdots<g_{J_a}<d_b.
$$

Set the peak at $a$ to $D$. For $1\le j<J_a$ set the reading at $a+j$ to $D-g_j$. Put the last reading $D-g_{J_a}$ at $a+J_a$ if that index is within the horizon, and otherwise at index one. In the latter case $a>1$ because $H<T$. All other readings are zero. The ordinary spans are $[a,a+j-1]$ for $j=1,\ldots,J_a$, followed by overflow. The last extra reading creates length $H+1$ or the full horizon, respectively.

From the exact values, take the difference between adjacent capacity levels and use four-term inversion. Multiplying by $pD$ recovers the total dwell length of each ordinary interval in each band, summed over all trajectories. For the interval $[a,a]$ in band $b$, subtract a full band width for each trajectory with the same start and a later band. The remainder is $g_1-d_{b-1}$. For $j\ge2$ the interval $[a,a+j-1]$ in this band receives only $g_j-g_{j-1}$ from the assigned trajectory. Different starts never share an ordinary interval. Thus every gap is recovered. For each $j$ the number of assigned starts and bands with $J_a\ge j$ is $\min(p,B(T-j+1))$. All the gaps together vary over a nonempty open set in $L_*$ dimensions. Invariance of domain proves the lower bound.

For the upper bound, for each length $j$ choose the smaller of two representations. The first is the aggregate dwell length of each interval in each band, which takes $B(T-j+1)$ coordinates. The second reports two numbers per trajectory. If $w_{a,j}$ is the total dwell length of interval $[a,a+j-1]$ in that trajectory, report $\sum_a w_{a,j}$ and $\sum_a a w_{a,j}$. Every dwell length is continuous by four-term inversion of the realised values, even when ties occur. At most one interval of a given length has positive dwell length because the spans are nested, so its start and duration can be recovered. The lengths for which this second representation is cheaper form a prefix. Across that prefix one recovers each start level by summing the earlier dwell lengths of that trajectory. This suffices to split each duration between the capacity bands. For the remaining lengths the needed aggregate durations have already been stored. For continuous capacities, use the second representation at every length.

## Synthetic checks

Run `python check_ensemble.py --exhaustive` to compare both finite ensemble constructions with direct peak reductions. All 561 combinations of horizon, duration, grid and ensemble size passed with absolute tolerance $10^{-11}$. A separate check passed for all 54,135 combinations of profiles with readings in $\{0,0.5,2\}$, horizons from two to seven, admissible duration limits and three maximum capacities, at tolerance $10^{-14}$.

Run `python demo.py` with NumPy and SciPy. With $T=288$, $H=72$ and $B=20$ there are 18,180 windows and 363,600 values. The script reconstituted all values from 689 breakpoints for 28 artificial trajectories, including ties and overflow. The maximum absolute difference was $9.52\times10^{-17}$ in units of $D$ ([chains.csv](chains.csv)).

For the independent endpoint law above, 1,024 random triples gave mean maximum error 0.03944, complete random profiles gave 0.03403 and scrambled Sobol triples gave 0.00524 across 64 repetitions ([cube.csv](cube.csv)). In this example the product law is known exactly and its values can be computed without any sampling. The comparison isolates integration error. It establishes no forecast accuracy advantage over direct prediction. An arbitrary dependent forecast law need not preserve the discrepancy of Sobol points under an inverse transformation.
