# More than two forecast times and uncertainty over random assignments

## Which rankings are identifiable?

Group dates by site and weekday into blocks of $K$. Within each block randomly assign the $K$ tasks without replacement. Keep data preparation and optimisation randomness independent of the permutations. Fit once and score every task on each date. Let $M_{ab}$ be the mean loss of task $b$ on dates assigned to task $a$. Tasks can share parameters throughout. A random permutation within each block suffices. A Latin square can additionally balance assignment over positions, but the independent units for inference then become whole randomised squares. Rotating assignments across training passes changes which exposure the comparison measures.

For a vector $w$ of nonnegative evaluation shares with sum one, the mean loss for $b$ is $L_b(w)=\sum_a w_aM_{ab}$. The set of shares that favour $b$ consists of the intersection of the simplex with the half spaces $w^\top(M_{\cdot b}-M_{\cdot c})\le0$ for every $c$. If only rows $a$ and $d$ exchange weight $\delta$ from $d$ to $a$, the difference $L_b-L_c$ changes by

$$
\delta(M_{ab}-M_{ac}-M_{db}+M_{dc}).
$$

This removes any row or column offset. The full response of rankings to reweighting is therefore determined by the rankings and margins at equal shares together with the doubly centred matrix $HMH$, where $H=I-\mathbf 1\mathbf 1^\top/K$. For $K=2$, $a=b=A$ and $d=c=B$, this is $-2\delta g$ in Section 3.2. With positive denominators the percentage gain from switching from $b$ to $c$ is $100[1-L_c(w)/L_b(w)]$. This last expression needs the original score levels.

If $A$ denotes the mean diagonal loss and $O$ the mean off-diagonal loss, the improvement over independent uniform reassignment at evaluation is exactly $(K-1)(O-A)/K$. Conditional on a fitted model, a new uniform permutation within each block has expected loss equal to the grand mean. Subtract the diagonal mean to obtain the identity. Under the sharp null that assignments cannot affect any scores, within-block permutations also give an exact test of any fixed statistic, including a measure of how the preference varies with distance. Such a test cannot establish absolute accuracy on new dates.

To assess the effect of deleting the training date, replace $M$ by $R$, the mean score after deletion minus the original mean score in each cell. The [pilot](README.md) applies this definition. Its diagonal advantage compares the mean diagonal of $R$ with the other entries of $R$. This removes changes of score that would persist if the date were withheld. The effect of reassigning an example may differ from that of deleting it.

Changing actual training shares can alter every cell. As a counterexample, take two training algorithms that produce exactly the same predictions whenever shares are equal. Away from equality one can switch to a different constant prediction for one task, with arbitrary loss for that task. No observation under balance distinguishes these algorithms. Conversely, if absolute changes in each cell are bounded by $\epsilon_{ab}(w)$ after refitting, a predicted margin larger than $\sum_a w_a[\epsilon_{ab}(w)+\epsilon_{ac}(w)]$ in absolute value retains its sign. This is a sufficient condition and requires evidence independent of the balanced fit.

## Variance of the observed preference

We use the convention of Appendix A.1 of the ICML draft. Conditional on the panels, initial parameters and optimiser random numbers, the signs $Z_i$ of the $n$ pairs are independent fair draws. The contrast is $D_i$, the advantage of the early forecast on the first date minus that on the second date, divided by two. The observed preference $g=n^{-1}\sum_iZ_iD_i$ is known once the model has been fitted. The target for an interval is the expectation $\mu_g$ over new random assignments. This is a different estimand from a mean over new sites or dates.

Write $Z^{(j)}$ for the signs with sign $j$ reversed. Suppose the following bounds hold deterministically over assignments.

- At the changed pair, $|D_j(Z)+D_j(Z^{(j)})|\le 2A_j$.
- At each other pair, $|D_i(Z)-D_i(Z^{(j)})|\le b_{ij}$ for $i\ne j$.

Write $c_j=(2A_j+\sum_{i\ne j}b_{ij})/n$. The first bound contains a sum because the sign in $Z_jD_j$ reverses. A large preference that reverses with the sign need not increase $A_j$. All other signs are unchanged. By the triangle inequality $|g(Z)-g(Z^{(j)})|\le c_j$. Consequently

$$
\mathrm{Var}_Z(g)\le \tfrac14\sum_j c_j^2,\qquad
\Pr\!\left\{|g-\mu_g|>\sqrt{\tfrac12\log(2/\alpha)\sum_jc_j^2}\right\}\le\alpha .
$$

Reveal signs in sequence. The two possible conditional means after sign $j$ differ by at most $c_j$ when the remaining signs are coupled identically. Each martingale increment has conditional variance at most $c_j^2/4$. Summing the orthogonal increments gives the variance bound. The exponential bound is the [bounded differences inequality](https://web.stanford.edu/class/stats311/lecture-notes.pdf#page=80). A bound on the sum of changes over other pairs can also replace the separate $b_{ij}$ in the triangle inequality.

An important restriction is that if flipping any sign changes every loss on every date by at most $\beta$, then $|D_j(Z)-D_j(Z^{(j)})|\le 2\beta$ and $|\mu_g|\le\beta$ by Appendix A.1. A claim of uniform stability of order $1/n$ even on the changed pair would already exclude a nonvanishing effect. Stability across other pairs allows a large effect at the pair whose assignment changed.

## Simultaneous intervals for the predicted changes

Let $a,b,c,d$ denote $AA,AB,BA,BB$ in Section 3.2. Suppose reversing sign $j$ can change any one of these four means by at most $u_j$. For instance, if all losses lie in an interval of width $M$, the changed pair can change the contribution to a given cell by at most $M/n$. If each other date in pair $i$ changes by at most $\beta_{ij}$ in either task then $u_j=(M+\sum_{i\ne j}\beta_{ij})/n$ suffices. Each pair contributes one date per cell.

By the same argument with a union bound, with probability at least $1-\alpha$ each cell expectation lies within $r=\sqrt{\tfrac12\log(8/\alpha)\sum_j u_j^2}$ of its observed value. Intersect each interval with the nonnegative half-line. The identity

$$
P(s)=100(2s-1)\frac{bc-ad}{[sa+(1-s)c](a+c)}
$$

follows by subtraction of the two predicted gains. Apply this function to the entire four-dimensional confidence box for the cell expectations. Bounds for $bc-ad$ follow by taking lower or upper interval endpoints for each product. The denominator is nondecreasing in $a,c$ and must be positive. Taking the smallest and largest ratio over these separate bounds is conservative. If zero denominators enter the box, withhold a finite interval. The box is independent of $s$, so the resulting statements hold simultaneously for every weight. The target is the function applied to expected losses. It generally differs from the expectation of the ratio. This does not cover distortion after refitting or the performance of an unseen model.

## Application to the paired Chronos-Bolt estimates

At 16 passes the original balanced fits give $g=2.129$ for 993 SENSE pairs and $g=1.615$ for 1,200 Portuguese pairs. For each panel separately at 95% confidence, the root mean square of $A_j+\frac12\sum_{i\ne j}b_{ij}$ must fall below 24.70 and 20.60 respectively to exclude zero with this interval. If we use the elementary common cap $A_j=\sup_{z,i}|D_i(z)|$, even setting all other changes to zero yields a half-width of at least 7.87 in SENSE and 10.01 in Portugal. The observed maxima give lower bounds on the required common cap. They cannot certify an upper bound over assignments.

A joint interval for the four cells excludes zero in $P(s)$ for all $s>1/2$ only if the common radius is below $(bc-ad)/(a+b+c+d)$ for the observed positive determinants. This follows by expanding $(b-r)(c-r)-(a+r)(d+r)$. The limits are 1.05 and 0.81. Even ignoring changes on other dates, a single common loss range in the formula above implies radii of at least 10.17 and 8.15. For joint coverage across panels, checkpoints or families of statistics the radii would be larger.

Consequently, a generic stability assumption gives no useful interval in this application. Stronger results require a model-specific bound on the sum of changes across other dates and on the two potential contrasts for the same pair. A handful of optimisation seeds cannot establish those bounds. A separate study could specify bounded contrasts in advance and use a learner for which changes can be bounded analytically. That would address a different target from the original unbounded CRPS comparison.

[Calculations](bounds.csv) use the saved aggregate and pair scores. The script checks the inequalities on every assignment for small examples with shared parameters, including the perfectly dependent sign product in Appendix A, and checks the ratio formula and enclosures on 1,000 sets of positive losses.
