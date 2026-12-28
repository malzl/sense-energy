# Which deployment scores can a small ensemble identify?

[Decision and data](icml_weather_routes.md) · [Code](../../code/scripts/icml_routes/README.md) · Research note, 25 December 2026

These are candidate arguments for internal review. The underlying polynomial and sampling tools are established. The questions for a paper are how to design forecast comparisons that require fewer archived members, and how to select a forecast in finite samples when the unbiased estimate is noisy.

## A test for a fixed pair of forecasts

Fix an observed context and a binary event. Among the full set of \(N\) members, \(K\) predict that event. A uniform random subset of \(m\) members is retained without replacement, giving count \(J\). The verifying outcome \(Y\) is always observed. The archive has no other information about the missing members. Define

\[
H_{kj}=\Pr(J=j\mid K=k,Y)=\binom{k}{j}\binom{N-k}{m-j}/\binom Nm.
\]

This is an experimental design. Members can be correlated, provided selection is uniform conditional on the realised full set and outcome. For each outcome \(y\), let \(D_y(k)\) be the loss of a fixed method A minus the loss of a fixed method B on the **full** ensemble. Both methods use the count and known context only.

**Claim.** The expected score difference is identified for every joint law of \((K,Y)\) exactly when \(D_y\) belongs to the column space of \(H\) for each \(y\). Equivalently, on the grid \(0,\ldots,N\) each difference agrees with a polynomial of degree at most \(m\). When this fails and the difference takes both signs across states, even the preferred method can be unidentifiable.

*Proof.* If \(Ha_y=D_y\), return \(a_Y(J)\). Its expectation conditional on each full count and outcome is the required gap. The columns of \(H\) are degree at most \(m\). Conversely, with falling factorials, \(E[(J)_r\mid K=k]=(m)_r(k)_r/(N)_r\) for \(0\le r\le m\). These span the polynomial space. If the equation fails, there is a vector annihilated by \(H^\top\) whose inner product with the difference is nonzero. Its entries sum to zero. Normalising its positive and negative parts gives two populations with the same observations and different gaps. Put them at the offending outcome. If their gaps do not straddle zero, mix both with the same state of opposite sign to their midpoint, with the same weight, until the midpoint is zero. This preserves identical observations and gives opposite preferences. ∎

The claim concerns unrestricted populations, known random retention, and fixed methods. It does not imply a particular dataset is ambiguous. With a known law of \((J,Y)\), minimise and maximise the gap over nonnegative masses \(q_{ky}\) satisfying \(H^\top q_{\cdot y}=P(J=\cdot,Y=y)\). Both bounds are sharp. In finite samples, use simultaneous confidence regions for those probabilities, or check bias and sampling variation directly. Reusing dates for fitting and verification requires separate controls.

## A comparison that costs four members when either forecast costs six

Let \(p=K/N\), \(h(p)=p(1-p)(2p-1)\), and define two reported probabilities \(g_\pm(p)=p\pm h(p)/2\). Both maps are strictly increasing, preserve the endpoints and give valid CDFs when applied pointwise to a CDF. The plus map sharpens it. Each Brier loss has degree six, but

\[
(g_+(p)-y)^2-(g_-(p)-y)^2=2(p-y)h(p)
\]

has degree four. For \(N\ge6\) these are exact minimal orders. Separate score estimates require six members under the unrestricted design. The difference needs four. This cancellation generalises to a shared centre \(b\) and opposite perturbations \(\pm h\), where the gap is \(4(b-y)h\).

At \(N=50\), for \(y=0\), the unbiased coefficients for counts 0 to 4 are \((0,-0.009408,-0.288512,0.460992,0)\). Reverse for \(y=1\). [The calculation](../../code/scripts/icml_routes/weather_contrast.py) checks all orders through six. For a concrete lower bound, place mass \((1,6,1)/8\) at full counts \((0,24,48)\) in one population and equal mass on \((12,36)\) in the other. The difference is a fourth finite difference, invisible with three draws. A shared atom chosen as in the proof gives Brier gaps of −0.014013 and +0.014013 at identical three-member observation laws.

Integrating over thresholds gives the CRPS result for compactly supported CDFs, or finite empirical ensembles with integrable range. Reuse the same sampled members at every threshold. The lower bound follows by taking binary-valued members and binary-valued outcomes, so only one interval contributes. For smoothed forecasts replace votes by member CDF values. Expand powers of their mean and weight every term involving \(r\) distinct members by \((N)_r/(m)_r\) before dividing by the appropriate power of \(N\). [Explicit expansion](../../code/scripts/icml_routes/weather_smoothing.py) through order four also works in reverse to compute exact expected results under subsampling.

## Can we design the proper score to fit the archive?

**A second possible theorem.** Fix one continuous increasing bijection \(g:[0,1]\to[0,1]\). The forecaster reports \(q=g(p)\). Require the same continuous strictly proper binary loss for all ensemble sizes, with its expected deployment loss recoverable from a fixed number \(m\) of uniform draws for every \(N\ge m\). Such a loss exists exactly when \(g=A/B\) is rational in reduced form with \(B>0\) on the interval and \(\max(\deg A,\deg B)\le m-1\).

*Necessity.* The two composite losses \(L_y(p)=S(g(p),y)\) agree with degree-\(m\) polynomials on every grid. On sizes that are multiples of \(m\ge1\) these polynomials agree at the \(m+1\) common points, and hence everywhere. Continuity and density give a common polynomial for each outcome. At the true probability \(g(p)\), the derivative of expected loss vanishes at each interior \(p\). Hence

\[
g(p)=\frac{L'_0(p)}{L'_0(p)-L'_1(p)}
\]

where the denominator is nonzero. It cannot vanish identically under strict propriety. Cancel common factors and use continuity. Both degrees are at most \(m-1\).

*Sufficiency.* Set \(L_y(p)=\int_y^p[A(v)-yB(v)]\,dv\) and \(S(q,y)=L_y(g^{-1}(q))\). At true probability \(u\) the expected derivative is \(B(p)(g(p)-u)\), which changes sign exactly at the optimum. The composite losses have degree at most \(m\), so the preceding estimator applies. On bounded supports the corresponding threshold integral gives a strictly proper distribution score. ∎

A fixed cubic transformation can therefore be trained with four members under a suitable loss. A rational transformation such as \(p^2/(p^2+(1-p)^2)\) needs three. Use one fixed link and score for all competitors in such an experiment. Changing the scoring rule changes the estimand and can change rankings. This result cannot recover the ordinary CRPS of arbitrary transformations. Its novelty needs scrutiny against [proper composite losses](https://www.jmlr.org/papers/volume11/reid10a/reid10a.pdf), [multi-observation elicitation](https://arxiv.org/abs/1706.01394) and [black-box proper losses](https://proceedings.mlr.press/v202/kimpara23a.html).

## Other estimators and the finite-sample problem

**Interacting members.** Average a learned CDF over all size-\(d\) subsets. CRPS is a linear term and a product of two subset forecasts integrated over thresholds. The overlap \(r\) between the two independent uniform subsets has weights \(\binom dr\binom{N-d}{d-r}/\binom Nd\). Average the product separately in each observed overlap class and apply the deployment weights. When \(N\ge 2d\), \(m\ge2d\) suffices for arbitrary heads. The all-success head gives probability \(\binom Kd/\binom Nd\), whose Brier loss at zero has degree \(2d\), so this is sharp in the worst case. This construction uses standard [U-statistic second moments, §2](https://www3.stat.sinica.edu.tw/sstest/oldpdf/A24n34.pdf) and [subset pooling](https://arxiv.org/abs/1811.01900). The learned model needs fresh verification data. Our [one-parameter example](../../code/scripts/icml_routes/weather_size.py) failed to improve on a simpler Gaussian model.

**Noise.** For a fixed binary threshold, write \(b_k=(Ha)_k-D(k)\) and \(v_k=(Ha^2)_k-(Ha)_k^2\), using elementwise squares. Over \(n\) fixed cases with independent random member masks, the worst mean squared error of the average of a common table is exactly \(\max_{k,y}(b_{ky}^2+v_{ky}/n)\). Jensen gives the upper bound. Repeating the worst state attains it. [The solver](../../code/scripts/icml_routes/member_risk.py) fixes the two endpoint coefficients at zero, uses symmetry and checks the optimum against a dual lower bound. It optimises one threshold. CRPS integrates dependent errors, often with heterogeneous scales. The resulting estimator did poorly on that objective. A serious next result would control the loss from choosing the wrong model after integrating over the *same* random set of paths, including decisions to abstain.

**Boundary with prior work.** [Ferro](https://doi.org/10.1175/WAF1034.1) and [Ferro et al.](https://doi.org/10.1002/met.45) already adjust scores across ensemble sizes. [Kimpara et al.](https://proceedings.mlr.press/v202/kimpara23a.html) establish polynomial implementability for independent samples. [Population recovery](https://proceedings.mlr.press/v65/polyanskiy17a.html) covers general linear inverse problems. [Roberts](https://arxiv.org/abs/2602.15830) demonstrates that coupling members during learned postprocessing compromises conventional fair-score reasoning. The paper needs a useful result on selecting or designing **interacting probabilistic forecasters** from small archives. A change of sampling distribution from binomial to hypergeometric by itself is too small a contribution.
