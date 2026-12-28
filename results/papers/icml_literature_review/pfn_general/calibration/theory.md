# The effect of marginal updates on the largest change

[Research brief](brief.pdf) · [Population checks](population.py) · [Simulation](growth.py) · [Limits with unspecified dependence](theory_aux/README.md) · [Finite assignment problem](theory_aux/assignment.md)

These are research derivations. The probability arguments use classical results on [maxima of Gaussian sequences](https://www.sciencedirect.com/science/article/pii/0304414975900022) and the [CRPS representation by absolute distances](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf). The derivations below give the argument for the specific model. A literature review has yet to establish priority for the combined result.

## 1. What information changes the target?

Let \(\mathcal F\) be the original information and let \(\mathcal G\) include the additional information. For a scalar quantity \(R\) of the future path, let \(F,H\) denote the true conditional CDFs given \(\mathcal F,\mathcal G\), respectively. Let \(Q\) be a replacement CDF constructed with the new information. Assume finite first moments. Write \(d^2(A,B)=\int_{\mathbb R}(A(x)-B(x))^2\,dx\). Conditional expectation of the integrated Brier loss gives
\[
 E[\operatorname{CRPS}(Q,R)-\operatorname{CRPS}(F,R)]
   =E[d^2(Q,H)]-E[d^2(F,H)] .
\]
The rightmost term measures the value of the information for this particular quantity. If the information only resolves a common level, the term is zero for every shift-invariant quantity. Any change to its correct CDF then increases expected loss unless the CDF stays identical almost everywhere. The statement assumes a correct original CDF. It permits improvement when an existing forecasting model is inaccurate.

## 2. A Gaussian example with exact forecasts at every time

Let \(Y_t=S+\epsilon_t\) for \(1\le t\le T\), with independent \(S\sim N(0,\sigma_S^2)\) and iid \(\epsilon_t\sim N(0,\sigma_e^2)\), where \(\sigma_e>0\). Suppose the additional information reveals \(S\). Define
\[
 b=\frac{\sigma_e}{\sqrt{\sigma_e^2+\sigma_S^2}},
 \qquad R_T(y)=\max_{2\le t\le T}|y_t-y_{t-1}|/(\sqrt 2\sigma_e).
\]
For an independent original forecast draw \(X\), population rank matching gives the new draw \(S+bX\). This has all the correct conditional univariate laws. Expected CRPS for each individual time decreases from \(\sqrt{\sigma_e^2+\sigma_S^2}/\sqrt\pi\) to \(\sigma_e/\sqrt\pi\), since for a true forecast the expected score equals half the mean distance between independent draws. Yet \(R_T(S+bX)=b R_T(X)\), whereas \(R_T(Y)\) is independent of \(S\). The same scaling holds for every shift-invariant functional that is homogeneous of degree one.

Let \(R,R'\) be independent copies of \(R_T(Y)\). Write \(L_b\) for the expected CRPS of the CDF of \(bR'\) against \(R\). Write \(L_*\) for the expected CRPS of the true conditional law. The absolute-distance formula gives
\[
 L_*=\tfrac12 E|R-R'|,\qquad
 L_b-L_*=E|R-bR'|-\tfrac{1+b}2 E|R-R'|.
\]
For \(T=2\), \(R\) has the half-normal distribution with scale one. Put \(c=\sqrt{2/\pi}\). Integrating in polar coordinates in the first quadrant gives \(E\max(R,bR')=c\sqrt{1+b^2}\). Consequently
\[
 L_*=c(\sqrt 2-1),\qquad
 L_b-L_*=c\{2\sqrt{1+b^2}-\sqrt 2(1+b)\}.
\]
The [numerical check](normal.py) integrates the squared CDF difference independently. At \(b=0.5\), loss rises 27.70% while each marginal score improves by 50%. The [continuous uniform example](theory_aux/README.md) gives a related failure with bounded outcomes.

## 3. Horizon dependence

**Proposition.** Put \(n=T-1\), \(u=\Phi^{-1}(1-1/(2n))\) and \(a_n=(1-b)u^2\), allowing \(b\in(0,1]\) to depend on \(n\). As \(n\to\infty\), \(uL_*\to\log 2\). If \(a_n\to a<\infty\),
\[
 \frac{L_b-L_*}{L_*}\longrightarrow
        \frac{2\log\cosh(a/2)}{\log 2},
 \qquad
 P(R\le b F_R^{-1}(p))\longrightarrow p^{\exp(a)}
 \quad (0<p<1).
\]
If \(a_n\to\infty\), the relative excess is asymptotic to \(a_n/\log 2\), and the coverage tends to zero. Since \(u^2\sim 2\log n\), the relative excess vanishes exactly when \((1-b)\log n\to0\). The result concerns the population forecast. Finite ensemble approximation introduces a separate error.

**Proof.** Write \(W_i=(\epsilon_{i+1}-\epsilon_i)/(\sqrt{2}\sigma_e)\). These are standard Gaussian, independent at distances greater than one, with adjacent correlation \(-1/2\) before taking absolute values. For \(v=u+x/u\) at fixed real \(x\), the Gaussian tail ratio gives \(nP(|W_i|>v)\to e^{-x}\). If two adjacent absolute values exceed \(v\), one of four signed sums exceeds \(2v\). Each sum has variance at most three. Hence
\[
 P(|W_i|>v,|W_{i+1}|>v)\le 4\exp(-2v^2/3)=o(1/n).
\]
Divide the sequence into blocks of length \(\lfloor\sqrt n\rfloor\) separated by one omitted term. The omitted terms have total exceedance probability \(o(1)\). Within the blocks the sum of probabilities of adjacent double exceedances is \(o(1)\), and for all nonadjacent pairs in the same blocks it is \(O(n^{-1/2})\) by independence. The block exceedance probabilities sum to \(e^{-x}+o(1)\) and their maximum tends to zero. Independence between blocks gives \(Z_n=u(R-u)\Rightarrow G\), where \(P(G\le x)=\exp(-e^{-x})\).

For \(x\ge0\), the normal hazard above \(t\ge0\) is at least \(t\). The union bound gives \(P(Z_n>x)\le e^{-x}\). Taking only odd indices gives \(P(Z_n<-x)\le\exp(-e^{x/2}/2)\) for \(0\le x\le u^2\), and the probability is zero beyond that interval. These bounds ensure convergence of absolute first moments and uniform integrability of any fixed power.

The difference of two independent Gumbels has logistic CDF \(1/(1+e^{-x})\), as follows by writing each as minus the logarithm of a unit exponential. Thus \(uL_*\to E|G-G'|/2=\log 2\). For independent copies \(Z_n,Z_n'\),
\[
 u(L_b-L_*)=E|a_n+Z_n-b Z_n'|-\tfrac{1+b}2 E|Z_n-Z_n'| .
\]
For finite \(a\), \(b\to1\). The change in the absolute first moment of the logistic difference under translation by \(a\) equals \(2\log\cosh(a/2)\), by integrating the derivative \(2/(1+e^{-a})-1\). For divergent \(a_n\) the right-hand side is \(a_n+O(1)\). The coverage assertion follows because the proposed \(p\)-quantile on the scale of \(Z_n\) tends to \(-\log(-\log p)-a\) in the finite case and to \(-\infty\) in the divergent case. Subsequences give the final equivalence.

[Monte Carlo results](growth.csv) use all unequal pairs of independent draws for each expectation. For a 10% marginal improvement the relative loss at two periods is 0.90% analytically and 0.89% in simulation. The estimates are 15.87% at 48 periods and 35.63% at 288. At the boundary \(a_n=1\) the predicted limiting loss is 34.66%. Convergence is slow. At 65,536 periods the estimate is about 44%. The finite calculations use the sample size reported in each row.

## 4. Correct updates and what can be recovered

**Common level.** For the model in section 2 the centred draw \(X-\bar X\mathbf1\) is independent of \(\bar X\). Its covariance is \(\sigma_e^2(I-\mathbf1\mathbf1^\top/T)\). Conditional draws can therefore be obtained by
\[
 S\mathbf1+(X-\bar X\mathbf1)+
 \frac{\sigma_e}{\sqrt{T\sigma_S^2+\sigma_e^2}}\bar X\mathbf1.
\]
The last term has covariance \(\sigma_e^2\mathbf1\mathbf1^\top/T\). The output has the full correct Gaussian law, and every increment is unchanged. For a partially resolved common level, replace \(S\) by the posterior mean and use the square root of the ratio of posterior to prior variances of the path average.

**A single Gaussian signal.** Suppose instead that the original law is \(N(m,V)\), with \(V\) positive definite. Let a standard normal signal \(Z\) be jointly Gaussian with the path. Write \(v=\operatorname{Cov}(Y,Z)\). The new mean is \(m'=m+vZ\) and the new covariance is \(V-vv^\top\). If the new marginal means and variances \(s_t^2\) are available, a single nonzero realisation determines \(vv^\top\) almost surely. Specifically, take \(v_t=\operatorname{sign}(m'_t-m_t)\sqrt{V_{tt}-s_t^2}\) up to an overall sign. These moments must be consistent with a common \(Z\) and a positive semidefinite covariance. For \(w=V^{-1}v\) and \(c=v^\top w\le1\), define \(A=I-vw^\top/(1+\sqrt{1-c})\). Multiplication gives \(AVA^\top=V-vv^\top\). Thus \(m'+A(X-m)\) has the exact conditional law. This is a form of [ensemble square root update](https://twister.caps.ou.edu/OBAN2019/Whitaker_HamilMWR2002.pdf). The [checks](normal.py) include 250 random covariance updates.

If several signals are allowed, marginal forecasts at one origin need not identify the new covariance. For \(V=I_2\), take either of the two new covariance matrices with diagonal 0.5 and off-diagonal \(+0.4\) or \(-0.4\). Both are positive definite and dominated by \(V\). Both can arise by observing an independent additive Gaussian mean component with covariance \(V-V_{\rm new}\), whose density has full support in each case. At the same new mean, the univariate conditional laws agree. The variances of the difference are 0.2 and 1.8.

## 5. Population solution of the penalised problem

Let \(D\) denote the first difference matrix for an open chain. Set \(M=I+\lambda D^\top D\), with \(\lambda\ge0\). Let \(X\sim N(0,V)\) with \(V\) positive definite. Prescribe \(Y_t\sim N(0,s_t^2)\) for all \(s_t>0\). Nonzero means can be subtracted first, since the displacement of the means adds a constant to the expected objective. Minimise \(E[(Y-X)^\top M(Y-X)]\) over all couplings of \(X\) with any joint \(Y\) having these marginals.

**Proposition.** There is a unique optimal map \(Y=AX\) almost surely, where
\[
 A=(M+\operatorname{diag}\eta)^{-1} M,\qquad
 \operatorname{diag}(AVA^\top)=s^2.
\]
The vector \(\eta\) is the unique minimiser, subject to \(W=M+\operatorname{diag}\eta\succ0\), of
\[
 f(\eta)=\operatorname{tr}(MVM W^{-1})+\eta^\top s^2 .
\]

**Proof.** Put \(S=MVM\) and \(K=W^{-1}SW^{-1}\). The gradient is \(s^2-\operatorname{diag} K\). The Hessian is \(2W^{-1}\circ K\), positive definite by the Schur product theorem. Since each \(\eta_i>-M_{ii}\) and \(s_i>0\), the linear term diverges along any unbounded sequence in the domain. At any finite singular boundary the trace diverges because \(S\succ0\). A unique interior minimiser exists. Add the zero term \(E[Y^\top\operatorname{diag}(\eta)Y]-\eta^\top s^2\) to the objective. Completing the square gives the lower bound \(\operatorname{tr}(MV)-f(\eta)\) with equality exactly for \(Y=W^{-1}MX\). At the minimiser this is a Gaussian vector with the prescribed variances, which proves optimality among all couplings.

[The solver](population.py) uses a damped Newton step and checks equality against the dual value. For 48 periods and \(b=0.9\), independent simulations of 32,000 trajectories give excess largest-change CRPS of 15.94% under rank matching, 1.54% for \(\lambda=4\), and 0.34% for \(\lambda=16\). These [population estimates](population.csv) describe the Gaussian minimiser. They are separate from the [finite path experiment](controlled.csv), in which the assignment algorithm can retain a larger error.

## 6. How much does a fixed penalty protect?

For the Gaussian common level model let the residual variance be one, let \(r=1-b\) tend to zero and hold \(\lambda\) fixed. Write \(H=M^{-1}\). The leading relative contraction of the standard deviation of increment \(i\) under the population optimum is
\[
 1-\sqrt{\operatorname{Var}((DY)_i)/2}
 = r\left[1-\frac{H_{i,i+1}}{2}
       \left(\frac1{H_{ii}}+\frac1{H_{i+1,i+1}}\right)\right]+O(r^2).
\]
To see this, write \(V=I+(2r+O(r^2))\mathbf1\mathbf1^\top\). Then \(A=(I+H\operatorname{diag}\eta)^{-1}\). The variance equations give \(0=2r-2H_{tt}\eta_t+O(r^2)\), and substitution in \(DAVA^\top D^\top\) gives the formula. The expansion is uniform in \(T\). Indeed, \(P=I-D^\top D/2\) is symmetric and stochastic and
\[
 H=(1+2\lambda)^{-1}\sum_{k\ge0}
       [2\lambda/(1+2\lambda)]^k P^k .
\]
Both row and column sums of \(H\) equal one, with \(H_{tt}\ge 1/(1+2\lambda)\). On a sup-norm ball of radius \(Cr\) the Neumann expansion has remainder bounded by a constant times \(r^2\) and Lipschitz constant \(O(r)\) in \(\eta\). Solving the diagonal first-order equations with the remainder on the right is a contraction for large enough fixed \(C\) and small \(r\).

Far from either endpoint the coefficient in brackets tends to \(\kappa=2/(1+\sqrt{1+4\lambda})\). The series above gives exponentially small boundary effects. On the infinite line the diagonal is \(1/\sqrt{1+4\lambda}\) by summing the even return probabilities \(\binom{2j}{j}/4^j\). The adjacent entry follows from \(MH=I\).

**Consequence for the maximum.** When \(ru^2\to a<\infty\), the score and coverage limits in section 3 for the population optimum hold with \(\kappa a\) in place of \(a\). To justify this step, regress the corrected signed increment in units of \(\sqrt 2\) on the original \(W_i\). The regression coefficient is \(1-\kappa_i r+O(r^2)\), with \(\kappa_i\) the bracket above. This follows from the same expansion for \(A\). The Gaussian residual is independent of that \(W_i\) and has standard deviation \(O(r)\) uniformly. A union bound shows the maximum perturbation multiplied by \(u\) is bounded in second moment because \(ru^2\) is bounded.

With probability arbitrarily close to one, both maxima therefore occur among indices with \(|W_i|>u-L/u\) for sufficiently large fixed \(L\). The expected number of candidates is bounded for fixed \(L\). The probability of any candidate among the first or last \(\lceil\log n\rceil\) indices tends to zero. For the other candidates, independence of each residual from its own \(W_i\) and a union bound give probability at most \(O(e^L)\exp[-c\delta^2/(u^2r^2)]\) that any scaled residual exceeds fixed \(\delta>0\). This tends to zero. On these candidates \(\kappa_i\to\kappa\) uniformly and the shift of the scaled maximum converges in probability to \(-\kappa a\). The second moment bound gives uniform integrability, so the CRPS calculation carries over using independent forecast and observation draws.

At \(\lambda=4\), \(\kappa\) is about 0.39. No finite fixed penalty removes the entire limiting excess when \(a>0\). As a conservative sufficient condition, \(\lambda/T\to\infty\) removes it for bounded \(a_n\). The feasible exact correction in section 4 preserves every increment and costs at most \(T(b^{-2}-1)\) in centred units. The optimum therefore has \(E\|D(Y-X)\|^2\le T(b^{-2}-1)/\lambda\), so its expected scaled maximum perturbation tends to zero. This condition is sufficient only. The argument does not assert convergence of a finite permutation solver to the population optimum.
