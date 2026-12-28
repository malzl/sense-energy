# Resolving changes in an ensemble of forecast paths

[Experiments and reproduction](README.md) · [Initial example](../resolution.md) · [Literature](sources.md)

Let \(m\ge2\) be the number of equiprobable paths and \(N\ge2\) the number of time intervals on \([0,1]\). For \(x=(x_0,\ldots,x_N)\), define the maximum rate \(R_N(x)=N\max_{1\le j\le N}|x_j-x_{j-1}|\), and the displacement \(D(x)=|x_N-x_0|\). Write \(\Delta_Z=\int(\widehat F_Z-F_Z)^2\) for the expected excess CRPS of a forecast of scalar target \(Z\), relative to the correct law. Integrals use Lebesgue measure. Paths and outcomes are independent conditional on the forecast information. Assume the variables scored have finite first moments.

For a forecast with specified marginal quantile function \(Q(t,\cdot)\), fixed midpoints prescribe one path at each value \(Q(t,(k+1/2)/m)\), for \(0\le k<m\). A stratified forecast instead uses one probability anywhere in each closed bin \([k/m,(k+1)/m]\). Ties at boundaries can be assigned to either adjacent bin so each bin receives one path.

## 1. An obstruction for any dependence model

**Proposition.** Suppose the marginal quantiles satisfy, for all \(s,t\) and \(0<u<v<1\),
\[
 |Q(t,u)-Q(s,u)|\le B|t-s|,\qquad
 Q(t,v)-Q(t,u)\ge \ell(v-u),
\]
with \(B\ge0\), \(\ell>0\). Define \(H=\ell N/m-2B\). For \(H>0\), let \(Z=\min\{(R_N-B)_+,H\}\) under the true process and let \(Z'\) be an independent copy. Any forecast with fixed midpoints satisfies
\[
 \Delta_{R_N}\ \ge\ {\mathbb E}\min(Z,Z')-
       \frac{({\mathbb E}Z)^2}{H}.
\]

**Proof.** A forecast path that never switches rank has rate at most \(B\). Any switch requires a step of at least \(\ell/m-B/N\), hence a rate of at least \(B+H\). Thus the forecast CDF is constant on \((B,B+H)\). On this gap its minimum possible integrated squared error is the error of the best constant approximation to \(F_{R_N}\). Use the equivalent survival function, whose integral over the gap is \(\mathbb E Z\), and whose squared integral in the sense \(\int_B^{B+H}(1-F)^2\,dx\) is \(\mathbb E\min(Z,Z')\). Subtracting the squared mean times the length proves the result.

The argument applies without change to any ensemble with a common rank spacing and a bound on the drift of each rank. In particular, if the largest same-rank step is \(a\) and the smallest distinct-rank step between adjacent times is \(b>a\), the gap is \((Na,Nb)\). This latter version is entirely computable from a finite forecast grid. A measured gap of zero makes the lower bound vacuous.

**Smooth Gaussian example.** Let \(X_t=A\cos(\pi t)+C\sin(\pi t)\) for independent standard normal \(A,C\). All margins are standard normal. Here \(B=0\) and \(\ell=\sqrt{2\pi}\) by the maximum normal density. As \(N\to\infty\), \(R_N\to\pi\sqrt{A^2+C^2}\) almost surely because the path has a continuous derivative whose maximum absolute value over a half cycle is its amplitude times \(\pi\). This same variable bounds all \(R_N\). When \(m=o(N)\), dominated convergence gives
\[
 \liminf\Delta_{R_N}\ \ge\ 
 \pi\int_0^\infty \exp(-x^2)\,dx=\frac{\pi\sqrt\pi}{2}.
\]
Indeed the norm of two independent standard normals has survival function \(\exp(-x^2/2)\). The Bayes CRPS tends to \(\pi\sqrt\pi(\sqrt2-1)/2\) since it equals \(\frac12\mathbb E|R_N-R_N'|=\mathbb E R_N-\mathbb E\min(R_N,R_N')\). The asymptotic relative excess is therefore at least \(1/(\sqrt2-1)\), or 241.4%. Constant paths at the fixed quantiles attain this limiting lower bound for the rate alone and predict zero displacement.

**Finite resolutions.** In polar coordinates the amplitude \(V=\sqrt{A^2+C^2}\) and the phase are independent. Differencing the sinusoid shows \(R_N=V S\), where \(S=2N\sin(\pi/(2N))\cos\Psi\). The angle \(\Psi\) from the nearest midpoint direction is uniform on \([-\pi/(2N),\pi/(2N)]\) by symmetry modulo \(\pi\). For \(s>0\) put \(a_H(s)=s\sqrt{\pi/2}\operatorname{erf}(H/(s\sqrt2))\). Integration of the conditional Rayleigh survival function gives \(\mathbb E[Z\mid S=s]=a_H(s)\). For independent \(S,S'\), let \(W=(S^{-2}+(S')^{-2})^{-1/2}\). Multiplying the two conditional survival functions then integrating yields the lower bound \(\mathbb E a_H(W)-(\mathbb E a_H(S))^2/H\). The Bayes loss is \(\sqrt{\pi/2}\mathbb E(S-W)\). Using [Gaussian quadrature](gaussian.py), the [relative bounds](gaussian.csv) for 16 paths at 48, 96 and 288 intervals are 68.45%, 152.05% and 211.63% to two decimal places. The 32-node and 64-node formulas agree to numerical tolerance.

For the unscaled largest change, both loss and the bound are divided by \(N\), so the ratio of excess to Bayes loss remains the same. This is a result for a growing sampling frequency over a fixed duration. It does not imply a corresponding deterioration when one appends future observations to a forecast at fixed frequency.

**If displacement is also required.** In this same Gaussian example, allow each midpoint probability to move by \(\rho/m\) with \(0\le\rho\le1/2\). Suppose \(m\to\infty\) and \(\Delta_D\to0\) for the displacement \(D=2|A|\). Then
\[
 \sqrt{2\pi}(1-2\rho)N/m\to\infty
 \quad\Longrightarrow\quad
 \liminf \frac{\Delta_{R_N}}{\sqrt{2\pi}(1-2\rho)N/m}\ge1.
\]
Indeed, for each fixed \(\epsilon>0\), the normal quantile is uniformly continuous on \([\epsilon,1-\epsilon]\). Every path that holds the same central label throughout has displacement \(o(1)\). At most \(2\epsilon+2/m\) of the labels fall outside this set of bins. If the fraction of paths with constant labels were bounded below by \(c>0\) on a subsequence, choose \(\epsilon<c/8\) and then \(d>0\) with \(P(2|A|\le d)<c/4\). Eventually along this subsequence the forecast CDF of displacement would exceed \(c/2\) throughout \([d/2,d]\), contrary to \(\Delta_D\to0\). Thus the switching fraction \(p\to1\). Each switch entails rate at least \(J=\sqrt{2\pi}(1-2\rho)N/m\). The forecast CDF is at most \(1-p\) on \([0,J)\). The true rate exceeds \(\sqrt J\) with probability tending to zero, since it is bounded by the amplitude above. Integrating on \([\sqrt J,J)\) proves the claim.

## 2. Exact consistency conditions for motion at constant speed

Take \(g(z)=1-|1-(z\bmod 2)|\) and \(X_t=g(U+t)\), with \(U\) uniform on \([0,2]\). As in the original example, every marginal and the displacement are uniform on the unit interval, and \(R_N=1\) almost surely. Set \(h=N/m\). Let \(m,N\to\infty\).

**Fixed midpoints.** There exist assignments with \(\Delta_{R_N}\to0\) and \(\Delta_D\to0\) if and only if
\[
 d=\operatorname{dist}(1,h\mathbb Z)\to0.
\]
Let \(a=h\lfloor1/h\rfloor\) and \(b=a+h\). The predicted rate is an integer multiple of \(h\) and its CDF is constant on \((a,b)\). The correct CDF jumps at 1. Fitting the best constant yields
\[
 \Delta_{R_N}\ge (1-a)(b-1)/h\ge d/2 .
\]
This covers \(a=1\), where the bound is zero. For sufficiency choose \(k\) the nearest integer to \(m/N\), take \(u_i=(2i+1/2)/m\) for \(0\le i<m\), and predict \(g(u_i+jk/m)\) at step \(j\). The unfolded phases times \(m\) have a common half-integer part and their integer parts are all the residues of one parity modulo \(2m\). Folding back the upper half switches parity. Every column therefore has exactly the prescribed values.

The path advances \(k/m\) each time. Since \(v=Nk/m\to1\), there are at most two interior turns for all sufficiently large \(N\), hence at least one full step without a turn. Consequently all predicted rates equal \(v\) and \(\Delta_{R_N}=|1-v|=d\). Couple \(U\) to \(u_i\) when \(U\in[2i/m,2(i+1)/m)\). The difference between forecast and true displacement is at most \(4/m+|1-v|\), since \(g\) is 1-Lipschitz. This also bounds \(\Delta_D\) because integrated squared CDF difference is at most integrated absolute CDF difference, in turn at most mean absolute difference under any coupling. Thus even when \(m\ge N\), a noninteger limiting ratio \(m/N\) can obstruct consistency. If \(m=N\), the rate is exactly right.

**Partial freedom inside each bin.** Let \(\rho\in[0,1/2]\) vary with \(m,N\) and allow deviations from each midpoint by at most \(\rho/m\). In the regime \(m=o(N)\), joint consistency for \(R_N\) and \(D\) holds if and only if
\[
 [h(1-2\rho)-1]_+\to0 .
\]
To see necessity let \(p\) be the fraction of paths that use more than one label. A path with a constant label has displacement at most \(2\rho/m\). A path that switches label has rate at least \(h(1-2\rho)\). Thus \(\Delta_D\ge[1-p-2\rho/m]_+^3/3\), and \(\Delta_{R_N}\ge p^2[h(1-2\rho)-1]_+\). The first bound forces \(p\to1\).

For sufficiency let \(k=\lfloor1/\max(m/N,1-2\rho)\rfloor\). Then \(k/h\to1\) and \(1/k\ge1-2\rho\). Use
\[
 x_{ij}=g\left((2i+1/(2k))/m+j/(mk)\right).
\]
The fractional part of each unfolded phase times \(m\) lies between \(1/(2k)\) and \(1-1/(2k)\). The same parity argument proves that one value lands in each allowed interval. As above, all rates equal \(v=h/k\to1\) eventually, and the displacement loss is at most \(4/m+|1-v|\). This proves sufficiency without access to any unobserved values.

## 3. A constructive bound for changing quantile functions

**Proposition.** Take \(X_t=Q(t,g(U+t))\), where \(Q\) is nondecreasing in its second argument on the unit square and both first partial derivatives are bounded and Lipschitz. Put \(M=\sup(|Q_t|+|Q_u|)\). Choose \(K\) so both \(Q_t\pm Q_u\) are \(K\)-Lipschitz in the maximum norm. Using phases \(u_i=(2i+1/2)/m\) and the paths \(Q(t,g(u_i+t))\), we have for every \(N\ge2\)
\[
 \Delta_{X_t}\le\frac{Q(t,1)-Q(t,0)}{m^2},\qquad
 \Delta_{R_N}\le\frac{14K+8M}{m}.
\]
The displacement bound \(\Delta_D\le 4M/m\) follows directly from the phase coupling in section 2. The result gives simultaneous approximation at every sampling frequency under this particular dependence law. It does not claim that the listed quantiles identify the true dependence law.

**Proof.** Exactly one value falls in each probability bin by the parity argument, using continuity at ties. The empirical CDF is within \(1/m\) of the marginal CDF, which gives the first bound.

For the second bound write \(R(u)\) for the maximum rate at phase \(u\). Its total variation over \([0,2]\) is bounded independently of \(N\). To see this, divide the phase range into \(2N\) equal cells of length \(1/N\). Inside a given cell the index \(c\) of the unique step containing a turn is fixed. Each other signed step rate is the average, over that step, of \(Q_t\pm Q_u\) along a straight segment. Each is \(K\)-Lipschitz as a function of phase within the cell. So is \(F\), the maximum of their absolute values. All estimates extend by continuity to the closed cell.

The signed rate on the turning step is monotone across the cell. Its endpoints in the rank coordinate move oppositely with the phase, and \(Q\) is nondecreasing in rank. Its magnitude \(G\) first decreases and then increases, with either part possibly empty. In particular \(G\) is bounded by the larger of its endpoint values. If \(c\) is neither the first nor the last step, each endpoint of the cell places the turn at a sample time. At each such endpoint the turning step is an ordinary straight step. Its signed rate differs by at most \(K/N\) from that of the adjacent full step on the same side of the turn, by translation of the averaging interval by \(1/N\). Consequently \(\sup G\le\inf F+2K/N\). The variation of \(\max(G,\inf F)\) on this cell is at most \(4K/N\), and the variation of \(R=\max(F,\max(G,\inf F))\) is at most \(5K/N\).

For the four cells where the first or the last step turns, the bound \(G\le M\) gives variation at most \(K/N+2M\) for \(R\). Summing over the \(2N\) cells gives the stated conservative bound on total variation. On each phase interval \([2i/m,2(i+1)/m]\), couple the random phase to \(u_i\). The expected error of the rate is at most \(1/m\) times the sum of the variations on these intervals, which proves the assertion.

## 4. A bound for the practical correction with fixed bin labels

Fix the assignment of bins to rows and times. If the assigned interval of values for a path at time \(t\) is \([a_t,b_t]\) and its original value is \(x_t\), write \(l_t=a_t-x_t\) and \(u_t=b_t-x_t\). The smallest possible maximum change of the correction \(c\) on this row is
\[
 r=\min_{l_t\le c_t\le u_t}\max_t |c_t-c_{t-1}|
 =\max_{s\ne t}\frac{(l_s-u_t)_+}{|s-t|}.
\]
Every feasible correction satisfies the lower bound by telescoping. For the upper bound put
\[
 L_t=\max_s(l_s-r|s-t|),\qquad U_t=\min_s(u_s+r|s-t|).
\]
Then \(l_t\le L_t\le U_t\le u_t\) by the triangle inequality. These two envelopes are \(r\)-Lipschitz. Both their average and the projection \(\max(L_t,\min(0,U_t))\) are \(r\)-Lipschitz. Projection minimises \(|c_t|\) simultaneously at every time among all minimisers because each feasible minimiser lies between the envelopes. The formula is a version of the classical Lipschitz extension construction.

For the unscaled largest change \(A(x)=R_N(x)/N\) the change in \(A\) is at most \(r\) on that row. Thus for the original ensemble CDF \(F\) and revised CDF \(G\) of \(A\), \(\int(F-G)^2\le\int|F-G|\le m^{-1}\sum_i r_i\). The second inequality follows by coupling corresponding rows and integrating the absolute difference of their threshold indicators. For any true CDF \(P\), the triangle inequality gives
\[
 \left(\int (G-P)^2\right)^{1/2}
 \le \left(\int(F-P)^2\right)^{1/2}+\sqrt{\frac1m\sum_i r_i}.
\]
These estimates apply to the pair of ensembles used to define the intervals and corrections. In particular, post hoc clipping changes those ensembles. A guarantee after clipping requires the constraints and original forecasts to incorporate it before optimisation. A lower bound on possible distortion and an upper bound on loss do not guarantee improved prediction.
