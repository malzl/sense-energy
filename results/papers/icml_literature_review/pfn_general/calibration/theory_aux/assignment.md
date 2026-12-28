# Complexity and the price relaxation

[Exact arithmetic and exhaustive comparison](gap.py) · [Calibration and threshold probabilities](README.md)

Consider \(n\) original paths \(X_i\) over \(T\) times. At each time \(t\), a permutation of the supplied values \(q_{tj}\) gives a replacement column \(Y_{\cdot t}\). Write \(C=Y-X\) for the matrix of corrections. Fix a positive rational \(\lambda\). The objective is
\[
 J(Y)=\sum_{it} C_{it}^2+\lambda\sum_{i,t>1}(C_{it}-C_{i,t-1})^2.
\]

## Two periods suffice for computational hardness

**Proposition.** Deciding if an assignment with cost at most a supplied threshold exists is strongly NP-complete, even for \(T=2\), for each fixed positive rational penalty.

**Proof.** Reduce [Numerical Three-Dimensional Matching](https://mathworld.wolfram.com/NumericalThree-DimensionalMatchingProblem.html), which is strongly NP-complete. The input consists of three sets of \(n\) positive integer weights \(a_i,b_j,c_k\) and a target sum \(B\). Assume their total is \(nB\), since a mismatch gives an immediate negative answer. Write \(u=\lambda/(1+2\lambda)\). Use paths \(X_i=(-u a_i,u a_i)\) and new columns \(b_j,-c_k\). For any assigned triple, its cost is
\[
 (b_j+u a_i)^2+(c_k+u a_i)^2+\lambda(b_j+c_k+2u a_i)^2
 =\lambda(a_i+b_j+c_k)^2+b_j^2+c_k^2-u a_i^2.
\]
Every index appears once. Summing and subtracting the threshold
\[
 L=\lambda nB^2+\sum_i(b_i^2+c_i^2-u a_i^2)
\]
leaves \(\lambda\sum_i(a_i+b_{j(i)}+c_{k(i)}-B)^2\). The threshold is achieved exactly when the original instance has a perfect equal-sum matching. A common shift of all values makes them nonnegative. A common integer scaling clears denominators and scales the threshold quadratically. For fixed \(\lambda\) these operations preserve polynomial bounds on the magnitudes. Verification of a proposed assignment is polynomial. The reduction also applies to the increment term alone by taking \(X_i=(-a_i/2,a_i/2)\).

## The strongest possible bound from separate prices

Let \(p=(j_1,\ldots,j_T)\) index a candidate replacement path. Let \(d_{ip}\) be the contribution of assigning that path to original row \(i\). Replace the binary choice of path with weights \(w_{ip}\geq0\). Enforce \(\sum_p w_{ip}=1\) for each row and \(\sum_i\sum_{p:j_t=j}w_{ip}=1\) for each time and value label. The objective is the linear form \(\sum_{ip}w_{ip}d_{ip}\). Its dual value is
\[
 \max_\alpha\left\{\sum_{tj}\alpha_{tj}+\sum_i\min_p\left(d_{ip}-\sum_t\alpha_{t,j_t}\right)\right\}.
\]
Each inner minimisation is a shortest path calculation on a chain. Strong linear programming duality identifies the best possible separate-price bound with the fractional optimum. A finite number of price updates may give a weaker bound.

For an explicit gap, take \(n=6,\ B=14\) and
\[
 a=(7,9,4,8,1,3),\quad b=(5,8,3,7,1,6),\quad c=(2,5,7,3,1,4).
\]
Using indices from zero, assign weight \(1/2\) to each of the twelve triples
\[
 (0,0,0),(0,5,4),(1,2,0),(1,4,5),(2,2,2),(2,3,3),
 (3,4,1),(3,0,4),(4,1,1),(4,5,2),(5,3,5),(5,1,3).
\]
Each label occurs exactly twice and all sums are 14. This yields the fractional lower bound \(L\). For any assignment of the \(b\) column, the least squared error is attained by matching \(c\) in reverse order against the sorted \(a+b\) values. Over all \(6!=720\) permutations the minimum sum of squared deviations from 14 is 2. Hence the optimal feasible assignment costs \(L+2\lambda\). The [verification script](gap.py) checks this gap and the algebraic identity for four penalties, including \(\lambda=4\), where the difference equals 8.

## Why separate displacement distributions do not suffice

In a lower bound based on the squared Wasserstein distance between the corrections at adjacent times, each distribution depends on the assignment. Even given both distributions, the bound can be strict. Take \(X_1=(0,1)\), \(X_2=(1,0)\), and let each replacement column contain \(-\epsilon,1+\epsilon\), where \(\epsilon>0\). Rank matching gives the same displacement distribution at both times, supported on \(\{-\epsilon,\epsilon\}\). The squared Wasserstein distance between them is zero. Every possible replacement increment belongs to \(\{0,\pm(1+2\epsilon)\}\). No assignment preserves the original increments \(\pm1\).
