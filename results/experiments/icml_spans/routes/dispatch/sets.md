# Uniform reductions on one or several intervals

For a fixed day with maximum $M$, define $A_s$ as the set of times for which demand exceeds $M-s$. Let $W$ be any nonempty proper set of periods and $d$ the power removed in every period in $W$. Clipping demand at zero gives a reduction of at least $s$ for $0<s\le d$ exactly when $A_s\subseteq W$. Consequently the expected reduction is the integral from zero to $d$ of this containment probability. This calculation assumes a uniform action that is fixed before the day begins.

## Two disjoint windows

For a single interval, the extremes of $A_s$ are sufficient. Consider instead the union of two windows $[i,j]$ and $[k,l]$ with a nonempty gap. The hit sets $\{1,5\}$ and $\{1,3,5\}$ have identical outer endpoints. A reduction that covers only periods 1 and 5 succeeds for the first set and fails for the second. Flat peaks at those positions and zero demand elsewhere realise this example for all positive targets up to the peak height.

Let $L,R$ be the first and last hits in $A_s$. The union contains the hits in precisely three disjoint cases.

1. Both endpoints lie in the first window.
2. Both endpoints lie in the second window.
3. The outer endpoints satisfy $L\ge i$ and $R\le l$, and a consecutive pair $u,v$ in the ordered hit set satisfies $u\le j$ and $v\ge k$.

In the last case there is exactly one such pair. The two endpoint probabilities and the expected count of these pairs, indexed by $(L,R,u,v)$ and integrated over the target bands, suffice to value every such union. The proof uses the untruncated hit set. An overflow indicator for a single window loses information about the gap. This result identifies a sufficient summary without asserting that every component of the summary is necessary.

## Exact dimension for any finite menu of sets

Let $\mathcal F$ contain $K$ distinct nonempty proper subsets. Suppose every set is available at each positive capacity $d_1<\dots<d_B=D$. An exact real summary of the expected reductions for arbitrary profile laws needs $BK$ coordinates if it varies continuously with the probabilities on every fixed finite support.

To see this, for each $A\in\mathcal F$ and each $r$ construct a profile equal to $D$ on $A$ and $D-d_r$ elsewhere. The reduction from $(W,d_b)$ is exactly $\mathbf 1\{A\subseteq W\}\min(d_r,d_b)$. Order the sets by size. The matrix of containment indicators is triangular with unit diagonal. The matrix of minima is invertible because it is a triangular cumulative sum matrix times a positive diagonal of successive capacity increments times its transpose. Thus their Kronecker product has full rank $BK$. A constant profile adds a zero vector. Their mixture weights determine a simplex of dimension $BK$, so invariance of domain gives the bound. Reporting the values attains it. Arbitrary known costs with free abstention recover any value by isolating the action and varying its cost.

The result also applies to distinct sets with only a subset of capacities available for each. The same construction now gives a block triangular matrix with the corresponding invertible matrix of minima on each diagonal block. A full-day block requires a separate argument, since the constant profile no longer has zero reduction. For a finite menu that includes the full day, replace the construction above by profiles of height $d_r$ on $A$ and zero elsewhere, and add an all-zero day. With clipping at zero the very same containment and minimum formula holds, including for the full day.

The numerical check in [two_windows.py](../evaluation/two_windows.py) exhausts all nonempty hit sets for 3 to 9 periods and every pair of disjoint separated intervals. It also checks the matrix formula by direct subtraction for all proper sets with one or two components at three capacities. [The simulation](README.md) compares schedules at equal energy. The finite menu rank is a property of unrestricted laws. It does not imply an increase in attainable benefit when the menu grows.
