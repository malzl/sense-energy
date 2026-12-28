# The exact dimension for a finite trajectory forecast

## Result

Suppose an operator can lower demand by at most $d$ in each period of a single interval $W$ of length at most $H$. There are $T$ periods, $2\le H<T$, and $0\le d\le D$ with $D>0$. The forecast consists of $p$ indexed trajectories with equal weights. We require a vector that is continuous in the $pT$ readings and determines the mean peak reduction for every $W$ and $d$. **The minimum dimension of this vector is exactly $pH$.** This improves the upper bound of $2pH$ in the draft.

The same equality holds on any fixed grid of $B$ positive capacities for which $p\le B(T-H+1)$. This includes the four bands and 28 trajectories used in all eight experiments. With 48 readings and a maximum duration of 12 periods, the dimension falls from 1,344 raw readings to 336 real coordinates. This is a result about continuous coordinates with exact arithmetic. Discrete endpoints, floating point formats, measured bytes and computation times are separate questions.

## Retaining the attainable reductions

Use period indices $0,\ldots,T-1$. For a single trajectory $y$, define $g_t=\max_i y_i-y_t$ and $G_W=\min_{t\notin W}g_t$. A discharge of power $d$ lowers the maximum by $\min(d,G_W)$. Define

$$
q=\min\{D,\max_{|W|=H}G_W\},\qquad
z_t=\max\{\min_{u\le t}g_u,\min_{u\ge t}g_u\},\qquad
h_t=(q-z_t)_+ .
$$

For $0<s\le q$, period $t$ lies between the first and last readings with gap below $s$ exactly when $z_t<s$. This is equivalent to $h_t>q-s$. Therefore $h_t$ is the total width of the ranges of attainable targets whose spans include $t$. It can be recovered from the original list of spans by adding each width to all periods between its endpoints.

The maximum of $h$ is $q$. If $q=0$, all reductions are zero. Otherwise the positive entries form the span at $q$, which fits inside a window of length $H$. For any feasible window, the achievable reduction is

$$
\min(d,G_W)=\min\{d,q-\max_{t\notin W} h_t\}.
$$

Indeed both sides reach target $s$ exactly when $d\ge s$ and the window contains that span. A target above $q$ is impossible for any eligible window. All operations that define $h$ are continuous in the readings, including at ties.

## Encoding the position without a discrete start

Set $m=H-1$. Store the $m$ sums $r_j=\sum_{t\bmod m=j}h_t$ and the first moment $v=\sum_t t h_t$. This gives exactly $H$ real numbers.

Suppose the support fits in $[a,a+m]$. Every residue modulo $m$ occurs once in this interval except the shared residue of the first and last periods. All interior entries are therefore known. Write

$$
A_a=\sum_{t=a}^{a+m-1}t\,r_{t\bmod m}.
$$

The first moment lies in $[A_a,A_{a+1}]$, since $A_{a+1}-A_a=m\,r_{a\bmod m}$. The last entry is $(v-A_a)/m$ and the first is $r_{a\bmod m}$ minus this amount. Choose any admissible $a$ whose interval contains $v$. The intervals are ordered. At a shared endpoint the two reconstructions coincide on the overlap and vanish elsewhere. Intervals of zero width move no mass. The decoder is continuous and piecewise linear on the feasible image.

Apply the same map to each indexed trajectory, recover its reductions and average. This representation allows schedules to change after the forecast is issued.

## Why fewer coordinates cannot suffice

For a grid of $B$ bands with endpoints $0=d_0<\cdots<d_B=D$, choose $p$ distinct pairs of start $a\in\{0,\ldots,T-H\}$ and band $b$. On the trajectory assigned to a pair, choose $H$ independent ordered gaps $d_{b-1}<g_1<\cdots<g_H<d_b$. Put height $D$ at $a$ and heights $D-g_j$ at $a+j$ for $1\le j<H$. Put $D-g_H$ at $a+H$ if it exists and at period zero otherwise. All other heights are zero.

The first $H$ spans start at $a$ with lengths one through $H$. At larger targets the span overflows. Differences of expected reductions at adjacent capacities give the mean width of each band for which the span is contained in $W$. Two successive differences in the left and right endpoints recover the mean width for each exact span. Multiply by $p$ to recover totals. For start $a$ and band $b$ the singleton total is $g_1-d_{b-1}$ plus one complete band width for each assigned trajectory with that start and a later band. The assignment is fixed. For length $j\ge2$ only the trajectory assigned to $(a,b)$ contributes, with width $g_j-g_{j-1}$. These determine all $pH$ gaps.

The gaps range over an open set in $\mathbb R^{pH}$. A continuous vector that determines the values must be injective there, so invariance of domain excludes fewer than $pH$ coordinates. For the continuous capacity problem one may choose any sufficiently fine grid.

## Other grids and exceptions

Let $K(p)=\sum_{j=1}^H\min\{p,B(T-j+1)\}$. If the last length $L$ for which $p\le B(T-L+1)$ is at least two, use the construction with $H$ replaced by $L$. It determines the total widths by start and band for lengths at most $L$. For longer lengths retain those aggregate widths explicitly. The total is $K(p)$, which meets the lower bound in Appendix A of the draft. If $p\ge BT$, the full table already attains the lower bound. This argument leaves the case $B(T-1)<p<BT$ open. For $H=1$ the residue construction is undefined. With three possible peak locations, one trajectory and only singleton windows, the three branches of positive reductions meet at zero and cannot be embedded continuously in one real coordinate.

## Why forecasting the mean code can fail

Consider three periods, $H=2$, $D=1$ and equally likely profiles $(1,0,0)$ and $(0,0,1)$. The codes are $(1,0)$ and $(1,2)$. Their mean $(1,1)$ decodes to $(0,1,0)$, a profile that never occurs. For a one-period discharge of one unit, that forecast selects the middle and earns zero. Either end earns 0.5 in expectation. The exact construction preserves the individual trajectories for the decision calculation. It does not justify replacing their distribution with the mean code.

## Checks and scope

[Code](coordinates.py) checks every feasible window on profiles of lengths three to nine over three values, three power limits and all eligible maximum durations. It also checks the forecast panels and two simple alternatives based on the largest readings. See [the numerical checks](controls/verification.log) and [the panel results](controls/). This is a working mathematical note. The novelty of the construction and the proof still need independent scholarly assessment.
