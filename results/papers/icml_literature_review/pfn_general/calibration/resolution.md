# When fixed forecast values prevent a correct forecast of change

[Proofs for a population forecast](theory.md) · [Simulation](resolution.py) · [Numerical results](resolution.csv) · [Forecast experiments](intervals.py)

The Gaussian example isolates a change of information. Here the information stays fixed. We ask how many distinct values a forecast must supply to represent motion at a given time resolution. Earlier work documented discontinuities where trajectories cross in [precipitation fields](https://journals.ametsoc.org/view/journals/hydr/19/10/jhm-d-18-0067_1.xml) and [hydrological forecasts](https://doi.org/10.1029/2018WR022601). The result below gives a lower bound on forecast scores for **every** assignment of values. It includes alternatives that ignore the original ranks entirely.

## A conflict between two quantities

Observe \(N+1\) equally spaced times on the unit interval, with \(N\ge2\). Put \(g(u)=1-|1-(u\bmod 2)|\). Take a random phase \(U\) uniform on \([0,2]\) and define \(X_j=g(U+j/N)\). Each observation is uniform on \([0,1]\). The path has speed one and reverses direction at most once in the interior. Two quantities describe its motion.

* The largest absolute change per unit time is \(R=N\max_{j\ge1}|X_j-X_{j-1}|=1\) almost surely. At least one time interval contains no reversal.
* The displacement \(D=|X_N-X_0|=|1-2X_0|\) is uniform on \([0,1]\).

Let a forecast have \(m\ge2\) equally likely paths. At each time it must supply one point near each marginal midpoint \(q_k=(k+1/2)/m\), \(k=0,\ldots,m-1\). Allow a distance of at most \(\rho/m\) from a midpoint, with \(0\le \rho\le1/2\). A fixed midpoint corresponds to \(\rho=0\). A value anywhere within its probability interval corresponds to \(\rho=1/2\). Let \(p\) denote the fraction of paths that use more than one midpoint label. At shared boundaries take any admissible labelling.

**Proposition.** Write \(\Delta_R,\Delta_D\) for the expected excess CRPS of each quantity over its true distribution. With \([z]_+=\max(z,0)\), any such forecast satisfies
\[
  \Delta_R\ \ge\ p^2 [N(1-2\rho)/m-1]_+,\qquad
  \Delta_D\ \ge\ \tfrac13[1-p-2\rho/m]_+^3.
\]

**Proof.** Each switch between labels requires a step of at least \((1-2\rho)/m\). Between 1 and \(N(1-2\rho)/m\), the CDF of the forecast rate is at most \(1-p\), while the true CDF is one. Integrating the squared difference gives the first bound. Every path with a constant label has displacement at most \(2\rho/m\). The forecast CDF of displacement is at least \(1-p\) from there to \(1-p\), while the true CDF equals its argument. Integration gives the second bound.

For fixed midpoints, accurate displacement requires \(p\to1\), so the rate score diverges if \(m=o(N)\). With \(\rho<1/2\) fixed, both excess scores cannot vanish in this regime as \(m,N\to\infty\). For any sequence of successful forecasts, \(1-2\rho\le(1+o(1))m/N\). Equivalently, almost the entire bin must become available when there are few paths relative to the time resolution. For the unscaled maximum, divide the rate loss by \(N\). The divergence concerns the rate on a fixed time interval, which differs from increasing the duration of a forecast at a fixed sampling frequency in [the Gaussian result](theory.md).

## A construction that attains the correct rate

Choose \(m\) phases \(u_i=(2i+1/2)/m\) for \(0\le i<m\), and issue the paths \(g(u_i+j/N)\). Their rates are all exactly one. At any time, multiply the unfolded phases by \(m\) and reduce modulo \(2m\). They have common fractional part and their integer parts are all the even or all the odd residues. When the upper half folds back, the integer part of each nonboundary point changes parity. Every bin therefore contains exactly one point, with ties assigned by continuity at the boundaries. At the two endpoints all paths are at bin midpoints. The displacements are \(|1-2q_k|\), which also have a representative in each closed bin. For even \(m\) two values can coincide at the common boundary of adjacent bins. For odd \(m\) there is one zero and the remaining values occur in pairs.

For any ordered points \(z_k\) in the unit interval the excess CRPS relative to the uniform law is
\[
 \int_0^1 (F_m(x)-x)^2\,dx
 =\frac{1}{12m^2}+\frac1m\sum_{k=0}^{m-1}(z_k-q_k)^2 .
\]
This follows by integrating between successive points. Each marginal and the displacement therefore have excess at most \(1/(3m^2)\). The construction works for any \(N\), even for \(m\ll N\). If \(m=N\), all values are exact midpoints at every time. Thus the linear order required by the lower bound for fixed midpoints is attainable.

Table 1 illustrates the conflict for 16 paths and 96 time intervals. The true rate is one. Rank matching uses the order of 16 independent paths from the true process. The assignment procedure reduces its error, but every path still changes label. In contrast, repeated values avoid jumps at the cost of predicting zero displacement. Results average 24 ensembles where the procedure uses random paths. The phases in the last row use the known process.

| Forecast | CRPS of rate | Excess CRPS of displacement | Mean marginal excess |
|---|---:|---:|---:|
| Fixed midpoints, ordinary rank matching | 8.156 | 0.00130 | 0.00033 |
| Fixed midpoints, penalised assignment | 5.000 | 0.00256 | 0.00033 |
| Fixed midpoints, constant paths | 1.000 | 0.33333 | 0.00033 |
| Interval assignment from the penalised solution | 3.741 | 0.00302 | 0.00096 |
| Equally spaced phases, one point per interval | 0.000 | 0.00130 | 0.00067 |

## What transfers to ordinary forecast models

For a supplied quantile function \(Q_t\), permit any value in \([Q_t(k/m),Q_t((k+1)/m)]\) at each rank \(k\). The empirical CDF at each time differs from the supplied CDF by at most \(1/m\), provided the endpoints follow the support and ties are assigned consistently. In particular, if the supplied law is correct and supported on an interval of length \(L\), the marginal excess CRPS is at most \(L/m^2\). The interpolated quantile functions in the experiments have constant tails. This bound concerns those supplied laws. It gives no guarantee that they predict observations well.

We start at the penalised midpoint assignment and alternate odd and even times for six more sweeps with penalty four. For each column, compute the unconstrained optimal value for each path conditional on its neighbours. Sort these values and project each into the interval for its rank. The update is exact for that column. To see why, for any pair of ordered intervals the difference of squared distances to the lower and upper interval is nondecreasing. Exchanging an inversion therefore never increases the objective. The procedure can reach a local minimum. The simulation demonstrates the gap between a feasible construction with known phases and the practical solver.

Table 2 shows the percentage reduction in CRPS relative to the **original PathFM forecast**, with the original Chronos-3 Base quantile range. These experiments followed the results with fixed midpoints. The samples differ in horizon and ensemble size. Improvements in the measured CRPS of individual times are allowed because forecast values can change.

| Evaluation | Individual times | Signed changes | Largest absolute change | Peak |
|---|---:|---:|---:|---:|
| [24 development tasks, 16 paths](original_intervals_scores.csv) | 4.64% | 1.70% | 2.54% | 4.75% |
| [31 additional tasks, 32 paths](public_intervals_scores.csv) | 3.74% | 1.70% | 1.17% | 0.54% |
| [77 SENSE sites, 28 paths](nhs_intervals_scores.csv) | 5.26% | 1.07% | 3.31% | 3.96% |

On the 31 additional tasks, interval assignment reduced peak CRPS by 5.86% (95% interval 2.53 to 10.54%) relative to the fixed midpoint solution. The reduction relative to PathFM was uncertain (−7.46 to 5.46%). For the largest change, the reduction was 1.17% (0.12 to 1.91%) relative to PathFM and 0.17% (−0.95 to 1.15%) relative to a Gaussian filter on the corrections. The corresponding SENSE estimates were 3.31% (1.08 to 5.40%) and 1.60% (−0.23 to 3.42%). The filter also allows the individual forecast values to change.

The conclusion depends on the marginal forecast. After we capped the tails on the 31 tasks, interval assignment increased CRPS for the largest change by 1.01% relative to PathFM at 32 paths. With [Chronos-3 Large and issued temperature](nhs_weather_intervals_scores.csv), it increased the same score by 0.57% relative to fixed midpoint assignment (95% interval for the reduction −1.14 to 0.08%). A general predictive advantage over simpler alternatives remains unestablished. The example proves a representation limit. It does not identify the cause of the empirical errors.
