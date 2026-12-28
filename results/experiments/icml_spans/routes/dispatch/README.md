# Peak reduction under a threshold and a daily energy budget

## Findings

A daily threshold outperformed a scheduled block in the complete clinical and Portuguese samples **only when the controller could react to the current half-hour**. The aggregate data do not establish that such feedback is feasible. A rule which used the previous completed half-hour gave smaller reductions than the scheduled block in every comparison. The differences combine access to feedback and more freedom to allocate energy. They cannot be attributed to forecast quality alone.

Table 1 reports simulated reductions in percentage points of historical mean demand. The differences compare each threshold with the best forecast choice among 1,035 blocks. Brackets give paired 95% intervals. The acute hospitals are part of the full NHS sample.

| Profiles available when the action is selected | Series | Block | Current reading | Difference | Previous reading | Difference |
|---|---:|---:|---:|---:|---:|---:|
| NHS through day $t-2$ | 77 | 5.31 | 7.67 | 2.36 [1.40, 3.39] | 3.52 | −1.79 [−2.02, −1.55] |
| Acute through day $t-2$ | 11 | 5.56 | 5.98 | 0.42 [−0.30, 1.20] | 3.62 | −1.93 [−2.44, −1.33] |
| Portugal through day $t-2$ | 64 | 6.58 | 8.06 | 1.49 [1.00, 1.95] | 4.07 | −2.50 [−2.96, −2.11] |
| NHS archived forecasts on $t-1$ | 77 | 5.76 | 9.81 | 4.05 [3.27, 4.92] | 4.39 | −1.37 [−1.55, −1.10] |
| Acute archived forecasts on $t-1$ | 11 | 5.76 | 8.41 | 2.65 [2.19, 3.14] | 4.99 | −0.78 [−1.22, −0.36] |

For the full NHS sample, acute hospitals and Portugal respectively, a single threshold fitted to earlier days achieved 5.18, 2.34 and 5.67 points with current readings. With perfect foresight, the best block achieved 11.23, 10.22 and 10.82 points. The least feasible peak under unrestricted allocation yielded 16.43, 15.13 and 15.75 points of reduction. These are retrospective bounds.

## What the forecast must preserve

Let $y_i$ denote nonnegative demand in slot $i$, $M$ its daily maximum, and $s_i$ the signal available when a controller acts. The signal is independent of the chosen threshold in the sense that it measures gross demand before the simulated action. At each slot the controller requests $x_i(h)=\min(P,(s_i-h)_+)$ for a threshold $h\ge0$. It applies the smaller of this amount and the remaining budget, then debits the command. Net demand is clipped at zero. The current signal uses $s_i=y_i$, which idealises immediate response to a half-hour average. The delayed rule uses $s_1=0$ and $s_i=y_{i-1}$, so it selects the command before each interval. Both have a fixed power limit $P=0.2$ and budget $B=0.8$ in summed half-hour powers, equivalent to 0.4 hours at historical mean demand. There is no recharge.

**Counterexample.** Consider two days with successive values
$(.8,.8,.8,.7,1,0,.8)$ and $(.8,.8,.8,0,1,.7,.8)$, followed by zeros. Their peak, peak time, sorted readings, energy above every threshold and first and last exceedance times all agree. For $s_i=y_i$ and $h=.5$, the first day spends the entire budget before the peak and delivers zero. The second saves .2. Mix each day with probability $2/3$ and an isolated .7 peak with probability $1/3$. The second population attains .2 at $h=.5$ and any maximiser requires $h\le.5$. In the first population every such threshold achieves at most $.2/3$, whereas $h=.8$ achieves $.4/3$. The proposed joint law therefore cannot identify an optimal threshold.

**Sufficient target.** Fix a desired reduction $0<r\le P$, write $z=M-r$, and let $L$ be the last index with $y_L>z$. Reduction reaches $r$ exactly if $z\ge0$ and

$$
0\le h\le U_r=\min_{i:y_i>z}(s_i-y_i+z),
\qquad \sum_{i<L}x_i(h)+y_L-z\le B.
$$

Every exceedance requires a command of at least $y_i-z$, which gives the upper bound. A positive command at $L$ requires all earlier requests to have been met in full. Those two conditions also suffice because every later reading is at most $z$. The budget term decreases weakly in $h$, so successful thresholds form a closed interval $[A_r,U_r]$ or the empty set. With current readings $U_r=z$.

Draw $r$ uniformly on $(0,P]$ independently of the day and let $C$ denote a nonempty interval. Conditional on the forecast information, expected reduction at $h$ is

$$
P\{\Pr(C,A_r\le h)-\Pr(C,U_r<h)\}.
$$

This follows by integrating the indicator of success. Two endpoint subdistributions suffice at fixed power, budget and feedback rule. Repeated profiles allow direct estimation without sampling $r$. A scalar action still permits a large family of values. For $m$ ordered thresholds, place an isolated peak just above each threshold but below the next. With current readings, the resulting value matrix is triangular with positive diagonal. Adding a zero day gives affine dimension $m$ for exact expected values, which rules out fewer than $m$ linear expectation summaries for all laws.

**Loss of order.** Under current readings, sorting each forecast day in ascending order minimises the reduction at every $h$ and sorting in descending order maximises it. For $h\le z$, the energy needed before and at $L$ includes all requests from exceedances, less $x_L-(y_L-z)=\min(z-h,P+z-y_L)$, plus any requests from lower readings before $L$. Descending order maximises the deduction and omits the lower readings. Ascending order reverses both. These bounds concern the forecast trajectory at a fixed threshold. When we selected thresholds on ascending profiles and evaluated them chronologically, the loss versus the original order was 0.34 points [0.16, 0.55] across the 77 sites and 0.27 [0.08, 0.47] in Portugal under $t-2$. In acute hospitals the loss was 0.16 [−0.10, 0.42].

## Two scheduled blocks without feedback

We compared day-ahead schedules on identical trajectories from the NHS archive and Portuguese histories through $t-2$. Each schedule uses $k$ half-hours at power $0.8/k$, either continuously or in two equal blocks with at least one unused half-hour between them. We jointly selected the duration and both start times. At two and four hours, the choice expanded from 86 single blocks to 1,896 schedules. Table 2 shows the paired gain in simulated reduction, the corresponding gain with perfect foresight, and the difference from a more flexible single block. Brackets give paired 95% intervals.

| Sample | Split schedules chosen | Gain over the 86 single blocks | Gain with perfect foresight | Difference from 1,035 single blocks |
|---|---:|---:|---:|---:|
| NHS | 37% | 0.21 [0.12, 0.32] | 1.49 | −0.23 [−0.39, −0.06] |
| Acute | 34% | 0.17 [−0.09, 0.40] | 1.02 | −0.40 [−0.62, −0.16] |
| Portugal | 43% | 0.14 [0.03, 0.25] | 1.15 | −0.56 [−0.75, −0.38] |

The option to vary the duration of a single block was more valuable than the option to split two or four hours. Adding all 7,843 equal splits at even durations to the 1,035 single blocks gained 0.15 points [0.07, 0.26] in the NHS, 0.05 [−0.10, 0.18] in acute hospitals and 0.08 [−0.01, 0.18] in Portugal. We checked every split against direct subtraction on 64 synthetic days.

## Reproduction

The test panels contain 21,240 NHS days at 77 sites, including 3,043 at 11 acute hospitals, and 23,232 Portuguese client days. Fixed thresholds use 23,640 earlier NHS cases or 23,168 Portuguese cases after exclusion of the last training date. The original scaling is retained. The historical forecasts use 28 trajectories selected by weekday or weekend from the 28 most recent complete dates through $t-2$, with midpoint resampling. Eighteen NHS cases with fewer than three matching dates use all 28. The separate clinical archive uses the original quantile forecasts issued at 16:30 on $t-1$ and ranks from errors through $t-2$.

Each day both approaches maximise the mean reduction on the same trajectories. We choose the highest maximiser on 401 equally spaced thresholds from zero to the largest forecast reading. We optimise the delayed rule separately. Repeating the current rule with 201 thresholds changed each daily policy mean by at most 0.03 points. For a block of $k=4,\ldots,48$ half-hours the power is $0.8/k$. We average over ties and abstain for zero forecast benefit. We verified all starts and durations by direct subtraction, including the full day with reduction $\min(M,0.8/48)$. Intervals use equal series weights and 3,999 paired replicates with exponential weights on shared 14-day blocks and trusts or clients, conditional on fitted rules. These exploratory intervals omit model selection uncertainty.

Run these commands from this directory in a fresh copy without the eight output CSVs. They require NumPy, pandas, Numba, PyTorch, the existing panel files under the experiments directory and the original aggregate dispatch summaries. Omit nhs for public data only. The first script is self-contained and requires only NumPy.

~~~sh
python -B check_intervals.py
python -B online_dispatch.py nhs electricity
python -B order_and_delay.py nhs electricity
python -B all_blocks.py nhs electricity
python -B two_windows.py nhs electricity
~~~

The online CSVs compare fixed thresholds, daily thresholds and the two-duration menu. The delay CSVs test reordered forecasts and previous readings. The blocks and two_windows CSVs contain the comparisons in Tables 1 and 2, respectively. Only aggregate results are written.
