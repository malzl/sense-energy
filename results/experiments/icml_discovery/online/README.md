# Sequential decisions under a fixed energy budget

**Updating the allocation helps, but a simple forecast update captures most of the benefit in hospitals.** On 77 NHS sites, giving the same neural network access to previous readings raised the simulated peak reduction by 0.39 points. Its advantage over the receding controller was 0.08 points. The policy improved on that controller at 41 of 77 sites and 48 of 64 Portuguese clients. A different controller, which averages the cost of each action over forecast trajectories, gave the highest mean among the original controls on Redset (10.09 points). The [additional continuous controller](TARGETS.md) reached 10.52 points on Redset and 7.02 on the NHS panel.

Table 1 shows simulated reductions in percentage points of historical mean demand. The 11 acute hospitals are part of the full NHS sample. The single block can last 2 to 24 hours in half-hour increments, with 1,035 possible schedules. The two neural columns use the same architecture and seeds. In the first, the 13 inputs that depend on observations within the day are masked during training and testing. The last column compares the updated network with continuous reallocation, with a paired 95% interval.

| Sample | Days | Single block | Neural, masked | Neural, updated | Reallocation | Hindsight | Updated minus reallocation |
|---|---:|---:|---:|---:|---:|---:|---:|
| NHS | 21,240 | 5.76 | 6.64 | 7.03 | 6.96 | 16.43 | 0.077 [0.006, 0.171] |
| Acute | 3,043 | 5.76 | 7.21 | 7.66 | 7.69 | 15.13 | −0.026 [−0.224, 0.201] |
| Portugal | 23,232 | 6.58 | 7.41 | 7.82 | 7.38 | 15.75 | 0.440 [0.253, 0.677] |
| Redset | 1,866 | 8.66 | 9.34 | 9.58 | 9.48 | 18.40 | 0.095 [−0.426, 0.660] |

The paired gains from access to previous readings were 0.392 [0.307, 0.500] points across NHS sites, 0.459 [0.240, 0.725] at acute hospitals and 0.410 [0.288, 0.542] in Portugal. The Redset interval includes zero (0.237 [−0.101, 0.537]). Comparing with a fixed window also changes which actions are available. These are exploratory policy simulations on previously studied data. They cannot establish operational feasibility or causal savings.

## Reliability and timing of observations

The policy spreads small amounts across many periods, so the frequency of any positive gain can overstate its usefulness. On the NHS panel, zero reduction fell from 14.64% of days under reallocation to 0.27% under the learned policy. Average reduction on the worst tenth of days rose from 0 to only 0.19 points. The learned policy achieved at least five points less often (57.50% against 59.04%, difference −1.54 percentage points [−2.68, −0.39]) and at least ten points less often (23.92% against 25.86%, difference −1.93 [−2.95, −0.83]). It achieved at least 15 points more often (11.04% against 10.20%, difference 0.84 [0.23, 1.65]). These are illustrative targets. Clinical and tariff requirements were unavailable.

On paired NHS days, the policy fell at least five points short of reallocation on 2.01% and exceeded it by at least five points on 3.20%. On acute sites, the chance of at least ten points fell by 4.21 percentage points [−6.55, −2.12]. In Portugal the difference at ten points was 1.07 [−0.20, 2.62]. The policies optimise mean reduction and can rank differently at a particular target.

For the delay test the latest available reading moves from index $i-1$ to $i-2$, one hour before the target by interval timestamp. This withholds one additional complete half-hour. Without retraining, NHS benefit fell by 0.44 points. After refitting, the loss was 0.27 [0.20, 0.36]. Refitted mean reduction was 6.76 points across NHS sites, 7.30 at acute hospitals and 7.56 in Portugal. The corresponding differences from reallocation, retuned with the same delay, were 0.06 [−0.03, 0.15], −0.16 [−0.36, 0.05] and 0.34 [0.15, 0.57].

## Decision and comparison

At slot $i$ the controller knows the original 28 forecast trajectories and gross demand through $i-1$. It chooses an amount before seeing $Y_i$. Maximum power is 20% of historical mean demand. The daily budget is 0.4 hours at that mean, equivalent to 0.8 units summed over the 48 slots. We debit the full command, clip net demand at zero and allow no recharge. Peak increases and rebound are impossible by construction. The analogous Redset exercise reallocates a query budget and has no physical energy interpretation.

The neural policy learns a positive priority $w_j$ for each future period from the original forecast. At $i$ a second network adjusts only the current priority to $v_i$ using available observations. With remaining budget $b_i$ the command is
$\min(0.20,b_i v_i/(v_i+\sum_{j>i} w_j))$.
The denominator excludes future updates. We train on a smooth maximum of residual demand, score the exact daily peak, and average the feasible commands of three refits. This directly learns a decision. It does not estimate a conditional distribution.

The continuous control updates the forecast mean or median for $j\ge i$ by adding $\alpha\rho^{j-i}$ times the latest observed error. It recomputes the smallest feasible peak on the remaining forecast profile, then applies only the current excess. The preferred settings were median, 0.75, 0.90 in SENSE and mean, 0.25, 0.60 in Portugal. Other controls use a fixed forecast plan, a lagged threshold, or a receding optimisation over trajectories. The latter minimises the expected peak over nine possible current commands under perfect future recourse within each trajectory. A second learned method predicts the marginal value of each quantum under this assumption. It gave lower reductions than the neural policy in both electricity samples.

## Evaluation and reproduction

We use the original chronological validation dates and gaps, then refit through the permitted cutoff. The public refits exclude the day immediately before testing. Input trajectories are archived Chronos-3 forecasts with historical error ranks on SENSE and historical profiles through day $t-2$ on the public data. We select training epochs on the first seed and refit with seeds 413, 103 and 1709. Each series has equal weight. The 3,999 paired replicates weight common 14-day blocks and trusts or individual public series, conditional on fitted policies. Redset has three time blocks. Intervals do not adjust for multiple comparisons or retraining.

Run from this directory in a fresh copy without output CSVs. The scripts use the existing half-hour panels and dispatch scripts under icml_spans. No new profiles, identifiers or fitted parameters are written. Omit nhs for public data only.

~~~sh
for panel in nhs electricity redset
do
  python -B controls.py "$panel"
  python -B learn.py "$panel"
  python -B policy.py "$panel"
  python -B evaluate.py "$panel"
  python -B matched.py "$panel"
  python -B delay.py "$panel"
done
python -B check.py nhs electricity redset
~~~

The validation files record all candidates. The results files give paired mean differences, and matched_results repeats the fit with the masked comparison. In tails and pairs, suffix 1 or 2 is the number of slots between the last available reading and the decision. Frozen uses the original fit with older inputs. The bottom decile includes exactly 10% of the probability under equal series weights. Paired events and mean losses against an alternative use a zero reference for the interval calculation. The expected_shortfall field is the mean positive part of the comparator advantage across all days.

Commands and origin-specific outcomes remain in memory. Checks replace inaccessible readings at every possible cutoff, verify the energy and power limits and reproduce the original single block, lagged threshold and hindsight scores on both electricity panels.

[The target comparison](TARGETS.md) tests partial reservation, a conditional policy, updated ranks and continuous alternatives when the objective includes the chance of a specified reduction.
