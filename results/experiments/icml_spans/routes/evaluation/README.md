# Which trajectory errors matter for a peak reduction decision?

This exploratory comparison uses the archived forecasts. Each score is a loss, so a lower value is better. The two policy measures are benefits, so a higher value is better. All comparisons use the same test outcomes within each panel. The simulated action subtracts a constant amount during the selected periods and clips demand at zero.

## What a score identifies

For a fixed forecast origin, write $v_i$ for the conditional expected reduction from action $i$ and $q_i$ for its forecast. The grid consists of all starts, all lengths up to six hours and capacities of 5%, 10%, 15% and 20% of the historical mean. In band $b$, draw a reduction target uniformly between consecutive capacities. The span comprises the first and last readings that must be covered to achieve the target. An overflow state represents spans longer than six hours. Let $p_b$ be its true distribution and $f_b$ the forecast. Let $C_b(W)$ be the chance that this span fits within a candidate window $W$.

* The excess expected marginal log loss in band $b$ is $\mathrm{KL}(p_b\Vert f_b)$. For the multiclass Brier score the excess is $\sum_u(f_b(u)-p_b(u))^2$. Both uniquely identify the band probabilities. The joint likelihood of a sequence of nested spans is a different score.
* The grid approximation to gap CRPS sums integrated binary losses for containment. Its expected excess at a given window is $\sum_b\Delta_b(\widehat C_b(W)-C_b(W))^2$, where $\Delta_b$ denotes band width. Positive weights on **all** windows and bands identify the whole vector of grid values by summation and differencing. A four-hour score alone cannot identify values at other durations. A finite grid only identifies band averages.
* The same target can be elicited by squared errors of action values. Conditional on an isolated action of capacity $d_i$ with realised reduction $R_i$, charge a fee $c$ uniform on $[0,d_i]$ and act if $q_i>c$. Integrating $(R_i-c)$ over accepted fees gives $(q_i R_i-q_i^2/2)/d_i$. The expected shortfall relative to a truthful forecast is $(q_i-v_i)^2/(2d_i)$. Normalising benefits by capacity gives half the squared error in the fraction of capacity. Positive weight on each isolated action identifies every value. A single menu with one common fee reveals the highest value and a maximiser, with no such guarantee for losing actions.

These statements concern the population optimum of a score. A fixed average across windows, fees or bands cannot order every pair of imperfect forecasts for all users. [Pic et al.](https://ascmo.copernicus.org/articles/11/23/2025/index.html) give a general construction for scores of transformed forecasts. [Ehm et al.](https://arxiv.org/abs/1503.08195) explain why dominance requires comparisons across elementary losses. The question here is which transformed outcomes recover the values of the specified actions. The [approximation note](../approximation/README.md) shows that the largest regret over arbitrary nonnegative action costs with free abstention equals the range of the conditional value errors, with zero included. This identity concerns conditional means and cannot be estimated by substituting a single realised day.

### Two examples with known probabilities

For three binary variables $i,j,k$, use demand $(90+9i,90+9j,100,90+9(1-j),90+9k)$ kW. Select the parity of the sum to be even with probability $a$, then draw one of the four triples of that parity uniformly. The marginal and pairwise distributions are the same for every $a$. When a 10 kW action covers readings 2–3 or 3–4, its expected reduction is $1+2.25(1-a)$ or $1+2.25a$ kW. All other two-period actions leave the peak in place.

At the true $a=0.60$, a forecast of 0.49 chooses readings 2–3. A forecast of 0.99 chooses 3–4. Table 1 gives expected losses above the truthful minimum and net benefit with and without a fee. The one-band score uses the interval from 0 to 10 kW.

| Forecast | Excess span log loss | Excess grid gap score | Expected reduction at zero fee | Expected net benefit at fee equivalent to 3 kW |
|---|---:|---:|---:|---:|
| 0.49 | 0.00548 | 0.00136 | 1.90 kW | 0 |
| 0.99 | 0.26439 | 0.01711 | 2.35 kW | −0.65 kW |

The lower loss selects the inferior window at zero fee. Once the fee rises, that forecast correctly declines, while the other predicts 3.2275 kW and acts. The preferred forecast changes with the fee. Any fixed strict ranking would be wrong in one setting.

For a second example append two low readings, each 0 or 60 kW with equal probability, independent of the first five. They agree with probability 0.9. Compare an error in the peak pattern ($a=0.49$) with an error only in the low readings (agreement probability 0.1). All marginal distributions remain identical. The energy and variogram scores both prefer the first forecast. The span and gap scores prefer the second. Its error has no effect on a 10 kW action. Both examples are enumerated in [counterexamples.csv](tables/counterexamples.csv). They demonstrate different objectives. A score of the whole path can legitimately penalise an error irrelevant to a particular action.

## Experiments with the same marginal distributions

We score a 28-member empirical distribution. At each time point the code verifies equality of the entire sorted column for all dependence alternatives. Raw PathFM trajectories have their own marginals. PathFM ranks transfer their temporal ordering to the reference marginals. For the clinical sample, the reference combines Chronos 3 quantiles with historical error ranks. The other full panels use earlier days of the same type. The original task dates, scaling and paired samples are unchanged. The [coverage note](../coverage/README.md) distinguishes the five additional diagnostics and gives the limits of the benchmark.

The unrestricted experiment shuffles each time point independently across ensemble members. A comonotone alternative orders every column in the same direction. Two additional experiments separate the locations of the changes. Let $M_j$ be the maximum of member $j$ and $D$ the largest capacity.

1. For the comparison **below the peak band**, permute only values at or below $M_j-D$ and require each assigned value to be at or below the corresponding limit of its destination. Visit destinations in ascending order of their limits and choose uniformly among eligible remaining values. The maximum stays fixed and the set of readings above $M_j-s$ is identical for every $0<s\le D$. All scheduled values and span probabilities therefore stay fixed.
2. For the comparison **near the peak**, independently permute values above the original limits at each time. This can change the maximum or the readings that a window must cover. The number of altered values can differ between these two experiments.
3. For the sensitivity with **equal counts**, pair members at random within each time point. Identify disjoint, unequal pairs eligible for exchange below the limits and pairs in which both readings are above their limits. Exchange the smaller of the two counts in each forecast. Assert equality of the counts at every origin and every time. This matches counts, while the sizes of changes and the pairing rule differ from the unrestricted experiment.

For every perturbation the estimate is the average of ten separately scored and optimised permutations. The score for the average of the ten forecasts would answer a different question. A controlled perturbation diagnoses sensitivity to forecast errors. It cannot establish the relative accuracy of trained models.

## Outputs and units

The [aggregate tables](tables/) have one row per comparison and measure. In pairs, perturb and matched_swap tables, diff is method minus reference. In the perturbation tables “below” and “near” refer to the first two changes described above. The summary workbook uses the same sign convention. Each series has equal weight after averaging its dates. We use 3,999 paired draws with exponential weights on shared time blocks and on trusts or series clusters. Equal weights within each cluster are modified only by the date weights. Intervals describe paired differences conditional on the fitted forecasts. They do not account for multiple comparisons, earlier model development, or forecast refitting. Several public panels share observations and have few independent dates. A single cluster or time block provides no variation along that dimension.

| Field | Definition |
|---|---|
| energy | Empirical energy score with Euclidean distance divided by the square root of the number of readings. Includes the diagonal of the empirical distribution. |
| variogram | Variogram score of order 0.5. Unordered time pairs have weights proportional to inverse time lag, normalised to sum to one. |
| span_brier | Expected multiclass Brier score for a uniformly sampled target within each band, averaged over four bands. |
| zero_support, uncovered_mass | Fraction of forecasts assigning zero probability to at least one realised span of positive band mass, and mean mass unaccounted for. Any positive uncovered mass gives infinite raw log loss for that forecast. |
| log_001, log_01, log_05 | Log loss after mixing 0.1%, 1% or 5% uniform mass across valid span states and overflow. Evaluates the modified distribution. |
| gap_all, gap_four | Grid gap CRPS in points of historical mean demand, averaged over all eligible windows or four-hour windows alone. |
| value_mse | Mean squared error of the predicted fraction of capacity used, averaged over all windows and four capacities. |
| nine | Mean percentage of scheduled power that lowers the daily peak for each of nine fixed duration and capacity pairs. The choices use 2, 4 and 6 hours at 5%, 10% and 20%. |
| joint | Net benefit in points of historical mean demand, integrated over a uniform cost from 0 to 20 points. Each forecast can choose a start, either two hours at 20% or four hours at 10%, or decline. |
| changed, absolute_change | Percentage of member readings altered. For the equal-count sensitivity the mean absolute change is also reported as a fraction of historical mean demand. |

## Reproduction

From the repository root, use the existing project environment and authorised local arrays. The PathFM directory must contain the original three groups of sample batches. The checks for counterexamples and scores use synthetic profiles, including tied peaks at 24, 48, 96 and 288 readings. They also verify the worst regret identity in 1,000 random examples.

~~~bash
D=results/experiments/icml_spans/routes/evaluation
for f in scores perturb
do
  g++ -std=c++17 -Wall -O3 -fPIC -shared "$D/$f.cpp" -o "$D/$f.so"
done
python -B "$D/check_scores.py"
python -B "$D/two_windows.py"
python -B "$D/evaluate.py" --paths "$PATHFM_ARCHIVE" --jobs 6 fev_entsoe_15T fev_solar_with_weather_15T fev_solar_with_weather_1H fev_redset_15T fev_redset_1H nhs_matched electricity_matched redset_matched nhs electricity redset fev_redset_5T fev_LOOP_SEATTLE_5T fev_bizitobs_l2c_1H fev_bizitobs_l2c_5T fev_epf_np
python -B "$D/perturb.py" --jobs 6
python -B "$D/perturb.py" --matched --jobs 6 nhs electricity redset fev_entsoe_15T fev_redset_15T fev_redset_1H fev_solar_with_weather_1H fev_solar_with_weather_15T
~~~
