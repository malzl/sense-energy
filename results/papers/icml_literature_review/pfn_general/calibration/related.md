# Correcting trajectories under fixed marginal forecasts

[Bounds on the optimum and results for a stronger solver](optimality/README.md)

## What survives a comparison with previous work

The strongest question is whether an external forecast of the distribution at each time can improve individual forecasts while the paths retain their information about increments. The candidate method keeps every supplied value and uses a separate trajectory forecast at the same issue time. Prior work covers most of the ingredients. A novelty claim should focus on the precise failure of rank matching, the special structure of the assignment problem and evidence that the solution transfers across forecasting systems.

| Closest work | Overlap and distinction |
|---|---|
| [Schefzik et al., ensemble copula coupling](https://arxiv.org/abs/1302.7149) and [Ben Bouallègue et al., dual coupling](https://arxiv.org/abs/1511.05877) | The first procedure matches adjusted values by rank. The second uses the square root of the historical error correlation to modify the corrections, then reorders again. Both preserve the final empirical marginals. The proposed penalty acts directly on consecutive corrections and needs no error archive. |
| [Lakatos, score-optimised copula coupling](https://arxiv.org/pdf/2610.24591) | This preprint optimises permutations by greedy swaps with energy and variogram scores on training cases. The new objective uses only the issued forecast paths. Where historical forecasts exist, include a score-trained competitor. |
| [Choi et al.](https://arxiv.org/abs/2609.25980) and [Poludnyakov and Zaytsev, AskTwice](https://arxiv.org/abs/2612.23306) | Choi et al. already isolate dependence by holding empirical marginal values fixed. AskTwice infers serial dependence through a second forecast of increments. Compare at the same origins, horizon and ensemble size, with a second comparison that fixes the exact marginal grid. |
| [Ferradans et al., section 3, equation 3.2](https://arxiv.org/pdf/1307.5551) | Their graph penalty applies to the displacement caused by transport. With a squared cost, a graph of adjacent times within each source path, zero target penalty, transport restricted to equal times and permutation constraints, this gives the proposed objective. Their continuous relaxation permits fractional assignments. A new graph penalty alone would be a weak claim. |
| [Karapetyan and Gutin, multidimensional assignment](https://arxiv.org/abs/0806.3258) and [Boudt et al., block rearrangement](https://research.vu.nl/ws/portalfiles/portal/108218614/Block_rearranging_elements_within_matrix_columnsto_minimize_the_variability_of_the_row_sums.pdf) | Reassigning one column while fixing the rest is a known search strategy. Here a column update reduces to sorting, and alternating nonadjacent columns permits parallel updates. Exchanging any subset of times between a pair of rows is a second known neighbourhood. For this objective the best such exchange costs only linear time in the horizon by dynamic programming over two states. |
| [Altschuler and Boix-Adserà, structured multimarginal transport](https://arxiv.org/abs/2008.03006) and [Backhoff Veraguas et al., causal transport](https://arxiv.org/abs/1606.04062) | The fractional coupling between a source path label and values at successive times has treewidth two. A polynomial linear programme can mix paths within a source label. The integer assignment requires one path per label. All future quantiles are available at issue time, so temporal nonanticipation constraints describe a different problem. |

## Why a global optimum is difficult

The following reduction concerns the **integer assignment objective**. It does not concern the difficulty of forecasting demand or of projecting a distribution onto a set of feasible probabilities.

For any fixed rational \(\lambda>0\), minimising the objective is strongly NP-hard even for two times. Start with [numerical three-dimensional matching, definition I.1](https://arxiv.org/pdf/2608.01256), where three lists of positive integers \(a,b,c\) of length \(n\) have combined sum \(nB\). The task is to form triples of sum \(B\), each entry used once. Label rows by \(c_i\). Put \(z_i=\lambda c_i/(1+2\lambda)\) and give row \(i\) the source values \((z_i,-z_i)\). The prescribed columns consist of the values \(-a_j\) and \(b_k\). For any assignment of a triple, the row cost is

\[
(-a-z)^2+(b+z)^2+\lambda(a+b+2z)^2
=\lambda(a+b+c)^2+a^2+b^2-\frac{\lambda}{1+2\lambda}c^2.
\]

Only the first term depends on the matching after summation. Its sum is at least \(\lambda nB^2\), with equality exactly for a feasible matching. A common shift of all inputs makes every value nonnegative. Clearing the fixed denominator preserves polynomial bounds on integer values. This reduction and the numerical example below were derived for this audit.

Even a strict local minimum can be suboptimal. With \(\lambda=4\), take source columns \((0,1,2)\) and \((0,2,1)\) and prescribed sorted columns \((0,1,2)\) and \((0,3,5)\). Rank matching gives columns \((0,1,2)\) and \((0,5,3)\), with cost 65. Every nontrivial change to one column alone costs at least 67. Of the 36 possible assignments, the pair \((1,2,0)\), \((3,5,0)\) achieves the minimum of 61.

## What would weaken the claim

Check whether a cap on extreme quantiles, dual coupling fitted on actual historical errors, or a score-trained permutation explains the gain. Repeat the test on matched origins with a different path generator and with known conditional distributions. Compare the assignment objective with forecast losses for the largest change, individual increments, peak and total. If the assignment cost falls but the predictive scores do not improve, the optimisation guarantee is insufficient for a forecasting claim. A targeted literature search found no proof of priority for the combined application.
