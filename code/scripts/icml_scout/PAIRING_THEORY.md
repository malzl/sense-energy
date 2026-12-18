# What does a lower score after reassigning donor outcomes mean?

The [pairing experiment](profile_pairing.py) measures how a frozen forecaster responds to a change in its inputs. A lower score after reassignment can reveal a forecasting error even if the true links contain useful information.

## What the comparison holds fixed

For each query the script samples one eligible earlier date uniformly. It uses four distinct units on that date, either randomly sampled or the closest four profiles. All come from outside the fold of the target. They can belong to different donor folds. The [prediction code](profile_support.py) fixes the target context and donor histories and rotates only the four completed outcomes. Each outcome retains its original weekly normalization. Each of the three nonzero cyclic shifts breaks every original pair. Together they use each incorrect pair once.

These are three of the nine derangements of four objects. They change which normalized trajectories meet in the same model input row. A shift may create a discontinuity or alter the width of the forecast intervals. It does not erase all information about the original links. A known shift is invertible, and a hidden nonzero shift even rules out some assignments. Averaging over the four cyclic rotations leaves invariance to cyclic rotations only.

## Information and forecast regret

Let $Z$ contain the target context and the ordered, correctly linked donor examples. Let $W$ be the shifted input with a uniformly chosen nonzero shift, drawn independently of the target outcome given $Z$. Write $F_Z,F_W$ for the corresponding conditional target CDFs. Let $Q_0,Q_W$ be the forecasts from the frozen model on those inputs. Use finite first moments and integrate squared CDF differences over thresholds, averaging over horizons. Include the same factor of 100 as in the reported CRPS in the squared norm. Denote population mean scores by $R$.

Since $W$ is generated from $Z$, $F_W=\mathbb E[F_Z\mid W]$. Expanding the squared threshold errors and conditioning gives

$$
R(Q_0)-R(Q_W)
=\mathbb E\|Q_0-F_Z\|^2-\mathbb E\|Q_W-F_W\|^2
-\mathbb E\|F_Z-F_W\|^2 .
$$

The last term before subtraction is the Bayes cost of hiding the shift. It is nonnegative. Reassignment improves expected CRPS exactly when the reduction in excess risk for the model exceeds that cost. For example, take two possible true assignments with the same four histories and outcomes, differing by one cyclic rotation. Suppose they are equally likely and the binary target probabilities are 0.6 and 0.4. A frozen rule predicting 1 and 0 respectively and 0.5 on the other two rotations has mean squared probability error 0.16 with true links. A random nonzero shift gives $(0.36+0.01+0.01)/3$, below 0.16. The hidden shift has strictly positive information cost because either of the other two rotations could have come from either true assignment.

## A bound obtainable from the four score summaries

Let $M$ average the three shifted forecast CDFs for each query. Denote by $a,b,m,s$ the scores of the true forecast, a random nonzero shift, $M$, and $(Q_0+3M)/4$ respectively. The [CRPS mixture identity](EVENT_TRANSFER.md#combining-calendar-and-donor-forecasts) gives

$$
V=b-m=\mathbb E\|Q_W-M\|^2,\qquad
D=\mathbb E\|M-Q_0\|^2=\frac{16}{3}(a/4+3m/4-s).
$$

The improvement $a-b$ from a random shift excludes the extra gain $V$ from averaging predictions. Since $M$ is computable from $Z$, expanding $m$ around $Q_0$ gives $a-m+D=2\mathbb E\langle F_Z-Q_0,M-Q_0\rangle$. For $D>0$, Cauchy–Schwarz yields

$$
\mathbb E\|Q_0-F_Z\|^2\ \ge\ \frac{(a-m+D)^2}{4D}.
$$

If $D=0$, the true forecast and shifted mixture coincide almost surely and a random shift cannot improve the mean score. When $D>0$, the best constant weight on $M$ in a mixture with $Q_0$ is $(a-m+D)/(2D)$ clipped to $[0,1]$. This follows by minimizing $a-t(a-m+D)+t^2D$ over $t$.

The table substitutes site-weighted sample scores for population expectations. Positive $a-b$ favours reassignment. The final column is a hindsight weight.

| Random donors | True $a$ | Mean shift $b$ | $a-b$ | $V$ | $D$ | Weight on $M$ |
|---|---:|---:|---:|---:|---:|---:|
| [SENSE](../../../results/experiments/icml_scout/transfer/sense_pairing.csv) | 8.507 | 9.760 | −1.253 | 0.332 | 1.822 | 0.247 |
| [Portugal](../../../results/experiments/icml_scout/transfer/uci_pairing.csv) | 10.181 | 11.841 | −1.660 | 0.245 | 1.876 | 0.123 |
| [Seattle](../../../results/experiments/icml_scout/transfer/seattle_pairing.csv) | 6.478 | 5.784 | 0.694 | 0.100 | 0.746 | 1.000 |

The reversal in Seattle appears before averaging the forecasts. Its nominal 80% interval coverage rises from 59.4% to 78.0% under a random shift. This is compatible with undercoverage contributing to the result. Coverage alone cannot separate changes in location, spread or shape. The local calendar forecast still scores better at 5.076.

The mixture identities hold for the sample itself. The regret inequality concerns expectations under the data-generating law. Plugging in sample scores does not give a confidence bound on population regret. The reported resampling conditions on the donor draws, and Seattle has only seven target dates. These comparisons do not identify a causal response, quantify the information in an unordered donor set, or establish that reassignment is preferable on a new panel.
