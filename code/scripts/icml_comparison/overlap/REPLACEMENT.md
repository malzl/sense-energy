# How much does one overlapping training window change the score?

The [four training conditions](README.md) compare whole datasets. Moving a training period forward changes the age of all observations. A second analysis uses random variation within the full training condition to ask a narrower question. For the forecast of a given day, what happens to expected CRPS if one randomly chosen training window covers that day instead of a different part of the same series?

## A contrast from the random draws

For a fixed evaluation case, let \(A\) specify eligible windows on its own series that overlap the target in a particular way. Let \(B\) specify windows on that series that include no part of the target in either inputs or labels. Let \(N\) denote the number of draws, \(C_A\) the number in \(A\), \(p_A\) the probability of drawing an element of \(A\) in one slot, and \(\mu_A=Np_A\). Define the same quantities for \(B\). The completeness mask and fold determine the eligible origins. The probabilities include the chance of selecting the series. We omit a case when either probability is zero.

Write \(L\) for the realised CRPS of this case and \(U\) for a uniformly chosen training slot, independent of all draws. For a window \(Z_U\) in that slot,

\[
\mathbb E\left[\left(\frac{C_A}{\mu_A}-\frac{C_B}{\mu_B}\right)L\right]
=\mathbb E[L\mid Z_U\in A]-\mathbb E[L\mid Z_U\in B].
\]

To see this, expand the count as a sum of indicator variables. Each term in the first expectation equals the conditional loss for one slot divided by \(N\). Summing over the slots gives the first conditional expectation. Subtract the corresponding expression for the reference windows. Independent draws with replacement leave the remaining slots unchanged in distribution. The identity permits interactions among training examples and dependence on their order. It estimates the effect of replacing one draw under the specified sampling scheme, conditional on the panel, fold and starting checkpoint. It does not isolate a particular mechanism inside the model.

We use the same series and half-hour sampling scheme as the training script. To reduce variation across days, we subtract the mean loss of the other two independent training runs for each case. This leaves the expectation unchanged because the weight difference has mean zero and the other runs use separate seeds. We average across runs and dates within each series, then across series. There are only three runs. We also recompute each estimate after excluding each seed in turn.

## Results after four nominal passes

Each entry gives a change in CRPS in percentage points of historical mean demand. Negative entries favour the overlapping window. The rows describe separate comparisons against the same reference category. The exact origin belongs to the complete-label category. These estimates cannot be added.

| Kind of replacement window | SENSE Tiny | SENSE Mini | Portugal Tiny | Portugal Mini |
|---|---:|---:|---:|---:|
| Same issue time as evaluation | −0.129 | −0.154 | −0.079 | −0.114 |
| Labels cover all 48 target readings | −0.047 | −0.052 | −0.045 | −0.051 |
| Labels cover some of the day | −0.010 | −0.017 | −0.013 | −0.013 |
| Any overlap in labels | −0.016 | −0.022 | −0.018 | −0.019 |
| Overlap in inputs only | −0.002 | −0.003 | +0.002 | +0.004 |

Windows that start at the evaluation origin give the largest estimated gain per draw. For the full set of 23,467 SENSE cases, the mean proportion of exact matches over three seeds is 6.88%, although 98.09% of scored readings occur at least once as labels. The 29,040 Portuguese cases give 6.12% and 97.86%, respectively. The replacement estimates exclude cases where an origin cannot be drawn. Among eligible cases, the corresponding match frequencies are 7.03% and 6.20%. A window with partial overlap in the labels can also include some target readings in its input. Counting only identical input and target windows therefore misses most exposure. The per-window estimates do not measure the total effect of removing all overlaps, which can differ when a reading appears many times.

For each panel we also ask whether the observed association could arise if changing any training dates left every loss unchanged. Under this sharp null, we can hold the fitted scores and series draws fixed and redraw all origins independently from the eligible dates for each slot. This retains shared training windows across days and models. For each of 999 draws we compute the same centred statistic. The two-sided Monte Carlo probability includes the observed draw and we apply a Bonferroni correction across the 20 statistics in this table. The statistics for partial label overlap fall outside the null ranges for both sizes in both panels (adjusted \(p\) from 0.02 to 0.04). None of the four statistics for input overlap alone does so (adjusted \(p\geq0.98\)). The smallest attainable adjusted value is 0.02. These tests concern a common sharp null of date invariance. They cannot establish that input exposure has zero effect or quantify uncertainty in a particular causal effect. Reweighting remains exploratory because the contrasts were developed during the study.

## Checks and files

From the repository root, run the commands below after the [training runs](README.md). The tests enumerate ordered training examples for a nonlinear loss, check exact counts against direct interval comparisons and verify the randomisation calculation. The reanalysis also asserts that its independent calculation reproduces every observed replacement estimate.

```sh
P=code/scripts/icml_comparison/overlap
.venv/bin/python -B -m pytest -p no:cacheprovider -q "$P/replacement_test.py"
.venv/bin/python -B "$P/local_effect.py"
.venv/bin/python -B "$P/replacement_check.py"
```

Files under `results/experiments/icml_comparison/overlap` include `replacement_sense.csv`, `replacement_uci.csv`, `randomisation_sense.csv` and `randomisation_uci.csv`. The two-seed ranges in the first two files and null reference ranges in the last two files have different meanings. Neither is a confidence interval for the effect of a replacement.
