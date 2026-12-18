# When does a profile match help on a new date?

For a weakly informative profile, matching on four previous dates can raise expected CRPS even with infinitely many units. What matters is how differently the profiles respond to a given date.

## Fixed weights

Take $G$ fixed, observed groups with $m$ distinct units each and the same $D$ dates. Give each group equal target probability. Within group $g$, the target is independent of the panel and has the same marginal CDF $F_g$ as each donor cell. Assume finite first moments. Write $F$ for the group mean CDF and use hats for empirical CDFs. Define

$$
C_g=F_g-F,\quad \widehat C_g=\widehat F_g-\widehat F,\qquad
B=\operatorname{avg}_g\|C_g\|^2,\quad
V=\operatorname{avg}_g E\|\widehat C_g-C_g\|^2,
$$

where the squared norm integrates over outcome thresholds. For a fixed $w\in[0,1]$, compare $\widehat F+w\widehat C_g$ with pooling. Expanding CRPS, the cross term involving $\widehat F$ vanishes because the empirical contrasts sum to zero. Target independence and unbiasedness give $\operatorname{avg}_g E\langle F_g-F,\widehat C_g\rangle=B$. The expected squared empirical contrast is $B+V$. Thus

$$
E[\mathrm{CRPS}_{\rm pool}-\mathrm{CRPS}_w]
=2wB-w^2(B+V).
$$

Full matching helps exactly when $B>V$. The best constant weight is $B/(B+V)$ when the denominator is positive. Otherwise all weights tie.

Suppose each outcome is a group-specific function of independent latent draws for its unit, date and cell. Draws within each family are iid, and each date draw is shared across groups. At each threshold, decompose the indicator $\mathbf{1}\{Y_{gid}\leq t\}-F_g(t)$ into its conditional expectations given the unit alone and date alone, plus a residual. The components are orthogonal. Residuals from different cells are uncorrelated even when they share one index, by conditioning on that index. Center each component across groups at a common unit index and date. Let $U,I,R$ denote their respective expected squared norms averaged over groups. Averaging the panel gives

$$
V=U/m+I/D+R/(mD).
$$

An additive date effect shared by every **CDF** cancels from the contrasts. A common shift of outcomes can change CDFs differently across groups. Unequal panels, dependent dates and groups learned from these responses need separate analysis.

## Controlled experiment

There are eight groups with alternating signs $s_g=\pm1$, each with $m\in\{4,32,256\}$ units on $D\in\{4,16\}$ dates. Each unit has a persistent sign $T$ agreeing with its group sign with probability $(1+\rho)/2$. Independent fair signs $H_d,K_{gd}$ represent common and group-specific date conditions. Generate independent cells conditional on these signs, with $Y\in\{-1,1\}$ and

$$
P(Y_{gid}=-1\mid T,H,K)=1/2+aT_{gi}+cH_d+hK_{gd}.
$$

Set $a=6/32$, $(c,h)=(5,0)/32$ or $(3,4)/32$, and $\rho\in\{0,0.25,0.5,1\}$. Probabilities lie in $[3/32,29/32]$. Marginal response variance is one. Total date variance and the variance of persistent unit effects stay fixed. Even at $\rho=0$ units differ, though the observed groups have identical marginal response distributions. The CDFs differ only over a length-two interval. With $k=2(1-1/G)$,

$$
B=2a^2\rho^2,\quad U=ka^2(1-\rho^2),\quad I=kh^2,\quad
R=k(1/4-a^2-c^2-h^2).
$$

For $m,D\ge2$, average products of indicators of $Y=-1$ over pairs with **different units and different dates**. Multiply the within-group average minus the between-group average by $k$ to obtain unbiased $\widehat B$, since the expectation for each pair factors. Disjoint units alone give expectation $B+I/D$, and disjoint dates alone give $B+U/m$.

Write $\widehat Q=\operatorname{avg}_g\|\widehat C_g\|^2$. Then $\widehat V=\widehat Q-\widehat B$ is unbiased. The raw weight is $\widehat B/\widehat Q$, defaulting to zero when the forecasts coincide. The estimated mixture clips the weight to $[0,1]$. The unrestricted comparison keeps the raw weight and projects only invalid forecast probabilities onto $[0,1]$. The fixed-weight identity does not apply to either fitted rule.

## Results

Gains below are in thousandths of CRPS relative to pooling. Fixed weights use exact expectations. Fitted rules use simulation. All rows except “common” include profile-by-date interactions.

| Profile ρ | Units per group | Dates | Match | Half | Estimated mixture | Raw, projected | Constant oracle |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 256 | 4 | −7.40 | −1.85 | −0.93 | −4.11 | 0.00 |
| 0.25 | 4 | 4 | −37.69 | −7.23 | −4.43 | −19.66 | 0.42 |
| 0.25 | 32 | 4 | −6.85 | 0.49 | −0.10 | −3.07 | 1.24 |
| 0.25 | 256 | 4 | −2.99 | 1.45 | 0.57 | −1.09 | 1.64 |
| 0.25 | 256 | 16 | 2.38 | 2.79 | 2.72 | 2.70 | 3.01 |
| 0.25, common | 256 | 4 | 3.84 | 3.16 | 3.87 | 3.87 | 3.91 |
| 1 | 256 | 4 | 63.15 | 50.94 | 63.35 | 63.35 | 63.81 |

For $\rho=0.25$ and four dates with interactions, $B=0.004395$ and $I/D=0.006836$. As $m\to\infty$, full matching still loses 0.002441. The estimated mixture reduces the loss under zero signal but cannot guarantee improvement over pooling.

Run `.venv/bin/python -B code/scripts/icml_scout/profile_risk.py` from the repository root. Seed 20261218 gives 8,192 independent donor panels per setting, with sizes nested within each replicate. The script integrates the independent target exactly using the absolute-distance form of CRPS. Across 48 settings all [moment checks](../../../results/experiments/icml_scout/transfer/profile_moments.csv) and [fixed-weight risks and paired gains](../../../results/experiments/icml_scout/transfer/profile_risk.csv) were within 2.74 Monte Carlo standard errors of theory. Deviations above five standard errors trigger an error. This experiment evaluates empirical CDFs under the stated assumptions. It makes no claim about learned forecasts on real panels.
