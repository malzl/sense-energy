# Forecast Tomography: Coherent Sample Paths from a Foundation Model's Aggregate Answers

*Anonymous draft for internal review, 17 December 2026. Intended venue: ICML 2027, contribution type "General". All experiments in this draft were run on 17 December 2026 with one model family (Chronos-3 Base, and a replication of one table with Chronos-3 Large); Section 7 lists what is still missing and what would stop the paper.*

## Abstract

Time-series foundation models report one distribution for each future step. The questions an operator asks concern the path: the total over a shift, the peak of a day, the first time a limit is crossed, the peak that is left after a battery has discharged, the simultaneous peak of several sites. Per-step distributions leave these almost undetermined. The newest models can be asked a second kind of question: for any set of future steps they return the distribution of the sum, the maximum or the minimum over that set. We study what such answers determine and how to use them. We show that sums over intervals identify the covariance of the path, that maxima over overlapping windows identify maxima over their unions up to a slack that can be computed, and that no question that is symmetric in its steps can identify the direction of time, which is what a question about increments adds. We then audit the one released model with a trained aggregation head, Chronos-3, on 23,537 site-days of hospital electricity demand that no model has seen: its aggregate answers are calibrated at every window length (79 to 82% for a nominal 80%), its per-step intervals are too wide (84%), and no fixed coupling of the per-step forecasts reproduces the aggregate answers. We resolve this contradiction with a training-free reconciliation that moves a set of sample paths until their sums, maxima and minima over about two hundred windows match the model's answers. The paths need no record of past forecast errors. On 31 public tasks they lower the CRPS of the horizon maximum by 29% against a copula built from the series history and by 23% against our re-implementation of a method published last week that asks the model about increments, and the six-loss path score by 10% and 7%. On the hospital sites they lower the CRPS of the daily peak by 13.5% against a rank shuffle on 64 days of each site's own forecast errors, reproduce the model's direct peak forecast to within 0.6%, and move the per-step 80% intervals closer to nominal coverage (82.9% to 81.4% on 64 members). Scenarios summed over the sites of an organisation forecast its simultaneous peak 10% better than the history-based joint shuffle and as well as a direct forecast of the organisation total, while staying coherent with every site. A battery plan chosen from the paths captures 57.3% of the peak reduction that perfect foresight would give, against 49.2% for a plan made from the median forecast.

## 1 Introduction

A forecast is used through questions. A network planner asks how likely it is that demand stays above a rating for more than two hours. A site with a battery asks what peak will remain after a discharge of given power and energy. A retailer asks how much will be sold over the lead time of an order. Each question is about a function of the whole future path, so its answer depends on how the uncertainty at different steps hangs together.

Almost every current time-series foundation model answers a narrower question. Chronos-3, TimesFM-3, TiRex-2, Timestral, t0 and Toto 2.0 all return quantiles for each future step separately. This format is cheap and accurate, and it leaves path questions open to a degree that is easy to underestimate: with the per-step distributions fixed, the probability that the maximum of 48 steps exceeds a level x can lie anywhere between the largest single-step probability and the sum of all of them (Lai and Robbins 1976). A wave of work in the autumn of 2026 therefore adds dependence after the fact. A Gaussian copula with the lag-one autocorrelation of the series history is the accepted baseline (Baron et al. 2025; Choi et al. 2026). PathFM (Yao et al. 2026) is a separately pretrained path generator and introduced fps-bench, a path benchmark over the fev-bench tasks. AskTwice (arXiv 2612.23306, 14 December 2026) queries the frozen model a second time on first differences and reads the dependence of neighbouring steps from the answer.

The model released on 4 December 2026, Chronos-3, changes what can be asked. Besides per-step quantiles it has a trained head that returns, for any subset of forecast steps and for many subsets in one forward pass, the quantiles of the sum, the maximum and the minimum over that subset. The release presents this as a convenience for totals and peaks. It has no paper, and no evaluation of the head against the model's own per-step forecasts.

This paper starts from a different reading of that head. Every answer it gives is a one-dimensional view of the same unknown object, the joint distribution of the future path. A few hundred such views are available for the price of one forward pass. Three questions follow.

1. **What do the answers determine?** Which features of the joint distribution, and which downstream quantities, are fixed by answers about sums, maxima and minima, and which are provably not?
2. **Can the answers be trusted, and do they agree with each other?** AskTwice reports that frozen models answer sum questions incoherently when the question is posed by transforming the input series (in 51 to 72 of 92 windows the forecast variance of a sum exceeds what any coupling of the step forecasts allows). A trained head might behave differently.
3. **How does one turn the answers into one forecast?** An operator needs a single set of scenarios from which every quantity can be read, including quantities the head cannot be asked about, such as ramps, the peak after a discharge, or the peak of a group of sites.

Our findings, in the same order.

- **Identification (Section 3).** Sums over all intervals determine the covariance matrix of the path by an explicit formula, and no smaller family of sums does. Maxima over two windows bound the maximum over their union from both sides, and the bounds meet as the overlap grows; prefix maxima are exactly the first-passage distribution; three window maxima bound the whole distribution of the peak after a discharge. Sums, maxima and minima are all symmetric in their steps, and we show that no family of symmetric questions can identify the law of increments: two path laws can agree on every such answer and differ in which way the series moves. Questions about increments, as in AskTwice, are therefore complementary to aggregate questions and not a substitute.
- **Audit (Section 5.2).** On 23,537 complete site-days of half-hourly hospital demand, held out from every model by construction, the 80% intervals of Chronos-3's aggregate answers contain the realised sum, maximum and minimum 79.0 to 82.1% of the time at every window length from one hour to a day. The per-step 80% intervals contain 84.1%. Completing the per-step forecasts with equal ranks gives 94.8% for the daily sum and 73.1% for the daily maximum; completing them independently gives 52.1% and 42.7%. The answers of one model thus contradict each other, and the contradiction points at the per-step intervals.
- **Reconciliation (Sections 4 and 5).** We represent the forecast by N sample paths and move them until the sorted sums, maxima and minima over every queried window match the answered quantiles, with the per-step quantiles treated as answers of the same standing. The procedure needs one forward pass and a few hundredths of a second of optimisation per forecast. It uses no past forecast errors, so it applies from the first forecast of a new series.

**Contributions.**

1. A framework in which a forecaster is characterised by the questions it answers, with identification results for sum, maximum, minimum and increment questions and a list of coherence conditions that cost nothing to check (Section 3).
2. The first audit of a trained aggregation head against the per-step forecasts of the same model, on public tasks and on data that cannot have been seen in pretraining (Section 5.2).
3. A training-free reconciliation that turns the answers into coherent sample paths, extends to groups of series through the forecast of their total, and reproduces the direct answers while improving quantities that were never asked (Sections 4, 5.3 to 5.6).
4. Evidence on a public path benchmark, on 18,609 hospital site-days, on 756 organisation-days, and in a storage decision (Sections 5.4 to 5.7).

We state plainly what the evidence in this draft does not yet cover: one model size, one model family, a subset of the public benchmark, and a re-implementation of the closest competitor (Sections 6 and 7).

## 2 Related work

**Paths from per-step forecasts.** The Schaake shuffle (Clark et al. 2004) and ensemble copula coupling (Schefzik, Thorarinsdottir and Gneiting 2013) reorder samples of the margins by the ranks of past observations or of a physical ensemble. For foundation models, Baron et al. (arXiv 2510.02224) use a Gaussian copula with correlation ρ^|i−j|, ρ being the lag-one autocorrelation of the context; Choi et al. (arXiv 2609.25980) compare training-free couplings and find that a fixed ρ of 0.9 does almost as well as estimated ones. CPSS (arXiv 2612.00100) trains a small head on a frozen model to emit weighted trajectories. PathFM (arXiv 2610.22358) pretrains a flow-matching generator and introduces fps-bench; its lead over a quantile model with a history copula is within noise by the authors' own account. AskTwice (arXiv 2612.23306) derives a lag-one correlation per step from the widths of the forecasts of levels and of first differences. Its authors report three limits that define our starting point: totals do not improve because they depend on correlations beyond adjacent steps; tail dependence is not identified by the two queries; and further queries on transformed inputs come back incoherent. All of these methods keep the per-step forecasts fixed and add a dependence structure. We use a different source of information, the model's own answers about aggregates, and we do not assume that the per-step forecasts are the part to keep.

**Aggregates as forecasts.** Deshpande and Sarawagi (IJCAI 2022, arXiv 2111.03394) train separate forecasters for window averages and trends and fit a joint Gaussian to all of them by minimising a sum of KL divergences. Our setting differs in three respects: one frozen model answers all questions, the reconciled object is a set of paths with no Gaussian assumption, and maxima and minima are included, which carry the tail information that sums lack. Temporal hierarchies (Athanasopoulos et al. 2017) and probabilistic reconciliation (Ben Taieb, Taylor and Hyndman 2017; Panagiotelis et al. 2023; reconciliation by conditioning, Corani et al. 2021, Zambon et al. 2024) combine forecasts at several aggregation levels; they treat linear aggregates, and their reported gains over strong base forecasts are small (0 to 4%). Hu and Kang (arXiv 2609.15167) show that quantiles of a coherent joint forecast add up only under comonotonicity, which is why reconciliation has to act on distributions and not on reported quantiles. Chronos-3's head goes in the opposite direction to ours: it starts from the per-step quantiles and corrects them to obtain the aggregate.

**What margins determine.** The bounds on the distribution of a maximum given margins are classical (Lai and Robbins 1976; Meilijson and Nádas 1979), as are the Fréchet bounds for joint distributions and the convex-order maximality of the comonotone sum. In forecasting they are cited qualitatively (Perez-Diaz et al., arXiv 2510.19345). We are not aware of an analysis of what the answers of an aggregation head add to them. The operations-research literature on persistency and critical paths may contain related inequalities in other notation; a novelty search for Propositions 2 and 3 is on the list in Section 7.

**Evaluation and decisions.** UseCast (arXiv 2612.07139) finds that quantile-only models fail deployment checks mainly through broken coherence rules, and that scores on functionals and on decisions rank systems differently. Kodaira (arXiv 2612.06888) evaluates Chronos-2-derived probabilities in coincident-peak battery planning. No path method cited above reports a decision outcome; Section 5.7 does.

## 3 What aggregate answers identify

### 3.1 Questions, answers, coherence

Let Y = (Y_1, …, Y_H) be the future values and P their conditional law given the information at issue time. A *question* is a pair (S, a) of a non-empty set of steps S ⊆ {1, …, H} and an aggregate a ∈ {sum, max, min}. Its *answer* is a distribution μ_{S,a} on the real line, reported as quantiles, which is meant to be the law of a_S(Y) = a(Y_t : t ∈ S). Single steps give the usual per-step forecasts. A set of answers is *coherent* if one law P̂ on R^H produces all of them. The *identified set* of a set of answers is the set of all such laws; a quantity is *identified* if it takes the same value on the whole set.

### 3.2 Per-step answers alone

With only the margins F_t known, for every level x

  max(0, 1 − Σ_{t∈S} (1 − F_t(x))) ≤ P(max_{t∈S} Y_t ≤ x) ≤ min_{t∈S} F_t(x),

and both ends are attained by a coupling, for all x at once (Lai and Robbins 1976; Meilijson and Nádas 1979). For 48 Gaussian steps with equal means the expected maximum ranges from 0 to 2.41 standard deviations above the mean. The law of a sum can be any law dominated in convex order by the equal-rank sum. Totals, peaks, durations and first-passage times are therefore not identified by per-step forecasts. The only expectations that are identified are those of functions that are sums of one-step terms, such as the expected energy above a fixed level.

### 3.3 Sums over intervals identify the covariance

**Proposition 1.** Let P have finite second moments and write V(s, t) for the variance of Y_s + … + Y_t, with V(s, t) = 0 for s > t. Then for s < t

  Cov(Y_s, Y_t) = ½ [ V(s, t) − V(s+1, t) − V(s, t−1) + V(s+1, t−1) ].

Hence the answers to the H(H+1)/2 interval-sum questions determine the covariance matrix, and the map from covariance matrices to interval variances is a linear bijection, so no proper sub-family of intervals does. More generally a family 𝒮 of sum questions identifies the covariance if and only if the matrices 1_S 1_Sᵀ, S ∈ 𝒮, span the symmetric matrices.

*Proof.* V(s, t) is the sum of C_ij over the square [s, t]². The four-term combination assigns weight 1 to the two corner cells (s, t) and (t, s) and weight 0 to every other cell, by inclusion and exclusion. ∎

Consequences. (i) The variance of every linear functional is identified, including that of each increment Y_{t+1} − Y_t. (ii) Within the family of Gaussian copulas with the answered margins, the joint law is identified, because for fixed margins the covariance of two steps is strictly increasing in the latent correlation (Hoeffding). (iii) Under stationary dependence of the standardised errors, H window lengths suffice. Sums say nothing direct about joint tails.

### 3.4 Maxima over overlapping windows

Write G_S(x) = P(max_{t∈S} Y_t ≤ x) for the answer to the maximum question on S.

**Proposition 2.** For any two sets of steps A and B and every x,

  G_A(x) + G_B(x) − G_{A∩B}(x) ≤ G_{A∪B}(x) ≤ min(G_A(x), G_B(x)),

with G_∅ = 1. The gap between the two sides is G_{A∩B}(x) − max(G_A(x), G_B(x)).

*Proof.* The event {max over A∪B ≤ x} is the intersection of E = {max over A ≤ x} and F = {max over B ≤ x}. P(E ∩ F) = P(E) + P(F) − P(E ∪ F), and E ∪ F implies {max over A∩B ≤ x}. ∎

For disjoint windows this is the Fréchet bound. For overlapping windows the lower bound rises by 1 − G_{A∩B}(x), and the two sides meet when the overlap carries the risk. Three corollaries matter in practice.

- **First passage.** For a threshold x and T_x the first step with Y_t > x, P(T_x > t) = G_{{1,…,t}}(x). The first-passage law is the collection of prefix-maximum answers; nothing has to be inferred.
- **Peak after a discharge.** If a battery lowers demand by p on a window W, the remaining peak is Z = max(max_W Y − p, max_{W^c} Y), and with δ = G_{{1,…,H}}

  max( δ(x), δ(x+p) − [G_{W^c}(x+p) − G_{W^c}(x)] ) ≤ P(Z ≤ x) ≤ min( G_{W^c}(x), δ(x+p) ).

 Three maximum answers bound the whole distribution of a quantity that depends on the path in a non-trivial way. In a simulation made during the literature survey for this draft (Gaussian AR(1) errors, exact answers; script `aggregate_query_band.py` in the literature notes, not yet re-run independently), the interval for the expected remaining peak was 1.35 to 1.78 standard deviations wide from per-step forecasts and 0.02 to 0.31 wide from these three answers.
- **Tail dependence.** For a pair of steps the maximum answer is the bivariate distribution function on the diagonal, which is what determines upper tail dependence. Sums fix the body of the dependence (Proposition 1); maxima and minima fix its tails.

### 3.5 What no symmetric question identifies

**Proposition 3.** Let 𝒬 be any family of questions (S, φ_S) in which every φ_S is invariant under permutations of its arguments (sums, maxima, minima, order statistics, ranges). For every H ≥ 2 there are laws P ≠ P′ on R^H with the same answer to every question in 𝒬, including all per-step questions, and different laws of the increment Y_2 − Y_1.

*Proof.* Take (Y_1, Y_2) on a 3 × 3 grid with probabilities 1/9 + ε A_ij, A = [[0, 1, −1], [−1, 0, 1], [1, −1, 0]], independent of the remaining coordinates, and let P′ be the law of (Y_2, Y_1, Y_3, …). Both margins of the pair are uniform, so every question whose set contains at most one of the two steps has the same answer. A question whose set contains both is unchanged by the swap because φ_S is symmetric. The increment has the law of its negative under P′, and A is antisymmetric, so the two increment laws differ. ∎

The proposition explains a division of labour. AskTwice proves the converse limitation for its own queries: levels and adjacent differences do not determine the law of the horizon sum. Aggregate questions see how large values cluster; increment questions see in which direction the series moves. Section 5.3 shows the consequence on a time-irreversible process, and our method accepts increment answers as further constraints.

### 3.6 Sharp bounds as a linear programme

For a target quantity g and answers μ_k to questions φ_k, the largest value of E g over the identified set equals the smallest value of Σ_k ∫ ψ_k dμ_k over functions with Σ_k ψ_k(φ_k(y)) ≥ g(y) for all y (duality of a transport problem with prescribed laws of several functionals; on finite supports, linear-programming duality). Two readings are useful. A quantity is identified exactly when it can be sandwiched arbitrarily tightly between sums of one-dimensional functions of the asked aggregates. And the width of the identified interval is a number that can be computed for a given set of answers, so that the value of asking a further question can be measured before it is asked. Section 5.8 reports a first, approximate version of this computation on real answers.

### 3.7 Coherence conditions that cost nothing to check

Any coherent set of answers satisfies: (i) the mean of a sum answer equals the sum of the per-step means; (ii) a sum answer is dominated in convex order by the equal-rank sum, so its spread cannot exceed the sum of the per-step spreads; (iii) the τ-quantile of a maximum answer is at least the largest per-step τ-quantile, and correspondingly for minima; (iv) maxima over nested windows are stochastically ordered; (v) the inequality of Proposition 2. Chronos-3's head enforces (iii) by construction and nothing else.

## 4 Reconciling a forecaster's answers

**Objective.** We look for a law P̂ with N equally weighted atoms x^1, …, x^N ∈ R^H that minimises

  L(P̂) = Σ_{(S,a)} w_{S,a} · W_2²( a_S # P̂, μ_{S,a} ),

the sum of squared 2-Wasserstein distances between the law of each aggregate under P̂ and the answered law. For one-dimensional laws W_2² is the mean squared difference between the sorted values a_S(x^n) and the answered quantile function read at the plotting positions (n − ½)/N, so L is an explicit function of the N × H matrix of path values, differentiable almost everywhere: a sum passes its gradient to all steps of the window, a maximum to the step that attains it. Sums are compared per step of their window so that long windows do not dominate. This is the projection of a set of answers onto the coherent ones in the sense of Section 3.1, and it is the same object as tomographic reconstruction: an N-point distribution recovered from many one-dimensional views.

**Two variants.** *Reconciliation* treats the H per-step answers as questions like any other and gives every answer the same weight; nothing is tuned. *Reordering* keeps the per-step forecasts exactly: after the optimisation, the n-th smallest path value at each step is replaced by the n-th of N stratified draws from that step's forecast, so that only the ranks, the copula, come from the optimisation. Reordering isolates the dependence information in the answers; reconciliation also lets the aggregate answers correct the per-step forecasts.

**Initialisation and optimiser.** The objective is not convex. We start from a one-parameter coupling: N stratified draws per step ordered by a Gaussian AR(1) process whose parameter is chosen, per forecast, from a grid of twelve values to minimise L. This start is itself a zero-history coupling and is reported as a method of its own. From there we run 200 to 300 steps of Adam on the path matrix. On an A100, 64 paths over 48 steps with 221 questions take a few hundredths of a second per forecast in batches of 96.

**Groups of series.** For m series with a common parent, for example the sites of an organisation, we first reconcile each series alone. The joint scenarios are pairings of whole paths across series, which leaves every series' own reconciled law untouched. The pairing is chosen so that the summed scenarios match the model's answers for the parent series (its per-step forecasts and its window sums, maxima and minima): a one-factor Gaussian coupling of the paths' daily totals with its parameter chosen per forecast, followed by greedy swaps that lower the mismatch. The scenarios are coherent by construction: the organisation's scenario is the sum of its sites' scenarios.

**Increment answers.** When the model is also queried on first differences, the sorted increments x_t^n − x_{t−1}^n are matched to the answered increment quantiles by a further term of the same form.

## 5 Experiments

### 5.1 Setup

**Model.** Chronos-3 Base (473M parameters; weights and code are public), context up to 8,192 steps, raw forward pass: cross-learning across the batch, symmetric averaging and context upsampling are off, as the library itself requires when the aggregation head is used. One forward pass returns the 103 per-step quantiles and, for every mask, the quantiles of sum, maximum and minimum, of which we keep 25 levels from 0.005 to 0.995.

**Hospital data.** A restricted panel of half-hourly electricity imports at 77 clinical sites of 18 hospital organisations in England (11 acute hospitals, 26 other inpatient sites, 40 other clinical sites; 11 sites have on-site generation, so their import shows abrupt level shifts). The data have never been released, so no model can have seen them. Forecasts are issued at 16:30 for the 48 half-hours of the next local day, on every day from 1 June 2025 to 8 May 2026; the protocol, panel and case list were frozen on 13 December 2026 for a separate study, before this work began. Of 25,377 eligible site-days, 23,537 have a complete target day (audit), and 18,609 also have at least 64 earlier complete days of the same site in the test year, which the history-based baselines need; these 18,609 site-days on 277 days are the comparison set. The question set has 221 masks: 128 contiguous windows of 2, 4, 8, 16, 24 and 48 half-hours and 93 pairs of steps at lags 2 to 24. Another 48 masks are held out and never used for fitting.

**Public data.** The 31 tasks of fps-bench (the 94 fev-bench tasks scored by PathFM) that have a univariate target and no covariates: electricity (ERCOT at four resolutions), traffic and mobility, cloud workloads, retail, epidemiology, tourism and macroeconomic series, with horizons from 5 to 288 steps. Up to 256 item-windows per task, evenly spaced, with complete truth. We re-implemented the six fps-bench losses from the public scorer: energy score, energy score of increments, variogram score of order 0.5, CRPS of the horizon total and maximum, each scaled by the seasonal error, and CRPS of the first-passage time above the recent maximum. Losses are divided by the Seasonal Naive losses published with the benchmark and summarised by geometric means; skill is one minus the geometric mean over tasks and losses. 32 paths, as in the benchmark.

**Couplings compared.** All use the same stratified draws of the per-step forecasts unless stated.

| Name in the tables | Dependence taken from | History needed |
|---|---|---|
| Independent | nothing | none |
| Equal ranks | nothing (comonotone) | none |
| History copula | Gaussian AR(1), lag-one autocorrelation of the context (Baron et al.) | context only |
| Difference-query copula | lag-one correlation per step from a second query on first differences, Student-t(8) sampler (after AskTwice; our re-implementation omits the paper's value-to-latent calibration step) | none |
| Rank shuffle on past errors | ranks of the site's forecast errors on its last 64 days (Schaake shuffle); hospital data only | 64 days of forecasts and outcomes |
| Tuned AR(1) copula | Gaussian AR(1) with the parameter that scored best on the site's earlier days; hospital data only | all earlier days |
| Rank shuffle, recalibrated margins | as the rank shuffle, with the spread of the margins rescaled by the factor that scored best on earlier days | all earlier days |
| One-parameter implied coupling | Gaussian AR(1), parameter chosen per forecast to match the aggregate answers | none |
| Reordering (ours) | aggregate answers; per-step forecasts kept exactly | none |
| Reconciliation (ours) | aggregate answers; all answers reconciled | none |

**Statistics.** Hospital scores are in units of the site's mean half-hourly import, times 100. A site's score is the mean over its days and the panel score is the mean over sites. Intervals are 95% from 3,999 draws of 14-day date blocks, the same blocks for all sites. On public tasks, contrasts are relative changes of the geometric-mean loss with a bootstrap over tasks.

### 5.2 The aggregate answers are calibrated at every window length; the per-step intervals are not

![Coverage for window sums](figures/coverage_sum.png)
![Coverage for window maxima](figures/coverage_maximum.png)
![Coverage for window minima](figures/coverage_minimum.png)

*Figure 1. Share of 23,537 hospital site-days on which the realised window sum (top), maximum (middle) and minimum (bottom) lies inside the central 80% interval, by window length. Solid: the model's direct aggregate answer. Dashed: the per-step forecasts completed with equal ranks. Dotted: completed independently. At a window of one step all three coincide with the per-step forecast. Bands are 95% intervals from 14-day blocks; the horizontal line is the nominal 80%.*

| Window (half-hours) | 1 | 2 | 4 | 8 | 16 | 24 | 48 |
|---|---|---|---|---|---|---|---|
| Sum, aggregate answer | 84.1 | 80.9 | 80.9 | 81.1 | 81.6 | 81.4 | 81.6 |
| Sum, equal ranks | 84.1 | 86.4 | 88.3 | 90.1 | 92.3 | 93.4 | 94.8 |
| Sum, independent | 84.1 | 78.5 | 74.2 | 70.2 | 63.6 | 58.2 | 52.1 |
| Maximum, aggregate answer | 84.1 | 82.1 | 81.5 | 81.3 | 81.4 | 81.1 | 81.2 |
| Maximum, equal ranks | 84.1 | 84.1 | 83.0 | 81.3 | 78.6 | 75.7 | 73.1 |
| Maximum, independent | 84.1 | 75.0 | 66.7 | 60.8 | 56.8 | 50.1 | 42.7 |
| Minimum, aggregate answer | 84.1 | 81.7 | 80.8 | 80.4 | 80.2 | 79.2 | 79.0 |
| Minimum, equal ranks | 84.1 | 84.4 | 84.0 | 83.1 | 82.0 | 80.7 | 77.4 |
| Minimum, independent | 84.1 | 75.0 | 65.9 | 57.6 | 51.4 | 47.5 | 30.8 |

The aggregate answers hold their nominal coverage within two points for all three aggregates and all window lengths. The per-step intervals are too wide, and the two naive completions drift in opposite directions as the window grows. Two further checks point the same way. The mean of the answered daily sum is closer to the outcome than the sum of the per-step means (mean absolute error per half-hour 7.74 against 8.10). And for windows of two half-hours the answered sum is narrower than the per-step forecasts would give even under independence in 60% of forecasts; the condition that the spread of a sum cannot exceed the equal-rank spread is violated in under 0.1%. So the incoherence that AskTwice found for sum queries on transformed inputs (variance above the feasible range in most windows) does not occur with a trained head; what occurs is the reverse, a per-step forecast that is too wide for the model's own answers about short windows. This is why reconciling all answers does better than reordering fixed margins in what follows.

On the CRPS of the daily peak, the direct answer scores 14.70, against 17.09 for the rank shuffle on past errors, 19.67 for equal ranks and 37.27 for independence (18,609 site-days). The answers on the 48 held-out masks are reproduced by the reconstructed paths without having been used (Section 5.5).

### 5.3 Known joint laws are recovered from aggregate laws alone

Before using a real model's answers we checked that the reconstruction recovers known dependence when the answers are exact. Five laws on 48 steps were sampled 60,000 times; the reconstruction saw only the exact per-step quantiles and the exact quantiles of sum, maximum and minimum over the 221 masks, and returned 256 paths (reordering variant, started from the one-parameter coupling, 3,000 steps). Distances are energy distances to 4,000 fresh draws of the truth, times 1,000; "fresh sample" is the distance of 256 true paths and marks the noise floor.

| Law | Independent | Equal ranks | One-parameter | Reconstruction | Fresh sample | Rank correlation at lags 1 and 8: reconstruction (truth) |
|---|---|---|---|---|---|---|
| Gaussian copula, AR(1) 0.9 | 1.82 | 5.77 | 0.16 | 0.13 | 0.43 | 0.84, 0.43 (0.89, 0.42) |
| Gaussian copula, long memory plus blocks | 1.25 | 6.07 | 0.38 | 0.14 | 0.23 | 0.63, 0.37 (0.65, 0.38) |
| Student-t copula, 3 d.o.f. | 1.10 | 6.51 | 0.31 | 0.21 | 0.15 | 0.73, 0.14 (0.77, 0.15) |
| Two-state switching level | 29.65 | 9.17 | 2.32 | 0.55 | 0.58 | 0.89, 0.68 (0.91, 0.68) |
| Sawtooth (time-irreversible) | 4.10 | 20.69 | 3.81 | 0.74 | 0.72 | 0.66, −0.48 (0.66, −0.49) |

The reconstruction is at or below the noise floor on three laws and within 0.06 of it on the other two. The three include a bimodal switching process of the kind that on-site generation produces, where a one-parameter copula fails. Three limits showed. (i) The correlation of neighbouring steps is recovered with a downward bias (0.84 for 0.89), so the law of the largest increment is recovered poorly on the smooth processes; this is the quantity an increment query supplies. (ii) On the sawtooth process the largest increment stays 50 times further from the truth than a fresh sample, as Proposition 3 predicts. (iii) Started from independent draws instead of the one-parameter coupling, the optimiser reaches the same solution on four laws and a poor one on the switching law (distance 5.44): the objective is not convex and the start matters.

### 5.4 Public tasks: lower path losses than the history copula and than the difference query

| Coupling (Chronos-3 Base margins) | Energy score | Energy score of increments | Variogram | Total | Maximum | First passage | Skill |
|---|---|---|---|---|---|---|---|
| Independent | 0.570 | 0.741 | 0.466 | 0.557 | 0.903 | 0.453 | 0.404 |
| Equal ranks | 0.564 | 0.666 | 0.529 | 0.586 | 0.745 | 0.444 | 0.419 |
| History copula | 0.556 | 0.593 | 0.412 | 0.522 | 0.724 | 0.415 | 0.474 |
| Difference-query copula | 0.549 | 0.578 | 0.396 | 0.507 | 0.663 | 0.397 | 0.494 |
| One-parameter implied coupling | 0.546 | 0.575 | 0.391 | 0.518 | 0.583 | 0.382 | 0.508 |
| Reordering (ours) | 0.545 | 0.580 | 0.388 | 0.503 | 0.568 | 0.366 | 0.516 |
| Reconciliation (ours) | 0.543 | 0.579 | 0.383 | 0.498 | 0.512 | 0.360 | 0.528 |
| Reconciliation with increment answers (ours) | 0.542 | 0.570 | 0.383 | 0.498 | 0.512 | 0.360 | 0.530 |
| *PathFM-300M, authors' published losses* | *0.555* | *0.578* | *0.388* | *0.518* | *0.539* | *0.398* | *0.510* |

*Table 2. Geometric-mean ratio of each loss to Seasonal Naive over 31 public tasks (lower is better) and skill (higher is better). The last row uses the per-task losses published by the PathFM authors, which come from a different model, all items and their own sampling; it is shown for orientation and is not a like-for-like comparison.*

![Change of each loss on public tasks](figures/public_losses.png)

*Figure 2. Change of each task's loss when the reconciled paths replace the history copula (grey) or the difference-query copula (blue); one point per public task, with the distribution over the 31 tasks. Diamonds are the mean change with a 95% interval from a bootstrap over tasks.*

Paired over tasks, reconciliation against the history copula changes the six-loss mean by −10.4% (−14.5 to −6.6), the CRPS of the maximum by −29.2% (−40.3 to −17.3), of the first passage by −13.4% (−18.9 to −8.2), of the total by −4.7% (−7.8 to −2.0) and the variogram score by −7.0% (−10.3 to −4.0). Against the difference-query copula the changes are −6.7% (−10.2 to −3.5) overall, −22.7% (−35.0 to −11.4) for the maximum, −9.5% (−13.8 to −5.8) for the first passage, −1.8% (−3.3 to −0.6) for the total and −3.3% (−5.3 to −1.4) for the variogram score. The energy score of increments is the one loss on which reconciliation alone does not improve on the difference query (+0.1%, −1.6 to +3.0); with the increment answers added it does (−1.5%, −1.9 to −1.1), as Section 3.5 leads one to expect. In skill units the step from the difference query to reconciliation (0.494 to 0.528) is larger than the step from the history copula to the difference query (0.474 to 0.494).

The gains grow with the horizon. On the 16 tasks with 24 or more steps, skill is 0.388 for the history copula, 0.418 for the difference query and 0.480 for reconciliation, and the maximum loss ratio falls from 0.913 and 0.823 to 0.520. On the 15 shorter tasks the three lie within 0.025 of each other (0.552, 0.564, 0.575). This is the pattern the theory predicts: far dependence and tails matter more over long horizons, and they are what the aggregate answers carry.

### 5.5 Hospital sites: no error history, and better than 64 days of it

| Coupling | Daily peak | Peak after discharge | Daily energy | Daily minimum | Largest ramp | Daily range | Breadth of peak | Energy score | Variogram |
|---|---|---|---|---|---|---|---|---|---|
| Independent | 37.27 | 34.97 | 318.7 | 19.62 | 60.38 | 59.28 | 512.9 | 14.15 | 4.11 |
| Equal ranks | 19.67 | 17.74 | 300.2 | 6.76 | 20.38 | 25.08 | 591.2 | 13.37 | 3.68 |
| Rank shuffle on past errors (64 days) | 17.09 | 16.40 | 280.4 | 7.96 | 17.09 | 22.09 | 276.7 | 13.05 | 3.48 |
| Rank shuffle, recalibrated margins | 16.33 | 15.68 | 279.0 | 7.26 | 15.07 | 19.89 | 263.3 | 12.92 | 3.40 |
| Tuned AR(1) copula | 16.39 | 15.58 | 290.7 | 6.15 | 12.79 | 17.31 | 276.8 | 12.93 | 3.39 |
| One-parameter implied coupling (no history) | 15.94 | 15.26 | 285.7 | 6.68 | 12.05 | 17.71 | 265.0 | 12.93 | 3.40 |
| Reordering (ours, no history) | 15.42 | 14.92 | 278.3 | 6.47 | 12.72 | 17.83 | 238.4 | 12.90 | 3.40 |
| Reconciliation (ours, no history) | 14.78 | 14.26 | 275.8 | 5.60 | 11.65 | 16.02 | 235.8 | 12.78 | 3.32 |
| *Direct aggregate answer (not a path forecast)* | *14.70* | – | *274.5* | *5.47* | – | – | – | – | – |

*Table 3. CRPS of functionals of the next day's path and two path scores on 18,609 hospital site-days (77 sites, 277 days, 64 members; units of the site's mean half-hourly import, times 100; lower is better). Peak, energy and minimum are scored from 25 quantiles so that the direct answer is comparable. The first two rows and the last four use no record of past forecast errors.*

![Change of each score on the hospital sites](figures/hospital_functionals.png)

*Figure 3. Change of each score against the rank shuffle on past errors, with 95% intervals from 14-day blocks, on the hospital sites. Grey: the same shuffle with margins recalibrated on history. Light blue: reordering from the aggregate answers with the per-step forecasts kept. Dark blue: reconciliation of all answers.*

**Against 64 days of error history.** Reconciliation lowers the CRPS of the daily peak by 13.5% against the rank shuffle on past errors (95% interval 12.2 to 14.6; better at 76 of 77 sites), of the peak after a two-hour discharge by 13.1% (11.9 to 14.1), of the daily minimum by 29.6% (26.3 to 33.0), of the largest ramp by 31.8% (28.4 to 35.2), of the daily range by 27.5% (25.4 to 29.5), of the breadth of the peak by 14.8% (13.2 to 16.4) and of the daily energy by 1.6% (1.2 to 2.0). The energy score falls by 2.1% and the variogram score by 4.6%; these two scores move little between any two reasonable couplings, as others have found.

**Against the strongest history-based alternatives.** Recalibrating the margins on history before the shuffle recovers a third of the gap (peak −4.4%). Reconciliation stays 9.5% ahead of it on the peak (8.5 to 10.4), 9.1% on the peak after discharge and 22.7% on the ramp. Against an AR(1) copula whose parameter is tuned for each site on all its earlier days, reconciliation is 9.8% better on the peak (8.2 to 11.4), 8.5% on the peak after discharge (7.1 to 9.9), 5.1% on the daily energy, 8.9% on the minimum, 8.9% on the ramp and 14.8% on the breadth of the peak. No history-based coupling is ahead on any quantity.

**Reordering against reconciliation.** Keeping the per-step forecasts fixed gives about two thirds of the gain on the peak (−9.7% against the shuffle, 8.6 to 10.8) and loses to the tuned AR(1) copula on the daily minimum (+4.9%, 3.2 to 6.6) and the range (+3.0%). Reconciling the per-step answers as well improves on reordering for every quantity (peak −4.1%, 3.7 to 4.5; minimum −13.4%; ramp −8.5%). This is the practical content of Section 5.2: the per-step forecasts are the answers that were off.

**The paths reproduce the direct answers.** The daily peak read from the reconciled paths scores 14.78, the model's direct answer 14.70: a difference of 0.6% (0.4 to 0.8). For the rank shuffle the difference is 16.2%. On the 48 held-out masks, which were never used for fitting, the reordered paths score 12.46 on maxima against 12.30 for the direct answers and 12.75 for the rank shuffle (sums 7.20, 7.14, 7.24; minima 6.44, 6.27, 6.79). One set of paths therefore stands in for every answer the head gives, asked or not.

**Per-step forecasts are repaired, slightly.** Read from 64 members, the per-step 80% interval covers 82.9% with the model's margins and 81.4% after reconciliation (the model's own quantiles: 84.1%; history-based recalibration overshoots to 78.0%). Per-step CRPS changes by −0.3% (−0.35 to −0.19). The correction comes from the model's own answers about short windows and uses no outcomes.

**By type of site.** The reduction in peak CRPS against the rank shuffle is 8.1% at the 11 acute hospitals (4.0 to 12.1), 17.9% at the 26 other inpatient sites (16.9 to 18.9) and 13.2% at the 40 other clinical sites (11.7 to 15.0); 9.0% at the 11 sites with on-site generation (5.3 to 12.3) and 14.7% at the others (13.6 to 16.0). At least 91% of the sites in every group improve.

**Model size.** With Chronos-3 Large (1.5B parameters, same 8,192-step context) on every third site-day of the comparison set (6,203 site-days), the pattern is the same: reconciliation lowers the CRPS of the daily peak by 15.1% against the rank shuffle (13.1 to 16.8) and by 10.8% against the shuffle with recalibrated margins (9.1 to 12.2), the peak after discharge by 14.8% and the largest ramp by 34.4%; the peak read from the paths is within 0.7% of the direct answer (0.3 to 1.1), and per-step coverage moves from 83.0% to 81.6% on 64 members (the model's quantiles: 84.2%).

**The one-parameter coupling.** A single parameter per forecast, read from the aggregate answers, already beats the rank shuffle on the peak by 6.7% (5.2 to 8.2) without any history. It is worse on the daily energy (+1.9%), because one decay rate cannot represent what the answers say about short and long windows at once; the full reconciliation removes that deficit.

### 5.6 Organisations: coherent scenarios match the direct forecast of the total

Twelve organisations have between 2 and 16 sites in the panel. On 756 organisation-days (every second day on which all sites of an organisation are eligible and complete and 64 earlier such days exist) we built 64 joint scenarios for all sites and summed them. Scores are in units of the organisation's mean half-hourly import, times 100, with equal weight per organisation.

| Scenarios for the organisation | Simultaneous peak | Daily energy | Daily minimum | Per-step CRPS |
|---|---|---|---|---|
| Sites independent in time and across sites | 33.93 | 314.2 | 13.11 | 7.01 |
| Rank shuffle on each site's own past days, sites paired at random | 12.56 | 252.5 | 5.11 | 7.01 |
| Rank shuffle on shared past days (history-based joint coupling) | 12.80 | 253.5 | 5.30 | 7.03 |
| Reordered site paths (ours), sites paired at random | 11.57 | 248.6 | 4.09 | 7.01 |
| Reordered site paths, pairing chosen from the organisation's forecast (ours) | 11.50 | 248.9 | 4.06 | 7.00 |
| *Direct forecast of the organisation total (not coherent with the sites)* | *11.37* | *250.3* | *3.68* | *7.08* |

Against the history-based joint coupling, the coherent scenarios lower the CRPS of the simultaneous peak by 10.2% (16.0 to 4.6), of the peak after a discharge by 8.5% (14.2 to 3.3), of the daily minimum by 23.5% and of the largest ramp by 27.5%, in 10 of 12 organisations or more. Against the direct forecast of the organisation total they are statistically indistinguishable on the peak (+1.1%, −1.2 to +3.9) and slightly better per step (−1.1%, −2.0 to −0.4); the history-based coupling is 12.6% worse than the direct forecast on the peak (7.2 to 18.4). The site scenarios in this run use the reordering variant.

One result is negative and worth stating. Choosing the pairing of sites from the organisation's forecast changes the peak score by −0.6% (−1.1 to +0.0) against pairing at random. Forecast errors of different sites are close to independent in this estate (the implied cross-site parameter has a median of 0.2), so nearly all of the gain comes from the dependence over time within each site. The cross-series step needs a test on data with stronger common shocks (Section 7).

### 5.7 A decision: the day-ahead ceiling of a peak-shaving battery

Each site has a simulated battery with power equal to 20% of its mean import and energy for two hours at that power, full at midnight. At 16:30 the operator fixes one import ceiling for the next day; during the day the battery discharges whenever import exceeds the ceiling. A ceiling that is too low empties the battery before the peak, one that is too high leaves energy unused. Each ensemble chooses the ceiling that minimises the mean simulated peak over its 64 paths; the outcome is computed on the metered day. Capture is the realised peak reduction as a share of the reduction with perfect foresight. 4,653 site-days (every fourth of the comparison set).

| Ceiling chosen from | Capture (%) |
|---|---|
| Equal-rank paths | 48.6 |
| Median forecast (no scenarios) | 49.2 |
| Independent paths | 49.6 |
| One-parameter implied coupling | 54.6 |
| Rank shuffle on past errors | 55.8 |
| Rank shuffle, recalibrated margins | 56.4 |
| Reordering (ours) | 57.0 |
| Reconciliation (ours) | 57.3 |

Reconciliation captures 1.5 points more than the rank shuffle on past errors (0.7 to 2.3), 0.9 more than the shuffle with recalibrated margins (0.2 to 1.6) and 8.0 more than the plan from the median forecast (6.9 to 9.2). The decision is where the practical size of the effect shows: a good coupling is worth 6 to 8 points of capture over no coupling, and the difference between good couplings is one to two points. Reconciliation is the best of them and the only one among the top four that needs no error history. We regard the second statement as the more important.

### 5.8 How far the answers narrow questions that were not asked

For 384 site-days we searched for the smallest and largest forecast mean of several path quantities, first over couplings of the per-step forecasts alone, then over ensembles that match the aggregate answers about as well as the reconciliation does (mismatch at most 1.25 times its value). Both searches are local and can miss the extremes, so both widths are lower bounds; the comparison is indicative and the linear programme of Section 3.6 is the planned replacement.

| Quantity (mean over site-days, units as above) | Width from per-step forecasts | Width with aggregate answers |
|---|---|---|
| Daily peak (asked directly) | 57.3 | 12.1 |
| Peak after a two-hour discharge (not asked) | 60.6 | 14.5 |
| Largest half-hourly ramp (not asked) | 95.9 | 27.4 |
| Daily range (not asked) | 85.2 | 10.0 |
| Largest four-hour mean (not asked) | 19.2 | 16.4 |

The expected peak after a discharge, a quantity no head returns, is pinned almost as tightly as the daily peak that was asked for directly, and about four times more tightly than by the per-step forecasts. The expected energy above a fixed level and the expected daily energy have zero width in both columns, as they must: they are sums of one-step terms.

## 6 Discussion and limitations

**What the result is.** The newest generation of foundation models answers questions about aggregates. Those answers are not only a convenience. On data the model cannot have seen they are better calibrated than the per-step forecasts they were derived from, they contradict any simple completion of those forecasts, and a few hundred of them determine a set of paths from which unasked quantities can be read more accurately than from paths built on two months of forecast errors. The per-step quantiles were the part to revise.

**What it is not.** It is not a new source of information about the future: the reconciled paths contain what the model's head already knew. The gains over strong history-based couplings on the hospital sites are of the order of 10 to 15% for peaks and one to two points of decision capture, not multiples. The method depends on a model that answers aggregate questions well; AskTwice's negative result for sum queries on models without a trained head suggests that this capability does not come for free.

**Limits of the evidence.**

1. One model family. All tables use Chronos-3 Base with 8,192 steps of context; Chronos-3 Large was run on a third of the hospital comparison set only (Section 5.5). The Large model with 32,768 steps, the reference on the hospital data, has not been run.
2. The public comparison covers 31 of the 94 fps-bench tasks (univariate, no covariates), up to 256 item-windows per task, our own implementation of the scorer, and stratified draws; the official protocol uses all items and 32 independent draws.
3. The difference-query baseline is our re-implementation of AskTwice from the paper text without its calibration step; its code is not public. PathFM was not run; its row comes from published losses under another protocol.
4. The hospital comparison set requires 64 earlier days and so excludes the first weeks of the test year, the period in which a method without history has its natural advantage.
5. The optimiser is a local search on a non-convex objective. We have no guarantee of reaching the projection, and Section 5.3 shows a case where the start decides.
6. Propositions 1 to 3 are elementary. Their novelty relative to the operations-research literature on dependence bounds has not been checked.
7. The hospital data are restricted. Code, aggregate tables and the public experiments can be released; the site series cannot.
8. Chronos-3 has no paper. Its authors hold the head and a path benchmark, and a paper from them that covers part of this ground is likely.

## 7 What remains before submission, and what would stop it

| Step | Purpose | Stop or reposition if |
|---|---|---|
| Full fps-bench (94 tasks, all items, official scorer, 32 independent draws), Chronos-3 Large, covariate and multivariate tasks | make the public claim on the benchmark's own terms | reconciliation does not beat the difference query on the maximum and first-passage losses with paired intervals excluding zero |
| Faithful AskTwice (with its calibration step) and PathFM-300M run locally | like-for-like baselines | either one matches reconciliation on the six-loss mean |
| A second model: train only an aggregation head on a frozen open model without one (public pretraining data), or test coarse-resolution queries | show the result is not a property of one vendor's head | the head cannot be trained to calibrated answers; the claim is then restricted to models with native heads |
| Hospital data with Chronos-3 Large, leads of 2 to 14 days (paths of 336 to 672 steps), and the first weeks of a site without history | the long-horizon and cold-start cases the theory favours | no gain over the tuned AR(1) copula at long leads |
| A frozen, pre-registered run on hospital readings after 8 May 2026 | evidence that cannot be argued with (the lesson of prospective tests in health forecasting) | — |
| Sharp identified intervals by linear programming on real answers; coherence-violation rates (Section 3.7) on public tasks | replace the local search of Section 5.8; give the audit a public counterpart | — |
| Groups of series on public hierarchies (tourism, retail) and on a public feeder-to-substation panel | test the cross-series step where common shocks are strong | pairing from the parent forecast adds nothing there either; the hierarchy claim is then limited to coherence at no loss |
| Closed-loop version of the battery decision; a lead-time-demand decision on retail data | a second decision class | — |
| Novelty search for Propositions 2 and 3; proofs in full | theory section | results found in prior work are cited as such |

## Appendix A. Protocol details

- **Mask family, hospital runs (221 masks).** Contiguous windows of 2, 4, 8, 16, 24 and 48 half-hours with strides 1, 1, 2, 4, 6 (47, 45, 21, 9, 5 and 1 windows); pairs of steps at lags 2, 4, 8, 16 and 24 with every second start (23, 22, 20, 16, 12 pairs). Held out: 24 windows of 3, 6, 12 and 32 steps and 24 scattered sets of 3, 6 and 12 steps.
- **Mask family, public runs.** Sliding windows at dyadic lengths below the horizon (up to 32 positions per length), up to 16 prefixes, pairs at dyadic lags (up to 16 positions per lag), and the full horizon; 12 masks at a horizon of 5 and 399 at a horizon of 288.
- **Weights.** Every answer has weight one; sums are divided by the squared number of steps in their mask. In reconciliation the per-step term has weight H/(3K) for K masks, which gives each per-step answer the weight of one aggregate answer.
- **Margin draws.** N stratified draws at probabilities (n − ½)/N from the piecewise-linear quantile function through the 103 levels, constant beyond the outermost levels.
- **Functionals on the hospital sites.** Daily peak, energy and minimum; largest absolute change between consecutive half-hours (ramp); range; largest four-hour mean; energy above the peak of the median profile; lowest attainable peak with discharge power 20% of mean import and energy for two hours (peak after discharge); number of half-hours above 90% of the path's peak (breadth of the peak); time of the peak.
- **Tuned AR(1) copula.** For each site and day, the parameter among twelve whose paths had the lowest mean of three scaled scores (peak, energy, minimum) on the site's earlier scored days.

## Appendix B. Directions considered and set aside

The direction was chosen after a survey of ten areas (notes with sources are in `results/experiments/icml_scout/literature/`) and pilot checks on the hospital data. The alternatives, with the reason each was not chosen as the main line:

| Direction | Evidence | Why not the main line |
|---|---|---|
| Known-future event flags and what a model needs to use them | on the hospital data a holiday flag helps only when labelled holidays are in the context | published for calendar encodings in October 2026 (arXiv 2610.13676) and audited in eight further papers; the hospital result is in the companion data paper |
| What 32,768 steps of context buy, and cheaper substitutes | history length is the largest lever on the hospital data at long leads | no method beyond the model's own long context; reads as an analysis; profile covariates are published |
| Context chosen by operating regime for sites with on-site generation | forecasts recover within two days of a level shift; the shift itself is not predictable from history | little headroom: the error sits on the first day |
| Fine-tuning, ensembling, recalibration, classical reconciliation, test-time adaptation | each gives 0 to 5% here and in the 2026 literature | the regime that earned the earlier weak rejects |
| Pretrained forecasters as counterfactual estimators for dated site interventions (zero-shot synthetic control) | an open and well-rated niche; the meter data contain dated interventions | a different paper (causal estimation, not forecasting); a candidate for a second machine-learning paper |
| A law for what a frozen forecaster gains from sibling series, for new sites | held-out-organisation results exist in the project | cross-series in-context use is weak in current models; gains reported elsewhere are uneven |
| A pre-registered prospective audit of leaderboard models on unseen data | strongest evaluation template in the health literature | adopted as part of the plan (Section 7), not as the contribution |
| A small specialist model trained on a synthetic prior with switching regimes | documented single-GPU successes for specialists | five weeks is short for a new training pipeline; an earlier latent-space attempt failed |

## Appendix C. Reproduction

All code is in `code/scripts/icml_scout/`; outputs are in `results/experiments/icml_scout/`. The model runs need the Chronos 3.0.0 environment and one GPU; the reports need only the project environment.

| Result | Script | Output |
|---|---|---|
| Per-step and aggregate answers, hospital sites and organisations | `tomo_infer.py` (`--level site`, `--level trust`) | `tomography/cache/` |
| Audit of coverage (Figure 1, Section 5.2) | `tomo_audit.py` | `tomography/audit_coverage.csv` |
| Synthetic recovery (Section 5.3) | `tomo_synthetic.py` | `tomography/synthetic_recovery.csv` |
| Public tasks (Section 5.4) | `pub_data.py`, `pub_paths.py`, `pub_report.py` | `public/` |
| Hospital sites, couplings with fixed margins | `tomo_paths.py`, `tomo_report.py` | `tomography/scores_base_c8192_test_full.parquet`, `levels_*.csv`, `paired_*.csv` |
| Hospital sites, reconciliation and recalibrated baselines (Section 5.5) | `tomo_variants.py`, `tomo_variants_report.py` | `tomography/scores_variants_*.parquet`, `paired_variants_*.csv` |
| Organisations (Section 5.6) | `tomo_trust.py` | `tomography/scores_trust_base_c8192.parquet` |
| Battery decision (Section 5.7) | `tomo_decision.py` | `tomography/decision_base_c8192_test.parquet` |
| Identified intervals (Section 5.8) | `tomo_identified.py` | `tomography/identified_base_c8192.parquet` |
| Figures | `results/papers/icml_query_reconciliation/figure_code/` | `figures/` (PDF, PNG and data for each) |

## References

Athanasopoulos, Hyndman, Kourentzes, Petropoulos (2017). Forecasting with temporal hierarchies. *European Journal of Operational Research* 262.
Baron et al. (2025). Copula sample paths from quantile forecasts. arXiv 2510.02224.
Ben Taieb, Taylor, Hyndman (2017). Coherent probabilistic forecasts for hierarchical time series. *ICML*.
Choi, Jang, Lee, Kim (2026). Interweaving marginals into multivariate sample paths. arXiv 2609.25980.
Clark, Gangopadhyay, Hay, Rajagopalan, Wilby (2004). The Schaake shuffle. *Journal of Hydrometeorology* 5.
Corani, Azzimonti, Augusto, Zaffalon (2021). Probabilistic reconciliation of hierarchical forecast via Bayes' rule. *ECML PKDD*.
Deshpande, Sarawagi (2022). Coherent probabilistic aggregate queries on long-horizon forecasts. *IJCAI*. arXiv 2111.03394.
Hu, Kang (2026). Coherence is not enough. arXiv 2609.15167.
Kodaira (2026). Beyond forecast accuracy: decision-centric evaluation of Chronos-2-derived probabilities. arXiv 2612.06888.
Lai, Robbins (1976). Maximally dependent random variables. *PNAS* 73.
Meilijson, Nádas (1979). Convex majorization with an application to the length of critical paths. *Journal of Applied Probability* 16.
Naskar, Nath, Koley, Ganguly (2026). Conditional projective scenario systems. arXiv 2612.00100.
Panagiotelis, Gamakumara, Athanasopoulos, Hyndman (2023). Probabilistic forecast reconciliation. *European Journal of Operational Research* 306.
Perez-Diaz et al. (2025). Foundation model forecasts: form and function. arXiv 2510.19345.
Piao et al. (2026). UseCast. arXiv 2612.07139.
Schefzik, Thorarinsdottir, Gneiting (2013). Uncertainty quantification in complex simulation models using ensemble copula coupling. *Statistical Science* 28.
Shchur et al. (2026). fev-bench. *NeurIPS Evaluations and Datasets*. arXiv 2509.26468.
Yao et al. (2026). PathFM: fast generative forecasting of multivariate trajectories. arXiv 2610.22358.
Zambon, Azzimonti, Corani (2024). Efficient probabilistic reconciliation of forecasts for real-valued and count time series. *Statistics and Computing* 34.
AskTwice (2026). arXiv 2612.23306.
Chronos-3 (2026). Model card and code, amazon/chronos-3-base; Amazon Science blog, 4 December 2026.

*Reference details were collected by literature agents on 17 December 2026 and are marked in their notes as verified at source, abstract only, or from memory; every entry must be re-checked before submission.*
