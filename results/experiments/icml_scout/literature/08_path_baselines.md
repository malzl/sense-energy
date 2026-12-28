# 08 — Path baselines: from per-step quantiles to sample paths, the fps-bench protocol, and the Chronos-3 aggregation head

Survey date: 17 December 2026. Purpose: implementation-grade notes on four methods that turn the per-step quantile forecasts of a frozen time-series foundation model into sample paths (AskTwice, Baron et al., Choi et al., CPSS), the exact definition of the path benchmark fps-bench (released with PathFM), and everything the Chronos-3 release says about its aggregation head. A final section answers one question across all of them: does anybody use a model's forecasts of aggregates to infer or constrain the joint distribution of the per-step forecasts?

## How to read these notes

Every statement carries a verification mark.

- **[V]** read by eye in the full text: the TeX source of the stated arXiv version (downloaded from arxiv.org/src), or the web page itself (blog, model card, README, notebook).
- **[C]** read in public source code or data files (repository and date given).
- **[D]** derived by me from [V] or [C] material (algebra or a small computation). Not a statement by the authors.
- **[U]** not stated in any source I opened, or could not be verified. Nothing marked [U] should be coded as if it were the authors' choice.

Sources read in full (all on 17 December 2026):

| Item | Source | Version read |
|---|---|---|
| AskTwice | arXiv 2612.23306, "Ask Twice: Turning a Frozen Quantile Forecaster into a Path Generator", Poludnyakov and Zaytsev | v1, 14 Dec 2026, TeX source, all 24 pages and 23 tables |
| Baron et al. | arXiv 2510.02224, "Efficiently Generating Correlated Sample Paths from Multi-step Time Series Foundation Models" (NeurIPS 2025 workshop) | v1, 2 Oct 2025, TeX source |
| Choi et al. | arXiv 2609.25980, "Interweaving Marginals into Multivariate Sample Paths: Training-Free Dependence Construction for Probabilistic Time Series Foundation Models" (NeurIPS 2026 workshop "Foundation Models for Temporal Systems") | v2, 21 Nov 2026, TeX source with all appendices |
| CPSS | arXiv 2612.00100, "Conditional Projective Scenario Systems for Long-Horizon Joint Forecasting", Naskar, Nath, Koley, Ganguly | v1, 30 Nov 2026, TeX source with both appendix files |
| PathFM and fps-bench | arXiv 2610.22358, "PathFM: Fast Generative Forecasting of Multivariate Trajectories", Yao et al. | v2, 27 Nov 2026, TeX source; plus github.com/autogluon/PathFM, branch main, last commit 1 Nov 2026 |
| Chronos-3 | Amazon Science blog "Introducing Chronos-3: Steering forecasts with natural language" (published 4 Dec 2026); Hugging Face cards amazon/chronos-3-large, -base, -small, -tiny and config.json; github.com/amazon-science/chronos-forecasting (README, release notes v3.0.0, notebooks/chronos-3-quickstart.ipynb, src/chronos/chronos3/aggregation.py, model.py, pipeline.py, tests) as of 17 Dec 2026 | as stated |
| Cited works opened to answer section 7 | Deshpande and Sarawagi, arXiv 2111.03394 (IJCAI 2022); Choudhry et al., arXiv 2611.25171; Park et al., arXiv 2111.06581 (the quantile tails used by Baron); github.com/timradtke/shuffler (third-party implementation of Baron); github.com/autogluon/fev (benchmark definitions, commit of 15 Dec 2026) | TeX source or repository files |

Limits.

- The shared web-search budget ran out after one search. Statements of the form "nobody does X" in section 7 therefore rest on the papers above and on the works they cite, not on a broad search. Treat them as indications, not as proof of absence.
- Table numbers were checked against the arXiv HTML renderings. Numbers were copied from the TeX tables by eye.
- I re-implemented the AskTwice formulas (Appendix A) and ran them on synthetic quantiles as a consistency check. I recomputed the fps-bench skill from the per-task files in the PathFM repository and matched the paper. I did not run any foundation model.

---

## 0. One-table summary

| | AskTwice | Baron et al. | Choi et al. | CPSS | PathFM |
|---|---|---|---|---|---|
| Training needed | none | none (a trained variant is in an appendix) | none | yes: a scenario head, 0.64 million parameters, 1,000 updates | yes: a 126M or 300M flow-matching model |
| Model calls per forecast | 2 (series and its first differences) | 1 | 1 | 1 call of TimesFM-2.5 plus the head | 1 (one or two network evaluations per output block) |
| Where dependence comes from | the model's own forecast of first differences, per step of the horizon | lag-one autocorrelation of the context, one number | lag-one and cross-channel correlations of the rank-Gaussianised context, or historical rank templates | learned | learned |
| Dependence model | Gaussian chain with a different coefficient at every step, calibrated to the marginals, with one shared Student scale (8 degrees of freedom) per path | Gaussian copula, correlation rho^abs(i-j) | Gaussian copula with a Kronecker channel-by-time correlation; or a Schaake shuffle | 64 weighted trajectories on a binary tree with shared prefixes | free |
| Keeps the model's marginals | yes, exactly | yes | yes (in the main protocol the finite sample set is identical across methods) | no (marginals are induced by the scenarios; slightly worse than the carrier) | not applicable |
| Past data needed | the context only | the context only | the context only (32 complete time stamps for the channel matrix; 5 historical blocks for the Schaake variant) | a training bank | a pretraining corpus |
| Past forecast errors needed | no (tested as a control, worse) | no | no | no | no |
| Cross-series dependence | none: channels are sampled independently | none | yes: channel correlation matrix | none: univariate | yes |
| Code public | no ("in a future revision") | no official code; third-party package Shuffler | none stated | no ("with the final publication") | yes |

---

## 1. AskTwice (arXiv 2612.23306v1)

### 1.1 Setting and notation [V]

At forecast origin T the context is c = (x_{T-L+1}, ..., x_T). The future is Y_1..Y_H with Y_h = X_{T+h}. A frozen forecaster f returns, for each step h, a finite set of quantiles. The method builds sample paths whose per-step distributions equal the model's, and whose neighbouring steps have a correlation that is read from a second call to the same model.

### 1.2 Algorithm, step by step [V unless marked]

Algorithm 1 of the paper plus Appendix B ("Implementation details").

**Step 1. Two queries.**

- Q = f(c): the usual level forecast, quantiles for h = 1..H.
- D = f(delta c), where delta c = (x_{T-L+2} - x_{T-L+1}, ..., x_T - x_{T-1}) is the first-differenced context (one value shorter). The model reads it as an ordinary series, so D_h is its forecast of the increment Y_h - Y_{h-1}, with Y_0 = x_T.
- Same weights and same horizon H for both. The two queries can share one batch. With covariates, only the targets are differenced. In the fps-bench adapters for TimesFM-3 and Timestral "the missing first difference is imputed so that both queries have the same length and share the covariate arrays" (how it is imputed: [U]).
- Nothing generated is fed back into the model.

**Step 2. Common quantile grid and quantile function.**

- Grid of 21 levels: 0.01, 0.05, 0.10, 0.15, ..., 0.90, 0.95, 0.99.
- Chronos-2 and Timestral return these 21 levels (identity map). TimesFM-3, TiRex and Chronos-Bolt return the nine deciles; these are mapped to the grid "by linear interpolation in normal scores Phi^-1(pi) inside the returned range and linear extrapolation outside it".
- The grid is extended to a full quantile function Q_h on (0,1) "by the same rule": piecewise linear in z = Phi^-1(p) through the 21 knots, linear in z beyond 0.01 and 0.99. Which slope is used beyond the last knot is not stated [U]; the end-segment slope is the natural reading.
- Crossed quantiles are removed by sorting.
- Quantiles and generated values are clipped to the context range extended by three times its width on each side: [min(c) - 3 w, max(c) + 3 w] with w = max(c) - min(c). Clipping changes 0.007 per cent of generated values on fps-bench.
- No non-negativity constraint in the sampler. TimesFM-3 is called with its default positivity option.

**Step 3. Robust scale of a set of quantiles (equation 3).**

    w(Q) = (1/3) * sum over p in {0.75, 0.90, 0.95} of  [Q(p) - Q(1-p)] / [2 * Phi^-1(p)]

Set s_h = w(Q_h) (level spread) and d_h = w(D_h) (increment spread). For a Gaussian law w equals the standard deviation. For decile models only the 0.1 to 0.9 range comes from the model; the 0.05 and 0.95 levels are extrapolated.

**Step 4. Adjacent correlation target (equation 4), for h = 2..H.**

From Var(Y_h - Y_{h-1}) = Var(Y_{h-1}) + Var(Y_h) - 2 Cov(Y_{h-1}, Y_h):

    mu      = max(s_{h-1}, s_h, d_h), or 1 if that is 0
    a, b, e = s_{h-1}/mu, s_h/mu, d_h/mu
    rho_hat = (a^2 + b^2 - e^2) / (2 a b + 1e-9)
    rho_h   = clip(rho_hat, -0.99, 0.999)

- The edge between Y_1 and Y_2 uses D_2. D_1 is not used.
- If all three widths are zero the target is 0. If both level widths are zero but the increment width is not, the target ends at -0.99.
- The raw target lies outside [-1, 1] on 3.7 per cent of 13.6 million edges of the archive panel.
- The asymmetric clip bounds "were fixed on the development benchmark".

**Step 5. Calibration of the latent coefficient (NORTA).**

The target is a correlation of the levels. Paths are drawn from a latent Gaussian chain and pushed through Q_h, which changes correlations when Q_h is skewed or heavy-tailed. So the latent coefficient r_h is chosen such that the output correlation equals the target:

    kappa_h(r) = Corr( Q_{h-1}(Phi(Z)), Q_h(Phi(Z')) ),  (Z, Z') standard bivariate normal with correlation r
    r_h        = kappa_h^-1(rho_h)

Numerics given in the paper:

- Expand Q_h(Phi(z)) - E[Q_h] = sum over k >= 1 of c_{h,k} He_k(z) / sqrt(k!), with He_k the probabilists' Hermite polynomials. Mehler's formula gives Cov = sum over k >= 1 of c_{h-1,k} c_{h,k} r^k.
- Truncate at degree 12. Coefficients from 64-point Gauss-Hermite quadrature.
- A target outside the attainable range is clipped to the nearest end of [kappa_h(-0.99), kappa_h(0.999)] (7.5 per cent of edges hit this bound).
- Invert by 20 bisection steps on [0, 0.999] or on [-0.99, 0].
- If Q_{h-1} or Q_h is constant, set r_h = rho_h.
- Whether the variances in the denominator of kappa come from the truncated series or from the quadrature is not stated [U].

**Step 6. Sampler (equation 5).** For each path m = 1..M:

    W   ~ chi-square(nu) / nu,   nu = 8          one draw per path, shared by all steps
    G_1 ~ N(0, 1)
    G_h = r_h * G_{h-1} + sqrt(1 - r_h^2) * eps_h,   eps_h ~ N(0, 1) iid,   h = 2..H
    Y_h = Q_h( F_nu( G_h / sqrt(W) ) ),              F_nu = Student-t CDF with nu degrees of freedom

- Each G_h is standard normal and independent of W, so G_h / sqrt(W) is Student-t and Y_h has quantile function Q_h exactly, whatever the coefficients (Appendix A of the paper).
- The latent chain is the maximum-entropy Gaussian with the given adjacent correlations; its correlation at longer lags is the product r_{i+1} ... r_j.
- The shared W turns the Gaussian chain into a Student copula. It is not identified by the two queries; it is kept "because it improves the CRPS of the maximum".
- In multivariate tasks "each channel gets its own W and innovations".

### 1.3 Defaults [V]

| Quantity | Value | Remark |
|---|---|---|
| Model calls | 2 per backbone (4 for a two-model ensemble) | one extra forward pass |
| Quantile grid | 21 levels, 0.01 to 0.99 | deciles are mapped onto it in normal scores |
| Width levels | 0.75, 0.90, 0.95 | equation 3 |
| Clip of the target | [-0.99, 0.999] | |
| Denominator guard | 1e-9 | |
| Hermite degree, quadrature points, bisection steps | 12, 64, 20 | |
| Degrees of freedom nu | 8 | 4 gives the same score, 16 is 0.0004 to 0.0021 lower, no shared scale is 0.002 to 0.006 lower (Table 16) |
| Clipping band | context range plus three widths on each side | same for all completions |
| Paths M | 32 on fps-bench, 64 for panel path scores, 512 for decisions | iid paths |
| Ensemble guard | fall back to one model if the other returns non-finite values or a 5 to 95 per cent width above twenty times the context range | |

The degrees of freedom, quantile levels, clipping and ensemble guard "were fixed on a separate benchmark of 34 datasets" (not named).

### 1.4 What it needs [V]

- Past observations: only the context window c. The shortest tested is L = 96.
- Past forecast errors: none. Using the model's own backtest errors was tested as a control and is worse (section 1.7).
- Training: none.
- The forecaster must accept a differenced context, which is one step shorter and loses the level.

### 1.5 Evaluation set-up [V]

- **Models.** Chronos-2, TimesFM-3, "the ensemble" (average of the quantiles of Chronos-2 and Timestral-209M, for both queries), Timestral alone, TimesFM-3 plus Timestral. Table 4 adds Chronos-Bolt and TiRex. Chronos-3 was not tested.
- **Data.**
  - Post-release panel (main results): targets after 30 October 2026 15:56 UTC (upload time of the PathFM weights); 32 sources in 11 domains; 150 cells (a cell is a dataset with a history length L in {96, 511, 2048, 8096}); 20,714 windows with 96-step targets. Built in three stages; the sources are listed in Table 5.
  - fps-bench: 94 tasks, 32 paths, scored "with the authors' code". Intervals resample 33 source groups.
  - Replications: the same sources in October 2026, and 12 of them in October to November 2024.
  - Archive: 309 cells from 56 sources before the cutoff.
  - GIFT-Eval: 73 cells with horizons of 480 to 900 steps.
  - Twelve synthetic processes with known conditional dependence (Table 3, Tables 7 to 11).
- **Metrics.** Energy score on levels, energy score on increments, variogram score, CRPS of the total, of the maximum and of the first-passage time; on fps-bench the combined forecast path skill. Five decisions: coverage of the central 95 per cent interval of the maximum and of the total; whether the observed peak is within two steps of the modal peak step; Brier score of the probability that the maximum exceeds the 99th or 90th percentile of the history; a warning rule with cost 0.3 against a loss of 1; newsvendor cost of ordering the 0.95 quantile of the total.
- **Reporting.** Loss reductions in per cent, 100 * (1 - loss_AskTwice / loss_other), ratio of mean losses within a cell, geometric mean over the cells of a source, equal weight per source. Intervals are 95 per cent bootstrap intervals over sources (panel) or source groups (fps-bench), paired on identical windows. Primary contrast: AskTwice against Baron; secondary comparisons are not corrected for multiple testing.
- **Baselines.** Independent steps; Baron (Gaussian AR(1) copula on the lag-one autocorrelation of the context; with exponential tails on fps-bench and the synthetic processes, with AskTwice's own marginal map on the panel); "Choi" (a univariate version written by the AskTwice authors: Gaussian AR(1) on the lag-one rank correlation); PathFM-126M and PathFM-300M with their own sampler.

### 1.6 Headline numbers [V]

**Table 1** (post-release panel, ensemble marginals, 64 paths; how much lower the loss of AskTwice is, per cent, with 95 per cent source intervals):

| Loss | Against | L = 96 (52 cells, 32 sources) | L = 511 | L = 2048 | L = 8096 (13 cells) |
|---|---|---|---|---|---|
| CRPS of the maximum | Baron | +30.4 [23.1, 37.2] | +7.4 [4.0, 10.9] | +4.3 [0.4, 8.6] | +5.4 [-3.1, 13.6] |
| CRPS of the maximum | Choi | +38.8 [30.5, 46.6] | +9.4 [5.0, 14.2] | +7.2 [0.5, 15.7] | +5.0 [-2.1, 12.0] |
| CRPS of the maximum | same sampler, historical correlation | +15.5 [9.8, 21.0] | +3.2 [0.8, 5.8] | +1.8 [-0.9, 4.9] | +2.6 [-4.1, 9.4] |
| Variogram score | Baron | +9.6 [6.4, 12.8] | +2.4 [0.6, 4.6] | +2.6 [-1.1, 7.6] | +0.1 [-5.3, 4.6] |
| Energy score | Baron | +2.8 [1.4, 4.7] | +0.5 [0.1, 0.8] | +0.1 [-0.3, 0.5] | -0.8 [-2.3, 0.4] |
| CRPS of the total | Baron | +2.0 [0.2, 4.3] | +0.2 [-0.6, 1.2] | +0.3 [-0.7, 1.3] | -0.2 [-2.7, 2.1] |
| CRPS of the total | same sampler, historical correlation | +1.0 [-0.3, 2.4] | -0.4 [-1.1, 0.3] | 0.0 [-0.9, 0.9] | -0.9 [-3.4, 1.2] |

Reading: the gain is concentrated on the maximum and on short histories. About half of the gain over Baron (in log terms) comes from the second query and half from the sampler. Totals do not improve.

**Table 2** (fps-bench, 94 tasks, 32 iid paths, forecast path skill, higher is better):

| Backbone | Baron | Choi | AskTwice | AskTwice minus Baron | AskTwice minus PathFM-300M |
|---|---|---|---|---|---|
| Chronos-2 | 0.5201 | 0.5186 | 0.5313 | +0.011 [0.007, 0.015] | -0.005 [-0.013, 0.003] |
| TimesFM-3 | 0.5430 | 0.5477 | 0.5530 | +0.010 [0.007, 0.014] | +0.017 [0.004, 0.032] |
| Chronos-2 + Timestral | 0.5241 | 0.5232 | 0.5374 | +0.013 [0.008, 0.018] | +0.001 [-0.012, 0.014] |
| Timestral, with covariates | 0.5474 | 0.5459 | 0.5586 | +0.011 [0.007, 0.016] | +0.022 [0.007, 0.036] |
| Chronos-2 + Timestral, with covariates | 0.5436 | 0.5418 | 0.5544 | +0.011 [0.006, 0.015] | +0.018 [0.008, 0.028] |
| TimesFM-3 + Timestral, with covariates | 0.5531 | 0.5571 | 0.5654 | +0.012 [0.008, 0.016] | +0.029 [0.016, 0.043] |

PathFM with iid draws scores 0.5330 (126M) and 0.5362 (300M) in the AskTwice runs. PathFM's own paper reports 0.5341 (iid) and 0.5458 (stratified) for the 300M model.

**Table 17** (fps-bench component skills, 32 iid paths):

| Skill | TimesFM-3 + AskTwice | Ensemble + AskTwice | PathFM-126M | PathFM-300M |
|---|---|---|---|---|
| Energy score | 0.503 | 0.487 | 0.483 | 0.487 |
| Energy score on increments | 0.461 | 0.455 | 0.446 | 0.443 |
| Variogram score | 0.628 | 0.613 | 0.616 | 0.617 |
| CRPS of the sum | 0.559 | 0.538 | 0.529 | 0.536 |
| CRPS of the maximum | 0.512 | 0.500 | 0.510 | 0.516 |
| CRPS of the first passage | 0.627 | 0.608 | 0.592 | 0.595 |
| Forecast path skill | 0.5530 | 0.5374 | 0.5330 | 0.5362 |

Note: PathFM-300M still has the better skill on the maximum (0.516 against 0.512).

**Table 16** (fps-bench, one change per row, Chronos-2 / TimesFM-3 / ensemble):

| Row | Chronos-2 | TimesFM-3 | Ensemble |
|---|---|---|---|
| Historical AR(1), exponential tails (Baron) | 0.5201 | 0.5430 | 0.5241 |
| AskTwice's marginal map (linear tails, normal scores) | 0.5184 | 0.5462 | 0.5220 |
| plus shared Student scale, 8 degrees of freedom | 0.5238 | 0.5478 | 0.5289 |
| plus calibration and second-query target (AskTwice) | 0.5313 | 0.5530 | 0.5374 |
| AskTwice without the shared scale | 0.5265 | 0.5512 | 0.5317 |
| Recent-window AR(1) with calibration and shared scale | 0.5244 | 0.5497 | 0.5303 |
| Second query taken from another item or channel | 0.5181 | 0.5424 | 0.5274 |

**Table 4** (only the increment width changes, from one historical width to the forecast width; change in skill): TimesFM-3 +0.0112 [0.0069, 0.0173]; Chronos-2 +0.0105 [0.0049, 0.0171]; Timestral-209M +0.0093 [0.0028, 0.0173]; Chronos-Bolt +0.0089 [0.0034, 0.0159]; TiRex +0.0081 [0.0027, 0.0151].

**Table 6** (decisions, 512 paths, L = 96, 9,569 windows): the 95 per cent interval of the maximum contains the outcome in 88 per cent of windows with AskTwice, 80 with Baron, 83 with Baron plus the shared Student scale, 73 with Choi. With 64 paths and independent steps the figure is 26 per cent. Brier score of exceeding the 99th percentile of the history: Baron 21.0 log points worse, Choi 30.5 worse. Peak within two steps: 19.9 per cent against 18.4 (Baron). Order cost for the total: Baron is 3.9 log points better than AskTwice.

**Cost** (Table 23, Quadro RTX 4000, batch 16, 32 paths, measured with an earlier version of the sampler): Chronos-2 with AskTwice 20.9 ms per window against 38.6 ms for PathFM-300M. An autoregressive rollout of Chronos-2 (one value sampled per step and appended to the context) scores 0.396 on a timing sample with context 96 (independent steps: 0.397; AskTwice in the same run: 0.501) and is about 50 times slower (Appendix G).

**Synthetic processes** (Table 3, L = 96, mean of TimesFM-3 and Chronos-2): the CRPS of the maximum improves significantly against Baron on nine of twelve processes (3 to 49 per cent). It is worse on a daily cycle plus AR(1) (-10.2 per cent) and neutral on a linear trend plus AR(1). On a process that is zero at night the total gets worse (-4.4 per cent).

### 1.7 Controls: what did not work as a source of dependence [V]

All use the AskTwice sampler and differ only in the target (Table 13 and Appendix G):

- Recent-window AR(1) fitted to the last max(2H, 64) points: 0.003 to 0.007 behind.
- Seasonal-phase historical width: 0.004 to 0.006 behind.
- **Backtest-error copulas.** For every window the K blocks of H steps ending at T, T-H, ... are re-forecast with the same backbone; errors are standardised as (y - median) / s_h. Variants: one Pearson correlation of adjacent standardised errors per series (K = 4, 8, 16, 32); a correlation per step h pooled over blocks and series; backtest increment widths rescaled to the current level widths and put into equation 4; shrinkage towards the historical correlation with weights 0.25, 0.5, 0.75. All are worse than the second query: 0.0083 [0.0039, 0.0124] behind with four blocks on Chronos-2; the best variant (backtest increment widths, four blocks) is 0.0058 behind; on the 27 long-history tasks the gap is 0.014 to 0.016. "The model's own past errors are a worse guide to the dependence of its current forecast than the second query."
- Widths from the previous evaluation window of the same series (a cache): only 0.0007 to 0.0027 behind. Widths from another item or channel: 0.007 to 0.010 behind. So the query supplies mostly a series-specific profile of increment spread along the horizon, plus a smaller part specific to the origin.
- A Schaake shuffle with the ranks of the last 512 historical 96-step windows has the worst exceedance scores at L of 511 or more (Table 12).
- Rescaling the increment widths so that d_1 = s_1 (which removes the first-step incoherence of the two queries) does not help.

### 1.8 Stated limitations and remarks on dependence [V]

- **Totals and far dependence.** "Orders on the total are not improved, and at horizons of 480 to 900 steps PathFM's ordering of the same values gives a better maximum. Totals depend on correlations beyond adjacent steps, which two queries do not identify, and frozen models answer further queries incoherently." Proposition 1: the laws of all levels and of all adjacent differences do not determine the law of the horizon sum (three jointly Gaussian unit-variance levels with zero adjacent covariances and Cov(Y_1, Y_3) = a give Var of the sum = 3 + 2a for every a in [-1, 1]).
- **Maxima.** The main gains are on the CRPS of the maximum. The shared Student scale "makes a path's steps extreme together", "which helps the maximum". Dropping it lowers the skill for the maximum by 0.006 to 0.018.
- **Tail dependence.** "For nu = 8 the upper tail dependence of an adjacent pair is about 0.12 at r = 0.5 and 0.51 at r = 0.9, against zero for the Gaussian chain. It is not identified by the two queries." [D: I reproduce 0.117 and 0.509 from the Student-copula formula.]
- **Minima.** Nothing is said about minima.
- **Non-Gaussian dependence.** Apart from the shared scale, the dependence is a Gaussian chain. Volatility clustering is not captured: a GARCH(1,1) model with Student innovations beats AskTwice by 5 to 6 per cent in energy score on crypto returns at L = 96.
- **Negative targets** (13 per cent of pairs) are not reliable: such pairs have positively correlated errors. Setting them to zero changes the skill by at most 0.0007.
- **Reliability.** Pairs with a predicted correlation near 0.45 have standardised errors that correlate at 0.62; the target "is useful for how it ranks pairs and steps, not as a correlation forecast".
- **Incoherence of the two queries.** At h = 1 the level and increment widths should coincide; their median ratio s_1/d_1 is 0.83 for Chronos-2 (5th to 95th percentile 0.47 to 2.18) and 0.89 for TimesFM-3.
- **Cross-series dependence.** Channels are sampled independently; the cross-channel variogram score is 7.2 per cent [0.2, 16.8] worse than PathFM's. Asking the model about pairwise differences of standardised channels gives a correlation matrix that improves that score by 1.8 per cent, no better than the historical correlation (1.5 per cent).
- **Hierarchies.** Not mentioned.
- **Long histories.** On the 13 cells with L = 8096 no gain is significant and the energy score is 0.8 per cent higher than with Baron.
- **Scope.** Only one trained generator is compared (PathFM, whose seeds differ by up to 0.019). CopuAdapt and CPSS were not run. The lead over PathFM does not hold on the first stage of the panel alone. The post-release targets cover about five weeks of one season. In a preregistered test on five UCI sources AskTwice lost to the rank copula on the CRPS of the sum (-2.3 [-5.1, +0.9]).

### 1.9 Code [V]

Not public. "We plan to release the implementation and experimental scripts in a future revision." One web search found no repository. A re-implementation from the text is in Appendix A.

---

## 2. Baron et al. (arXiv 2510.02224v1), the "history-based AR(1) Gaussian copula"

### 2.1 Algorithm [V]

1. One forward pass of the model gives, for each step i = 1..H, quantiles at the knots 0.1, 0.2, ..., 0.9.
2. Turn the knots of each step into a full distribution F_i with the incremental quantile function of Park et al.: "linearly interpolating between the predicted quantile knots and using exponential decay extrapolation beyond the minimum/maximum knots. We set the decay towards 0 on the left as we exclusively consider non-negative time series in this paper". The paper gives no formula. The formula of Park et al. (arXiv 2111.06581, section 3.2) [V], with knots alpha_1 < ... < alpha_K and values q_1..q_K:

       inside:      Q(a) linear in a between neighbouring knots
       lower tail:  Q(a) = q_2     + (1/beta_L) * log(a / alpha_2),                 beta_L = log(alpha_2 / alpha_1) / (q_2 - q_1)
       upper tail:  Q(a) = q_{K-1} + (1/beta_R) * log((1 - alpha_{K-1}) / (1 - a)), beta_R = log((1 - alpha_{K-1}) / (1 - alpha_K)) / (q_K - q_{K-1})

   How exactly "the decay towards 0 on the left" changes the lower tail in Baron's own code is [U] (the formula above is unbounded below).
3. Dependence: one number per series, the lag-one autocorrelation of the raw context, rho = Corr(x_{1:T-1}, x_{2:T}).
4. Gaussian copula with a Toeplitz correlation matrix Sigma_ij = rho^abs(i-j).
5. Sampler: draw z ~ N(0, Sigma), set u_i = Phi(z_i), y_i = F_i^-1(u_i). Any number of paths from the one forward pass.

No hyperparameters. No clipping of rho is described. Ten sample paths per series in the experiments.

Appendix B of the paper (optional, trained): a small "pre-trained copula module" (multilayer perceptron with hidden sizes 64 and 32 on the last 30 steps; a temporal convolutional network; or a gated recurrent unit with state size 16 on at most 128 steps) predicts rho, or rho and beta with Sigma_ij = (1 - beta) rho^abs(i-j) + beta * delta_ij. Trained for 10 epochs on M1 Monthly, M4 Hourly, Daily, Weekly, Monthly and Tourism Monthly, 20 paths, H = 8, by minimising the variogram score with Adam (learning rate 0.001), inputs divided by their maximum, marginals from Chronos-Bolt Tiny. Result (Figure A4, M3 data): the recurrent module "improv[es] performance on three of the four evaluation datasets"; the two-parameter form does not help.

### 2.2 What it needs [V]

The context only. No past forecast errors, no training.

### 2.3 Evaluation [V]

- Models: TimesFM, Chronos-Bolt Tiny, TiRex.
- Data: M1, M3, M4 and Tourism from the Monash repository (16 dataset-frequency pairs, horizons 4 to 48; Table A1).
- Metrics: CRPS summed over the horizon and the variogram score of order 0.5 with equal weights on all pairs; medians across series, divided by the Seasonal Naive score.
- Baselines: independent sampling and autoregressive sampling (one step at a time, N times H forward passes).
- Headline: there are no numeric result tables, only figures. Text: the copula paths have "comparable or improved correlation structures compared to autoregressive sampling, as measured by VS" and better CRPS at longer horizons (attributed to snowballing errors of autoregressive sampling). Speed-ups over autoregressive sampling on M4 Daily: 3.7 times (Chronos-Bolt), 72.4 times (TiRex), 100.4 times (TimesFM).

### 2.4 Limitations and remarks [V]

- No limitations section. Univariate only: "our focus is specifically on multi-step forecasting for univariate time series".
- Only non-negative series are considered.
- "future research could explore more expressive parameterizations for Gaussian copulas, or even other types of copula structures."
- Nothing on maxima, minima, tail dependence, hierarchies or cross-series dependence. The introduction names aggregation windows as a use of joint distributions ("the 90th percentile estimate q_90(x_{T+5} + x_{T+6} + x_{T+7})"), not as a source of dependence.

### 2.5 Evidence from later papers [V]

- PathFM (Table 14): history AR(1) with exponential tails is the strongest of eight tested completions for Chronos-2 and TimesFM-3.
- Choi et al. (Table 14): a fixed rho = 0.9 recovers most of the gain of the estimated coefficient (Time-VS skill 20.27 against 21.52; the difference is not significant).
- AskTwice (Appendix E, Table 6): with 96 steps of history Baron's 95 per cent interval for the maximum is 9.4 log points wider than AskTwice's yet covers less often (80 against 88 per cent): "The historical intervals are wider, so they are misplaced rather than too narrow."

### 2.6 Code [V, C]

No code link in the paper or on its arXiv page. A third-party package, github.com/timradtke/shuffler (Apache-2.0, created 30 October 2026), "implements the copula-based approach by Baron et al. (2025)": lag-one autocorrelation with numpy.corrcoef(y[:-1], y[1:]), covariance rho^abs(i-j), multivariate normal draws, and the Park et al. tails exactly as in the formula above, unbounded on both sides (files src/shuffler/copula.py, draw.py, interpolate.py). It maps normal draws to probabilities with a polynomial approximation of the normal CDF rather than the exact one. AskTwice lists it as "Baron / Shuffler (AR(1), IQF)".

---

## 3. Choi, Jang, Lee, Kim (arXiv 2609.25980v2)

A controlled empirical study of simple couplings, not a new method. Its value as a baseline is the multivariate (channel by horizon) construction and the fixed-marginal protocol.

### 3.1 Marginals [V]

All three backbones provide the deciles 0.1 to 0.9. Within each channel-horizon coordinate: sort the knots (monotone rearrangement), interpolate linearly between knots, and extrapolate with

    u < 0.1:  Q(u) = q_0.1 - (q_0.2 - q_0.1) * log2(0.1 / u)
    u > 0.9:  Q(u) = q_0.9 + (q_0.9 - q_0.8) * log2(0.1 / (1 - u))

[D] For decile knots this is algebraically the same as the Park et al. exponential tail of section 2.1.

### 3.2 Dependence estimates, all from the context only [V]

- **Rank-Gaussianisation.** For channel d with T_d finite observations and average ranks r_{d,t}: u = r / (T_d + 1), z = Phi^-1(u).
- **Channel relation R_ch** (D by D): Pearson correlation matrix of the rank-Gaussianised channels over time stamps where all channels are finite. Fallback to the identity if fewer than 32 complete time stamps or D < 2. Eigenvalues clipped at 1e-6, rescaled to unit diagonal, Cholesky factor. No shrinkage.
- **Temporal relation R_time** (H by H): for each channel the lag-one Pearson correlation of consecutive rank-Gaussianised observations; rho is the median across usable channels, clipped to [-0.99, 0.99]; R_time[h, h'] = rho^abs(h-h').

### 3.3 Couplings [V]

Gaussian copula with a Kronecker correlation, in a two-by-two factorial:

    IID            R = I_D (x) I_H
    Temporal       R = I_D (x) R_time
    Channel        R = R_ch (x) I_H
    Channel-Time   R = R_ch (x) R_time

Latent draws: E in R^{N x D x H} with iid N(0,1) entries (shared by all variants for a seed), Z^(n) = L_ch E^(n) L_time^T with L L^T the Cholesky factorisations.

Two ways of turning Z into paths:

- **Controlled (main protocol), exactly fixed marginals.** For each coordinate the sample set is S_{d,h} = { Q_{d,h}((i - 1/2) / N), i = 1..N }. The r-th smallest value is given to the path whose latent value Z^(n)_{d,h} has rank r among the N draws. Every method uses the same values and changes only which values go together.
- **Direct sampling.** U = Phi(Z), Y_{d,h} = Q_{d,h}(U_{d,h}). 30 sampling seeds.

**Schaake-style variant** (non-parametric). Candidate D by H historical blocks are taken strictly before the origin, stepping back in increments of H (most recent non-overlapping fully finite blocks first). If fewer than N are available the spacing drops to one step (overlapping blocks); if still fewer, blocks are reused by cycling. A cell needs at least five eligible blocks (decided at N = 10). In the controlled protocol the blocks give rank templates per coordinate. In direct sampling the K distinct blocks give pseudo-observations U = (rank + 1) / (K + 1) and each scenario draws one template uniformly with replacement.

Path budgets: N = 10, 50, 100. One forward pass of the backbone.

### 3.4 What it needs [V]

The context only. No past forecast errors, no training.

### 3.5 Evaluation [V]

- Models: Chronos-2, TimesFM-3, TiRex-2, native multivariate inference (univariate inference as a check, Table 6).
- Data: 14 multivariate fev-bench tasks (Table 2): UCI Air Quality 1D, ETT 1D, 1H and 15min, Jena Weather 1H, BizITObs L2C 1H, UK COVID 1D and 1W (new and cumulative), Boomlet, FRED-MD CEE, FRED-QD CEE, GVAR. 654 item-origin cells common to all methods.
- Metrics, computed after standardising each channel with the mean and standard deviation of its context: fair energy score; variogram scores of order 0.5 on same-horizon cross-channel pairs (Ch.-VS) and on cross-horizon pairs within a channel (Time-VS), at most 2,000 pairs per cell; CRPS of the global mean and of the global maximum of the standardised future field.
- Reporting: skill relative to IID, 100 * (1 - S(M) / S(IID)), formed within each dataset-backbone pair, averaged over backbones and then datasets. Intervals from 10,000 hierarchical bootstrap replicates.

**Table 1** (skill relative to IID, per cent, N = 100):

| Method | Controlled: Energy | Ch.-VS | Time-VS | Direct: Energy | Ch.-VS | Time-VS |
|---|---|---|---|---|---|---|
| Temporal | 2.65 | 0.00 | 21.64 | 2.64 | 0.01 | 21.87 |
| Channel | 0.02 | 4.71 | -0.02 | 0.04 | 4.89 | 0.02 |
| Channel-Time | 2.52 | 4.69 | 21.61 | 2.51 | 4.94 | 21.86 |
| Schaake | 1.79 | 3.92 | 20.06 | 1.31 | 3.54 | 20.52 |

**Table 4** (controlled, N = 100, CRPS of the global maximum, skill relative to IID): Temporal 24.62; Channel 4.72; Channel-Time 26.07; Schaake 21.34. CRPS of the global mean: 10.32; 2.53; 6.56; 5.83.

**Table 14** (fixed temporal coefficient, N = 100, Time-VS skill for Temporal): historical estimate 21.52; rho = 0.5: 7.26; rho = 0.9: 20.27; rho = 0.99: 14.64. History minus rho = 0.9: 1.26 points with interval [-1.50, 3.69] (Table 15).

**Table 16** (Channel-Time minus comparator, N = 100): against Temporal, energy -0.13 [-0.64, 0.32] and global-max CRPS +1.45 [-3.17, 3.95] (no advantage shown); against Schaake, energy +0.72 [0.30, 1.29] and global-max CRPS +4.73 [0.07, 12.92].

**Table 7**: the historical channel matrix beats an equicorrelation matrix and a randomly relabelled matrix on Ch.-VS on 12 of 14 datasets.

### 3.6 Stated limitations [V]

- "Historical couplings require pre-forecast dependence to remain informative about future outcomes, which may fail under regime or dependence shifts."
- "Historical rank correlations are proxies for conditional future dependence; the observed diagnostic gains do not establish recovery of the true conditional copula or improvements in downstream decisions."
- "Our separable Gaussian copula imposes a horizon-invariant latent channel relation and a shared temporal correlation structure, limiting its ability to represent channel-pair-specific lead-lag patterns and asymmetric or non-Gaussian tail dependence."
- "Schaake-style coupling depends on sufficient, relevant historical rank templates."
- Maxima appear only as a supplementary diagnostic (global-maximum CRPS). Nothing on minima or hierarchies.
- Future work: "lightweight dependence generators that condition on the observed history and couple frozen TSFM marginals".

### 3.7 Code [V]

No repository is given in the paper or on its arXiv page.

---

## 4. CPSS (arXiv 2612.00100v1): a trained scenario head, not training-free

### 4.1 Construction [V]

- **Carrier.** Frozen TimesFM-2.5 gives nine quantile trajectories q_tau(x) in R^H. Centre m(x) = q_0.5(x). Scale c(x) = max( mean over t of abs(q_0.9,t - q_0.1,t), 1e-3 ).
- **Output.** A discrete law over L = 64 complete trajectories with weights: Q_x^H = sum over leaves l of omega_l(x) * delta at Z_l(x).
- **Tree.** Binary tree with 64 leaves and 127 nodes (depths 0 to 6). A node v has a start index tau_v after which its refinement is active; the suffix starts are (0, 4, 8, 16, 32, 64, 96) * H / 128, rounded half upward. [D] One start per depth, root first: the paper lists seven starts and speaks of "seven distinct temporal bases, one per tree depth", and this assignment reproduces the reported numbers of distinct prefixes.
- **Suffix basis.** phi_{tau,k}(t) = 1{t > tau} * kappa_{tau,k} * cos( pi * k * (t - tau - 1/2) / (H - tau) ), for t = 1..H, with kappa_{a,0} = (H - a)^(-1/2) and kappa_{a,k} = sqrt(2 / (H - a)) for k > 0. Four cosine components per node, k = 0, 1, 2, 3.
- **Node refinement.** u_v(x) = sum over k of alpha_{v,k}(x) * phi_{tau_v,k}, with coefficients bounded by tanh.
- **Leaf path.** Z_l(x) = m(x) + c(x) * sum over the nodes v on the root-to-leaf path (leaf included) of u_v(x). Two leaves are identical until their branches become active.
- **Weights.** Each internal node has a logit eta_v(x) and p_v = sigmoid(eta_v). omega_l = product over the internal nodes on the path of p_v^b * (1 - p_v)^(1 - b), b in {0, 1} the branch taken.
- **Restriction.** Truncating to a horizon h < H merges leaves with identical prefixes and sums their weights. Within one H = 720 forecast there are 8 distinct prefixes at h = 96, 16 at 192 and 336, 32 at 540, 64 at 720.
- **Conditioner.** Inputs: 64 resampled history values and 32 values from each of the carrier quantiles q_0.1, q_0.5, q_0.9 (160 inputs). Two affine layers of width 512, each with SiLU and layer normalisation. 640,059 trainable parameters. [D: 160-512-512 with two layer norms plus a linear output of 127 * 4 + 63 = 571 units gives exactly 640,059; the matched control with 64 * 8 + 64 = 576 outputs gives exactly 642,624.] How the inputs are normalised and clipped is [U].

### 4.2 Training [V]

- Loss, averaged over the restriction horizons h in (16, 32, 64, 96, 128) * H / 128:

      L = 1 / (2 * number of horizons) * sum over h of [ ES_h + 0.25 * CRPS_marg,h ]  +  0.1 * max(0.35 - mean normalised entropy, 0)^2

  with the energy score computed with the distance d_h(u, v) = h^(-1/2) * Euclidean norm of (u - v), weights included (ES = w' d_y - 0.5 * w' D w), CRPS_marg the coordinate-averaged CRPS of the induced marginals, and the entropy of the weights after merging prefixes, divided by the log of the number of distinct scenarios.
- Data: GIFT-Eval Pretrain; 36 domains for the horizon sweep, 37 domains and 2,368 records for the H = 128 heads; all evaluation domains excluded. Training contexts 96, 128, 256, 512 (sweep) or 128, 256, 512.
- Optimisation: 1,000 updates, 16 windows per batch, AdamW with betas (0.9, 0.95), weight decay 0.01, gradient-norm clipping at 1, peak learning rate 3e-4 with 50 warm-up updates and cosine decay to 3e-5. Final checkpoint evaluated. Two or three seeds.
- Separate heads for H = 96 (restricted for 12 to 96), 192, 336, 720 and 128.

### 4.3 Evaluation and headline numbers [V]

- **Matched control GB64**: same carrier, centre, scale and budget; each of 64 trajectories is m + c * (eight full-horizon cosine components) with softmax weights; 642,624 parameters.
- **Horizon sweep** (ETTh1, ETTh2, ETTm1, ETTm2, Electricity, Traffic, Weather, Exchange; 1,480 cases at context 512; three seeds). Bounded symmetric energy skill S = mean over datasets of 100 * (B - C) / ((abs(B) + abs(C)) / 2). Table B.2: -5.62 [-6.03, -5.26] at H = 12; -2.84 at 24; -0.53 at 48; +1.42 at 72; +3.35 at 96; +6.52 at 192; +7.52 at 336; +8.52 [8.06, 10.09] at 720. So CPSS is worse than the control below about 72 steps. Near zero on Weather and on Electricity at long horizons (Table B.1).
- **H = 128, 96 cases, 12 domains, two seeds** (Table 2, CRPS reductions against GB64): future maximum +18.87 per cent [11.92, 26.83]; temporal mean +13.57 [6.11, 18.46]; maximum one-step ramp +24.03 [14.84, 38.34]; fraction of time above a threshold +10.74 [-17.10, 22.61]; composite +16.80 [10.62, 22.36]. The energy score is 6.80 per cent lower than GB64's (abstract and introduction; no interval given there). On 569 further cases the composite gain is +3.92 per cent [0.98, 21.11] (Table D.4).
- **Against a TimeMCL adapter** (Table 1): energy +6.69 per cent [1.96, 9.67]; four-functional CRPS +11.18 [2.32, 19.14]; variogram -5.78 [-14.49, -0.14] (worse).
- **Marginals** (Table 3, 192 cases): pinball 0.2614 (CPSS) against 0.2660 (GB64); the frozen carrier is better (0.2528).
- **Components** (Table D.1, H = 720): 128 scenarios +1.74 energy skill points; 32 scenarios -1.98; eight basis functions +2.11; two -2.29; uniform weights +0.05 [-0.05, 0.15] (learned weights add nothing measurable); relaxing the exact suffix support improves energy by +2.79 but worsens the maximum-ramp CRPS by 12.2 points. A flat local-basis decoder beats CPSS on energy by 2.07 points at H = 720.
- **External systems at H = 720** (Table D.9): TimeMCL adapter -0.12 [-0.90, 0.53]; TACTiS-2 ranks on TimesFM marginals +0.14 [-1.01, 1.10]; both unresolved.
- Interval coverage degrades at long horizons according to a table that is commented out of the compiled paper (59.7 per cent empirical coverage of the nominal 80 per cent interval at H = 720). Treat as unpublished.

### 4.4 Stated limitations and remarks [V]

- "The experiments evaluated univariate forecasts with fixed branching schedules. Multivariate forecasting, adaptive branching and consistency between separately trained heads remained open directions."
- Overlap of the evaluation data with the pretraining data of the frozen carrier "has not been verified".
- Maxima and ramps are evaluated as path functionals. The functional results against flat heads are called exploratory by the authors (screened on the evaluation data).
- Nothing on tail dependence, minima, hierarchies or cross-series dependence.

### 4.5 Code [V]

"Code and experiment configurations will be released with the final publication." Not public. A fair re-implementation needs training; AskTwice also did not run it.

---

## 5. fps-bench (Forecast Path Score Bench), defined in PathFM (arXiv 2610.22358v2)

### 5.1 What is public [C]

- Repository: github.com/autogluon/PathFM (branch main, last commit 1 November 2026; licence CC BY-NC 4.0 for original material). Weights: autogluon/pathfm-125m and autogluon/pathfm-300m on Hugging Face.
- Files that define the benchmark:
  - `src/pathfm/benchmarks/fps.py`: aggregation into the skill, the 94-task check, bootstrap.
  - `src/pathfm/benchmarks/path_scores.py`: the six per-task losses.
  - `src/pathfm/benchmarks/empirical_scores.py`: CRPS and energy score of a finite ensemble.
  - `src/pathfm/benchmarks/fev.py` and `fev_data.py`: running the 100 fev-bench tasks, saving paths, seasonal error, first-passage thresholds.
  - `src/pathfm/benchmarks/protocols/fev-tasks.yaml`: the 100 task definitions. `protocols/datasets.json`: pinned data (autogluon/fev_datasets at revision f71c0fff4cf81283a2c43e7f3a73aa4f9826aef8). `protocols/fps-seasonal-naive.csv`: the per-task reference losses.
  - `evidence/c125/fps.csv`, `evidence/c300/fps.csv`: per-task losses of the two PathFM models (94 rows each).
  - Requirements: fev 0.9.0, numpy 1.26.4, Python 3.11 or 3.12.
- Commands from the README: `python -m pathfm.benchmarks.download fev --output datasets/fev`; `python -m pathfm.benchmarks.fev --model ... --data-root datasets/fev --output outputs/fev --device cuda --save-samples`; `python -m pathfm.benchmarks.fps --fev-output outputs/fev`.
- **Not public**: the code that completes quantile-only models into paths. The scorer refuses anything but native paths (`if copula != "native": raise ValueError("PathFM FPS scoring requires native forecast paths")`). No other branch and no separate repository was found. The site fpsbench.scientific.ml answers "Work in progress: Forecast Path Score Bench".

### 5.2 The 94 tasks [V, C]

Paper: "fps-bench evaluates 94 fev-bench tasks, excluding those with NaN values that prevent computing some path scores." Code: the common set is every task for which all six losses are finite for the model and for the reference; the scorer raises an error if this is not exactly 94.

The six fev-bench tasks left out are those with an undefined first-passage loss in `fps-seasonal-naive.csv` [C]: `rohlik_orders_1D`, `hierarchical_sales_1D`, `kdd_cup_2022_10T`, `uci_air_quality_1H`, `uci_air_quality_1D`, `fred_md_2025/macro`. AskTwice gives the reason: "no item has a fully observed horizon and a finite threshold". The full list of 94 is in Appendix B.

### 5.3 The six losses [V, C]

Notation: for one item n and target channel c, m sample paths x^(1..m) of length H and the observed path y. All CRPS and energy components use the exact score of the finite ensemble (not the fair version):

    S(P_m, y) = (1/m) * sum_i dist(x^(i), y)  -  1/(2 m^2) * sum_{i,j} dist(x^(i), x^(j))

| Key in the files | Loss | Definition |
|---|---|---|
| `es` | Energy score | dist(x, y) = Euclidean norm of x - y over the horizon. Not divided by sqrt(H). |
| `des` | Differenced energy score | dist(x, y) = Euclidean norm of D(x) - D(y), with D(x) = (x_1, x_2 - x_1, ..., x_H - x_{H-1}). The first coordinate is the level x_1, not an increment from the last observation. |
| `vs05` | Variogram score, order 0.5 | mean over all pairs s < t with both observations present of ( abs(y_s - y_t)^0.5 - (1/m) sum_i abs(x_s^(i) - x_t^(i))^0.5 )^2. Equal weights, divided by the number of pairs. |
| `cumsum_crps` | CRPS of the horizon total | dist = abs( sum_t x_t - sum_t y_t ) |
| `max_crps` | CRPS of the horizon maximum | dist = abs( max_t x_t - max_t y_t ) |
| `fpt_crps` | CRPS of the first-passage time | dist = abs( T(x) - T(y) ), T(u) = smallest t in 1..H with u_t > tau (strict), else H + 1 |

Scaling [V, C]: for the first five, paths and observations are divided by the seasonal error of the item and channel, a = mean of abs(h_t - h_{t-p}) over the history with seasonal period p of the task (taken from fev's own helper `_abs_seasonal_error_per_item`, computed on the full past data of the window). The first-passage loss uses original units and is measured in steps.

Threshold tau [C]: the maximum of the last min(H, number of finite context values) context steps, in original units, per item and channel (`context_stats_from_flat` in `fev_data.py`). The paper says "the maximum of the last available context segment of length at most L", where L is the forecast length in its notation.

Missing values [C]: for `es`, `cumsum_crps` and `max_crps`, steps with a missing observation are dropped from both the paths and the observation. For `des`, the first coordinate needs step 1 observed and an increment needs both neighbours. For `vs05`, a pair needs both steps. The first-passage loss needs a fully observed horizon and a finite tau; otherwise the item is undefined. Items with a zero or non-finite seasonal error are excluded.

### 5.4 Aggregation into the skill [V, C]

1. Per task and loss: mean over valid items within a channel, then mean over channels, then mean over forecast origins (windows).
2. Ratio to the reference: r = (model loss) / (Seasonal Naive loss) for each of the 94 tasks and 6 losses, clipped to [0.01, 100].
3. Forecast path skill:

       FPS = 1 - exp( mean over the 94 tasks and 6 losses of log r )

   Zero equals Seasonal Naive; higher is better; the maximum under clipping is 0.99. Component skills use the same rule for one loss.
4. Uncertainty: the paper uses 95 per cent percentile intervals from 10,000 paired bootstrap resamples of tasks; the public script uses 1,000 resamples with seed 42.

The reference losses come from `fps-seasonal-naive.csv`. How Seasonal Naive is turned into paths is not stated in the paper [U]. [D] Its first-passage losses are, for 90 of 94 tasks, exact fractions with small denominators, which is what a single deterministic path gives (CRPS equal to an absolute error in whole steps); PathFM's own losses are not. So the reference is most likely the seasonal naive point path scored as a degenerate ensemble. For a re-implementation simply use the file.

[D] Check: recomputing the skill from `evidence/c300/fps.csv` and `evidence/c125/fps.csv` with the rule above gives 0.5458 and 0.5386 and the component skills of Table 12 to four decimals.

### 5.5 Number of paths and sampling [V, C]

- "PathFM and all fps-bench forecasts use 32 paths per forecast." The scorer takes the first 32 saved paths (`--num-samples 32`, seed 42).
- The headline numbers (Figure 3, Table 12) use **stratified** sampling: "For PathFM, we use stratified Gaussian sources and one model evaluation per output block. We apply stratified sampling to the quantile completions as well as PathFM." For PathFM this means: each coordinate of the Gaussian source uses the midpoints u_r = (r - 1/2) / m of m equiprobable bins, independently permuted across paths (equation in Appendix C.1.2; `stratified_gaussian` in `src/pathfm/sampling.py`). How stratification is applied to a copula completion of quantiles is not described [U].
- With iid paths the picture changes (Table 9, PathFM-300M against TimesFM-3 with history AR(1) and exponential tails):

| Sampling | Paths | PathFM-300M | TimesFM-3 baseline | Difference | 95 per cent interval |
|---|---|---|---|---|---|
| iid | 32 | 0.5341 | 0.5373 | -0.0031 | [-0.0176, 0.0107] |
| iid | 128 | 0.5497 | 0.5458 | +0.0038 | [-0.0079, 0.0161] |
| iid | 512 | 0.5523 | 0.5480 | +0.0043 | [-0.0071, 0.0162] |
| iid | 2,000 | 0.5543 | 0.5486 | +0.0057 | [-0.0053, 0.0174] |
| stratified | 32 | 0.5458 | 0.5446 | +0.0011 | [-0.0100, 0.0129] |
| stratified | 512 | 0.5543 | 0.5486 | +0.0057 | [-0.0054, 0.0173] |

Every interval includes zero. The skill rises with the number of paths for every method (AskTwice: about +0.009 from 32 to 128 paths on Chronos-2, "the energy score rewards larger ensembles"). [D] The reason is that the score of a finite ensemble exceeds the score of the underlying law by half the expected distance between two draws, divided by the number of paths. Comparisons must therefore use the same number of paths and the same sampling scheme.

### 5.6 How quantile-only models are completed into paths [V]

Section 4 and Appendix E.3 of the paper. "We retain native samples when available" (PathFM, Sundial, Toto-1.0). For quantile models:

- **Independent**: "draws a separate rank at each forecast time and channel".
- **Comonotone**: "shares one rank across the forecast".
- **History AR(1)**: "follows Baron et al., estimating lag-one correlation from the observed context and using it to generate Gaussian-copula ranks". "At each forecast origin, it estimates a separate lag-one coefficient from adjacent observed pairs in each item and target channel, then generates stationary Gaussian-copula ranks."
- **Tails**: "Constant tails hold the outer quantile values fixed; IQF extrapolates beyond the outer knots by exponential decay."
- "Quantile models use their highest-scoring tested completion": history AR(1) with exponential tails for Chronos-2, TimesFM-3 and Toto-2.0; independent for TimesFM-2.5, TiRex and TiRex-2 (Table 12).
- For the cross-variable score only (Table 13): a "joint history AR(1) completion combines context-estimated temporal and cross-channel correlations".
- Table 14 lists five more completions (Residual AR(1), Toeplitz, Nonstationary, Empirical block, D-vine) without defining them [U].
- Which quantile knots the completions start from is not stated. [C] The dump format of the public code stores the nine fev deciles (0.1 to 0.9) for models without samples, so the completions were most likely built on nine deciles. Interpolation between knots is not described beyond the reference to Baron [U].

**Table 14** (forecast path skill at 32 paths; iid values average the losses of four ensembles, stratified values use one; for the last five completions only one of the two tail variants is copied here):

| Completion | Tails | Chronos-2 iid | Chronos-2 stratified | TimesFM-3 iid | TimesFM-3 stratified |
|---|---|---|---|---|---|
| Independent | constant | 0.4696 | 0.4747 | 0.4867 | 0.4918 |
| Independent | exponential | 0.4448 | 0.4577 | 0.4623 | 0.4752 |
| Comonotone | constant | 0.4437 | 0.4525 | 0.4588 | 0.4669 |
| Comonotone | exponential | 0.4495 | 0.4602 | 0.4643 | 0.4741 |
| History AR(1) | constant | 0.5109 | 0.5158 | 0.5288 | 0.5336 |
| History AR(1) | exponential | 0.5199 | 0.5274 | 0.5373 | 0.5446 |
| Residual AR(1) | constant | 0.5082 | 0.5127 | 0.5241 | 0.5288 |
| Toeplitz | constant | 0.4873 | 0.4917 | 0.5024 | 0.5072 |
| Nonstationary | constant | 0.4931 | 0.4979 | 0.5112 | 0.5163 |
| Empirical block | constant | 0.5046 | 0.5066 | 0.5221 | 0.5257 |
| D-vine | exponential | 0.5120 | 0.5205 | 0.5265 | 0.5358 |

Reproduction targets for a history AR(1) baseline with exponential tails and 32 iid paths: 0.5199 for Chronos-2 and 0.5373 for TimesFM-3. AskTwice reproduces 0.520 for Chronos-2 but gets 0.543 for TimesFM-3; the source of that difference "is unresolved".

### 5.7 Other reference numbers [V]

**Table 12** (32 paths, stratified where applicable; component skills and forecast path skill):

| Forecast | Completion | ES | DES | VS | Sum | Max | First passage | FPS | 95 per cent interval |
|---|---|---|---|---|---|---|---|---|---|
| TimesFM-3 | AR(1), exponential tails | 0.5061 | 0.4574 | 0.6171 | 0.5586 | 0.4860 | 0.6171 | 0.5446 | [0.5092, 0.5804] |
| Chronos-2 | AR(1), exponential tails | 0.4928 | 0.4457 | 0.6077 | 0.5382 | 0.4724 | 0.5856 | 0.5274 | [0.4948, 0.5606] |
| Toto-2.0-2.5B | AR(1), exponential tails | 0.4569 | 0.4303 | 0.5639 | 0.5022 | 0.4242 | 0.5881 | 0.4984 | [0.4603, 0.5361] |
| TimesFM-2.5 | independent | 0.4697 | 0.3293 | 0.5930 | 0.4829 | 0.3701 | 0.5165 | 0.4675 | [0.4217, 0.5139] |
| TiRex-2 | independent | 0.4661 | 0.3332 | 0.5828 | 0.4670 | 0.3708 | 0.5192 | 0.4631 | [0.4257, 0.5002] |
| TiRex | independent | 0.4381 | 0.2930 | 0.5461 | 0.4331 | 0.3262 | 0.4869 | 0.4271 | [0.3921, 0.4621] |
| Sundial | native iid | 0.3770 | 0.3612 | 0.5066 | 0.4278 | 0.2996 | 0.4123 | 0.4009 | [0.3679, 0.4347] |
| Toto-1.0 | native iid | 0.2627 | -0.1493 | 0.3818 | 0.4038 | -0.1366 | 0.4833 | 0.2462 | [0.1672, 0.3192] |
| PathFM-126M | native | 0.4917 | 0.4557 | 0.6244 | 0.5383 | 0.5103 | 0.5896 | 0.5386 | [0.5090, 0.5694] |
| PathFM-300M | native | 0.4995 | 0.4595 | 0.6305 | 0.5476 | 0.5234 | 0.5924 | 0.5458 | [0.5156, 0.5769] |

The difference between PathFM-300M and TimesFM-3 with the history AR(1) completion is not statistically significant (footnote to the table). PathFM's clearest lead is on the maximum.

- **Table 16** (same 128 marginal sample values of PathFM-300M, only the pairing changes): native pairing 0.5524; history AR(1) ranks 0.5321 (difference +0.0203 [0.0145, 0.0274]); independent ranks 0.4668.
- **Table 15** (context length limited, 128 stratified paths): PathFM minus TimesFM-3 with AR(1) is +0.0315 [0.0127, 0.0537] at context 64; +0.0120 [-0.0015, 0.0262] at 256; +0.0129 [0.0017, 0.0248] at 1,024; +0.0073 [-0.0032, 0.0186] at 8,192.
- **Table 5** (PathFM refinement objectives): adding CRPS of the horizon mean and maximum as training losses lowers the skill (0.5221 against 0.5252; -0.0032 [-0.0059, -0.0010]); adding the energy score changes nothing.
- **Table 13**: a separate cross-variable variogram score on 35 multivariate tasks (channels standardised with at most 8,192 context observations; arithmetic task means). It is not part of the skill.

### 5.8 Scoring your own paths with the authors' scorer [C]

`fps.py` reads, for each task, `<out>/samples/<stem>.npz` and `<out>/context_stats/<stem>.npz`, with `stem = f"{task_index:03d}_{task_name.replace('/', '_')}"`. Keys in the sample file: `task_name`, `num_windows`, `horizon`, `seasonality`, `quantile_levels`, `task_idx`, `entry_name`, and per window w: `w{w}_samples` with shape [items, paths, H, channels], `w{w}_y_true` [items, H, channels], `w{w}_seasonal_error` [items, channels], `w{w}_item_ids`, `w{w}_cutoff`. Keys in the context-stats file: `num_windows`, `w{w}_tau` [items, channels], `w{w}_item_ids`. Paths must be finite. Without `--allow-partial` all 100 tasks must be present. Output: `fps/task_scores.csv`, `fps/summary.json`.

### 5.9 Models in the PathFM paper [V]

Chronos-2, TimesFM-3, TimesFM-2.5, Toto-1.0, Toto-2.0, TiRex, TiRex-2, Sundial. Chronos-3 is not included (the paper predates it). PathFM's training data "excludes fev-bench datasets and GIFT-Eval test periods". PathFM's nominal 90 per cent interval covers 86.3 per cent on the 94 tasks with 512 iid paths.

---

## 6. The Chronos-3 aggregation head

### 6.1 Everything the release says in prose [V]

Blog (4 December 2026), key takeaways: "A new aggregation layer forecasts totals, maximums, or minimums across any number of time steps."

Blog, evaluation section (the only passage on the topic):

> "Chronos-3 can also do something that, to our knowledge, other leading time series foundation models can't do natively: answer questions about the forecast horizon as a whole. Many practical questions concern a period rather than a single step: How many units will we sell next week? What will peak electricity demand be tomorrow? Most existing TSFMs forecast each time step separately, and those forecasts cannot simply be added up. To see why, consider a product that sells about one unit a week, on an unpredictable day. On any given day the most likely outcome is no sale, so summing the daily forecasts gives zero for the week, even though the most likely weekly total is one. Chronos-3 answers such questions natively. It includes a new aggregation layer that forecasts the total, maximum, or minimum over any number of time steps, together with a measure of the forecast uncertainty. This reduces the error on fev-bench by up to 30% relative to naïvely combining the per-step forecasts."

Model card (identical for all sizes): capability table row "Aggregate forecasts (sum, max, min)", yes for Chronos-3, no for Chronos-2. "Chronos-3 can also directly forecast the sum, maximum, or minimum of a series over the forecast horizon." Architecture paragraph: "An aggregation head on top forecasts the total, maximum, and minimum over the forecast horizon."

README of chronos-forecasting: the same usage sentence and example (`aggregation="max"`). Release notes v3.0.0: no mention of the head.

Quick-start notebook, section "Aggregate Forecasts":

> "Chronos-3 can forecast aggregates over a window of the horizon, such as a product's total or peak demand, which are useful for downstream planning. Its aggregation head forecasts the quantiles of the sum, maximum or minimum directly. To use the head, pass `aggregation="sum"`, `"max"` or `"min"`, and optionally the steps to aggregate as `aggregation_indices` (by default, the whole horizon)."

> "It shows that the aggregation head gives more accurate and better calibrated forecasts than naively combining the per-step quantiles, which assumes that all steps are low or high together."

> "Other heuristics for combining the per-step quantiles exist, but each makes assumptions, such as normally distributed or independent errors, that often do not hold, especially for intermittent demand. The aggregation head forecasts the aggregate directly, without such assumptions."

Notebook example (chronos-3-base, 400 M5 products with intermittent demand, 28-day total, nine deciles): weighted quantile loss 0.2846 for the aggregation head against 0.4961 for the sum of the per-step quantiles ([D] 43 per cent lower); 49 per cent of true totals fall below the head's median against 7 per cent for the summed quantiles.

No technical report for Chronos-3 is linked from the blog, the model card or the README.

### 6.2 What the public code shows [C]

`src/chronos/chronos3/aggregation.py`, `model.py`, `pipeline.py` (repository state of 17 December 2026; config.json of chronos-3-large has `use_aggregation_head: true`, `aggregation_head_num_layers: 2`, 103 quantile levels from 0.001 to 0.999, output patch size 16, at most 64 output patches).

- **Interface.** `Chronos3Model.forward(..., aggregation_mask)` takes a mask of shape (batch, K, future length): K arbitrary subsets of forecast steps per series in one forward pass. Output `aggregate_preds` of shape (batch, K, 3, 103): quantiles of the sum, maximum and minimum, in this order, in original units. The pipeline exposes one mask per call: `predict(..., aggregation="sum" | "max" | "min", aggregation_indices=[...])`, default all steps; the indices need not be contiguous (the tests use [1, 3, 4]). The horizon must fit one forward pass (at most 64 * 16 = 1,024 steps for the large model). Not available together with text.
- **Architecture.** Docstring of the head: "Starts from the aggregates of the per-step quantiles and adds a learned correction, scaled by 1 - 1/k for k masked steps: a one-step aggregate is the per-step forecast, and the max (min) is never below (above) the per-step quantiles' max (min). The corrections come from one learned query per aggregation, attending to the forecast tokens of the patches with masked steps." In detail, per mask and quantile level q, with k masked steps and gate g = 1 - 1/k:

      mean_q = [mean over masked steps of the per-step q-quantile]  + g * correction_mean
      max_q  = [max  over masked steps of the per-step q-quantile]  + g * softplus(correction_max)
      min_q  = [min  over masked steps of the per-step q-quantile]  - g * softplus(correction_min)
      sum_q  = k * mean_q

  The starting point for the sum is thus the level-by-level sum of the per-step quantiles (the comonotone sum), and the correction to it may have either sign. The per-step quantiles entering the head are detached. The head receives the forecast tokens, the mask per patch and log(1 + number of masked steps); it has three learned queries and two attention plus feed-forward layer pairs. The mean is taken in the linear normalised scale (the arcsinh of the input normalisation is undone before averaging and redone after).
- **Loss.** `aggregate_loss`: quantile (pinball) loss, 2 * abs((target - prediction) * (1[target <= prediction] - q)), in normalised units, summed over the 103 levels, averaged over the three aggregates and over the non-empty masks. Targets are the mean, maximum and minimum of the normalised future target over each mask. It is added with weight one to the per-step quantile loss (`loss = loss + aggregate_loss_`). In the released code the head reads the forecast tokens without a stop-gradient, so the aggregate loss would also update the backbone; whether the backbone was frozen while the head was trained is [U].
- **Masks.** "Steps with a known future covariate or a missing target are left out of the masks."
- **At inference only.** The mean is clamped between the minimum and the maximum at each quantile level, and the quantiles of each aggregate are made monotone in the level by a running maximum.
- **Pipeline.** With an aggregation, symmetric averaging, trend differencing and context upsampling are switched off, with the comment "the aggregation head was trained and evaluated on raw forecasts". Clipping at zero for non-negative contexts and rounding for integer contexts still apply.

### 6.3 How it was trained: which masks, which loss

- Loss: as in section 6.2 [C]. Not described in prose anywhere.
- **Which masks were used in training is not stated anywhere** [U]. No training code is released (`fit` raises "Fine-tuning Chronos-3 is not supported"; the capability table says fine-tuning is "coming soon"). The blog says "over any number of time steps"; the notebook says "over a window of the horizon"; the model accepts arbitrary subsets. Whether training used contiguous windows, random subsets, the whole horizon, or a mixture cannot be told from public material.

### 6.4 The "up to 30%" claim

- Exact wording [V]: "This reduces the error on fev-bench by up to 30% relative to naïvely combining the per-step forecasts."
- Metric: not named in that sentence [U]. The rest of the blog reports skill "computed with respect to the quantile loss".
- Tasks: not named [U]. "Up to" suggests a maximum over tasks or aggregates, not an average; the blog gives no table or figure for it.
- The baseline: the notebook defines the naive combination as summing the per-step quantiles level by level.
- **Are there fev-bench aggregation tasks?** None are named in the blog, model card, README or notebook. [C] The fev repository (github.com/autogluon/fev, commit of 15 December 2026) contains only `benchmarks/fev_bench`, `benchmarks/fev_text`, `benchmarks/chronos_zeroshot` and `benchmarks/example`; its task class has no aggregation option; the fev leaderboard space was last changed on 13 November 2026 and has no aggregation page. So the evaluation behind the claim is unpublished, and there are no public task names to cite.

### 6.5 Sample paths, coherence, planned features

- **Sample paths.** Nothing. The blog, model card, README and notebook never mention sample paths, trajectories, joint distributions or copulas. The model "forecasts the quantiles of many future steps at once, without autoregressive sampling".
- **Coherence between per-step and aggregate forecasts.** Nothing in prose. In code [C], only the one-sided anchors of section 6.2: a one-step aggregate equals the per-step forecast; the quantile of the maximum is at least the largest per-step quantile at the same level; the quantile of the minimum is at most the smallest; minimum <= mean <= maximum at inference. [D] There is no constraint that aggregates over different masks agree with each other (each mask is processed independently, so the sum over two disjoint windows need not match the sum over their union in any sense), and none that the aggregate quantiles are attainable by some coupling of the per-step marginals.
- **Planned features.** Only "Fine-tuning: coming soon" in the capability table. Text conditioning is called "Experimental" in a docstring. Nothing about paths or about more aggregates.

### 6.6 Two further facts from the code that matter for path methods [C]

- The pipeline has an option `trend_differencing`: "series with a clear trend (a near-linear context or a running total) are also forecast from their first differences, and the two forecasts are averaged". This is a difference query used to improve the marginals, not to set dependence. An AskTwice-style second query on Chronos-3 should call the model with this and the other adjustments switched off.
- The model-level interface gives window sums, maxima and minima for many windows in the same forward pass as the per-step quantiles. This is what a method that uses aggregate forecasts as constraints would call.

---

## 7. Does anybody use a model's forecasts of aggregates to infer or constrain the joint distribution of the per-step forecasts?

Short answer: **none of the six items does this with a frozen foundation model.** One paper cited by AskTwice does it with separately trained aggregate forecasters, and AskTwice itself reports a negative result for sum queries on frozen models. Quotes below are verbatim except that TeX mathematics and citation commands are transliterated.

**7.1 AskTwice: a transformed-series query (differences, not aggregates), and a reported failure for sums and longer lags.** [V]

The method itself uses the model's forecast of first differences to set the correlation of neighbouring steps. It positions itself as follows (introduction):

> "Forecasts of transformed series provide another source of information about future trajectories. Deshpande & Sarawagi (2022) train separate forecasters for aggregates of a path and reconcile them with the step forecasts into a joint Gaussian, and Choudhry et al. (2026) query a frozen forecaster on several transformations of its input, including first differences, and average the views as marginal forecasts. The first needs trained models and replaces the step forecasts by the reconciled Gaussian; the second produces no paths. We ask whether a frozen model's forecast of first differences can set the dependence between steps while its level quantiles stay as they are."

It then reports that going beyond adjacent differences did not work (Appendix N, "Asking more than twice"):

> "Querying x_t ± x_{t-k} gives the forecast variances v± of Y_h ± Y_{h-k}, and Cov(Y_h, Y_{h-k}) = (v+ - v-)/4, so in principle further queries identify the far dependence that Proposition 1 leaves free. Frozen models answer such queries incoherently: the forecast variance of a horizon sum exceeds the largest variance attainable by any coupling of the step marginals in 51 of 92 river windows for TimesFM-3 and 72 of 92 for Chronos-2. A third query on lag-2 differences, used to fix lag-2 correlations in the maximum-entropy Gaussian, changes FPS by -0.0006 [-0.0036, +0.0016] on Chronos-2. Taking the far dependence from history instead, with the leading principal components of past H-step error paths, is neutral on fps-bench and improves the CRPS of the maximum by 4-6% on long GIFT-Eval horizons; the modes alone lose 0.011-0.014 FPS."

What this does and does not cover:

- It covers sums and lagged sums and differences obtained by feeding a transformed series to TimesFM-3 or Chronos-2, on 92 river windows, and a lag-2 difference query on fps-bench. How the forecast of a horizon sum was obtained is not described [U].
- It does not cover maxima or minima, coarser temporal resolutions, a parent series, a model with a trained aggregation head, or Chronos-3.
- The same appendix reports the cross-series analogue: differences of standardised channels give a correlation matrix "no better than the historical correlation".

**7.2 Deshpande and Sarawagi, "Coherent Probabilistic Aggregate Queries on Long-horizon Forecasts" (IJCAI 2022, arXiv 2111.03394): yes, but with separately trained aggregate forecasters and a Gaussian result.** [V]

> "We train multiple NAR models for forecasting different types of aggregate functions at different levels of granularity. During inference we obtain a consensus distribution, as a joint Gaussian distribution that can be marginalized in closed form for computing distributions over linear aggregates defined dynamically during analysis. The consensus distribution is obtained by minimizing the KL distance with the various base and aggregate-level forecasts by an efficient inference algorithm."

Details: aggregates are linear functions over disjoint windows of size K (the average, and a "trend" equal to the slope of a linear fit); a separate non-autoregressive transformer with Gaussian outputs is trained on each aggregated series; the consensus Q = N(mu, Sigma) over the R per-step values minimises the weighted sum of KL(Q's implied marginal for each aggregate, the forecast for that aggregate); Sigma = diagonal plus a low-rank term V V'. Evaluated on Panama electricity load, Solar, and ETT at two resolutions, with horizons 168 to 192. Code: github.com/pratham16cse/AggForecaster. Differences from the question asked here: the forecasters are trained per data set, not a frozen foundation model; the per-step marginals are replaced by a Gaussian rather than preserved; only linear aggregates, no maxima.

**7.3 Chronos-3: the direction is the reverse.** [C] The aggregation head starts from the per-step quantiles and corrects them; the per-step quantiles bound the aggregate from one side. Nothing in the release uses the aggregate forecasts to say anything about the joint distribution of the steps (section 6.5).

**7.4 The others.** [V]

- Baron et al.: aggregation windows are named as a use of a joint distribution, not as a source of it.
- Choi et al.: global-mean and global-maximum CRPS are diagnostics only.
- CPSS: path functionals (maximum, mean, ramp, duration) are evaluation targets only; training uses the energy score and marginal CRPS.
- PathFM: tested CRPS of the horizon mean and maximum as extra training losses on its own sample paths; it lowered the skill (Table 5). This is training on functionals of generated paths, not using a model's aggregate forecasts as constraints.
- Choudhry et al. (arXiv 2611.25171): a frozen model is queried on transformed contexts (crops, differencing, seasonal differencing, decompositions) and the resulting marginal forecasts are averaged after a backtest gate. Univariate marginals only, no paths. "Coarse resampling" is listed among the view families that were tried and rejected.

**7.5 What is therefore not in any source read here.** Using the quantiles that a natively trained aggregation head returns for sums, maxima or minima over windows (Chronos-3 offers exactly this, section 6.2) to identify the dependence that adjacent differences cannot: correlations beyond lag one, which drive totals, and joint tail behaviour, which drives maxima. AskTwice names both as open ("Totals depend on correlations beyond adjacent steps, which two queries do not identify"; the tail dependence "is not identified by the two queries"). Caveats: AskTwice's incoherence finding for sum queries is a warning that aggregate forecasts may not be consistent with any coupling of the step marginals, and whether a trained head behaves better is untested in these sources; and the search budget did not allow a broad check for other work, so this is an indication, not a novelty claim.

---

## 8. Notes for a like-for-like comparison of the baselines

- **Marginal maps differ and move the score.** Baron and Choi interpolate linearly in probability with exponential tails; AskTwice interpolates in normal scores with linear tails and a clipping band; PathFM's completions use constant or exponential tails. Changing only Baron's marginal map to AskTwice's moves the skill by -0.002 to +0.003 (AskTwice Table 16); constant against exponential tails moves the history AR(1) completion by about 0.009 and the independent completion by about 0.025 in the other direction (PathFM Table 14). Fix one map for all completions, or report both.
- **Paths and sampling scheme.** 32 iid paths is the only protocol that both papers define completely. Stratified sampling of copula completions is undefined in the PathFM paper.
- **Seeds.** Over four seeds the standard deviation of any AskTwice-style completion on fps-bench is at most 0.0008; PathFM seeds differ by up to 0.019.
- **Effect sizes to expect on fps-bench.** Independent to history AR(1): about +0.05 to +0.09. History AR(1) to AskTwice: +0.010 to +0.013. Shared Student scale alone: +0.002 to +0.007. These are small against the task-bootstrap intervals of a single model (about plus or minus 0.03), so paired intervals are needed.
- **Where the gains are.** Maximum, first passage and variogram score; almost nothing on the energy score and on totals. Short contexts (about 100 steps) show the largest differences between history-based and model-based dependence in both papers.

## 9. Not found or not verified

- AskTwice: slope used for extrapolation beyond the outer grid knots; how the missing first difference is imputed in two adapters; which variance enters the calibration; the development benchmark of 34 datasets; how the forecast of a horizon sum was obtained in Appendix N. No code.
- Baron: the exact lower-tail formula ("decay towards 0"); any clipping of rho; numeric results (figures only). No official code.
- Choi: no code.
- CPSS: input normalisation and clipping of the conditioner; the exact order of activation and normalisation. No code.
- fps-bench: the completion code for quantile models; definitions of five of the eight completions in Table 14; how stratification is applied to completions; which knots the completions use; how the Seasonal Naive reference paths were produced.
- Chronos-3: the mask distribution used in training; the tasks and the metric behind "up to 30%"; any statement on sample paths or on coherence.
- No broad literature search could be run for section 7.

---

## Appendix A. AskTwice re-implementation from the paper text

Not the authors' code. Written from Algorithm 1 and Appendix B of arXiv 2612.23306v1; choices the paper leaves open are marked ASSUMPTION. Checked on synthetic quantiles (run on 17 December 2026): for a Gaussian random walk the target equals sqrt((h-1)/h) to 5e-10, as the paper states; the empirical adjacent correlation of 40,000 paths is within 0.003 of the target; for log-normal marginals with target 0.70 the calibration gives a latent coefficient of 0.75 and an achieved correlation of 0.70 without the shared scale and 0.72 with it (the paper: the shared scale raises the achieved correlation by 0.01 to 0.02); the Student-copula tail dependence is 0.117 at r = 0.5 and 0.509 at r = 0.9.

```python
import math
import numpy as np
from numpy.polynomial.hermite_e import hermegauss, hermeval
from scipy.stats import norm, t as student_t

GRID = np.array([0.01] + [round(0.05 * i, 2) for i in range(1, 20)] + [0.99])  # 21 levels
Z_GRID = norm.ppf(GRID)
WIDTH_P = (0.75, 0.90, 0.95)
NU = 8
HERMITE_DEG = 12
GH_X, GH_W = hermegauss(64)           # weight exp(-x^2/2)
GH_W = GH_W / math.sqrt(2 * math.pi)  # expectations under N(0,1)
HE = np.stack([hermeval(GH_X, np.eye(HERMITE_DEG + 1)[k]) / math.sqrt(math.factorial(k))
               for k in range(HERMITE_DEG + 1)])  # (13, 64) normalised He_k


def interp_z(z_src, v_src, z_new):
    """Piecewise linear in normal scores; linear extrapolation with the end-segment slope (ASSUMPTION)."""
    out = np.interp(z_new, z_src, v_src)
    lo, hi = z_new < z_src[0], z_new > z_src[-1]
    out = np.where(lo, v_src[0] + (z_new - z_src[0]) * (v_src[1] - v_src[0]) / (z_src[1] - z_src[0]), out)
    out = np.where(hi, v_src[-1] + (z_new - z_src[-1]) * (v_src[-1] - v_src[-2]) / (z_src[-1] - z_src[-2]), out)
    return out


def to_grid(levels, values):
    """values (H, K) at `levels` -> (H, 21) on GRID; crossings removed by sorting."""
    z = norm.ppf(np.asarray(levels))
    return np.sort(np.stack([interp_z(z, v, Z_GRID) for v in values]), axis=1)


def qfun(q_grid_row, u):
    return interp_z(Z_GRID, q_grid_row, norm.ppf(u))


def width(q_grid):
    """Equation 3: robust scale; equals the standard deviation for a Gaussian."""
    w = 0.0
    for p in WIDTH_P:
        hi = np.array([qfun(r, p) for r in q_grid]); lo = np.array([qfun(r, 1 - p) for r in q_grid])
        w = w + (hi - lo) / (2 * norm.ppf(p))
    return w / len(WIDTH_P)


def rho_targets(s, d):
    """Equation 4 with the regularisation. rho[h] is the edge between steps h and h+1 (0-based h >= 1)."""
    H = len(s); rho = np.zeros(H)
    for h in range(1, H):
        mu = max(s[h - 1], s[h], d[h]) or 1.0
        a, b, c = s[h - 1] / mu, s[h] / mu, d[h] / mu
        rho[h] = np.clip((a * a + b * b - c * c) / (2 * a * b + 1e-9), -0.99, 0.999)
    return rho


def hermite_coeffs(q_grid_row):
    f = interp_z(Z_GRID, q_grid_row, GH_X)   # Q_h(Phi(z)) at the quadrature nodes
    c = HE @ (GH_W * f)                      # c_k = E[f(Z) He_k(Z)] / sqrt(k!)
    var = float(GH_W @ (f - c[0]) ** 2)      # ASSUMPTION: variance from the same quadrature
    return c[1:], var


def calibrate(rho, coeffs, variances, q_grid):
    """NORTA: latent r_h with kappa_h(r_h) = rho_h (Mehler series, 20 bisection steps)."""
    H = len(rho); r = np.zeros(H); powers = np.arange(1, HERMITE_DEG + 1)
    for h in range(1, H):
        const = np.ptp(q_grid[h - 1]) == 0 or np.ptp(q_grid[h]) == 0
        if const or variances[h - 1] <= 0 or variances[h] <= 0:
            r[h] = rho[h]; continue
        cc = coeffs[h - 1] * coeffs[h]; den = math.sqrt(variances[h - 1] * variances[h])
        kappa = lambda x: float(np.sum(cc * x ** powers) / den)
        target = min(max(rho[h], kappa(-0.99)), kappa(0.999))
        lo, hi = (0.0, 0.999) if target >= 0 else (-0.99, 0.0)
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if kappa(mid) < target else (lo, mid)
        r[h] = 0.5 * (lo + hi)
    return r


def sample_paths(q_grid, r, M, rng, nu=NU, clip=None):
    H = q_grid.shape[0]
    W = rng.chisquare(nu, size=M) / nu if np.isfinite(nu) else np.ones(M)   # one scale per path
    G = np.empty((M, H)); G[:, 0] = rng.standard_normal(M)
    for h in range(1, H):
        G[:, h] = r[h] * G[:, h - 1] + math.sqrt(1 - r[h] ** 2) * rng.standard_normal(M)
    T = G / np.sqrt(W)[:, None]
    U = student_t.cdf(T, df=nu) if np.isfinite(nu) else norm.cdf(T)
    Y = np.stack([qfun(q_grid[h], U[:, h]) for h in range(H)], axis=1)
    return Y if clip is None else np.clip(Y, *clip)


def asktwice(levels, level_quantiles, diff_quantiles, context, M=32, seed=0):
    """level_quantiles = f(c), diff_quantiles = f(diff(c)), both (H, K). Returns (M, H) paths, targets, latent r."""
    Q, D = to_grid(levels, level_quantiles), to_grid(levels, diff_quantiles)
    span = np.nanmax(context) - np.nanmin(context)
    band = (np.nanmin(context) - 3 * span, np.nanmax(context) + 3 * span)
    Q = np.clip(Q, *band)
    s, d = width(Q), width(D)                 # d[h] belongs to the increment ending at step h+1 (0-based)
    rho = rho_targets(s, d)
    cv = [hermite_coeffs(row) for row in Q]
    r = calibrate(rho, [c for c, _ in cv], [v for _, v in cv], Q)
    return sample_paths(Q, r, M, np.random.default_rng(seed), clip=band), rho, r
```

For multivariate tasks call it per channel with independent random numbers. The control "same sampler with the historical correlation" replaces `rho` by the lag-one autocorrelation of the context at every edge. "Baron plus shared scale" is the Baron completion with `G / sqrt(W)` and the Student CDF in place of the normal CDF.

## Appendix B. The 94 fps-bench tasks

Task names as in `protocols/fev-tasks.yaml` and the per-task files of the PathFM repository [C]:

ETT_15T, ETT_1D, ETT_1H, ETT_1W, LOOP_SEATTLE_1D, LOOP_SEATTLE_1H, LOOP_SEATTLE_5T, M_DENSE_1D, M_DENSE_1H, SZ_TAXI_15T, SZ_TAXI_1H, australian_tourism, bizitobs_l2c_1H, bizitobs_l2c_5T, boomlet_1062, boomlet_1209, boomlet_1225, boomlet_1230, boomlet_1282, boomlet_1487, boomlet_1631, boomlet_1676, boomlet_1855, boomlet_1975, boomlet_2187, boomlet_285, boomlet_619, boomlet_772, boomlet_963, ecdc_ili, entsoe_15T, entsoe_1H, entsoe_30T, epf_be, epf_de, epf_fr, epf_np, epf_pjm, ercot_1D, ercot_1H, ercot_1M, ercot_1W, favorita_stores_1D, favorita_stores_1M, favorita_stores_1W, favorita_transactions_1D, favorita_transactions_1M, favorita_transactions_1W, fred_md_2025/cee, fred_qd_2025/cee, fred_qd_2025/macro, gvar, hermes, hierarchical_sales_1W, hospital, hospital_admissions_1D, hospital_admissions_1W, jena_weather_10T, jena_weather_1D, jena_weather_1H, kdd_cup_2022_1D, kdd_cup_2022_30T, m5_1D, m5_1M, m5_1W, proenfo_gfc12, proenfo_gfc14, proenfo_gfc17, redset_15T, redset_1H, redset_5T, restaurant, rohlik_orders_1W, rohlik_sales_1D, rohlik_sales_1W, rossmann_1D, rossmann_1W, solar_1D, solar_1W, solar_with_weather_15T, solar_with_weather_1H, uk_covid_nation_1D/cumulative, uk_covid_nation_1D/new, uk_covid_nation_1W/cumulative, uk_covid_nation_1W/new, uk_covid_utla_1D/new, uk_covid_utla_1W/cumulative, us_consumption_1M, us_consumption_1Q, us_consumption_1Y, walmart, world_co2_emissions, world_life_expectancy, world_tourism.

Left out of the 100 fev-bench tasks: rohlik_orders_1D, hierarchical_sales_1D, kdd_cup_2022_10T, uci_air_quality_1H, uci_air_quality_1D, fred_md_2025/macro.

## Appendix C. The two historical completions in code form

Baron (as in the paper and in the third-party Shuffler package), for one series:

    rho   = corrcoef(context[:-1], context[1:])                  # raw levels; PathFM: adjacent observed pairs only
    Sigma = rho ** abs(i - j)                                    # H x H
    Z     ~ N(0, Sigma), M draws
    U     = Phi(Z)
    Y_h   = Q_h(U_h)   with Q_h linear in probability between knots and the exponential tails of section 2.1

Choi, Channel-Time, direct sampling, for one multivariate window with D channels:

    z_hist  = Phi^-1( rank(history_d) / (T_d + 1) )   per channel, average ranks
    R_ch    = corrcoef over channels of z_hist  (complete time stamps; identity if fewer than 32 or D < 2);
              eigenvalues clipped at 1e-6, unit diagonal
    rho     = median over channels of the lag-one correlation of z_hist, clipped to [-0.99, 0.99]
    R_time  = rho ** abs(h - h')
    E       ~ N(0, 1), shape (N, D, H)
    Z       = chol(R_ch) @ E @ chol(R_time).T
    Y_{d,h} = Q_{d,h}( Phi(Z_{d,h}) )   with Q linear between deciles and the log2 tails of section 3.1

For the controlled (fixed-marginal) variant replace the last line by: sort the fixed values Q_{d,h}((i - 1/2)/N), i = 1..N, and give the r-th smallest to the path whose Z_{d,h} has rank r.
