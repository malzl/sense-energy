# 05 — Theory and principles of in-context forecasting, prior-fitted networks, synthetic priors, tabular foundation models for time series

Survey date: 17 December 2026. Scope: sub-area 5 of the ICML 2027 scouting exercise.

## How to read these notes

Verification tags on every entry:

- **[A]** title, authors, date and abstract checked today on arXiv (API or abstract page).
- **[F]** full text consulted today through an automated page reader. Numbers were extracted from the HTML text; values that appear only in figures were not available, and long pages were read only up to about 100,000 characters. Re-check any number in the PDF before it goes into a paper.
- **[M]** from memory, not re-read today. Where an arXiv id is given it was matched to the title today.
- **[S]** secondary source only (press, blog coverage).

Coverage and limits:

- Systematic arXiv sweeps for 15 May to 17 December 2026 (all titles scanned): prior-fitted networks (98 hits); TabPFN with time series (29); time-series foundation models and zero-shot forecasting (296 across three windows); in-context learning with time series, dynamical systems, Markov or Kalman terms plus theory words (132).
- The shared web-search budget ran out part-way; only a handful of later queries went through (listed in the appendix). Otherwise I worked by opening known primary sources and following their reference lists. **Not freshly searched for June to December 2026**: forecast-combination and scoring-rule theory; online learning and regret for forecasting; neural processes and simulation-based inference for state-space models; meta-learning for forecasting; OpenReview (one query only for ICLR 2027 submissions; the NeurIPS 2026 accepted list not at all). These sections rest on established literature plus whatever the sweeps above surfaced.
- The arXiv phrase search misses papers that avoid the phrases "time series foundation model" or "zero-shot forecasting".
- Compute budgets are often simply not reported; I say so where that is the case rather than guess.

## 0. State of the field on 17 December 2026 (what moved since mid-2026)

Benchmark picture, taken mainly from two vendor reports with consistent normalisation (GIFT-Eval: MASE and CRPS relative to seasonal naive, lower is better; fev-bench: skill in per cent, higher is better). Sources: Timestral report Table 3 [F], TimeH2O report (leaderboard snapshot 23 October 2026) [F], Chronos-3 model card [F], Tafsut [F], TS-ICL v2 [F], t0 [A], TabPFN-3 report [F], TempoPFN [F], TinyCast [F].

| Model (date) | Params | GIFT-Eval MASE / CRPS | fev-bench SQL skill | Note |
|---|---|---|---|---|
| Chronos-3 base (Dec 2026) | 473M | ≈0.644 / ≈0.436 (from skill 35.6 / 56.4) | 53.1 | text-steered; sizes 25M to 1.5B |
| TimeH2O-v1 (Dec 2026) | 108.8M | 0.654 / 0.441 | 50.8 | PFN on temporal-causal-model prior plus real data |
| Timestral-209M (Oct 2026) | 209.3M | 0.658 / 0.446 | 50.4 | synthetic-only pretraining, then real+synthetic post-training |
| t0-gamma (2026) | n/a | 0.661 / 0.452 | 49.4 | |
| TimesFM-3 (Aug 2026) | 330M [S] | 0.667 / 0.456 | 49.0 | |
| Tafsut adapted (Nov 2026) | 102.7M + 50.1M | 0.669 / 0.461 | 47.8 | synthetic backbone plus covariate adapter |
| Timestral-28M | 27.8M | 0.678 / 0.461 | 48.4 | beats Chronos-2 on all six reported metrics |
| TiRex-2 (Jul 2026) | 38.4M (+44.1M) | 0.678 / 0.467 (matched corpus) | 45.5 | NeurIPS 2026 oral |
| TimeH2O-v1-tiny | 5.8M | 0.687 / 0.468 | 45.5 | univariate |
| TS-ICL v2 (Dec 2026) | 39M | ≈0.692 / ≈0.473 (from skill) | 48.5 | |
| Toto-2.0-2.5B (May 2026) | 2.5B | 0.696 / 0.476 | 44.4 | |
| Chronos-2 (Oct 2025) | 120M | 0.698 / 0.485 | 47.3 | the reference a mid-2026 reader has in mind |
| Timestral-5M | 5.2M | 0.705 / 0.479 | 46.2 | |
| TimesFM-2.5 | 200M | 0.705 / 0.490 | 42.2 | |
| TabPFN-TS-3 (May 2026) | 53–58M | n/a | 43.1 | synthetic only; 234.6 s runtime vs 0.8 s for Chronos-2 |
| TabPFN-TS (v2) | 11M | 0.771 / 0.544 | 39.6 | |
| TinyCast (Aug 2026) | 146,505 | 0.774 / 0.545 (WQL) | 30.4 | attention-free |
| TempoPFN (Oct 2025) | 40M | 0.788 / 0.533 | 25.7 (MASE board) | synthetic only |

Three readings that matter for scoping:

1. "First on fev-bench" was claimed by five different industrial reports between 8 October and 4 December 2026 (Timer-M1, TimeH2O, Timestral, ci-proto XL, Chronos-3). Aggregate leaderboard rank is not a realistic target for a small team.
2. Size is no longer the lever. A 5M to 30M model with a good prior and recipe sits at Chronos-2 level.
3. Synthetic-first pretraining is mainstream: Timestral pretrains on synthetic data only; Toto 2.0 used 57.5 % synthetic and 0 % public data; the synthetic-only TimeH2O variant loses about one skill point (49.79 vs 50.83).

---

## 1. Prior-data fitted networks, amortised Bayesian inference, tabular foundation models

### 1.1 Foundations

- **Transformers Can Do Bayesian Inference.** Müller, Hollmann, Pineda Arango, Grabocka, Hutter. ICLR 2022. arXiv 2112.10510 [A]. Defines PFNs: sample a task from a prior, mask a label, train a transformer on the prior-data negative log-likelihood; the minimiser is the posterior predictive distribution (PPD). Assumes one can sample from the prior. Says nothing about approximation quality or behaviour off the prior.
- **Statistical Foundations of Prior-Data Fitted Networks.** Nagler. ICML 2023. arXiv 2305.11097 [A, details M]. PFNs as pre-tuned, untrained predictors. Variance vanishes with context size if the predictor is insensitive to single points; bias vanishes only if the predictor localises around the test point. Explains why PFNs keep improving beyond the pretraining context size, and where they stop.
- **How Well Do Prior-Data Fitted Networks Amortize Bayesian Inference?** Hülskamp, Kobialka, Sommer, Nagler, Rügamer. Oct 2026. arXiv 2610.13764 [F]. Decomposes deployment error into prior, context and amortisation error (amortisation error = expected KL from the true PPD). Against an MCMC reference the PFN tracks the PPD closely, but a residual persists in settings that are rare under the prior and is barely reduced by more data or capacity (disagreement rate 9.1 % to 7.6 % with more training; 7.5 % to 5.9 % from 1.5M to 9M parameters). Deep ensembles of independently pretrained PFNs gain 1.7 to 3.1 % log predictive density. Reference prior is a small Bayesian neural network; tabular only. Authors leave "pretraining adjustments to improve amortisation at the prior's tails" as future work.
- **Characterizing the Separability Gap in Prior-Data Fitted Networks.** Kobialka, Hülskamp, Nagler, Rügamer. Oct 2026. arXiv 2610.14989 [A]. Common PFN priors are non-separable (feature law and label mechanism are dependent), so the trained target is not the textbook PPD; the difference vanishes under posterior concentration but matters under misspecification, where it trades conditional fit for feature fit. Also the reason PFNs can learn from unlabelled rows.
- **Transformers Can Learn Posterior Predictive Distributions In-Context.** Kang, Lee, Cheng. May 2026. arXiv 2605.26713 [A]. Constructive proof for Gaussian-process regression: transformers implement gradient descent on posterior mean and variance and map to binned PPD probabilities; error bounds in depth and bin resolution; normalisation and depth govern extrapolation beyond the pretraining context size.
- **Adaptive Mean Estimation by In-Context Learning: A Gradient-Flow Analysis.** Eppert, Balasubramanian, Ghosh, Klusowski, Tan. Oct 2026. arXiv 2610.07804 [A]. Shows how a PFN learns statistical adaptivity (Gaussian data: sample mean, rate n⁻¹; uniform data: mid-range, rate n⁻²) with about n^(1+ε) pretraining tasks. Location estimation only.
- **Multi-Task Bayesian In-Context Learning.** Zhu, Oermann, Cho. ICML 2026. arXiv 2606.20538 [A]. Prior information is given as a prefix of in-context datasets, so one transformer adapts across families of priors and matches oracle Bayesian predictors on out-of-meta-distribution priors. Directly relevant to supplying a fleet as context.
- **Can Transformers Learn Full Bayesian Inference in Context?** Reuter, Rudner, Fortuin, Rügamer. ICML 2025. arXiv 2501.16825 [A]. PFN plus continuous normalising flows returns full posteriors for GLMs, factor analysis and Gaussian mixtures with quality close to HMC.
- **Position: The Future of Bayesian Prediction Is Prior-Fitted.** Müller, Reuter, Hollmann, Rügamer, Hutter. ICML 2025. arXiv 2505.23947 [A]. Agenda paper; lists open problems.
- **Uncertainty Quantification for PFNs using Martingale Posteriors.** Nagler, Rügamer. arXiv 2505.11325 [A]. Posterior for functionals (means, quantiles) of a PFN via martingale posteriors, with a convergence proof.
- **Functional Martingale Coherence and Amortized Uncertainty for Frozen Forecasters.** Cho, Lee. 16 Dec 2026. arXiv 2612.26212 [A]. Frozen forecasters (TabPFN, LLMs) drift under their own imputations; proposes a coherence repair by reweighting and an amortised covariance estimator.
- **When to Trust a PFN: Detecting Harmful Shift in Tabular Foundation Models.** Nguyen, Bergström, Rabanser, Krishnan. NeurIPS 2026. arXiv 2611.34767 [A]. Label-free monitor with a one-sided test for harmful shift.
- **On the Uncertainty Quantification Ability of Tabular Foundation Models.** Johnson et al. May 2026. arXiv 2606.01427 [A]. TabPFN-2.5 vs Gaussian processes: a GP with a well-matched kernel beats the PFN in data-scarce settings. An explicit prior that fits beats a learned general prior when context is short.

### 1.2 Tabular foundation models

- **TabPFN v2.** Hollmann et al., *Nature* 637 (2025) [M]. Row and column attention; trained on structural-causal-model priors; up to about 10,000 rows.
- **TabPFN-2.5.** Grinsztajn et al. Nov 2025. arXiv 2511.08667 [A]. 50,000 rows, 2,000 features; leads TabArena.
- **TabPFN-3: Technical Report.** Grinsztajn et al. May 2026 (v4 Nov 2026). arXiv 2605.13986 [F]. 1M rows; 53M (classification) and 58M (regression) parameters; trained on more than 8 trillion tokens, purely synthetic; test-time compute scaling ("Thinking"). Ships **TabPFN-TS-3**, fine-tuned on synthetic time series: fev-bench SQL skill 43.1 and MASE skill 30.6 (Chronos-2 47.3 / 35.5; TiRex 42.6 / 30.0), 0 % leakage by construction, runtime 234.6 s against 0.8 s. GPU budget not reported.
- **TabPFN-3.5: Technical Report.** Jäger et al. (47 authors). Sep 2026 (v4 Nov 2026). arXiv 2609.17895 [A, via page reader]. Flagship successor; extends to non-i.i.d. data, text and image cells, relational data; reports gains on time-series forecasting. Details not read.
- **TabICL.** Qu, Holzmüller, Varoquaux, Le Morvan. ICML 2025. arXiv 2502.05564 [A]. Column-then-row architecture that scales in-context learning to large tables.
- **TabICLv2.** Same authors. ICML 2026. arXiv 2602.11139 [F]. About 28M parameters; 24.5 H100 GPU-days per model; about 35M synthetic datasets. The new prior "yields the largest effect"; Muon optimiser, early target inclusion and a scalable softmax each add about 100 Elo. No temporal experiments; distribution shift is listed as future work.
- **Mitra.** Zhang, Maddix et al. NeurIPS 2025. arXiv 2510.21204 [A]. First systematic study of which synthetic priors to mix. **Mitra-v2 Technical Report.** Tao et al. Sep 2026. arXiv 2609.04540 [A]. 77M parameters, synthetic only, reports parity with a 1.6B model.
- **LimiX.** Zhang et al. Sep 2025. arXiv 2509.03505 [A]. 16M and 2M models; masked joint-distribution modelling so any variable can be the query.
- **TabDPT** (Ma et al., NeurIPS 2025, arXiv 2410.18164 [A]) and **Real-TabPFN** (Garg et al., arXiv 2507.03971 [A]): real-data pretraining or continued pretraining improves synthetic-only PFNs.
- **TabAbax.** Cheng et al. Oct 2026. arXiv 2611.00562 [A]. Built on TabICLv2; a prior-only ablation gives +228 Elo on regression: "prior quality is the dominant knob".
- **GIST: Generator-state-Informed Supervision.** Peng et al. Oct 2026. arXiv 2610.12904 [A]. Uses the generator's intermediate state to average the query loss over the conditional label distribution: same population objective, provably no larger gradient covariance; wins 62.1 % of paired comparisons.
- **Structured Priors: Towards an algebra of component priors for PFNs.** Bartz-Beielstein. Nov 2026. arXiv 2611.04056 [A]. Five-page working paper; operators (mixture, convolution, scaling, projection) on component priors. Weak evidence, useful vocabulary.
- **Drift-Resilient TabPFN.** Helli, Schnurr, Hollmann, Müller, Hutter. NeurIPS 2024. arXiv 2411.10634 [A]. Prior of structural causal models whose parameters shift gradually over time through a second causal model; the PFN learns in context to extrapolate the drift. Gradual drift only; no abrupt switching.
- **TabPFN-MT.** Cureton, Armanfard. May 2026. arXiv 2605.20234 [A]. Multi-target prior and head so several targets share information in one pass.

### 1.3 PFNs and tabular models applied to time series

- **ForecastPFN.** Dooley, Khurana, Mohapatra, Naidu, White. NeurIPS 2023. arXiv 2311.01933 [A]. First synthetic-only zero-shot forecaster; prior of trend × seasonality × Weibull noise. Good only with very short histories; beaten by everything since.
- **LaT-PFN.** Verdenius, Zerio, Wang. May 2024. arXiv 2405.10093 [A]. Joint-embedding predictive architecture plus PFN, forecasting in latent space with related series as context. I found no later benchmark evidence for it on GIFT-Eval or fev-bench.
- **Mamba4Cast.** Bhethanabhotla, Swelam, Siems, Salinas, Hutter. Oct 2024. arXiv 2410.09385 [F]. 27M parameters; prior 70 % GP kernel compositions and 30 % ForecastPFN-style; **one RTX 2080 Ti for three days**. Roughly level with Chronos-Base on 17 Chronos zero-shot datasets (lower MASE on 9 of 17). Point forecasts, univariate, context at most 512.
- **TimePFN.** Taga, Ildiz, Oymak. AAAI 2025. arXiv 2502.16294 [F]. 8.5M parameters; GP kernels coupled by a linear model of coregionalisation; **about 10 hours on one L40S**. Fixed 96-in 96-out. Authors name changepoint kernels as missing.
- **TabPFN-TS.** Hoo, Müller, Salinas, Hutter. Jan 2025 (v5 Nov 2026). arXiv 2501.02945 [F]. Forecasting as tabular regression on a running index, 17 calendar features and FFT-derived seasonal features; no lags; 11M parameters; context 4,096. Strongest on covariate-informed fev-bench tasks among the baselines it compares with. Stated limits: cannot extrapolate beyond the observed target range; about 30 times the inference time of Chronos-Bolt; covariates give little on linear trends. No analysis of level shifts.
- **TabPFN-TS-MV.** Jayawardhana et al. Apr 2026. arXiv 2604.08400 [A]. Multivariate forecasting recast as a sequence of scalar regressions for any tabular model.
- **ApolloPFN.** Potapczynski et al. TMLR 2026. arXiv 2603.15802 [F]. Time-aware PFN with exogenous covariates; 11M parameters; 400k steps; prior of single-root causal graphs excited by sinusoid sums. 5.7 % lower RMSSE than TabPFN-TS on M5 and about 5.6 % lower scaled CRPS on electricity prices. States plainly: "behaviours absent from the synthetic prior cannot be reliably recovered at test time". No explicit holiday or level-shift generator.
- **TS-ICL.** Le Naour, Nabil, Petralia. Jun 2026. arXiv 2606.05878 [F]. 27M; timestamp-aligned regression; real plus TempoPFN-generated series with a causal covariate prior. Within about 6 % of Chronos-2 on fev-bench; far more robust to missing look-back (MASE 1.89 vs 2.44 at 50 % missing). **TS-ICL v2.** Le Naour, Nabil, Vautier. 8 Dec 2026. arXiv 2612.13610 [F]. 39M; fev-bench SQL skill 48.5; with eight irrelevant covariates its error rises 14 % against 69 % for Chronos-2 and 11.7-fold for Timestral-209M.
- **TimeH2O.** Murray et al. 8 Dec 2026. arXiv 2612.13597 [F]. Explicitly a PFN. Prior over temporal causal models: exogenous nodes are a trend, a seasonal cycle or an abrupt level change; endogenous nodes are random linear or nonlinear functions of lagged causes. 108.8M parameters (5.8M tiny). Known-future covariates through a separately trained adapter: 44.7 to 54.7 skill on the 28 tasks that have them. Compute not reported; the authors say their ablations do not separate prior from architecture; non-commercial licence.
- **GRAIN (The Price of Generality in TSFMs).** Long, Wu, Dempster, Schmidt, Bergmeir. 3 Dec 2026. arXiv 2612.05032 [F]. Theory: pretraining is empirical-Bayes risk minimisation under a corpus-induced task prior; the *price of generality* is the regret of the generalist prior on a target task set; Proposition 1 gives it as (1 − w_T)² times the squared gap between the Bayes rules of the non-target and the target priors, where w_T is the posterior weight the data put on the target (specialist) component. The price is large only when the prompt carries little evidence. Method: a 1.54M-parameter specialist PFN trained on 161,250 series simulated from a local-and-global-trend model whose parameters are posterior draws fitted to 645 M3 yearly series. Ranks first among non-leaking models on the yearly subset of GIFT-Eval (normalised MASE 0.731, CRPS 0.754). Oracle priors assumed; no explicit rate in context length.
- **Trio.** Chen et al. Jun 2026. arXiv 2606.07291 [A]. Temporal, spatial and sample attention; a time-series causal-model generator with dynamic lags, feedback and drift. Authors decline to call it a general PFN forecaster.
- **MTS-CFM.** Balik, Marttinen, Lähdesmäki. Dec 2026. arXiv 2612.05159 [A]. PFN on temporal causal models with explicit treatment assignment; forecasts all variables under a planned treatment sequence given a context set of related trajectories.
- **CausalTimePrior.** Thumm, Chen. ICLR 2026 workshop. arXiv 2603.11090 [A]. Temporal causal-model prior with paired observational and interventional series, nonlinear autoregressive mechanisms and regime-switching dynamics.
- **ICICLE.** Fredsgaard, Andersen, Schmidt. NeurIPS 2026 workshop. arXiv 2611.24469 [A]. 1.28M-parameter PFN for learning-curve extrapolation; shows that a small PFN with a well-chosen prior matches a much larger one.

### 1.4 Synthetic-only and synthetic-heavy time-series foundation models

- **Chronos** (KernelSynth, TSMixup). Ansari et al. 2024. arXiv 2403.07815 [F]. KernelSynth draws from GPs with random compositions of linear, RBF and periodic kernels. About 10 % synthetic share was best; a synthetic-only model was worse than real-data models but far better than ForecastPFN. Trained on 8 A100 (40 GB), 200k steps. Context gains saturated at 1,024.
- **CauKer.** Xie, Feofanov et al. ICLR 2026 oral. arXiv 2508.02879 [F]. GP kernel compositions as roots of random causal graphs with random activations. Classification models pretrained on 100k CauKer series match those pretrained on about 1.4 to 1.9M real series; clean scaling laws on synthetic data and irregular ones on real data. Side result: Chronos tiny to base pretrained on 0.5B CauKer points are statistically indistinguishable from the originals trained on 84B tokens (Wilcoxon p = 0.84).
- **TempoPFN.** Oct 2025. arXiv 2510.25502 [F]. 40M-parameter linear RNN (GatedDeltaProduct); about 10M series from ten generators (GP, KernelSynth, CauKer, ForecastPFN, sawtooth, step, anomaly, spike, sine, a regime-switching time-inhomogeneous Ornstein–Uhlenbeck SDE) plus audio-style generators and augmentations including regime change and calendar effects. 8 to 16 A100 or H100 GPUs, 3M iterations; wall-clock not stated. GIFT-Eval CRPS 0.533, MASE 0.788. **Leave-one-generator-out (500k iterations, base CRPS 0.577): removing the regime-switching SDE is worst (0.729, +26 %); removing the plain GP matters least (0.591, +2.4 %).** Trained on a single generator, CauKer is best (0.600) and the SDE alone is poor (0.815): the SDE is complementary, not sufficient. Univariate, no covariates, no repeated seeds. Generation throughput is a bottleneck: KernelSynth 0.32 and CauKer 0.66 series per second at length 2,048.
- **TiRex.** Auer et al. NeurIPS 2025. arXiv 2505.23719 [F]. 35M xLSTM; 47.5M series (30M TSMixup of Chronos corpora, 15M GP synthetic, 2.5M GIFT-Eval pretrain); 500k steps, batch 256. Removing all augmentations costs about 5 % CRPS. **TiRex-2.** Podest et al. NeurIPS 2026 oral. arXiv 2607.01204 [F]. 38.4M active parameters univariate plus 44.1M for the variate mixer; asymmetric group attention so targets stay causal while future-known covariates are read; synthetic coupling of univariate series (identity, functional, linear mixing, cointegration, linear and nonlinear causal models); 22 H100, 700k steps. fev-bench SQL skill 45.5 (Chronos-2 47.3); removing group attention costs 9.67 skill points; shrinking context from 8k to 2k costs 0.12.
- **Chronos-2.** Ansari et al. Oct 2025. arXiv 2510.15821 [F]; extended version arXiv 2610.41956 (Oct 2026) [A]. 120M (28M small); group attention; all multivariate and covariate ability comes from synthetic "multivariatisers" over AR, ETS, TSI and KernelSynth bases. The synthetic-only variant is slightly below on GIFT-Eval (0.720 / 0.496 against 0.698 / 0.485, numbers from the TiRex-2 paper) with a larger gap on fev-bench. Compute not reported.
- **Toto 2.0.** Khwaja et al. May 2026. arXiv 2605.20119 [F]. Five sizes from 4M to 2.5B; 5.04 trillion points; mix 42.5 % observability telemetry, 57.5 % synthetic (TempoPFN method), 0 % public data. Monotone gains with size on its own benchmark. The 4M model "collapses past its training context" on a long-horizon synthetic test; the authors list regime shifts as a weakness.
- **Timestral.** Petralia et al. (Mistral). 27 Oct 2026. arXiv 2610.37585 [F]. 5.2M, 27.8M, 122.6M, 209.3M; patch 32; 21 quantiles; pretraining exclusively on a synthetic corpus that includes regime changes, localised events, level shifts and counts, with synthetic covariate roles; post-training on real plus synthetic data at context 32,768. Known-future covariates attend only to each other. No ablations, no compute, no result for the synthetic-only stage.
- **Tafsut.** Si-Salem, Doroch, Michiardi, Rossi. 28 Nov 2026. arXiv 2611.38847 [F]. Open generator of 24 white-box components (seasonal ARMA, volatility clustering, self-exciting arrivals, changepoints, persistent regimes, hysteresis, intermittent demand, latent calendars with gating, censoring). Synthetic-only backbone (102.7M) beats Chronos-2-Synth by 2.65 % MASE on GIFT-Eval and 1.53 % on fev-bench; a 50.1M covariate adapter lowers MASE by 11.2 % on tasks with known-future covariates and transfers to seven other backbones (6.1 to 10.3 % MASE reduction). Raising the context cap from 8k to 32k helps on both benchmarks. Their overlap audit found 38 exact same-frequency conflicts in GIFT-Eval histories.
- **SPECTOR.** Nguyen et al. 5 Dec 2026. arXiv 2612.08457 [F]. Compiles sum-product kernel expressions into linear-time samplers (spectral and feature-space constructions) with covariance-preserving guarantees; 18 base kernels; hundreds of times faster than covariance-based samplers. 74 to 91 % pairwise win rates against other synthetic priors across six architectures and 210 tasks. A PatchTST-FM trained only on SPECTOR slightly exceeds its real-plus-synthetic checkpoint on univariate fev-bench (33.1 vs 32.5). Prior is hand-specified; multivariate and covariates are preliminary.
- **Timer-M1** (Zhang et al., Oct 2026, arXiv 2610.11734 [A]): primitive-based synthesis and episodes with explicit covariate roles. **Tabby** (Xie et al., Sep 2026, arXiv 2609.13956 [F]): open recipe, 145M (40M small trained in 110k steps on eight GPUs); removing the 10 % CauKerV2 share costs 2.29 % MASE. **t0** (Meyer et al., Sep 2026, arXiv 2609.24559 [A]): 102M and 256M, known-future covariates add 6.3 skill points on 30 tasks. **ci-proto** (Berndt et al., Nov 2026, arXiv 2611.16934 [A]): Mamba-3 recurrences, claims the fev-bench Pareto frontier. **CITRAS-FM** (Yamaguchi et al., EUSIPCO 2026, arXiv 2606.10798 [A]): 7M, covariate-informed, synthetic covariates built from decomposed targets.
- **Chronos-3.** Amazon, 4 Dec 2026. Blog and model card only, no paper [F]. Five sizes: 25M, 46M, 156M, 473M, 1.5B. Context 32,768; 103 quantiles from 0.001 to 0.999. Text statements are embedded by a frozen encoder and prefixed; **binary event markers** are added to the time steps a statement refers to; an LLM translates free text (for example "this date is a holiday, and here is what past holidays did") into a restricted vocabulary. Training text comes from synthetic generators that inject spikes, level shifts and trends and describe them by template. An **aggregation head forecasts the sum, maximum and minimum over the horizon**, cutting error by up to 30 % against summing per-step forecasts. Vendor numbers: text reduces error by about 30 % on its own fev-text benchmark; Easter Monday electricity load error down 53 %. No independent validation yet.
- **TimesFM-3.** Google, 31 Aug 2026 [S for specifications; existence confirmed by its appearance as a baseline in arXiv 2610.37585, 2612.13597, 2610.13676]. Reported as 330M, multivariate, non-commercial weights.
- **Tiny models.** TinyCast (Steinhauser, Aug 2026, arXiv 2608.15767 [F]): 146,505 parameters, computes dominant periods by FFT and folds the context on them; GIFT-Eval 0.774 / 0.545. Fracast-0 (Zhan et al., Sep 2026, arXiv 2609.32209 [A]): 85,001 parameters, 0.808 / 0.564. Fit2Mix (Ao, Fan, Zhan, Dec 2026, arXiv 2612.04974 [A]): 2,430 shared parameters that weight locally fitted operators using in-window backtests.
- **Dynamical-systems line.** DynaMix (Hemmer, Durstewitz, arXiv 2505.13192 [A]); DynaBase (Hemmer, Plaswig, Durstewitz, Jul 2026, arXiv 2607.14937 [A]): reduces DynaMix to a two-parameter blend of the current state and the successor of its nearest in-context neighbour, still competitive; Panda (Lai, Bao, Gilpin, arXiv 2505.13755 [A]); context parroting (section 2.5).

### 1.5 Training-objective and data-efficiency results for synthetic pretraining

- **Distillation of Synthetic Data for TSFMs.** Biswas, El Karoui. Sep 2026. arXiv 2609.09586 [A]. Train against the known conditional forecast distribution of each synthetic trajectory instead of its realised future (Rao-Blackwellisation): same expected gradient, provably smaller gradient covariance; 10 to 40 % fewer iterations on GP data across 4M to 2.5B models.
- **Mix, Don't Pick.** Nagpal et al. ICML 2026 workshop. arXiv 2606.09912 [F]. Eleven generator families, two small architectures (20M, 13.8M) trained from scratch, 1M windows, 50k steps. Best to worst single generator differs by 1.6 to 2.1 times in CRPS; rankings do not transfer between architectures; an equal-weight mixture matches the best single generator. Synthetic-only beats real-only for Moirai-Small (0.735 vs 0.830) and loses for Chronos-T5-Mini (0.906 vs 0.779).
- **Revisiting the Generic Transformer.** Wen et al. Feb 2026 (v2 Nov 2026). arXiv 2602.06909 [F]. A plain patch transformer with a careful protocol matches Chronos-2 and TimesFM-2.5 statistically. Data composition, contiguous patch masking (MASE 0.750 to 0.696) and context length (2,048: 0.721; 4,096: 0.717; 8,192: 0.696) matter most. KernelSynth alone was worst, real alone suboptimal, the mix best.
- **Loss-Guided Pretraining Data Selection** (Li, Song, Wang, arXiv 2609.37255 [A]) and **QUALS** (Li et al., VLDB 2027, arXiv 2609.20156 [A]): fewer, better-chosen windows beat the full corpus. **Scale-Invariant Training** (Stepka et al., arXiv 2610.07324 [A]): computing the loss after inverting instance normalisation weights each series by its scale to the power of the loss degree; computing it on scaled targets removes this.

### 1.6 What the priors contain, and the evidence on which ingredients matter

| Ingredient | Where it appears | Evidence that it matters |
|---|---|---|
| GP kernel compositions | KernelSynth, Mamba4Cast, TimePFN, TiRex, SPECTOR, Tabby | Best single generator by CRPS in Mix-Don't-Pick for both architectures; least missed in TempoPFN's leave-one-out. SPECTOR wins 74–91 % pairwise. |
| Causal graphs over series | TabPFN family, CauKer, ApolloPFN, TimeH2O, TS-ICL, TiRex-2 coupling, Chronos-2 multivariatisers | Best single generator in TempoPFN; graph generator is ApolloPFN's largest single gain; each TiRex-2 coupling mechanism is worth 2 to 3 skill points. |
| Regime switches, level shifts, steps | TempoPFN (switching SDE, steps), Tafsut, Timestral, TimeH2O, TS-ICL v2, Chronos-3, CausalTimePrior | **Only one ablation exists**: TempoPFN, where removing the switching SDE is the costliest removal. Nobody reports regime-stratified accuracy for their model. |
| Calendar and holiday effects | TempoPFN (augmentation), Tafsut (latent calendars), TS-ICL v2 (calendar cycles), Chronos-3 (event markers with text) | No ablation anywhere. |
| Covariate effects | Chronos-2, COSMIC, TimeH2O, Tafsut, TS-ICL, ApolloPFN, CITRAS-FM, Timestral, t0 | Large on covariate tasks (TimeH2O +10 skill points; Tafsut −11.2 % MASE; t0 +6.3 points), yet audits in section 2.7 show the learned response is associational and attenuated. |
| Observation effects (censoring, quantisation, missing) | TiRex, Tafsut, TS-ICL | TS-ICL's robustness to missing data. |
| Real data added to synthetic | most | Worth about one skill point for TimeH2O; helps one architecture and not the other in Mix-Don't-Pick; zero public data in Toto 2.0. |

No published model outputs a posterior over latent regimes, and no prior that I could find makes the switching hazard depend on calendar or covariates.

---

## 2. Theory of in-context learning relevant to forecasting

### 2.1 In-context learning as Bayesian inference and model averaging

- **An Explanation of In-context Learning as Implicit Bayesian Inference.** Xie, Raghunathan, Liang, Ma. ICLR 2022. arXiv 2111.02080 [A]. With a mixture-of-HMMs pretraining distribution, in-context learning is inference of a shared latent concept; proved despite the mismatch between prompts and pretraining documents.
- **What and How does In-Context Learning Learn? Bayesian Model Averaging, Parameterization, and Generalization.** Zhang, Zhang, Yang, Wang. 2023. arXiv 2305.19420 [id checked]. In-context learning implements Bayesian model averaging, with regret bounds.
- **In-Context Learning through the Bayesian Prism.** Panwar, Ahuja, Goyal. arXiv 2306.04891 [id checked]. Transformers match the Bayes predictor on mixtures of function classes; deviations appear off the pretraining prior.
- **Transformers as Statisticians.** Bai, Chen, Wang, Xiong, Mei. NeurIPS 2023. arXiv 2306.04637 [A]. Transformers can implement least squares, ridge, Lasso and GLM fitting in context and select among algorithms from the data.
- **Transformers as Algorithms.** Li, Ildiz, Papailiopoulos, Oymak. ICML 2023. arXiv 2301.07067 [A]. Generalisation bounds for in-context learning when the prompt is i.i.d. pairs or a trajectory of a dynamical system; excess risk tied to algorithmic stability.
- **An Information-Theoretic Analysis of In-Context Learning.** Jeon, Lee, Lei, Van Roy. Jan 2024. arXiv 2401.15530 [F]. For the Bayes-optimal predictor with M sequences of length T, shared meta-parameter ψ and sequence-specific θ_m, the average log-loss decomposes **exactly** into irreducible error + I(H; ψ)/(MT) + I(D_m; θ_m | ψ)/T. What is shared across sequences is learned at rate 1/(MT); what is specific is learned at 1/T. No mixing assumptions. Information-theoretic only, no algorithm. This is the ready-made frame for a fleet of related series.
- **Is In-Context Learning in LLMs Bayesian? A Martingale Perspective.** Falck, Wang, Holmes. ICML 2024. arXiv 2406.00793 [A]. Bayesian predictive sequences must be martingales; LLMs violate this. A cheap diagnostic applicable to forecasters.
- **Exchangeable Sequence Models Quantify Uncertainty Over Latent Concepts.** Ye, Namkoong. arXiv 2408.03307 [A]. De Finetti view: sequence models are valid Bayesian models for exchangeable data.
- **In-Context Learning Strategies Emerge Rationally** (Wurgaft et al., arXiv 2506.17859) and **Competition Dynamics Shape Algorithmic Phases of ICL** (Park et al., arXiv 2412.01003) [ids checked]: memorising and generalising predictors compete, with the outcome set by task diversity and training time.

### 2.2 Linear-regression theory: task diversity, sample complexity, context length

- **What Can Transformers Learn In-Context?** Garg, Tsipras, Liang, Valiant. NeurIPS 2022. arXiv 2208.01066 [id checked]. The empirical template.
- **Pretraining task diversity and the emergence of non-Bayesian in-context learning for regression.** Raventós, Paul, Chen, Ganguli. NeurIPS 2023. arXiv 2306.15063 [A]. A task-diversity threshold: below it the model is the Bayes estimator for the finite set of pretraining tasks and fails on new ones; above it the model behaves like ridge regression, the Bayes rule for the continuous prior. For synthetic priors: generator diversity has a threshold.
- **How Many Pretraining Tasks Are Needed for In-Context Learning of Linear Regression?** Wu, Zou, Chen, Braverman, Gu, Bartlett. ICLR 2024. arXiv 2310.08391 [A]. Single-layer linear attention needs few independent tasks and is nearly Bayes-optimal at a fixed context length; optimality is tied to the pretraining context length [last clause M].
- **Trained Transformers Learn Linear Models In-Context.** Zhang, Frei, Bartlett. JMLR 2024. arXiv 2306.09927 [A, details M]. Gradient flow reaches a global minimum competitive with the best linear predictor; robust to task and query shift, brittle to covariate shift.
- **Asymptotic theory of in-context learning by linear attention.** Lu, Letey, Zavatone-Veth, Maiti, Pehlevan. PNAS 2025. arXiv 2405.11751 [A]. Exactly solvable learning curves with a phase transition between memorisation and genuine in-context learning as task diversity grows.
- **Transformers are Minimax Optimal Nonparametric In-Context Learners.** Kim, Nakamaki, Suzuki. NeurIPS 2024. arXiv 2408.12186 [A]. Minimax rates in Besov classes; separate pretraining and in-context generalisation gaps; lower bounds in both the number of tasks and the number of in-context examples.
- **Context-Scaling versus Task-Scaling.** Abedsoltan, Radhakrishnan, Wu, Belkin. arXiv 2410.12783 [A]. MLPs only improve with more tasks; transformers also improve with more context.
- **The Learnability of In-Context Learning** (Wies, Levine, Shashua, arXiv 2303.07895), **In-Context Convergence of Transformers** (Huang, Cheng, Liang, arXiv 2310.05249), **Training Dynamics of ICL in Linear Attention** (Zhang, Singh, Latham, Saxe, arXiv 2501.16265), **Task Diversity Shortens the ICL Plateau** (Kim et al., arXiv 2410.05448), **Fine-grained Analysis of In-context Linear Estimation** (Li et al., arXiv 2407.10005) [ids checked].
- **Two-Sided Excess-Risk Bounds and Scaling Properties for Pretraining with One-Block Causal Transformers.** Cao, Gao. 16 Dec 2026. arXiv 2612.25899 [A]. Upper and lower excess-risk bounds jointly in parameters and samples; explicit exponents for order-r Markov data with Zipf token frequencies.

### 2.3 Autoregressive processes, linear dynamical systems, Kalman filtering

- **Transformers learn in-context by gradient descent** (von Oswald et al., ICML 2023, arXiv 2212.07677) and **Uncovering mesa-optimization algorithms in Transformers** (von Oswald et al., arXiv 2309.05858 [A]): next-token training on linear dynamics yields an in-context optimiser.
- **How do Transformers perform In-Context Autoregressive Learning?** Sander, Giryes, Suzuki, Blondel, Peyré. ICML 2024. arXiv 2402.05787 [A]. For s_{t+1} = W s_t with commuting orthogonal W, a trained one-layer linear transformer does one gradient step on an inner objective. Noise-free, first order.
- **On Mesa-Optimization in Autoregressively Trained Transformers.** Zheng et al. NeurIPS 2024. arXiv 2405.16845 [A]. One-layer linear causal attention converges to the gradient-descent solution only under conditions on the data distribution; otherwise it does not.
- **Can Transformers Learn Optimal Filtering for Unknown Systems?** Balim, Du, Oymak, Ozay. arXiv 2308.08536 [A]. Trained across systems, a transformer matches the Kalman filter on unseen linear systems; sample-complexity guarantees; identifies two problem classes where it degrades.
- **Can a Transformer Represent a Kalman Filter?** Goel, Bartlett. arXiv 2312.06937 [A]. Explicit causal transformer approximating the Kalman filter with error bounded uniformly in time, via softmax attention as Nadaraya–Watson smoothing. Known system.
- **Transformers as Implicit State Estimators.** Akram, Vikalo. arXiv 2410.16546 [A]. Matches the Kalman filter in linear-Gaussian regimes and approaches particle filters in nonlinear ones.
- **In-Context Learning of Linear Dynamical Systems with Transformers: Approximation Bounds and Depth-Separation.** Cole, Zhao, Lu, Zhang. NeurIPS 2025. arXiv 2502.08136 [A]. Logarithmic depth reaches least-squares-like error; single-layer linear transformers have a non-vanishing lower bound. Dependent data are provably harder than i.i.d. data for shallow models.
- **Understanding Transformers in Time Series Forecasting: A Case Study on MOIRAI.** Wu, He, Cao, Fan, Liu. ICLR 2026 (arXiv 2502.03383 under an earlier title) [A; ICLR title page read]. Transformers exist that fit AR models by in-context gradient descent; MOIRAI's any-variate design can fit AR models with any number of covariates; pretraining generalisation bound under Dobrushin's condition. Existence results; the AR-with-covariates model has fixed linear effects.
- **Why and When Do Transformers Fail to Forecast Time Series In-Context?** Zhou, Wang, Goel, Zhang. Oct 2025, substantially extended 10 Dec 2026. arXiv 2510.09776 [F]. Stationary AR(p), attention-only models. One-layer linear self-attention has excess risk κ·ν/n + O(n⁻²) over the Bayes linear forecast; L layers at best n^(−(3^L−1)/2). The cause is homogeneity: the attention readout is cubic in the data, the Bayes forecast is linear. Under a random per-window scale the gap does not vanish at all. **Instance normalisation, a token-wise MLP, a linear readout or positional encodings remove it.** Multi-step: the attainable improvement over the mean decays exponentially with horizon for any forecaster. On six real datasets plain one-layer attention is 5 to 48 times worse than linear regression; with positions or MLPs it reaches 0.79 to 1.1 times. Open per the authors: three or more layers, ARMA, VAR, and "nonstationary series with exogenous factors".
- **In-context Time Series Predictor.** Lu, Sun, Yang. ICLR 2025. arXiv 2405.14982 [A]. Tokens are (lookback, future) pairs, so the forecasting task itself is the in-context example.
- **Test-Time Forecasting: Recurrent Depth Enables In-Context Dynamics Prediction.** Lai, Quinn, Bao, Gilpin. Oct 2026. arXiv 2610.19552 [A]. Linear attention linked to (extended) dynamic mode decomposition; looped transformers emulate propagators.
- **The Price of a Vocabulary.** Hu, Liu, Fu. AAAI 2027. arXiv 2612.05476 [A]. Finite-sample theory for value tokenisation: optimal vocabulary size scales as n^(1/(d+2)) in the occupancy dimension d of the context stream.
- **Understanding axial attention in TSFMs through single location regression.** Pantea, Dieuleveut. Oct 2026. arXiv 2610.40188 [A]. A solvable model of time-by-variate attention when the target depends on a few tokens: Bayes optimality with the inner nonlinearity, failure of semi-linear simplifications, global convergence of projected gradient descent.

### 2.4 Markov chains and hidden Markov models

- **The Evolution of Statistical Induction Heads.** Edelman, Edelman, Goel, Malach, Tsilivis. arXiv 2402.11004 [A]. Training passes from unigram to bigram in-context statistics in phases.
- **Attention with Markov** (Makkuva et al., arXiv 2402.04161), **How Transformers Learn Causal Structure with Gradient Descent** (Nichani, Damian, Lee, arXiv 2402.14735), **Transformers on Markov Data: Constant Depth Suffices** (Rajaraman et al., arXiv 2407.17686 [A]).
- **An Information-Theoretic Approach to Transformers' ICL of Variable-Order Markov Chains.** Zhou, Tian, Diggavi. AISTATS 2026. arXiv 2410.05493 [A]. Context-tree weighting is the Bayes solution; one layer fails, two or more succeed.
- **Transformers represent belief state geometry in their residual stream.** Shai et al. NeurIPS 2024. arXiv 2405.15943 [id checked]. Belief states of the generating HMM are linearly decodable.
- **On Limitation of Transformer for Learning HMMs.** Hu, Liu, Jin. arXiv 2406.04089 [A]. Transformers trail RNNs on HMMs in speed and accuracy; the learnable sequence length depends on depth.
- **Pre-trained LLMs Learn HMMs In-context.** Dai, Gao, Sattar, Dean, Sun. NeurIPS 2025. arXiv 2506.07298 [A]. Near-optimal prediction on synthetic HMMs, with convergence governed by mixing and entropy. **Extracting Algorithms in Pre-trained LLMs: A Case on HMMs.** Same group. Jun 2026. arXiv 2607.22646 [A]. No single candidate algorithm explains behaviour across settings; low-dimensional causal representations found by probing.
- **When can Optimally Trained Transformers Achieve Near-Lossless Token Prediction for non-Markovian Data?** Akman, Feldman Starosta, Saldi, Yüksel. Oct 2026. arXiv 2610.41038 [A]. For hidden Markov sources with filter stability, a window of M tokens gives error decaying like α^⌊M/N⌋; a depth-(M+1) transformer realises the truncated filter.

### 2.5 Context length, memory and horizon

- **Prediction with a Short Memory.** Sharan, Kakade, Liang, Valiant. STOC 2018. arXiv 1612.02526 [A]. If past–future mutual information is at most I, a Markov model on the last I/ε observations has average KL error ε; for an n-state HMM, I ≤ log n, with no mixing assumption.
- **Short-Context Prediction in Continuous-State Dynamical Systems.** Park, Tu. 14 Dec 2026. arXiv 2612.21956 [F]. Risk = average KL between the full-history predictor and the last-k predictor of the next H observations. Upper bound (2H/k) × capacity for nonlinear continuous-state hidden Markov models, needing only sub-linear capacity growth and non-degenerate process noise, not mixing or stability. Lower bound min{1, H/k}·log N for an N²-state HMM, so the H/k form is tight in general. For uniformly observable and controllable linear Gaussian systems the risk decays exponentially in k with only a min{n, Hp} prefactor in H. Leaves finite-sample learning of the short-context predictor open. **The bound is for the joint H-step block, not for the marginal at lead h.**
- **Why Do Time Series Models Need Long Context Windows?** Butera, De Felice, Cini, Alippi. Jun 2026. arXiv 2606.01999 [F]. Splits forecasting a group of series into generative-process identification (which process is this?) and conditional forecasting. The optimal predictor is a posterior average over processes; even with memory P, a window strictly longer than P is necessary to reach the noise floor whenever the last P values do not identify the process (Theorem 3.2). Identification can use non-adjacent history, so a cached long-context embedding plus a short recent window is Pareto-better. **Theory is one-step only, gives no rate in window length, and assumes stationarity.** The authors name time-varying processes as open.
- **A Unified Scaling Law for TSFMs.** Dai, Liu, Dong, Yang, Xu. Oct 2026. arXiv 2610.05269 [F]. Fits log R = c + α log H − γ log L − β log N log L + q (log L)² on 18,768 cells from 21 checkpoints (R = MASE relative to seasonal naive, L context, H horizon, N parameters in millions): 0.966, 0.043, 0.362, 0.0018, 0.022. **Horizon enters only as a common shift; there is no context-by-horizon term in the main law.** Appendix C.6 adds context-by-horizon and capacity-by-horizon terms and reports only that "validation errors remain comparable across these forms", with no coefficients; the grid covers horizons 48 to 720 and contexts 128 to 8,192. Paired context gains, aggregated over horizons, are 3.46 % from 1,024 to 2,048 and 1.33 % from 2,048 to 4,096. Point-level fit error is about 10 to 13 %. Their Gaussian model has error σ² + Σ ψ²τ²/(1 + Lντ²) + unlearned terms. Adaptation cut TimesFM-2.5 MASE from 0.923 to 0.788 and shrank the gap between 96 and 512 context steps from 0.240 to 0.077: weight learning and context substitute for each other.
- **Context parroting.** Zhang, Gilpin. ICLR 2026. arXiv 2505.11349 [F]. Copy the continuation of the best-matching earlier motif. Beats Chronos, TimesFM and TimeMoE on 135 chaotic systems at six orders of magnitude lower cost. One-step error scales as L^(−1/d_cor) with d_cor the correlation dimension of the attractor (Spearman 0.85 with fitted exponents). Deterministic ergodic systems only. Chronos stopped using context beyond 512.
- **Scaling Law for Time Series Forecasting.** Shi, Ma, Ma, Li. NeurIPS 2024. arXiv 2405.15124 [A]. Theory of why a longer look-back can hurt at fixed data size: the optimal horizon grows with dataset size [details M].
- **Investigating the effects of the patch size in TSFMs.** Yehya et al. Nov 2026. arXiv 2611.02750 [A]. Context gains diminish beyond 2,048 for encoder-only models; the preferred decoder patch size grows with forecast horizon.
- **Exposure Bias as Epistemic Underidentification in Recursive Forecasting.** Green, Abdallah, Silva Filho. ICML 2026 workshop. arXiv 2606.12990 [A]. Under partial observability, one-step supervision does not identify the recursive predictor on self-generated states.
- **The Cost of Long Memory** (Song, arXiv 2610.08816) [title only].

### 2.6 Non-stationarity, regime change, distribution shift, rare events

- **In-Context Learning Under Regime Change.** Dudley, Bi, Liu, Oymak. Apr 2026. arXiv 2604.16988 [F]. Linear regression with one change point at an unknown position among at most R candidates. Theorem 1: a constant-depth causal transformer with O(R) heads approximates Bayesian model averaging over change-point hypotheses. Corollary 2: with the change point known through a positional encoding, O(1) heads reach the oracle segmented ridge. Trained transformers track these baselines on synthetic regression and piecewise-linear dynamical systems. Real data: adding a distance-to-change-point feature to a TabPFN-TS-style model cuts MAE by about 25 % near the change in Thai disease data and helps around FOMC dates. **Single change point, linear tasks, existence not learnability; no recurring regimes, no hidden Markov switching, no multiple change points.** Closest prior work per the authors: Gating is Weighting (Li et al., arXiv 2504.04308 [A]).
- **A Closer Look at ICL under Distribution Shifts.** Ahuja, Lopez-Paz. arXiv 2305.16704 [A]. Transformers tolerate mild shifts better than set-MLPs; both fail under severe shifts.
- **Pretraining Data Mixtures Enable Narrow Model Selection Capabilities.** Yadlowsky, Doshi, Tripuraneni. arXiv 2311.00871 [A]. Near-optimal selection among pretraining function classes, failure outside them. The formal counterpart of ApolloPFN's remark about behaviours absent from the prior.
- **Data Distributional Properties Drive Emergent ICL.** Chan et al. NeurIPS 2022. arXiv 2205.05055 [A]. Burstiness and many rare classes produce in-context learning. **The Transient Nature of Emergent ICL.** Singh et al. arXiv 2311.08360 [A]. With more training, in-context learning can give way to in-weights learning. **Reddy** (arXiv 2312.03002 [id checked]): mechanism of the abrupt transition.
- **Dissecting In-Context Continual Learning Under Passive and Active Non-Stationarity.** Wang et al. 10 Dec 2026. arXiv 2612.16519 [A]. Twenty LLMs on non-stationary bandits: the best matches a Bayesian change-point baseline, yet **every frontier model suffers negative transfer from obsolete context**.
- **Causal Analysis for TSFMs.** Jander, van Heeswijk, Mes. Aug 2026. arXiv 2608.24303 [A]. Interventions on parameterised generators: Chronos-2 and TimesFM-2.5 over-estimate persistence and show sudden failures on the regime-switch pattern.
- **Do TSFM Benchmarks Hide Regime-Dependent Failures?** Wang et al. ICML 2026 workshop. arXiv 2606.18367 [A]. Traffic speed: MAE 11 mph in transitions against 3 overall; 90 % interval coverage as low as 55 %; a mixture with the historical conditional distribution restores coverage.
- **When, Not How Much: Evaluating TSFMs on Sparse Events.** Schoess, von Wangenheim. Sep 2026. arXiv 2609.39386 [A]. Twelve models add at most 0.031 chance-corrected average precision over training-free references for *when* events occur; linear probes on frozen backbones beat the backbone's own forecast in 29 of 30 pairs; averaging quantiles beats the median.
- **Forecast Collapse in TSFMs.** Wan et al. Aug 2026. arXiv 2608.14106 [A]. Low predictability flattens calibrated forecasts; per-series objectives leave cross-series structure unidentified.
- **Foundations without Fundamentals.** Ghoroghchian et al. Oct 2026. arXiv 2610.02058 [A]. Chronos-2, Moirai and Toto fail simple unit tests (monotone trends, leading-indicator covariates); fine-tuning Chronos-2 on one pattern degrades others.
- **Severe but Harmless** (Bishi et al., arXiv 2611.21562 [A]): distribution-distance measures of shift severity do not predict degradation of instance-normalised models.

### 2.7 Covariates and events: what is identifiable in context

No theorem yet states when an event or covariate effect is identifiable from a forecasting context. What exists is a burst of audits from October to December 2026 and two theory fragments.

- **Forecasting Associations, Not Interventions.** Bai. Oct 2026. arXiv 2610.31869 [F]. Theory: a Bayes-optimal observational predictor answers what-if queries associationally unless the adjustment set is supplied; closed-form confounding gap for in-context least squares; **ridge shrinkage: the response is multiplied by v/(v + λ/L)** with v the partial variance of the covariate and L the context length. Behaviour: Chronos-2, TiRex-2, TabPFN-TS and TimesFM-2.5 follow the closed-form line (R² 0.90–1.00) but more confounded than regression (slopes 1.3–1.8). Under randomised context Chronos-2's sensitivity rises 0.77, 0.96, 0.99 at L = 128, 512, 2,048. Linear probes decode regime (94–96 %) and effect (R² 0.7–0.9): the information is represented and not used. Single author; propositions are linear-Gaussian.
- **Attenuated in-context identification in TSFMs.** Won. Oct 2026. arXiv 2610.08118 [A]. Forced engineering systems: TimesFM-2.5 and TabPFN-TS respond to a covariate as a memoryless same-time function; Chronos-2 recovers dynamics but at 0.33–0.80 of the true effect, and its error plateaus at 0.57 with 8,192 context samples where ARX with 256 samples reaches 0.02. A 26-minute fine-tune on synthetic forced systems restores the magnitude.
- **TSFMs for Predictive Control: The Role of Excitation.** Amria et al. NeurIPS 2026 workshop. arXiv 2610.06447 [F]. Heat-pump control on 191 simulated buildings. Chronos-2 recovers the input–response relationship **only when the context contains sufficient independent variation of the control input**; longer unexcited context lowers forecast error without improving response gain; fine-tuning reduces but does not remove the need. No formal identifiability statement.
- **WhatIf-Bench.** Ashok et al. Oct 2026. arXiv 2610.26582 [F]. 37,665 semi-synthetic tasks; a history of events that set covariates, then a future event that replays seen values or sets unseen ones. Replay skill 48–85 %; novel skill −7 to 50 %. Replay "can be predicted with as little as a single event"; novel skill rises with the number of past events (Chronos-2 from 6 % to 35 %; linear regression from −27 % to 9 % at 64 events). Frontier LLMs lead overall (72.5 %) ahead of the best TSFM (64.5 %).
- **CovNovBench.** Pan, Selvam, Mahoney, Jauhari, Cao, Efimov, Oreshkin. NeurIPS 2026 workshop. arXiv 2611.33732 [F]. 88,476 series; treatment values outside the historical support. Error rises in 52 of 54 comparisons; for a treatment that was never active in the history, mean scaled error (RMSSE) is 7.8 to 9.9 across the six models against 1.0 to 1.4 in distribution, and on the tumour-growth simulator conditional directional accuracy is below chance for five of six models. Suggested remedies: retrieval of series where the treatment was observed, or text describing its expected effect.
- **On the Encoding of Calendar Features in Covariate-Informed TSFMs.** Kreusel et al. Oct 2026. arXiv 2610.13676 [F]. Four models, nine hourly datasets, context 8,192. **Target encodings (the mean target over context steps sharing the calendar category, supplied as a covariate over history and horizon) dominate ordinal, one-hot and cyclic flags.** Holiday MASE for Chronos-2: 2.23 without covariates, 1.56 ordinal flag, 1.23 best target encoding; TimesFM-3: 2.12, 1.38, 1.00; TiRex-2 gains nothing from a binary flag (2.16 to 2.08) and a lot from a target encoding (1.23). The paper does not vary how many past holidays the context holds, and notes that fine category splits "may occur only a few times, or not at all".
- **Mind the Gap.** Zhu et al. 7 Dec 2026. arXiv 2612.10921 [A]. Isolates cross-variate in-context learning from within-variate extrapolation; skill varies by two orders of magnitude across five models; traced to training pairs cut adjacently from one recording; continued pretraining of Chronos-2 on synthetic data improves nowcasting by 7–40 %.
- **When TSFMs Fail Under Cross-Channel Dependence.** Choi, Jang, Lee, Kim. Nov 2026. arXiv 2611.39397 [A]. Statistical baselines fitted to the same context recover relationships the models under-use; conditioning on a model's own median covariate forecast hurts coverage.
- **From Forecasting to World Modeling** (Hong, Hwang, Shankar, arXiv 2611.15009 [A]): forecast accuracy does not indicate accuracy of the predicted price effect; more context improves forecasts but not the effect.
- Two smaller data points. The t0 report (arXiv 2609.24559) is quoted as finding that 11 of its 30 known-future-covariate tasks score *worse* with covariates [via search summary, not read by me]. A practitioner blog post (ovidiudan.com, 24 June 2026) reports a naive single-day holiday flag making a forecast 38.5 % worse even with a previous occurrence in the history, and that flagging the lead-up days halved the damage [S, anecdote]. A targeted search found **no paper that varies the number of in-context occurrences of a calendar event while holding the flag fixed**.
- **COSMIC** (Auer et al., arXiv 2506.03128 [A]) and **ChronosX** (Pineda Arango et al., AISTATS 2025, arXiv 2503.12107 [A]): the earlier covariate mechanisms (informative covariate augmentation; adapters).

### 2.8 Latent-space forecasting (relevant to the failed latent PFN)

- **Don't Forecast the Noise: Latent-Space Pretraining for TSFMs.** Cochoy. 30 Nov 2026. arXiv 2611.41588 [A]. Encoder, patch embedding and causal forecaster trained jointly to predict the next patch in latent space (EMA teacher, contrastive term, SIGReg against collapse), with a small value head on the frozen model. Result: parity, not gain (GM-MASE 0.93 against 0.94 for a value-space model of similar size, on about 20 % of the GIFT-Eval pretraining corpus). Single author.
- **Saturn.** Maggioni et al. 15 Dec 2026. arXiv 2612.23735 [A]. Latent prediction between time-stretched copies of a window for *representations* of physical systems; claims value-forecasting models do not learn better state representations with scale. Not a forecasting result.
- Together with LaT-PFN (section 1.3): nobody has shown that forecasting in latent space beats value-space quantile heads on a public forecasting benchmark.

---

## 3. Amortised inference for structured time-series models

### 3.1 Foundation inference models (zero-shot estimation of the generator, not of the forecast)

- **Foundation Inference Models for Markov Jump Processes.** Berghaus, Cvejoski, Seifner, Ojeda, Sánchez. NeurIPS 2024. arXiv 2406.06419 [F]. Pretrained on 45,000 synthetic jump processes (2 to 6 states; Beta-distributed rates; regular and irregular grids; 1 % or 10 % label noise). Input: K paths of noisy **discrete state labels**; output: rate matrix with variance, and initial distribution. Works from one path (rate RMSE 0.193) and improves with a fleet (0.048 at 100 paths, 0.046 at 300). Matches per-dataset NeuralMJP on four real systems. **Two A100 80 GB for about 2.5 days.** Limits: at most six states; within K ≤ 300 paths of ≤ 100 points; degrades when rates span more than about three orders of magnitude; continuous observations must first be coarse-grained into states by another method.
- **In-Context Learning of SDEs with Foundation Inference Models.** Seifner et al. NeurIPS 2025. arXiv 2502.19049 [A]. Zero-shot drift and diffusion functions for low-dimensional SDEs from noisy paths.
- **Zero-shot Imputation with Foundation Inference Models for Dynamical Systems.** Seifner et al. arXiv 2402.07594 [id checked].
- **In-Context Learning of Temporal Point Processes with Foundation Inference Models.** Berghaus, Seifner, Cvejoski, Ojeda, Sánchez. ICLR 2026 [title page and abstract read from the proceedings PDF]. Infers conditional intensity functions of marked point processes from a context set of event sequences; matches specialised models zero-shot and beats most after brief fine-tuning. The paper states the distinction cleanly: PFNs amortise the predictive distribution, FIMs amortise the infinitesimal operator.
- **EventFM.** Glavas et al. 5 Dec 2026. arXiv 2612.08454 [A]. Zero-shot next-mark and next-time prediction for marked point processes.

### 3.2 Change points

- **Bayesian Online Changepoint Detection.** Adams, MacKay. 2007. arXiv 0710.3742 [id checked]. Run-length posterior by message passing; the Bayes predictor is a mixture over run lengths. The reference algorithm any in-context switching result should be compared with. Fearnhead and Liu, JRSS-B 2007 [M], give the equivalent particle formulation.
- **Optimal detection of changepoints with a linear computational cost (PELT).** Killick, Fearnhead, Eckley. arXiv 1101.1438 [id checked].
- **Automatic Change-Point Detection in Time Series via Deep Learning.** Li, Fearnhead, Fryzlewicz, Wang. JRSS-B 2024. arXiv 2211.03860 [A]. Classical change tests are representable by simple networks, so a trained network is at least as good; error-rate theory. Offline, supervised, per problem class; not in-context.
- **In-Context Learning Under Regime Change** (section 2.6) is the only in-context change-point theory found.
- **Bayesian Autoregressive Online Change-Point Detection with Time-Varying Parameters.** Tsaknaki, Lillo, Mazzarisi. arXiv 2407.16376 [A]. Run-length recursion extended to autoregressive dynamics within regimes.
- **Conformal Prediction for Time-series Forecasting with Change Points.** Sun, Yu. Sep 2025. arXiv 2509.02844 [A]. Combines a state predictor with online conformal prediction; validity under minimal assumptions.
- "Time Series Change Point Detection with Gaussian Processes" (Isupova et al., Nov 2026, arXiv 2611.13295) [title only].

### 3.3 Regime-switching state-space models (all trained per dataset)

- Hamilton, *Econometrica* 1989 [M]: Markov-switching autoregression. Blom and Bar-Shalom, IEEE TAC 1988 [M]: the interacting-multiple-model filter, the standard approximate Bayes filter for Markov jump linear systems.
- **Recurrent switching linear dynamical systems.** Linderman et al. arXiv 1610.08466 [id checked]. Switch probabilities depend on the continuous state.
- **Collapsed Amortized Variational Inference for Switching Nonlinear Dynamical Systems.** Dong et al. arXiv 1910.09588 [id checked]. Amortised within a dataset, not across datasets.
- **Deep Explicit Duration Switching Models for Time Series.** Ansari et al. NeurIPS 2021. arXiv 2110.13878 [id checked]. State- and duration-dependent switching with exact inference over discrete states.
- **Deep Switching State Space Model.** Xu, Peng, Chen. arXiv 2106.02329 [A].
- **On the Identifiability of Switching Dynamical Systems.** Balsells-Rodas, Wang, Li. ICML 2024. arXiv 2305.15925 [A]. Markov switching models with nonlinear Gaussian transitions are identifiable under stated conditions; latent variables and nonlinear emission maps of switching dynamical systems are identifiable up to affine transformations. Identifiability of the model class, not of what can be inferred from a finite context.
- None of these is zero-shot. I found no model that amortises inference of hidden regimes with continuous emissions across datasets, for one series or for a fleet.

### 3.4 Neural processes and simulation-based inference

- **Neural Processes** (Garnelo et al., arXiv 1807.01622), **Attentive Neural Processes** (Kim et al., arXiv 1901.05761), **Convolutional Conditional Neural Processes** (Gordon et al., arXiv 1910.13556), **Transformer Neural Processes** (Nguyen, Grover, ICML 2022, arXiv 2207.04179) [ids checked]. Same objective as PFNs up to the choice of prior and architecture; the PFN line won on scale of prior and training.
- **All-in-one simulation-based inference (Simformer).** Gloeckler et al. ICML 2024. arXiv 2404.09636 [id checked]. One transformer for arbitrary conditionals of the joint over parameters and data.
- **Compositional simulation-based inference for time series.** Gloeckler, Toyota, Fukumizu, Macke. ICLR 2025. arXiv 2411.02728 [A]. For Markovian simulators, amortise on single transitions and compose local posteriors into the full-series posterior; far more simulation-efficient.
- **Amortized Probabilistic Conditioning (ACE).** Chang et al. arXiv 2410.15320 [id checked]. Priors can be injected at run time.
- **Amortized In-Context Bayesian Posterior Estimation.** Mittal et al. arXiv 2502.06601 [A]. Comparative analysis of objectives and architectures.
- **BayesFlow** (Radev et al., arXiv 2306.16015 [id checked]). **Neural Superstatistics.** Schumacher, Bürkner, Voss, Köthe, Radev. arXiv 2211.13165 [A]. Amortised recovery of time-varying parameters under a low-level observation model and a high-level transition model, on long behavioural series. The nearest existing template for amortised inference of a latent switching process; I recall regime-switching transition models in the follow-up work [M].
- **Amortized Bayesian Mixture Models** (Kucharský, Bürkner, arXiv 2501.10229 [A]): amortised component membership and parameters, handling label switching. **Amortized Bayesian Multilevel Models** (Habermann et al., *Bayesian Analysis* 2025, arXiv 2408.13230 [A]).
- "Reinforced Neural Processes" (Khan et al., Dec 2026, arXiv 2612.23780) [title only].

### 3.5 Meta-learning for forecasting

- **Meta-learning framework with applications to zero-shot time-series forecasting.** Oreshkin, Carpov, Chapados, Bengio. AAAI 2021. arXiv 2002.02887 [A]. Residual stacks act as an inner adaptation loop that updates the final linear layer from the input window; N-BEATS (arXiv 1905.10437) as a meta-learner. The first statement that a forecaster's forward pass is in-context learning.
- **Meta-Forecasting by combining Global Deep Representations with Local Adaptation.** Grazzi et al. arXiv 2111.03418 [id checked]. **DeepTime.** Woo et al. ICML 2023. arXiv 2207.06046 [id checked]. Closed-form ridge inner loop on time-index features.
- **MetaARIMA.** Cerqueira, Inácio, Soares. Oct 2026. arXiv 2610.34171 [A]. Transfer at the level of ARIMA configurations.
- FFORMA (Montero-Manso et al., IJF 2020) [M]: learned combination weights from series features.

### 3.6 Structural time series done in context

- Classical: Bayesian structural time series (Scott, Varian 2014) and Prophet (Taylor, Letham 2018; piecewise-linear trend with a sparse prior on change points, plus holiday regressors) [M].
- In context: ForecastPFN and Tafsut use white-box structural generators; TimeH2O puts trend, cycle and level-change nodes into a causal graph; **GRAIN is the cleanest case: fit a structural model family to a reference set, simulate from its posterior, train a small PFN**. None returns a decomposition or a posterior over components; all return predictive quantiles only.

### 3.7 Hierarchical amortisation

- **MetaBeta.** Kipnis, Binz, Schulz. Sep 2026. arXiv 2609.24422 [A]. In-context Bayesian inference for generalised linear mixed models; the prior and model specification are supplied as context; set transformers and flows mirror the hierarchy; refined by independence Metropolis–Hastings.
- **AICMET.** Ojeda Marin et al. arXiv 2508.15659 [A]. Mixed-effects transformer for pharmacokinetics: predictions for a new patient condition on the context of previously profiled patients.
- With Multi-Task Bayesian ICL (section 1.1), these show that group-level structure can be supplied and exploited in context. None is for forecasting.

---

## 4. Scaling laws, pretraining data, context length, leakage

### 4.1 Scaling

- **Scaling-laws for Large Time-series Models.** Edwards et al. NeurIPS 2024 workshop. arXiv 2405.13867 [A]. Power laws in parameters, data and compute over five orders of magnitude for decoder-only models.
- **Towards Neural Scaling Laws for TSFMs.** Yao et al. ICLR 2025. arXiv 2410.12360 [A]. Similar scaling in and out of distribution; encoder-only scales better than decoder-only.
- **Toto 2.0** (section 1.4): monotone gains from 4M to 2.5B under one recipe, on a telemetry-heavy mix. **Timestral**: accuracy still rising from 123M to 209M, but 28M already beats Chronos-2.
- **A Unified Scaling Law** (section 2.5): capacity gains grow with context; context gains saturate; my reading of their coefficients puts the saturation scale near 3,500 to 4,000 steps for small models (derived by me, not stated by the authors).
- **Into the ORBIT** (Xia et al., arXiv 2608.13262 [A]): explicit control of the training distribution over context lengths and horizons. **When Do Foundation Models Pay Off?** (Tan Jerome, Simon, arXiv 2607.04919 [A]): zero-shot models beat classical methods at every training fraction on 16 of 30 datasets.

### 4.2 Context length (empirical)

| Source | Finding |
|---|---|
| Chronos 2024 | gains to 1,024, then flat or worse |
| Wen et al. 2026 | GIFT-Eval MASE 0.721 / 0.717 / 0.696 at 2,048 / 4,096 / 8,192 |
| TiRex-2 | 8k to 2k costs 0.12 skill points on fev-bench |
| Tafsut | 8k to 32k improves both benchmarks |
| Yehya et al. | diminishing beyond 2,048 for encoder-only; preferred patch grows with horizon |
| Chronos-3, Timestral, TabPFN-TS-3 | maximum context 32,768 or 32k |
| Kreusel et al. | 8,192 hourly steps is about 49 weeks; nobody in that study tested more than a year |
| Dai et al. | horizon modelled as a common shift, independent of context length |

Nobody reports the gain from context broken down by forecast lead.

### 4.3 Synthetic versus real pretraining data

- Chronos 2024: about 10 % synthetic best. Kuvshinova et al. 2024 (arXiv 2403.02534 [A]): synthetic alone is not enough [conclusion M]. Wen et al.: KernelSynth alone worst, mix best.
- 2026 evidence moves the other way: Timestral (synthetic-only pretraining), Toto 2.0 (57.5 % synthetic, no public data), TimeH2O (synthetic-only within one skill point), SPECTOR (synthetic-only near parity on univariate fev-bench), Tafsut-Synth ahead of Chronos-2-Synth, Mix-Don't-Pick (architecture-dependent), CauKer (0.5B synthetic points matching 84B real tokens for Chronos).
- **Empowering Time Series Analysis with Synthetic Data: A Survey.** Liu et al. arXiv 2503.11411 [id checked]. **BLAST** (Shao et al., KDD 2025, arXiv 2505.17871 [A]): balanced sampling of 321B real observations.

### 4.4 Leakage and evaluation

- **Rethinking Evaluation in the Era of TSFMs.** Meyer et al. arXiv 2510.13654 [A]. Two leak types: train–test overlap through dataset reuse, and temporal overlap of correlated series.
- **TSFMAudit.** Li et al. May 2026. arXiv 2605.26161 [A]. Contamination shows as unusually efficient adaptation under a fine-tuning probe; 6 models, 187 datasets.
- **How much does pretraining contamination help TSFMs?** Yang, Sehgal, Bayati. Nov 2026. arXiv 2611.35071 [F]. Rain gauges verified value by value in the Chronos corpus against neighbours outside it: the membership-associated gap is below about 5 to 6 % in token cross-entropy and is a non-detection; standard membership detectors score AUROC 0.48–0.50. Planted exact copies become detectable after 8 to 80 exposures depending on the model family. One family, one variable.
- **A Later Test Set Is Not a New Domain** (Naser Moghadasi, Ghaderi, arXiv 2609.10357 [A]): on data published after every model's release, pretrained models win 5 of 7 groups.
- Benchmarks now in use: GIFT-Eval (arXiv 2410.10393); **fev-bench** (NeurIPS 2026 datasets track, arXiv 2509.26468) [A]; **TIME** (Qiao et al., ICML 2026, arXiv 2602.12147 [A]): 50 fresh datasets, 98 tasks, built to be leak-free, now the standard third benchmark; LiveHouse-TS (arXiv 2608.17299), UseCast (arXiv 2612.07139: laws, paths and events on 2026 windows), CaFE (arXiv 2610.26251), fev-text (Amazon), IND-Eval (arXiv 2610.16652) [A or title]. The fev-bench board flags 10 % leakage for TimesFM-2.5 and 28 % for Moirai-2.0 (per the TabPFN-3 report).
- **Evaluating Uncertainty Calibration in Probabilistic TSFMs.** Decker, Tresp. NeurIPS 2026 datasets track. arXiv 2611.03592 [A]. Systematic, model-specific miscalibration patterns hidden by pooled metrics; distinguishes pooled, horizon-wise and conditional calibration.
- **TimeCanary** (Han et al., arXiv 2612.00890 [A]): randomised marks to test whether a model trained on one's released data.

---

## 5. Theory of probabilistic forecasting a method paper could lean on

Sections 5.1 to 5.4 are established literature recalled from memory unless tagged; I did not search for 2026 additions.

### 5.1 Scoring rules, elicitability, extremes

- Gneiting, Raftery, JASA 2007 [M]: strictly proper scoring rules; CRPS as the integral of quantile (or Brier) losses; energy score.
- **Making and Evaluating Point Forecasts.** Gneiting. JASA 2011. arXiv 0912.0902 [id checked]. A point forecast is only meaningful with its target functional; consistent scoring functions.
- **Higher order elicitability and Osband's principle.** Fissler, Ziegel. *Annals of Statistics* 2016. arXiv 1503.08123 [id checked]. Expected shortfall is jointly elicitable with the quantile though not alone.
- **Elicitation Complexity of Statistical Properties.** Frongillo, Kash. *Biometrika* 2021. arXiv 1506.07212 [id checked]. How many dimensions must be reported to elicit a property.
- **Forecast Evaluation of Quantiles, Prediction Intervals, and other Set-Valued Functionals.** Fissler, Frongillo, Hlavinová, Rudloff. arXiv 1910.07912 [id checked].
- Heinrich, *Biometrika* 2014 [M]: the mode is not elicitable. Brehmer, Strokorb, *Electronic Journal of Statistics* 2019 [M]: tail properties such as the tail index cannot be assessed by scoring functions.
- **Forecaster's Dilemma.** Lerch et al. *Statistical Science* 2017. arXiv 1512.09244 [id checked]. Evaluating only on realised extremes rewards over-forecasting; use weighted proper scores (Gneiting, Ranjan, JBES 2011 [M]).
- **Evaluating forecasts for high-impact events using transformed kernel scores** (Allen, Ginsbourger, Ziegel, arXiv 2202.12732), **Tail calibration of probabilistic forecasts** (Allen, Koh, Segers, Ziegel, arXiv 2407.03167), **Evaluating probabilistic forecasts of extremes using CRPS distributions** (Taillardat et al., arXiv 1905.04022) [ids checked].
- Note for peak-type targets: the maximum over the horizon is a one-dimensional variable whose quantiles are elicitable directly, but its law is not determined by per-step marginals; only Fréchet bounds follow from them. Chronos-3 now trains a head for exactly these aggregates (sum, maximum, minimum).

### 5.2 Forecast combination

- Bates, Granger 1969; Stock, Watson 2004 (the combination puzzle); Claeskens, Magnus, Vasnev, Wang, IJF 2016 (estimation error in the weights explains why equal weights win) [M].
- Hora, *Management Science* 2004; Ranjan, Gneiting, JRSS-B 2010 [M]: a linear pool of calibrated, distinct forecasts is over-dispersed.
- **Combining Predictive Distributions.** Gneiting, Ranjan. *Electronic Journal of Statistics* 2013. arXiv 1106.1638 [id checked]. Linear pools cannot be calibrated; spread-adjusted and beta-transformed pools can.
- Lichtendahl, Grushka-Cockayne, Winkler, *Management Science* 2013 [M]: averaging quantiles gives sharper pools than averaging probabilities; in one dimension quantile averaging is the Wasserstein barycentre.
- **From Proper Scoring Rules to Max-Min Optimal Forecast Aggregation.** Neyman, Roughgarden. arXiv 2102.07081 [A]. Each proper scoring rule has its own pooling method (quasi-arithmetic pooling): quadratic score gives the linear pool, log score the logarithmic pool. The pooled score is concave in the weights, so weights can be learned online with no regret.
- **Forecast combinations: an over 50-year review.** Wang, Hyndman, Li, Kang. IJF 2023. arXiv 2205.04216 [id checked]. Yao et al., *Bayesian Analysis* 2018 (stacking of predictive distributions); Geweke, Amisano 2011 (optimal pools) [M].
- 2026, TSFM-specific: **QUAL** (Kang et al., NeurIPS 2026 workshop, arXiv 2610.41100 [A]): label-free quantile alignment against the pool, 7.4 % lower average member MASE on GIFT-Eval. **Latent Inference-Time Guidance** (Hashimoto-Cullen et al., arXiv 2609.38058 [A]): time-varying combination with identifiability guarantees. Hülskamp et al.: ensembles of independently pretrained PFNs. Fit2Mix: learned combination of locally fitted operators.

### 5.3 Online prediction, regret, non-stationarity

- Herbster, Warmuth, *Machine Learning* 1998 [M]: tracking the best expert; fixed share has regret of order (k+1) log N + k log(T/k) against a comparator that switches k times. Fixed share is the Bayes mixture under a Markov switching prior over experts.
- Merhav, IEEE Trans. Inf. Theory 1993; Willems 1996 [M, verify before citing]: for piecewise-stationary sources each change costs about log T in cumulative log-loss, in addition to the parametric cost of each segment; this is a lower bound.
- Clarke, Barron, IEEE Trans. Inf. Theory 1990 [M]: Bayes redundancy (d/2) log n for d parameters, hence per-step excess about d/(2n).
- **Strongly Adaptive Online Learning** (Daniely, Gonen, Shalev-Shwartz, arXiv 1502.07073); **Online Forecasting of Total-Variation-bounded Sequences** (Baby, Wang, NeurIPS 2019, arXiv 1906.03364: minimax rate n^(1/3) C^(2/3), unattainable by linear forecasters); **Optimal Dynamic Regret in Exp-Concave Online Learning** (Baby, Wang, arXiv 2104.11824) [ids checked].
- **Mixability of Integral Losses.** Korotin, V'yugin, Burnaev. arXiv 1912.07048 [id checked]. CRPS inherits mixability, so probabilistic forecasts can be aggregated with constant regret.
- **CRPS Learning.** Berrisch, Ziel. *Journal of Econometrics* 2023. arXiv 2102.00968 [A]. Online combination weights that vary over quantile level as well as time, with optimality results for Bernstein online aggregation.
- Kuznetsov, Mohri, NeurIPS 2015 [M]: learning guarantees for non-stationary, non-mixing series via discrepancy. **Learning Linear Dynamical Systems via Spectral Filtering** (Hazan, Singh, Zhang, arXiv 1711.00946); **Online Learning of the Kalman Filter with Logarithmic Regret** (Tsiamis, Pappas, arXiv 2002.05141) [ids checked].
- Conformal: **Adaptive Conformal Inference Under Distribution Shift** (Gibbs, Candès, arXiv 2106.00170), **Adaptive Conformal Predictions for Time Series** (Zaffran et al., arXiv 2202.07282), **Conformal PID Control** (Angelopoulos, Candès, Tibshirani, arXiv 2307.16895) [ids checked]; with change points, Sun and Yu (section 3.2). **"Calibeating"** (Foster, Hart, arXiv 2209.04892 [id checked]).
- 2026, TSFM-specific: **Learning the Context of Errors (ORCA)** (Dai et al., NeurIPS 2026, arXiv 2606.14222 [A]): black-box online residual adaptation conditioned on the base model's input and output. **ECHO** (arXiv 2610.16433 [A]): correction from historical analogues and past errors. **Non-Stationary Multi-Armed Bandit Algorithms with TSFMs** (Gilardini, Zhang, arXiv 2612.14283 [A]).

### 5.4 Optimal transport and max-plus (tropical) tools

- **Tropical Geometry of Deep Neural Networks.** Zhang, Naitzat, Lim. ICML 2018. arXiv 1805.07091 [id checked]. ReLU networks are tropical rational maps.
- **Max-linear models on directed acyclic graphs** (Gissibl, Klüppelberg, arXiv 1512.07522); **Conditional Independence in Max-linear Bayesian Networks** (Améndola et al., arXiv 2002.09233); **Estimating a Directed Tree for Extremes** (Tran, Buck, Klüppelberg, arXiv 2102.06197) [ids checked]. Max-plus structure for extremes.
- I found no work that uses tropical or max-plus tools for forecasting as such, and did not get to search for it after the budget ran out. Treat this as unexplored rather than absent.

---

## 6. Cross-series and hierarchical in-context learning

- **Principles and Algorithms for Forecasting Groups of Time Series: Locality and Globality.** Montero-Manso, Hyndman. IJF 2021. arXiv 2008.00444 [A, details M]. Global and local methods can express the same forecasts; a global model needs higher complexity and longer memory to do so; global models generalise even on heterogeneous sets. The classical argument for why long windows help global models, which Butera et al. sharpen.
- **Set Transformer** (Lee et al., arXiv 1810.00825 [id checked]): permutation-invariant attention over a set.
- **Moirai** (Woo et al., ICML 2024, arXiv 2402.02592) any-variate attention; **Moirai 2.0** (arXiv 2511.11698 [A]) drops it for a simpler decoder. **Timer-XL** (Liu et al., ICLR 2025, arXiv 2410.04803 [A]): multivariate next-token prediction over one long context.
- **In-Context Fine-Tuning for TSFMs.** Das, Faw, Sen, Zhou. arXiv 2410.24087 [A]. A model trained to take several related series as examples in its context; reported to rival explicit fine-tuning on the target domain [result M].
- **Chronos-2 group attention**: series sharing a group id attend to each other at the same patch position, giving cross-learning, multivariate and covariate modes in one mechanism. Cold start is claimed without numbers; multivariate gains over univariate mode are "modest". **TiRex-2**: removing group attention costs 9.67 skill points. **TimeH2O**, **Timestral**, **t0**, **TS-ICL v2**: variate attention every layer or every fourth block.
- **Retrieval as cross-series context.** RAF (Tire, Taga, Ildiz, Oymak, arXiv 2411.08249 [A]); TS-RAG (Ning et al., arXiv 2503.07649 [A]); **Align-RAG** (Asadi et al., Aug 2026, arXiv 2608.05571 [A]): closed-form amplitude rescaling and integer-lag shift of retrieved windows, no learned parameters, beats the trained retrieval adapter on all seven datasets (−3.75 % MSE); ROAR (arXiv 2605.24911 [A]); **RACE** (Shi et al., arXiv 2610.00405 [A]): neighbour-rich forecasting where neighbours are not equally relevant; GITCO (arXiv 2606.05332 [A]): suppressing anomalous context patches gives +1.95 % MASE on TimesFM-2.5.
- **Cold start from metadata.** Longarini et al. (ICML 2026 workshop, arXiv 2606.07457 [A]): generate a synthetic history from plant metadata and weather so a covariate-aware model can condition on it; 1.7 to 2 times better than baselines across 440 photovoltaic sites. "RAID" (arXiv 2606.16925) [title only].
- **Theory.** Jeon et al. (section 2.1): shared structure learned at rate 1/(MT), series-specific at 1/T. Forecast Collapse (section 2.6): per-series objectives leave cross-series structure unidentified. Mind the Gap and Choi et al. (section 2.7): cross-variate in-context learning is weak and brittle in every model tested.
- **A Foundation Model for Instruction-Conditioned In-Context Time Series Tasks (iAmTime).** Saha, Shmakov. Mar 2026. arXiv 2603.22586 [A]. Tasks inferred from input–output demonstrations with semantic tokens that exchange information across demonstrations.
- **Chronos-2, extended version** (arXiv 2610.41956 [F, first 100,000 characters]). Passing a whole hierarchy as one group, with no hierarchy information, cuts mean coherence error from 3.8 % to 2.0 % (Tourism quarterly, 89 series) and from 15.2 % to 4.4 % (Tourism monthly, 555 series). Group attention adds 4.1 skill points on fev-bench over univariate inference. Regime changes are discussed only qualitatively: an observed "open" covariate lets the model switch modes during a store closure; "observable covariates often carry information about the latent regime state". In hydrology the zero-shot model reaches a median efficiency of 0.68 against 0.90 for a trained LSTM ensemble, and light fine-tuning closes the gap. Cross-learning with scarce history is called "particularly pronounced" without numbers.
- A targeted search for hierarchical or empirical-Bayes pooling of rare-event evidence across a fleet of series inside a foundation model's context returned nothing matching.

---

## 7. Open theoretical questions

Each is stated with what is known, what is missing, and why an empirical phenomenon of the kind the team has observed would illustrate it. The reasoning in this section is mine unless a source is named.

### Q1. The value of context resolved by forecast lead

- Known. Park and Tu: truncating to the last k observations costs at most (2H/k) × capacity for the joint H-step block, tight in general, and exponentially little in k for observable linear Gaussian systems. Butera et al.: a window longer than the memory length is necessary because the process itself must be identified; one-step only, no rate. Zhou et al.: for a stationary AR(p) process the attainable gain over the mean decays exponentially with horizon. Dai et al.: an empirical law in which horizon is a common shift with no context-by-horizon term.
- Missing. The per-lead profile Δ(h, k): the loss at lead h from using the last k observations instead of the whole history. No paper gives it.
- Conjecture. Δ(h, k) splits into a *state* part, which decays in k (filter stability) and in h (mixing), and an *identification* part (which process, which seasonal shape, which slope, which level regime), which decays in k roughly like d/(2k) (Clarke and Barron) and does not decay in h; for integrated or seasonal components it grows with h, since a slope error contributes in proportion to h². The share of attainable skill that comes from old context therefore rises with lead. This reconciles Zhou et al. (true when there is nothing to identify) with the observation that long context matters most at long lead. It is in tension with Dai et al., who find an interaction term adds nothing on their grid (horizons to 720, contexts to 8,192, aggregate MASE); so the effect, if general, should show at longer contexts and leads, in probabilistic scores, or in series with slow structure such as annual cycles.
- Why it is clean. Closed forms exist for linear-Gaussian structural models; the claim is checkable on any open model by truncating context and scoring by lead on public benchmarks.

### Q2. Identifiability of sparse event effects in context

- Known. Bai's ridge-shrinkage factor v/(v + λ/L). For a binary flag active on k of L steps, v ≈ k/L, so the factor is about k/(k + λ): **what counts is the number of labelled occurrences, not the context length** (my corollary of Bai's Proposition 2). WhatIf-Bench: a replayed event needs one past example; skill on unseen values grows with the number of past events. Amria et al.: excitation, not length. Kreusel et al.: the per-category context mean, fed back as a covariate, beats any flag. CovNovBench: a treatment never active in the history gives direction accuracy below chance.
- Missing. (i) The Bayes-optimal response at k = 0. With a symmetric prior over effects the flag should leave the median unchanged and *widen* the predictive distribution by the prior variance of the effect. Whether any model does this has not been tested; it separates "Bayes-optimal ignorance" from "failure to read the covariate". (ii) Finite-k risk under hierarchical or heavy-tailed effect priors. (iii) The fleet version: by the Jeon et al. decomposition, effect hyper-parameters shared across M series are learned at rate 1/(M·k), so k = 0 at the target series need not be fatal if other series' labelled events are in context. (iv) The implied prior of existing models, recoverable from their shrinkage curves.
- Why it is clean. The statement "a known-future flag helps only when the context holds labelled examples" is exactly what Bayes optimality predicts; the theory turns it from a disappointment into a law with a measurable constant.

### Q3. In-context learning under recurrent hidden switching

- Known. Dudley et al.: one change point, linear regression, model averaging with O(R) heads. Akman et al.: truncated filters with depth growing in the window. Hu et al.: transformers lag RNNs on HMMs. Dai et al.: LLMs near-optimal on discrete HMMs. Wang et al. (Dec 2026): every frontier LLM is hurt by obsolete context after a shift.
- Missing. Constructions and learnability for Markov-switching regression or state-space models with unknown hazard and regime parameters (an in-context interacting-multiple-model or run-length filter); resource scaling in the number of regimes; whether recurrent backbones (xLSTM, linear RNNs, Mamba) have a provable state-tracking advantage; what weighting of old context is optimal after a switch and whether models with 32k context realise it.

### Q4. The floor: what cannot be learned in context

- Known. Classical redundancy bounds for piecewise-stationary sources (about log T per change; Merhav, Willems), the matching fixed-share upper bound, and Park and Tu's lower-bound construction. Empirically: bimodal transitions with 55 % coverage of 90 % intervals (Wang et al.), sudden failures on switch patterns (Jander et al.).
- Missing, for a level-switching process with hazard λ, level gap Δ and noise σ, observed without the switch signal: (a) the Bayes floor at lead h under CRPS or pinball loss as a function of λh and Δ/σ (for a two-state chain the predictive is a two-component mixture whose weights follow the h-step transition law); (b) the gap between the best unimodal forecaster and that mixture; (c) the value of an auxiliary status signal, which under log-loss is exactly the conditional mutual information between the future and the signal given the past.
- Why it matters. It says in advance how much any method can gain, when a larger model or fine-tuning cannot help because the error is aleatoric given the inputs, and what an extra measured signal is worth.

### Q5. When can fine-tuning help?

- Known. Long et al.: the price of generality is (1 − w_T)² times the gap between the non-target and target Bayes rules, large only when the prompt carries little evidence. Dai et al.: after adaptation the benefit of longer context shrinks (the gap between 96 and 512 steps fell from 0.240 to 0.077), so weights and context are substitutes. Ghoroghchian et al.: fine-tuning on one pattern degrades others. Won: a 26-minute fine-tune repairs an attenuated covariate response. Laglil et al. (arXiv 2607.23146 [A]) report that fine-tuning consistently improves on zero-shot on standard datasets, and the extended Chronos-2 paper needs fine-tuning to match a trained ensemble in hydrology; so "fine-tuning barely helps" is a property of some settings, which a theory should predict.
- Missing. The rate at which w_T approaches one with context length for dependent data, and a component-wise version: with a long context the price is near zero for the regular dynamics and can remain large for components with few in-context examples (events, switches). Prediction: fine-tuning gains concentrate on event days and transitions, and on short-history series.

### Q6. Amortisation error where the prior is thin

- Known. Hülskamp et al.: residual amortisation error sits in settings rare under the prior and does not go away with scale. Biswas and El Karoui; GIST: training against generator-side conditional targets reduces gradient variance without changing the objective.
- Missing. Whether event windows and regime transitions are the high-amortisation-error region of forecasting models; whether tilting the prior toward rare structure, with conditional targets, removes it; any PFN theory for dependent data (Nagler's and Kobialka's results are for i.i.d. tables).

### Q7. Smaller questions

- Zhou et al. list "nonstationary series with exogenous factors" as open. Whether the homogeneity obstruction they prove for attention has an analogue for covariate effects would make the attenuation seen by Won and Bai representational rather than a training artefact. Speculative.
- Martingale and coherence diagnostics (Falck et al.; Cho and Lee) have not been applied to forecasting models on series with events.
- Which functionals of the forecast path (horizon maximum, sum, first-passage time) can be bounded from per-step quantiles and which need a joint model. Chronos-3's aggregation head is trained without such a theory.

---

## 8. What small synthetic-prior models can do (with compute budgets)

Reported budgets, as far as papers state them:

| Model | Params | Training data | Compute as reported | What it reached |
|---|---|---|---|---|
| TimePFN (2502.16294) | 8.5M | 1.5M synthetic multivariate windows | 1 × L40S, about 10 h | 2025-era zero-shot on 96-step tasks; strong few-shot |
| Mamba4Cast (2410.09385) | 27M | synthetic only | 1 × RTX 2080 Ti, 3 days | about Chronos-Base (2024) on 17 datasets, point forecasts |
| FIM-MJP (2406.06419) | n/a | 45k synthetic jump processes × 300 paths | 2 × A100, about 2.5 days | zero-shot rate matrices on a par with per-dataset training |
| GRAIN (2612.05032) | 1.54M | 161,250 simulated yearly series | not reported; small | first among non-leaking models on the yearly GIFT-Eval subset |
| ICICLE (2611.24469) | 1.28M | synthetic curves | not reported | matches a PFN 11 times larger |
| TempoPFN (2510.25502) | 40M | about 10M synthetic series | 8–16 A100/H100, 3M iterations | GIFT-Eval 0.788 / 0.533 |
| Tabby-Small (2609.13956) | 40.3M | real + synthetic | 8 GPUs, 110k steps | GIFT-Eval 0.737 / 0.504 |
| TiRex (2505.23719) | 35M | 47.5M series, about two-thirds real-derived | 500k steps, batch 256, A40/H100 | fev-bench 42.6 |
| TiRex-2 (2607.01204) | 38.4M + 44.1M | — | 22 × H100, 700k steps | fev-bench 45.5 |
| TabICLv2, tabular (2602.11139) | 28M | 35M synthetic datasets | 24.5 H100 GPU-days | tabular state of the art at release |
| Chronos-T5 (2403.07815) | 20–710M | — | 8 × A100, 200k steps | 2024 reference |
| Timestral-5M / 28M (2610.37585) | 5.2M / 27.8M | synthetic, then real + synthetic | **not reported** | GIFT-Eval 0.705 / 0.479 and 0.678 / 0.461; fev-bench 46.2 and 48.4 |
| TimeH2O-v1-tiny (2612.13597) | 5.8M | synthetic prior + real | **not reported** | GIFT-Eval 0.687 / 0.468; fev-bench 45.5 |
| TinyCast (2608.15767) | 146,505 | real + KernelSynth | not captured | GIFT-Eval 0.774 / 0.545 |

Assessment (mine):

1. **Parameter count is not the obstacle.** Models of 5M to 30M sit at or above Chronos-2 on aggregate benchmarks (Timestral-28M on all six metrics; Timestral-5M and TimeH2O-tiny within one to two skill points on fev-bench and ahead on GIFT-Eval).
2. **Whether one A100 for a few days reaches that level is not established.** Every result at Chronos-2 level comes from a vendor that does not report compute. Every result with a documented single-GPU budget is either a 2024-level generalist (Mamba4Cast, TimePFN) or a specialist (GRAIN, FIM-MJP, ICICLE). Where budgets are reported for current generalists they are tens of GPUs for hundreds of thousands of steps.
3. **A specialist is within budget.** GRAIN shows that a 1.5M-parameter PFN with a prior fitted to the target regime beats every non-leaking generalist on that regime. This is the documented route to winning with one GPU.
4. **Prior and recipe choices with evidence behind them**: a mixture of generators rather than a single one (Mix-Don't-Pick, Raventós-type diversity threshold); GP-kernel compositions plus causal-graph coupling plus switching dynamics (TempoPFN ablation); a linear-time generator so sampling is not the bottleneck (SPECTOR; TempoPFN's kernel generators run at under one series per second); conditional-distribution targets (10 to 40 % fewer iterations on GP data); loss on scaled targets (Stepka et al.); contiguous patch masking and long context (Wen et al.); instance normalisation plus a degree-one path (Zhou et al.).
5. **Synthetic-only costs about one skill point at the top** (TimeH2O 49.79 against 50.83) and nothing in leakage arguments.

---

## 9. Gaps

1. **No amortised inference of hidden regimes for forecasting.** FIM-MJP needs discrete state labels, at most six states and short paths. Switching state-space models are trained per dataset. Dudley et al. cover one change point in linear regression. No forecasting model returns a regime posterior, and no prior found lets the hazard depend on calendar or covariates.
2. **No fleet-level in-context forecasting theory or method.** Hierarchical amortisation exists for mixed models and pharmacokinetics only. Group attention supports cross-learning across related series, but nobody has designed or evaluated it for sharing rare-event evidence across entities. The 1/(MT) rate of Jeon et al. has not been instantiated for forecasting.
3. **No identifiability theorem for covariate or event effects in context.** Eight audits between October and December 2026, two theory fragments (Bai; the MOIRAI existence result).
4. **No lead-resolved account of context.** Theory is for one step or for the joint block; the one empirical law finds no need for an interaction term, on a grid limited to 8,192 context steps and 720-step horizons.
5. **Almost no multi-step theory of in-context forecasting.** AR, state-space and Kalman results are one-step.
6. **No ablation isolates calendar, holiday or event priors**, and only TempoPFN ablates switching dynamics. Nobody reports regime-stratified or event-stratified scores for their own model. Vendor reports from October to December 2026 contain almost no ablations at all.
7. **No benchmark with ground-truth latent switching** for forecasting. WhatIf-Bench has observed events; the traffic study uses observed regimes.
8. **Compute is unreported** for the models that matter, so the cost of a competitive small generalist is unknown.
9. **Latent-space forecasting has parity at best.**
10. **PFN theory covers i.i.d. tables**, not dependent data.
11. **Not checked by me**: ICLR 2027 submissions on OpenReview; 2026 work on forecast combination, online learning and neural processes; the limitations section and training appendix of TS-ICL v2 (not present in the HTML I could read); the time-series part of the TabPFN-3.5 report.

---

## 10. Ideas worth testing

Ordered by cost. Each has a kill criterion because the stated failure mode of earlier submissions was a method whose gain turned out small.

### 10.1 Measure the headroom before building anything

- What. (a) Oracle run: give the forecaster the true or post-hoc regime state and measure the gain; this bounds every switching-aware method. (b) Fit hazard, level gap and noise per series and compute the Bayes floor of Q4.
- Why. The error from an unobserved switch is partly irreducible. If the oracle gain is small, or the current model already sits near the floor, no prior or architecture will produce a step change on that component, and the paper should be about the floor.
- Kill. Oracle gain below what would matter to a reviewer on transition windows.

### 10.2 A lead-resolved law for the value of context (Q1)

- What. Truncate context on three to five open models (Chronos-2 or 3, TiRex-2, Timestral, TimesFM-2.5, TabPFN-TS-3) over a grid up to 32k, score by lead on fev-bench, GIFT-Eval and TIME, and test an additive law against one with a context-by-lead term. Derive the closed form in a structural model. Inference only.
- Why. The claim is new, cheap to test, and the kind of result reviewers can verify. The one published check (Dai et al., appendix C.6) found no need for an interaction term, but only up to 8,192 context steps and 720-step horizons, in aggregate point error, and without reporting the coefficient.
- Kill. No interaction beyond noise on public data once context extends past a year of the series' dominant cycle and scores are probabilistic.

### 10.3 Event-count shrinkage curves and fleet-as-context (Q2)

- What. Inject event effects of known size into public series, vary the number k of labelled past occurrences, and measure each model's response and predictive width, including k = 0. Fit the implied prior. Then put other series' labelled events into the group context and see whether k = 0 behaviour moves. Compare with a pooled, shrunken target encoding computed in closed form.
- Why. It turns the team's observation into a law, tests an untested Bayes signature, and reaches the fleet setting that nobody has addressed.
- Must beat. Kreusel-style target encodings; Chronos-3 with the past effect stated in text; linear empirical Bayes across the fleet.
- Kill. The pooled target encoding captures the whole gain. Then the contribution is the theory and the diagnosis, not a model.

### 10.4 A specialist switching PFN on top of a frozen generalist

- What. A small PFN (1M to 10M) trained on a hierarchical Markov-switching prior whose hyper-parameters are fitted to the fleet (the GRAIN recipe), with hazards that depend on calendar and covariates. It models the residual of a frozen generalist and returns a regime posterior and mixture quantiles. Train against the exact mixture predictive from the forward filter (conditional targets), with the prior tilted toward transitions.
- Why this design. With long contexts the generalist is already near the specialist on regular dynamics (price of generality near zero), so there is nothing to win there. Per-series evidence is thin only for switches and events, which is where a fleet prior helps and where amortisation error is expected to be largest. Conditional targets are available in closed form for this prior and cut variance where data are rarest. One A100 suffices.
- Evaluate. Regime-stratified CRPS and coverage on transition windows; public sets with visible switching (traffic, telemetry) as well as the panel.
- Kill. Headroom from 10.1 too small, or a post-hoc mixture with the historical conditional distribution (the baseline of Wang et al.) matches it.

### 10.5 An information-accounting theory as the spine of the paper

- What. One model (linear-Gaussian structural series with sparse event regressors and a Markov-switching level, M series sharing hyper-parameters) in which excess risk at lead h with context k splits into state, identification, event, fleet and switching-floor terms. Model-free bounds where available (Park–Tu-type truncation inequalities by lead; the Jeon decomposition with event counts; conditional mutual information for side signals). Four predictions checked on public benchmarks across several models and on the panel: context-by-lead interaction; count-based shrinkage; fine-tuning gains only where in-context evidence is thin; a computable floor under latent switching.
- Why it could be a step change. At least eight 2026 papers each report one of these phenomena in isolation. No one has a single account that predicts all four and says where a method can and cannot win. It does not depend on leaderboard rank, which is out of reach, and it makes the private panel an illustration rather than the only evidence.
- Risk. A linear-Gaussian analysis may read as elementary. Mitigation: model-free lower bounds, and breadth of confirmation across models and benchmarks.

### 10.6 Cheap side results

- Martingale and coherence checks of forecasting models around events.
- Regime- and event-stratified scoring of the public leaderboard models, which nobody has published.

### Not recommended

- Another latent-space forecaster: parity at best in the literature and a failure in-house.
- A pure audit of covariate use: crowded since October 2026.
- Competing on aggregate fev-bench or GIFT-Eval rank.
- A horizon-aggregate (peak) head as the headline: Chronos-3 ships one. The theory of which path functionals need a joint model remains open.

---

## 11. Where knowledge that stops in mid-2026 is out of date

- **Chronos-2 is no longer the reference.** Six models report better scores on both GIFT-Eval and fev-bench: TimesFM-3 (31 Aug), t0-gamma, Timer-M1 (8 Oct), Timestral (27 Oct), TimeH2O (8 Dec), Chronos-3 (4 Dec); ci-proto XL (12 Nov) claims the top of fev-bench. TiRex-2 is a NeurIPS 2026 oral.
- **Chronos-3** conditions on text and binary event markers, takes 32,768 steps of context, emits 103 quantiles and has a head for the horizon sum, maximum and minimum.
- **Small is competitive**: 5M to 30M models at Chronos-2 level; sub-200k models near 2025 synthetic PFNs.
- **Synthetic-first pretraining is standard** in Timestral, Toto 2.0, TimeH2O, Tafsut, TabPFN-TS-3.
- **Tabular line**: TabPFN-3 (May) and 3.5 (Sep), TabICLv2 (ICML 2026), Mitra-v2 (Sep); TabPFN-TS-3 and TS-ICL v1/v2 for time series.
- **Benchmarks**: TIME (ICML 2026) is the third standard benchmark; fev-bench is a NeurIPS 2026 paper; WhatIf-Bench, CovNovBench, UseCast, fev-text, LiveHouse-TS are new.
- **Covariate and event use has been audited repeatedly** since October 2026 (arXiv 2610.31869, 2610.08118, 2610.06447, 2610.26582, 2610.13676, 2611.33732, 2611.39397, 2612.10921). The bare observation that flags need in-context examples is no longer novel.
- **New theory**: Park and Tu (2612.21956), Butera et al. (2606.01999), Dudley et al. (2604.16988), Long et al. (2612.05032), Hülskamp et al. (2610.13764), Kobialka et al. (2610.14989), Zhou et al. v2 (2510.09776, Dec 2026), Dai et al. (2610.05269), the MOIRAI theory paper at ICLR 2026.
- **Leakage**: first quantitative estimate (2611.35071) finds no detectable membership effect for Chronos on its test case.

---

## Appendix: coverage log

- arXiv keyword sweeps, 15 May to 17 December 2026, run before the web-search budget ran out: prior-fitted networks; TabPFN with time series; time-series foundation models and zero-shot forecasting (three date windows); in-context learning with sequence and theory terms; in-context learning with change-point and regime terms (noisy; first 50 of 399 hits read).
- Web searches that returned results: TabPFN-TS successors; synthetic-only models; in-context forecasting theory; amortised regime-switching inference (twice); Chronos-3; TimesFM-3; TabPFN-3; TabICLv2; ICLR 2027 submissions on in-context forecasting theory (one unrelated hit); holiday flags needing in-context examples (no direct test found); fleet-level or hierarchical in-context pooling (nothing matching).
- Web searches refused for budget: foundation inference models 2026; amortised change-point detection; HMM and switching theory 2026; NeurIPS 2026 in-context forecasting theory; single-GPU synthetic models; forecast-combination theory 2026; zero-shot switching state-space inference; lead-dependent benefit of context.
- Primary sources read in full-text mode (first 100,000 characters unless noted): 2612.21956, 2606.01999, 2604.16988, 2612.13597, 2610.37585, 2510.25502 (both halves), 2611.38847, 2612.05032, 2612.08457, 2612.13610, 2510.09776 (first 200,000), 2610.13764, 2610.06447, 2610.13676, 2610.05269, 2610.26582, 2610.31869, 2606.09912, 2510.15821, 2607.01204, 2605.20119, 2611.35071, 2602.06909, 2609.13956, 2410.09385, 2505.23719, 2505.11349, 2611.33732, 2501.02945, 2603.15802, 2406.06419, 2401.15530, 2605.13986, 2403.07815, 2502.16294, 2508.02879, 2602.11139, 2606.05878, 2608.15767; Chronos-3 blog and model card; two ICLR 2026 title pages.
- No project, site or dataset detail was placed in any query or request.
