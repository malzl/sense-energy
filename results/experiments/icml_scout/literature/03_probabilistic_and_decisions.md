# 03 — Probabilistic, joint and decision-oriented forecasting, classic to December 2026

Survey date: 17 December 2026. Scope: from marginal quantiles to trajectories, joint forecasting with foundation models, functionals of paths, calibration and conformal prediction, hierarchical reconciliation, decision-focused and value-oriented forecasting, and evaluation. Companion notes in this folder cover the model frontier (`01_tsfm_frontier.md`) and load forecasting (`04_energy_load_forecasting.md`); I cross-refer to them instead of repeating leaderboards.

## How to read these notes

**Layout.** Sections 0 to 13 are the synthesis. Three detailed parts follow as appendices, each written by a delegated reader with its own verification tags:

- Part A: calibration and conformal prediction for multi-step series (about 60 entries).
- Part B: probabilistic hierarchical forecasting and reconciliation (about 70 entries).
- Part C: theory of decision-oriented evaluation and calibration (about 115 entries).

**Verification tags in sections 0 to 13.**

- `[V]` I opened the primary source in this session (arXiv abstract page, arXiv HTML, publisher or vendor page).
- `[A]`, `[B]`, `[C]` opened by the reader of that part; the entry there carries the detail and its own tag.
- `[S]` taken from a sibling note in this folder (`01` or `04`), not re-opened by me.
- `[T]` present in the bibliography of the team's earlier drafts, not re-opened.
- `[M]` from memory, not re-verified. Treat as unverified until checked.

**Caveats that apply to everything.**

1. Pages were read through a fetch tool that returns a model-written extraction, not raw text. Every number below came through that extraction. Re-read the source before quoting a number in a paper.
2. The web-search budget shared by all scouts (200 calls) ran out part-way. After that I worked by opening known identifiers and following reference lists. Searches that were not run are listed in section 13. "Not found" is therefore weaker evidence than it looks, most of all for decision-focused learning in 2026 and for model predictive control with probabilistic forecasts.
3. Sections 8 and 11 contain derivations and a small simulation of my own. They are marked as such and are not literature.

Scripts for the numerical checks are in `03_probabilistic_and_decisions_data/` (CPU only).

---

## 0. What changed between June and December 2026 (read this first)

| Date | Item | Why it matters here |
|---|---|---|
| 22 Sep 2026 | Choi et al., training-free coupling of TSFM marginals into paths (arXiv 2609.25980) [V] | Controlled study: a history AR(1) Gaussian copula or a Schaake shuffle on frozen marginals gives +20 to 22 % variogram skill and +26 % CRPS skill on the path maximum over independent sampling. The energy score moves 2 to 3 %. No decision task. |
| 14 Sep 2026 | Hu and Kang, "Coherence is not enough" (arXiv 2609.15167) [V] | Marginal quantiles of a coherent joint forecast do not add up; forecast rankings reverse between squared error and an inventory loss. |
| 12 Sep 2026 | Chin et al., "Accuracy is not service" (ICDM 2026, arXiv 2609.13840) [V] | 38 methods: accuracy rank and service rank correlate at −0.555 on 20,330 orders. A training-free bias fix to Chronos-2 lifts fill rate 77.5 to 92.0 %. |
| 31 Aug 2026 | Lipiecki and Weron, TSFMs for price forecasting and battery arbitrage (arXiv 2609.00089) [V] | The CRPS winner (TabPFN-3) is not the profit winner under cautious strategies. Best strategy captures 83 to 93 % of perfect-foresight profit [A]. |
| 15 Oct 2026 | PathFM and fps-bench (Amazon, arXiv 2610.22358) [V] | First pretrained flow-matching path generator from the Chronos group, plus a path benchmark (energy, variogram, CRPS of total, maximum, first-passage time). A quantile model with an AR(1) copula on top is within noise of it. |
| 30 Oct 2026 | Chronos-2 extended paper (arXiv 2610.41956) [V] | States that Chronos-2 "does not provide a joint predictive distribution" [B]; adds a calibration analysis. |
| 2 Nov 2026 | Decker and Tresp, calibration of 14 TSFMs (NeurIPS 2026 E&D, arXiv 2611.03592) [V] | Horizon-wise miscalibration exceeds pooled in 98 % of model–dataset pairs; recalibration fixes the pooled error, not the conditional one [A]. |
| 27 Nov 2026 | Wang, Zhou, Dobriban, decision-aware online conformal (arXiv 2611.38217) [V] | Sequential follow-up of the ICML 2026 oral "Optimal decision-making based on prediction sets". Repeated one-shot decisions, finite labels. |
| 30 Nov 2026 | CPSS (arXiv 2612.00100) [V] | 64 weighted nested trajectories from frozen TimesFM-2.5 marginals; 16.8 % lower CRPS on path functionals against a matched basis control. |
| 2 Dec 2026 | DARL (Salesforce, arXiv 2612.03928) [V] | Post-trains Chronos-2 and Moirai 2.0 on downstream decision cost by reinforcement learning: −25.8 % cost on average against −7.0 % for predictive fine-tuning. |
| 4 Dec 2026 | Chronos-3 (Amazon Science blog [V] and model card [A, B]; no paper) | 103 quantile levels (0.001 to 0.999) and an aggregation head that forecasts quantiles of the sum, maximum or minimum over any window. "TSFMs only emit per-step marginals" is no longer true. |
| 4 Dec 2026 | UseCast (arXiv 2612.07139) [V] | Deployment benchmark with laws, paths and events. Quantile loss and deployment success pick different winners on 33 % of system pairs. |
| 4 Dec 2026 | Kodaira, Chronos-2 for coincident-peak battery planning (arXiv 2612.06888) [V] | The more accurate model earns 1.8 % more under daily scheduling and 28 % less under threshold-based day selection. |
| 14 Dec 2026 | AskTwice (arXiv 2612.23306) [V] | Training-free: a second query on first differences gives a forecast-aware coupling. CRPS of the path maximum −30 % against the history AR(1) copula with 96 points of history; beats PathFM-300M on fps-bench with TimesFM-3. |

Three readings.

1. Five papers on "paths from quantile forecasters" appeared between 22 September and 14 December 2026, plus a native head for horizon aggregates. A new coupling or shuffle is now incremental by default.
2. "Accuracy and decision value come apart" is published at scale (UseCast, Chin et al., Lipiecki and Weron, Kodaira, DARL's motivation). A paper needs the explanation or the remedy, not the observation.
3. No paper in this window gives a quantitative theory of what marginal-only forecasts cannot deliver, treats a decision maker who re-plans within the horizon, or evaluates the new aggregation head on maxima.

---

## 1. From marginals to trajectories

### 1.1 Classical constructions

**Schaake shuffle.** Clark, Gangopadhyay, Hay, Rajagopalan, Wilby (2004). "The Schaake shuffle: a method for reconstructing space–time variability in forecasted precipitation and temperature fields." *J. Hydrometeorology* 5(1):243–262. `[T]`
- Method: keep each margin's forecast values, reorder them by the rank pattern of historical observed trajectories. Marginals unchanged; dependence taken from climatology.
- Limits: the dependence template does not depend on the forecast situation unless dates are selected by similarity.

**Ensemble copula coupling (ECC).** Schefzik, Thorarinsdottir, Gneiting (2013). "Uncertainty quantification in complex simulation models using ensemble copula coupling." *Statistical Science* 28(4):616–640. `[T]`
- Method: reorder calibrated marginal samples by the rank pattern of the raw physical ensemble, so the dependence is flow-dependent. Needs a raw ensemble with meaningful joint structure; a TSFM that emits only quantiles has none.

**Gaussian copula scenarios.** Pinson, Madsen, Nielsen, Papaefthymiou, Klöckl (2009). "From probabilistic forecasts to statistical scenarios of short-term wind power production." *Wind Energy* 12(1):51–62. `[M]`
- Method: transform past observations by the forecast CDFs, estimate a correlation matrix across lead times recursively, sample and map back through the marginal quantile functions. The template for every "AR(1) copula on quantiles" method below.

**Vine copulas.** Aas, Czado, Frigessi, Bakken (2009). "Pair-copula constructions of multiple dependence." *Insurance: Mathematics and Economics* 44(2):182–198. `[M]` PathFM reports a D-vine completion as one of its comparison points `[V]`.

**Wen and Torkkola (2019).** "Deep generative quantile-copula models for probabilistic forecasting." arXiv 1907.10697. `[V: identifier seen in search results; abstract not opened]` Multi-horizon quantile network plus a learned Gaussian copula across horizons.

**Score-optimised coupling.** Lakatos (2026). "Score-optimized copula coupling for multivariate ensemble post-processing." arXiv 2610.24591 (v2 23 Oct 2026). `[V]`
- Method: reorder calibrated samples by a dependence template optimised for a multivariate score.
- Numbers: against the strongest benchmark, energy score 1.08 to 2.02 % better and variogram score 5.45 to 7.97 % better (spatial cases); 3.98 % and 3.69 % in a 24-station case. Weather ensembles, not TSFMs.
- Reading: the realistic size of a "better shuffle" once a sensible shuffle is in place is one-digit per cent.

**Ramp events from shuffled scenarios.** Worsnop, Scheuerer, Hamill, Lundquist (2018). "Generating wind power scenarios for probabilistic ramp event prediction using multivariate statistical post-processing." *Wind Energy Science* 3:371–393. `[T]` Schaake shuffle and ECC variants for ramp probabilities; the precedent for the team's ramp draft.

### 1.2 Generative forecasters that emit paths natively

| Model | Reference | How paths arise | Tag |
|---|---|---|---|
| DeepAR | Salinas, Flunkert, Gasthaus, Januschowski, *Int. J. Forecasting* 36(3), 2020; arXiv 1704.04110 | Autoregressive sampling from a parametric head | `[M]` |
| GP-copula | Salinas et al., NeurIPS 2019; arXiv 1910.03002 | Low-rank Gaussian copula process across series | `[M]` |
| TimeGrad | Rasul, Seward, Schuster, Vollgraf, ICML 2021, PMLR 139:8857–8868; arXiv 2101.12072 | Autoregressive denoising diffusion per step | `[V]` |
| CSDI | Tashiro, Song, Song, Ermon, NeurIPS 2021; arXiv 2107.03502 | Conditional score-based diffusion over the whole window; 40 to 65 % better probabilistic imputation than earlier methods | `[V]` |
| TSDiff | Kollovieh et al., NeurIPS 2023; arXiv 2307.11494 | Unconditional diffusion with self-guidance | `[M]` |
| TACTiS-2 | Ashok, Marcotte, Zantedeschi, Chapados, Drouin, ICLR 2024; arXiv 2310.01327 | Attentional copula with marginals and dependence learned in two stages | `[V]` |
| Chronos (v1), Lag-Llama, Moirai 1, Toto 1.0 | arXiv 2403.07815, 2310.08278, 2402.02592, 2407.07874 | Autoregressive token or parametric sampling | `[M]` |
| Sundial | Liu, Qin, Shi, Chen, Yang, Huang, Wang, Long; arXiv 2502.00816 (v4 9 May 2026) | Flow-matching loss on the next patch; pre-trained on 10^12 points; several plausible forecasts per input | `[V]` |
| TimeMCL, TimePrism | Cortes et al. 2025; Dai et al. 2026 (as cited in CPSS) | Winner-takes-all sets of hypotheses (64 trajectories) | `[V: citation in CPSS only]` |
| JointFM-0.1 | Hackmann (DataRobot), arXiv 2603.20266 (v2 3 Apr 2026) | Trained on synthetic stochastic differential equations to predict joint laws of coupled series; 21.1 % lower energy loss than the strongest baseline on unseen synthetic systems | `[V]` |
| PathFM | section 1.3 | Flow matching over whole multivariate paths, distilled to one or two steps | `[V]` |

What the 2026 evidence says about native path models:

- **They are not automatically better than quantile models with a copula.** On fps-bench, Sundial (native) scores 0.4009 and Toto-1.0 (native) 0.2462, against 0.5274 for Chronos-2 with an AR(1) copula `[V]`.
- **Their paths can be unrealistic.** UseCast: Moirai-1.1, Sundial and Toto pass a roughness-and-spike realism check on 13 %, 31 % and 17 % of tasks with their own paths; after reducing them to quantiles and rebuilding paths with a Schaake wrapper the pass rates are 39 %, 52 % and 50 %. Toto and Moirai paths are 8 to 9 times as jumpy as the truth `[V]`.
- **The frontier still emits quantiles.** Chronos-3, Timestral, t0, TimesFM-3, Toto 2.0 and TiRex-2 are quantile models; Toto dropped sampling in version 2.0 `[S: 01, section 4.1]`.

### 1.3 Sample paths from quantile foundation models (the crowded cluster)

**Perez-Diaz, Loach, Toutoungi, Middleton (2025).** "Foundation model forecasts: form and function." arXiv 2510.19345 (22 Oct 2025). `[V]`
- Content: survey of 53 TSFMs; about two thirds emit only point or parametric forecasts. Maps six tasks to minimal sufficient forecast types. Proposition 2: for horizon two or more with continuous marginals, at least two joint laws share the marginals and differ on a path-dependent event `[B, C]`.
- Limits: qualitative. No bound on how much the path quantity can vary, no decision statement, no experiment.

**Baron, Oreshkin, Ma, Zhang, Torkkola, Mahoney, Wilson, Konstantinova (2025).** "Efficiently generating correlated sample paths from multi-step time series foundation models." arXiv 2510.02224; NeurIPS 2025 workshop on TSFMs. `[V]`
- Method: fit a Gaussian AR(1) copula to the lag-one autocorrelation of the context, sample correlated ranks, map through the model's quantiles. One forward pass.
- Claim: orders of magnitude faster than autoregressive sampling and less compounding error. No numbers in the abstract. This is the "history AR(1)" baseline used by PathFM and AskTwice.

**Choi, Jang, Lee, Kim (2026).** "Interweaving marginals into multivariate sample paths: training-free dependence construction for probabilistic time series foundation models." arXiv 2609.25980 (v2 21 Nov 2026). `[V, HTML]`
- Method: a controlled study, not a new method. The marginal sample multiset at each coordinate is held fixed and only the permutation changes. Couplings: independent, temporal AR(1) Gaussian copula, cross-channel Gaussian copula, their Kronecker product, Schaake shuffle, plus controls. Backbones Chronos-2, TimesFM-3, TiRex-2; 14 multivariate fev-bench tasks.
- Numbers (skill over independent sampling, 100 samples; energy / channel variogram / time variogram): temporal 2.65 / 0.00 / 21.64 %; channel 0.02 / 4.71 / −0.02 %; channel–time 2.52 / 4.69 / 21.61 %; Schaake 1.79 / 3.92 / 20.06 %. CRPS of the path mean and maximum: +6.56 % and +26.07 % for channel–time.
- Negative findings inside the paper: the energy score barely responds (channel coupling gives 4.23 % variogram skill and 0.02 % energy skill at 10 samples); estimating the AR coefficient gives no clear gain over a fixed high-persistence value; Schaake has negative energy skill at 10 samples (−1.48 %).
- Limits: the authors state that the gains "do not establish improvements in downstream decisions".

**Yao, Zhang, Yu, Han, Ansari, Zhang, Bohlke-Schneider, Wang (2026).** "PathFM: fast generative forecasting of multivariate trajectories." arXiv 2610.22358 (v2 27 Nov 2026); code at github.com/autogluon/PathFM. `[V, HTML in two parts]`
- Method: conditional flow matching over whole L×C paths with a T5-style transformer (126M and 300M parameters); history attention cache shared across sampled paths; parallel-decoding distillation to one or two evaluations; post-training with a fair-CRPS term. Trained on an 83M-row mix following the Chronos-2 recipe.
- **fps-bench**: 94 fev-bench tasks; six components (energy score, energy score on increments, variogram score, CRPS of the horizon total, of the maximum, and of the first-passage time over a history-derived threshold); FPS skill is one minus the geometric mean of loss ratios to seasonal naive; 32 paths.
- Numbers (FEV skill / FPS skill): PathFM-300M 0.4735 / 0.5458; TimesFM-3 with history AR(1) copula and extrapolated tails 0.4900 / 0.5446; Chronos-2 with the same completion 0.4728 / 0.5274; TiRex-2 independent 0.4550 / 0.4631; Sundial native 0.3342 / 0.4009. Maximum-CRPS skill component: PathFM-300M 0.5234, TimesFM-3 with copula 0.4860, TiRex-2 independent 0.3708.
- How much the completion matters: Chronos-2 independent 0.4696 → AR(1) copula 0.5199; TimesFM-3 0.4867 → 0.5373; comonotone 0.4437 (worse than independent). With PathFM's own marginals held fixed: native pairing 0.5524, history AR(1) ranks 0.5321, independent ranks 0.4668.
- Negative findings inside the paper: the lead over TimesFM-3 with an AR(1) copula is not statistically significant; the lead over D-vine and AR(1) completions is "unresolved"; training on the energy score changed FPS by +0.00002 (interval −0.00079 to 0.00080); adding CRPS of the mean and maximum to training hurt FPS (−0.00317); 90 % intervals cover 86.5 %.
- Limits: no downstream decision task; no text conditioning; 51.6 ms for 32 paths on an L4 against 21.8 ms for one Chronos-2 quantile query.

**Naskar, Nath, Koley, Ganguly (2026).** "Conditional projective scenario systems for long-horizon joint forecasting." arXiv 2612.00100 (30 Nov 2026). `[V, HTML]`
- Method: a scenario head on a frozen TimesFM-2.5 builds 64 weighted trajectories as leaves of a binary tree; siblings share an exact prefix, so truncating the horizon merges paths and sums their weights.
- Numbers: against a matched 64-trajectory global-basis control, four-functional CRPS (maximum, mean, largest ramp, time above threshold) −16.80 % (interval 10.62 to 22.36) on 96 cases; per functional: maximum 18.87 %, ramp 24.03 %, high duration 10.74 % (interval includes zero). On a larger 569-case set the gain is 3.9 %. Energy skill against the control is negative below 48 steps and reaches +8.5 points at 720 steps.
- Limits: the control is not a copula or a shuffle, so the comparison with section 1.3's other methods is missing; univariate only; the abstract's 6.80 % could not be located in the body by the reader.

**Poludnyakov and Zaytsev (2026).** "Ask twice: turning a frozen quantile forecaster into a path generator." arXiv 2612.23306 (14 Dec 2026). `[V abstract; details B and S, both from the HTML]`
- Method: query the frozen model on the series and on its first differences. The variance of the difference forecast fixes a correlation for each pair of neighbouring steps. A Markov Gaussian chain with a shared Student-t scale is mapped through the model's own quantile functions. Marginals exact; one extra forward pass.
- Numbers: on 20,714 windows observed after every model's release, CRPS of the path maximum −30.4 % against the history AR(1) copula with 96 points of history, −15.5 % against its own sampler fed the historical correlation, −38.8 % against a rank copula. With TimesFM-3 it beats PathFM-300M on fps-bench by 0.017 (0.004 to 0.032); with Chronos-2 it trails by 0.005.
- Where the gain disappears: 7.4 % with 511 points of history, not significant with 8,096; CRPS of the horizon total only 2.0 % better; peak timing within two steps 19.9 % against 18.4 %; a 95 % interval for the maximum covers 88 %; on a synthetic daily cycle with short history the maximum is 10 % worse than the AR(1) copula; at 480 to 900 steps PathFM gives a better maximum.
- A finding with wider consequences: further queries on sums or lagged differences are answered **incoherently**. The forecast variance of a horizon sum exceeds the largest variance any coupling of the step marginals allows in 51 of 92 windows for TimesFM-3 and 72 of 92 for Chronos-2 `[S: 01]`.
- Chronos-3 and its aggregation head are not mentioned.

**Chronos-3 aggregation head (4 Dec 2026).** Amazon Science blog "Introducing Chronos-3: steering forecasts with natural language"; Hugging Face card amazon/chronos-3-base; no paper. `[V blog; card and notebook A, B]`
- What it does: `aggregation="sum" | "max" | "min"` returns quantiles of that aggregate over the whole horizon or a chosen set of steps. Five sizes from 25M to 1.5B parameters; ranks first on fev-bench, GIFT-Eval and TIME by the vendor's account.
- Numbers: "up to 30 %" lower error on fev-bench than naively combining per-step forecasts (blog). Notebook: 28-day totals of 400 intermittent M5 products, weighted quantile loss 0.2846 against 0.4961 for the sum of per-step quantiles `[B]`.
- Limits: the only baseline is the sum of per-step quantiles; every published number is for sums; no evaluation of the maximum anywhere; no output for the time of the maximum; nothing ties the aggregate quantiles to the per-step quantiles or to each other across windows.

**UseCast wrappers.** Piao et al. (section 6) build paths for quantile-only models with a Schaake wrapper. Reducing an exact synthetic forecast to nine quantiles and rebuilding paths lowers its success from 78 % to 54 %; with independent steps success falls from 8–26 % to 1–2 % `[V]`.

Summary of the cluster.

- The first step, from independent sampling to any history-based temporal coupling, is large (+0.05 path skill; +20 % variogram; +26 % maximum CRPS) and is captured by a one-parameter copula.
- Every later step is small or conditional: a trained 300M path model is within noise of the copula; the forecast-aware coupling wins by 30 % only with short history and only for the maximum.
- No paper in the cluster reports a decision outcome. The team's own shuffle experiment (capacity use 28.6 % against 23.3 % after destroying dependence, from the earlier draft) is one of the few decision numbers that exist.

### 1.4 Evaluating joint calibration

**Energy score and its sensitivity.**
- Gneiting and Raftery (2007), *JASA* 102(477):359–378 `[T]`: energy score, strictly proper.
- Pinson and Tastu (2013), "Discrimination ability of the energy score", DTU technical report `[M]`: the energy score is far less sensitive to errors in dependence than to errors in mean and variance.
- Scheuerer and Hamill (2015), "Variogram-based proper scoring rules for probabilistic forecasts of multivariate quantities", *Monthly Weather Review* 143(4):1321–1334 `[T]`: variogram score, sensitive to correlation, insensitive to a common bias.
- Ziel and Berk (2019), "Multivariate forecasting evaluation: on sensitive and strictly proper scoring rules", arXiv 1910.07325 `[V]`: with Diebold–Mariano tests the energy score detects dependence errors about as well as alternatives, "which contradicts earlier studies"; proposes a copula score.
- Marcotte, Zantedeschi, Drouin, Chapados (2023), "Regions of reliability in the evaluation of multivariate probabilistic forecasts", ICML 2023, arXiv 2304.09836 `[V]`: finite-sample power analysis; common practice has "significant weaknesses".
- Alexander, Coulon, Han, Meng (2022), "Evaluating the discrimination ability of proper multi-variate scoring rules", *Annals of Operations Research* `[M]`.
- Koochali et al. (2022), on the CRPS-sum failing to separate random noise from good forecasts `[M]`.
- 2026 evidence: Choi et al. (2.65 % energy against 21.6 % variogram for the same change) `[V]`; PathFM (training on the energy score has no measurable effect) `[V]`; Howard and Barnes, arXiv 2608.08954: a diffusion weather forecaster's joint failure is "invisible to the energy score but detected by the variogram score" `[C]`; UseCast: the energy score ranks systems almost like quantile loss (8 % disagreement) and disagrees with deployment success on 31 % of pairs `[V]`.

**What can be scored about dependence at all.**
- Fissler and Hoga (2024), "How to compare copula forecasts?", arXiv 2410.04165 `[C]`: the copula is not elicitable on its own; it is elicitable given the marginals; a two-component score separates them but the copula component is consistent only if the marginals are right.
- Pic, Dombry, Naveau, Taillardat (2025), *ASCMO* 11:23–58, arXiv 2407.00650 `[T, C]`: any proper score applied to a transformation of the path (maximum, sum, exceedance) is proper for the joint forecast; recommends several targeted scores over one strictly proper score. fps-bench follows this recipe.
- Allen, Ziegel, Ginsbourger (2024), arXiv 2307.05846 `[C]`: multivariate rank histograms through a chosen pre-rank; the path maximum as pre-rank gives a calibration check for the peak.
- Decker and Tresp (2026) list calibration of the joint law across horizons as future work `[A, C]`.

Reading: the community's accepted path scores are the energy score (insensitive), the variogram score (sensitive to pairwise structure, blind to level), and CRPS of named functionals. None is tied to a decision, and they disagree with deployment-style outcomes on a quarter to a third of system pairs.

---

## 2. Joint forecasting with foundation models; functionals of paths; tails; heads

### 2.1 Multivariate and multi-horizon coherence in TSFMs

- **Chronos-2** (Ansari et al., arXiv 2510.15821; extended version arXiv 2610.41956, 30 Oct 2026, 25 authors) `[V]`. Group attention gives in-context cross-series learning; output is 21 marginal quantiles per step and series. The extended paper states that the model "does not provide a joint predictive distribution and cannot natively generate sample trajectories with coherent dependence across dimensions and time" `[B]`. Its hierarchical case study builds coherent samples by inverse-CDF sampling and summing, without stating how ranks are shared `[B]`.
- **Conditioning on point forecasts of covariates destroys calibration.** Choi, Jang, Lee, Kim (2026), "When time series foundation models fail under cross-channel dependence", arXiv 2611.39397 `[A]`: feeding the model's own median covariate forecast back as known drops 80 % coverage by 7 to 54 points in all 15 cases; propagating 100 covariate paths from a Gaussian copula restores most of it. A joint treatment of inputs matters as much as of outputs.
- **JointFM-0.1** (section 1.2) is the only model found that is trained for joint distributions of coupled series; evaluated on synthetic systems only `[V]`.
- **Multi-horizon coherence.** No frontier model guarantees that forecasts for overlapping windows, for different horizons, or from transformed queries agree. AskTwice documents the incoherence (section 1.3). CPSS enforces prefix coherence by construction for its own scenario set `[V]`.

### 2.2 Forecasting functionals of the path directly

| Functional | Direct forecasts | Path-based forecasts | What is known |
|---|---|---|---|
| Sum over a window | Chronos-3 head `[V]`; temporal hierarchies (Part B) | Any coupling | Coupling adds little for sums beyond AR(1) (AskTwice 2 %). Head beats summed quantiles by 30 to 43 % on intermittent totals. |
| Maximum | Chronos-3 head (unevaluated) `[V]`; daily-peak models (Gilbert et al.) `[B, T]` | Copula, AskTwice, PathFM, CPSS | Largest coupling effects are here: +26 % (Choi), −30 % (AskTwice, short history), −19 % (CPSS). |
| Time of maximum | None in any TSFM. Discrete-hazard model in Gilbert et al. `[B]`; BigDEAL 2022 challenge `[T]` | Implicit in paths | Almost no skill: 19.9 % against 18.4 % within two steps (AskTwice); household timing skill below 0.5 % (Gilbert et al.) `[B]`; timing Brier 0.646 for Chronos-2 against 0.679 for seasonal naive and 0.729 for XGBoost (Kodaira) `[V]`. |
| First-passage time | — | fps-bench component | TimesFM-3 with copula 0.6171 against PathFM-300M 0.5924 `[V]`. The extraction shows the same value for TimesFM-3's variogram component; check the table before quoting. |
| Largest one-step change (ramp) | — | CPSS; Worsnop et al. `[T]` | −24 % against a matched control (CPSS) `[V]`; UseCast: the realism check, not quantile loss, tracks the cost of sizing for the largest jump (rank correlation 0.52 against 0.22) `[V]`. |
| Threshold exceedance and duration | — | UseCast event call; CPSS high duration | After fixing documented constraints, a wrong threshold call is the most common first failure (28 to 31 % of windows) `[B]`; CPSS gain not significant `[V]`. |

Entries.

**Gilbert, Browell, Stephen (2023).** "Probabilistic load forecasting for the low voltage network: forecast fusion and daily peaks." *Sustainable Energy, Grids and Networks*; arXiv 2206.11745. `[T, B]` Fuses a half-hourly model with a daily-peak model and a discrete-hazard model for peak timing: CRPS 6 to 9 % better in peak periods, under 0.5 % overall; a half-hourly model about 10 % better on all periods is no better in the peak half-hours.

**Soman et al. (2020).** "Peak forecasting for battery-based energy optimizations in campus microgrids." e-Energy 2020. `[T, S]` A model for the k highest hours of the day beats adapted load forecasters by 11 to 32 %.

**Kodaira (2026).** Section 5.4. Derives peak-update and peak-hour probabilities from Chronos-2 medians plus a 365-day library of residual paths, not from the model's quantiles `[V]`.

**Chronos-3 head.** Section 1.3.

Conspicuously missing: a forecast of **when** the peak occurs with usable skill, and any evaluation of a directly forecast maximum against path-based maxima.

### 2.3 Tails and extremes

- **Lerch, Thorarinsdottir, Ravazzolo, Gneiting (2017).** "Forecaster's dilemma: extreme events and forecast evaluation." *Statistical Science* 32(1) `[journal M]`; arXiv 1512.09244 `[V]`. Scoring only the cases where the outcome was extreme discredits skilful forecasters; use weighted proper scores instead.
- **Gneiting and Ranjan (2011)**, threshold- and quantile-weighted CRPS, *JBES* 29(3) `[M]`; **Allen, Ginsbourger, Ziegel (2023)**, threshold-weighted kernel scores for multivariate forecasts, arXiv 2202.12732 `[C]`.
- **Brehmer and Strokorb (2019).** "Why scoring functions cannot assess tail properties." arXiv 1905.04233 `[C]`. No proper score separates tail classes: for any score and ε there is a forecast with a different tail index within ε in expected score.
- **Allen, Koh, Segers, Ziegel (2024–2025).** "Tail calibration of probabilistic forecasts." arXiv 2407.03167 (v3 22 May 2025) `[V]`. A calibration notion for the tail linked to peaks-over-threshold models, with diagnostics.
- **Wessel and Allen (2026).** Outcome-conditional recalibration for events of interest, arXiv 2610.10076 `[C]`. Standard recalibration can hide miscalibration on extremes; applied to negative day-ahead prices.
- **TSFM tails.** Nine quantiles (0.1 to 0.9) remain the norm at TimesFM-3, Toto 2.0 and TiRex-2; Chronos-2 has 21 levels (0.01 to 0.99); Chronos-3 has 103 (0.001 to 0.999) `[S, A]`. Decker and Tresp: Chronos-2 and Moirai-Base are off by about 0.010 in coverage at the 0.01 and 0.99 levels, as large as the nominal tail mass; Chronos-T5 and Sundial by more than ten times the tail mass `[A]`.
- **Extreme-value heads in deep forecasting** (Ding et al., KDD 2019; Galib et al., IJCAI 2022 "DeepExtrema") `[M]`: not searched in this session; no 2026 TSFM with an extreme-value head was seen in any source opened.

### 2.4 Quantile crossing and full-distribution heads

- **Wen, Torkkola, Narayanaswamy, Madeka (2017)**, multi-horizon quantile forecaster, arXiv 1711.11053 `[M]`: direct quantiles per horizon, the design every current quantile TSFM inherits. Marginal by construction.
- **Gasthaus et al. (2019)**, spline quantile function RNN, AISTATS `[M]`; **Park, Maddix, Aubet, Kan, Gasthaus, Wang (2022)**, "Learning quantile functions without quantile crossing for distribution-free time series forecasting", arXiv 2111.06581 (AISTATS 2022 `[venue M]`) `[V]`: incremental (spline) quantile functions that cannot cross and extrapolate beyond trained levels. PathFM's "IQF tails" completion uses this idea `[V]`.
- **Chronos-3**: non-crossing by construction (median plus cumulative sums of non-negative increments) `[A]`.
- **Calibration by head type** (Adler et al., ICLR 2026): quantile, Student-t and mixture heads calibrate alike; Gaussian heads are under-confident; autoregressive roll-outs in short blocks become over-confident `[A]`.
- **TabPFN-TS** uses a discretised (Riemann) distribution head `[A: Decker and Tresp taxonomy]`.

---

## 3. Calibration and conformal prediction for multi-step series (synthesis of Part A)

Part A has the entries. The decision-relevant points:

1. **Are TSFMs calibrated?** Pooled, roughly yes: probabilistic calibration error 0.01 to 0.05, no systematic over- or under-confidence (Adler et al., ICLR 2026, arXiv 2510.16060) `[A]`. By horizon and by predicted level, no: horizon-wise error exceeds pooled error in 98 % of model–dataset pairs, and errors of opposite sign at low and high predicted values cancel in the pooled figure (Decker and Tresp, NeurIPS 2026 E&D, arXiv 2611.03592) `[V, A]`.
2. **Direction of the error.** Published case studies mostly show under-coverage: 0.66 to 0.83 at 80 % nominal on demand, river flow and bikes (Cho and Matteson, arXiv 2610.31621) `[A]`; 0.61 to 0.78 on fev-bench mini (unreviewed manuscript) `[A]`. Over-coverage with misses on the low side is documented once, for Chronos-2 on ERCOT load: 95 % coverage at 90 % nominal (Simeone, arXiv 2602.10848; single-author preprint) `[V]`; the low-side asymmetry is from the Part A reader's extraction of the body `[A]`. The team's "too wide, misses at the lower bound" matches that one source and the sign-cancellation pattern in point 1, not the typical finding.
3. **Recalibration.** Isotonic recalibration of TSFM quantiles cuts pooled coverage error 37 %, horizon-wise 19 %, conditional 15 %; a random instead of chronological split would have shown 67 %. Well-calibrated models gain 0 to 13 %. No pinball loss or width reported (Decker and Tresp) `[A]`.
4. **Conformal wrappers on strong TSFMs repair coverage and worsen the score.** Adaptive conformal inference and quantile tracking add 22 to 50 % width on electricity demand and have worse rolling-window coverage than the native interval (Cho and Matteson) `[A]`. Interval score 1 to 3 % worse than native for Chronos-2, TimesFM-2.5 and TiRex (Kontogeorgis, grey literature) `[A]`. On 57 regression datasets post-hoc methods have higher CRPS than regularisation (Dheur and Ben Taieb, ICML 2023, arXiv 2306.02738) `[A]`.
5. **Where post-processing does pay:** point forecasters, Gaussian heads, weak bases (Winkler score more than halved against split conformal on a weak base; Lee, Lee, Xie, arXiv 2610.02357) `[A]`; persistent bias after regime change; model combination instead of recalibration (CRPS −8 %, Winkler −14 % on GB day-ahead prices, arXiv 2611.03661) `[A]`.
6. **Joint coverage over a horizon.** Finite-sample guarantees need exchangeable whole series (CF-RNN; copula conformal, Sun and Yu, ICLR 2024, arXiv 2212.03281; JANET, arXiv 2407.06390) `[A]`. From one series there is only per-horizon long-run coverage or asymptotic coverage. Joint regions are 1.4 to 3.7 times wider than per-horizon intervals (arXiv 2508.13362) `[A]`. None of these has been run on a TSFM.
7. **Decision-oriented conformal.** Kiyani, Pappas, Roth, Hassani (ICML 2025, arXiv 2502.02561): prediction sets are the optimal uncertainty object for a value-at-risk agent `[A, C]`. Wang and Dobriban (ICML 2026, arXiv 2602.00989): the minimax action given a set with coverage 1 − α minimises the worst in-set loss plus α times the out-of-set excess `[A, C]`. Wang, Zhou, Dobriban (arXiv 2611.38217): online version; decision loss 3.6 to 42 % below best response and 5 to 73 % below plain adaptive conformal on four series; best response loses because the predictor over-states the adverse event `[V, A]`. All three assume finite labels and one decision per round.
8. **The one multi-step storage design.** Yeh, Christianson, Wu, Wierman, Yue, "End-to-end conformal calibration for optimization under uncertainty" (TMLR 2025, arXiv 2409.20534): an uncertainty set over the whole 24-step price vector trained on the decision loss; beats estimate-then-optimise by up to 42 % over the best box set on battery arbitrage; needs end-to-end training, so it does not apply to a frozen model `[A]`.
9. **In an energy control loop,** one-sided adaptive conformal bounds on net load inside model predictive control raise total cost by 1.19 % while cutting low-state-of-charge time by 31 % (Cheng et al., *Energies* 19(17):4093, 2026) `[A]`.

---

## 4. Probabilistic hierarchical forecasting and reconciliation (synthesis of Part B)

Part B has the entries. The decision-relevant points:

1. **Classical results.** MinT (Wickramasuriya, Athanasopoulos, Hyndman 2019), coherent probabilistic forecasts (Ben Taieb, Taylor, Hyndman, ICML 2017 `[T]`), probabilistic reconciliation (Panagiotelis et al. 2023 `[T]`), reconciliation by conditioning (Corani, Zambon and co-authors), temporal hierarchies (Athanasopoulos et al. 2017), cross-temporal (Di Fonzo and Girolimetto; Girolimetto et al. 2024). Guarantees exist only for whole-vector squared error under projection, the log score under Gaussianity, and conformal region volume under i.i.d. elliptical residuals. None for CRPS or pinball loss `[B]`.
2. **Effect sizes with decent base forecasts are small.** MinT over ARIMA: +0.4 to +4.4 % overall, with top levels often worse (arXiv 2608.13886). Projection after a strong global neural model: 4 to 19 % worse than no reconciliation on five standard datasets (Rangapuram et al., ICML 2021; the reader's calculation from their table). After LightGBM on M5 nothing beats bottom-up in RMSE (arXiv 2310.12809) `[B]`.
3. **Closest precedent to site-level half-hourly demand.** Ben Taieb, Taylor, Hyndman (2021, *JASA*, DOI 10.1080/01621459.2020.1736081): CRPS skill negative at the meter level, positive at aggregates `[B]`.
4. **TSFMs.** In-context grouping in Chronos-2 cuts incoherence from 15.2 % to 4.4 % without reconciliation (arXiv 2610.41956) `[B]`. Reconciling Chronos-2 output gains 0.3 to 4.2 % MAE in one application paper `[B]`. Zero-shot models have no in-sample residuals for MinT; summing quantile-model medians bottom-up made a total 50 % worse in a practitioner test `[B]`.
5. **Non-linear aggregates.** Non-linear probabilistic reconciliation covers smooth constraints only (Biswas, Zambon, Nespoli, Corani, arXiv 2604.26668 `[T, B]`: ratios, one-step horizon, CRPS gains 3 to 9 %, OLS projection 9 to 36 % worse than base). Nobody treats the maximum or its timing as an aggregation constraint `[B]`.
6. **Hu and Kang (2026)**, arXiv 2609.15167 `[V, B]`: marginal quantiles of a coherent joint forecast add up only under comonotonicity; linear reconciliation cannot preserve non-median quantiles in a true hierarchy; means stay coherent only under affine constraints. On Australian tourism, two natural constructions of the national 95th percentile differ by 159.9 % of the 90 % interval width under bottom-up. Six outputs that all satisfy the same total give inventory regret from 0 to 61.3 % `[B]`.

Reading: reconciliation is not a route to a step change. The live question it leaves is how a directly forecast aggregate (the Chronos-3 head) should be made compatible with per-step quantiles.

---

## 5. Decision-focused and value-oriented forecasting

### 5.1 Foundations and surveys

**Donti, Amos, Kolter (2017).** "Task-based end-to-end model learning in stochastic optimization." NeurIPS 2017. `[M; cited in DARL]` Trains a probabilistic model through a stochastic programme; experiments on load forecasting with generator scheduling and on battery storage.

**Elmachtoub and Grigas (2022).** "Smart 'predict, then optimize'." *Management Science* 68(1):9–26. `[T]` SPO+ convex surrogate for decision regret with linear objectives.

**Wilder, Dilkina, Tambe (2019).** "Melding the data-decisions pipeline." AAAI 2019. `[M; cited in DARL]`

**Bertsimas and Kallus (2020).** "From predictive to prescriptive analytics." *Management Science* 66(3). `[M]` Conditional stochastic optimisation with local weights; the "coefficient of prescriptiveness".

**Mandi, Kotary, Berden, Mulamba, Bucarey, Guns, Fioretto (2024).** "Decision-focused learning: foundations, state of the art, benchmark and future opportunities." *JAIR* 81:1623–1701; arXiv 2307.13565. `[V, HTML third part]`
- Benchmark of eleven methods on seven problems with linear objectives.
- Findings: "no single DFL technique performs the best across all experiments". The prediction-focused baseline is best or tied when the model is well specified (shortest path, polynomial degree 1 and 2). On portfolio optimisation four decision-focused methods are worse than the baseline. On energy-cost scheduling two ranking losses are worse than the baseline. Decision-focused methods clearly win on Warcraft shortest path (images) and under strong misspecification. Training is "almost 100 times" slower for SPO+, black-box differentiation, I-MLE and Fenchel–Young.
- Open problems named: uncertainty in constraints, risk-sensitive losses, distributional predictions (high-variance gradients), non-linear objectives.

**Sadana, Chenreddy, Delage, Forel, Frejinger, Vidal (2025).** "A survey of contextual optimization methods for decision making under uncertainty." *EJOR* 320(2):271–289; arXiv 2306.10374. `[V]` Three frameworks: decision rules, sequential learn-then-optimise, integrated learning and optimisation.

**Tang and Khalil (2024).** PyEPO. *Mathematical Programming Computation* 16:297–335; arXiv 2206.14234. `[V]` Library and benchmark for linear and integer programmes.

### 5.2 When decision-focused training helps, and when it does not

- **Correct specification favours plug-in.** Elmachtoub, Lam, Zhang, Zhao, arXiv 2304.06833 `[C]`: when the model class contains the truth, estimate-then-optimise beats integrated estimation in the whole regret distribution asymptotically; the order reverses under misspecification. Hu, Kallus, Mao (*Management Science*; arXiv 2011.03030) `[C]`: plug-in prediction reaches faster regret rates for contextual linear optimisation.
- **Calibration is enough for best response.** Kiyani, Hassani, Pappas, Roth, "Robust decision making with partially calibrated forecasts", arXiv 2510.23471 `[C]`: under decision calibration, best response is minimax optimal.
- **The gap is about what the point prediction throws away.** Cameron, Hartford, Lundy, Leyton-Brown, "The perils of learning before optimizing", arXiv 2106.10349 (AAAI 2022 `[venue M]`) `[V]`: a two-stage approach must fix in advance which statistic to model (expectations); the gap to end-to-end is tied to the "price of correlation" in stochastic optimisation; constructions where two-stage is unboundedly worse and others where it is optimal. This is the decision-focused literature's own statement that ignoring dependence between predicted quantities is what costs.
- **Deterministic proxies fail for stochastic problems.** Schutte, Veviurko, Postek, Yorke-Smith, "Sufficient decision proxies for decision-focused learning", IJCAI 2026, pp. 2337–2345 `[V, T]`: predicting one scenario is optimal when the expected objective is linear in the uncertain parameters (Jensen with equality) and is suboptimal if and only if the true optimal decision is dominated scenario-wise; a scenario proxy with two scenarios already beats the deterministic proxy; a parameterised distribution proxy works only with a closed-form integral.
- **Distribution-free variant.** Kong et al., DF², UAI 2025, PMLR 286:2269–2290 `[T]`.
- **Benchmark evidence**: section 5.1 (Mandi et al.). In the IEEE-CIS predict-plus-optimise competition the most accurate team did not have the lowest cost, and the winner's gain from optimising over six forecast scenarios was at least 2 % over deterministic optimisation (Bergmeir et al. 2025, arXiv 2212.10723) `[S: 04]`.

Reading: decision-focused training pays under misspecification, perception-type inputs, and when the decision rule consumes a summary (a point, a median) that discards what the decision needs. With a well-specified joint predictive law it has nothing to add. A marginal-only output is a misspecification of exactly that kind for path-dependent decisions, which no training objective on the marginals removes `[C, section 6, the reader's inference]`.

### 5.3 Decision-aligned foundation models

**Beichter, Friederich, Pinter, Werling, Phipps, Beichter, Neumann, Mikut, Hagenmeyer, Heidrich (2025).** "Decision-focused fine-tuning of time series foundation models for dispatchable feeder optimization." *Energy and AI* 21:100533; arXiv 2503.01936. `[V]`
- Method: parameter-efficient fine-tuning of Moirai on a learned surrogate of the downstream cost for building-level dispatchable feeders.
- Number: 9.45 % lower average total daily cost than a prediction-focused fine-tuned model.

**Bao, Liew, Ang, Tung, Liu, Aksu, Yan, Sahoo, Savarese, Li (2026).** "Decision-aligned reinforcement learning for time-series foundation models" (DARL). arXiv 2612.03928 (v2 14 Dec 2026); code at github.com/SalesforceAIResearch/DARL. `[V, HTML]`
- Method: treats the decision system as a black box and post-trains a quantile TSFM by policy gradient on realised decision cost. Quantile-guided exploration turns the quantile output into a sampling policy: the trainable model sets where to sample, a frozen copy sets how widely.
- Tasks: call-centre staffing (Erlang-C, 96 steps of 15 minutes), cloud instance rental (48 steps of 5 minutes), generator commitment with grid purchases (48 hourly steps). Backbones Moirai 2.0 and Chronos-2.
- Numbers (change in test decision cost against the pretrained model; predictive fine-tuning / DARL): staffing −7.4 / −26.2 % and −6.6 / −26.6 %; cloud −8.8 / −44.7 % and −18.6 / −50.7 %; generator −0.4 / −3.1 % and −0.4 / −3.2 %. Average −7.0 / −25.8 %.
- What is not in the paper: forecast accuracy after post-training; any comparison with decision-focused baselines (SPO+, surrogates); any quantile-selection baseline. The decision rules consume the **median** trajectory. Costs are asymmetric in all three tasks (under-staffing penalties; delay penalties above 80 % utilisation; shortage at 4 times and surplus at 0.5 times in generator commitment), so a fixed higher quantile is the obvious competitor and was not run.
- Stated limits: "rules needing predictive distributions", such as stochastic inventory control or stochastic scheduling with ramping constraints, are outside the scope; within a block coordinates are sampled independently; no ablation of path dependence.
- Reading: the effect ranges from 3 % (generator commitment) to 51 % (cloud) and the paper does not explain the spread. Without a quantile-selection baseline it is unknown how much of it is a shift of the operating point that needs no training. It does not address path-dependent stochastic decisions.

**Montero-Manso and Scharth (2026).** "The Simulacrum: decision-theoretic pretraining for near-optimal time-series forecasting and inference." arXiv 2606.27711. `[A, C]` Pretrains on simulated worlds for a stated decision objective. No rates in the abstract.

### 5.4 Energy: value-oriented forecasting, peak shaving, storage

**Value-oriented forecasting.**
- Carriere and Kariniotakis (2019), "An integrated approach for value-oriented energy forecasting and data-driven decision-making: application to renewable energy trading", *IEEE Trans. Smart Grid* `[M]`.
- Stratigakos, Camal, Michiorri, Kariniotakis (2022), "Prescriptive trees for integrated forecasting and optimization applied in trading of renewable energy", *IEEE Trans. Power Systems* `[M]`.
- Zhang, Wen, Bian, Shi (2023), "Deriving loss function for value-oriented renewable energy forecasting", arXiv 2310.00571 `[V]`: bilevel formulation turned into a piecewise-linear training loss by multiparametric programming; lower operating cost than MSE; no numbers in the abstract.
- Werling et al. (2023), "The impact of forecast characteristics on the forecast value for the dispatchable feeder", e-Energy companion `[cited in DARL, not opened]`.
- Maciejowska, Lipiecki, Uniejewski (2026), "Statistical and economic evaluation of forecasts in electricity markets: beyond RMSE and MAE", *Energy Conversion and Management* 356:121408 `[cited in Kodaira, not opened]`.
- Classic: Murphy (1993), "What is a good forecast?", *Weather and Forecasting* 8:281–293 `[M]`: consistency, quality and value are distinct.

**Peak shaving and coincident peaks.**

**Kodaira (2026).** "Beyond forecast accuracy: decision-centric evaluation of Chronos-2-derived probabilities for day-ahead coincident-peak battery planning." arXiv 2612.06888 (4 Dec 2026). `[V, HTML]`
- Setting: Tokyo-area retailer; each day at 17:00 decide whether to prepare a 1.2 MWh, 500 kW battery schedule for the next day to hit the regional monthly peak hour; mixed-integer programme weighted by peak-update probability and peak-hour distribution.
- Probabilities come from Chronos-2 **medians** plus a rolling library of residual paths from the previous 365 days (at least 60 paths). The model's quantiles are not used.
- Numbers: update Brier 0.0738 (Chronos-2), 0.0805 (XGBoost), 0.105 (seasonal naive); timing Brier 0.646, 0.729, 0.679. Net value under daily scheduling 2,740 against 2,690 thousand JPY (+1.8 %); under threshold-based day selection 711 against 985 thousand JPY (−28 %).
- Why the more accurate model loses: Brier scores average over all days, money depends on six monthly peak days; Chronos-2 discharged at 2 of 6 final peaks, XGBoost at 3 of 6. Swapping only Chronos-2's preparation probability into the XGBoost pipeline at a common threshold raised value by 19.3 points, so the reversal comes from the interaction of model and model-specific threshold.
- Limits: one area, six months, no perfect-foresight reference, single author.

**Logan, Qi, Xu (2026).** "Nonparametric kernel regression for coordinated energy storage peak shaving with stacked services." arXiv 2602.16586; IEEE PES GM 2026. `[V abstract]` A policy learned directly from history, without a forecast, gives a "1.3 times improvement" over a leading forecast-based method on New York commercial building data. The sibling note reports 38 to 58 % of the perfect-foresight saving for the direct policy against 33 to 40 % for forecast-then-optimise `[S: 04, numbers from a snippet]`.

**Rafayal, Alnaggar, Cevik (2024).** "Optimizing electricity peak shaving through stochastic programming and probabilistic time series forecasting." *J. Building Engineering* 88:109163. `[T]` Not opened.

**Soman et al. (2020)**: section 2.2.

Classics on demand-charge control `[S: 04, all M]`: Hanna et al. (2014); Kumar et al. (2018), stochastic model predictive control of a campus battery with demand charges; Risbeck and Rawlings (2020), economic model predictive control with peak charges; Henni et al. (2022), peak shaving with probabilistic forecasts and risk attitude.

**Storage arbitrage with foundation models.** Lipiecki and Weron (2026), arXiv 2609.00089 `[V, A]`: nine zero-shot variants against market-specific models in Germany, Poland and Spain, 2021 to 2025. TabPFN-3 has the lowest CRPS everywhere (12 to 15 % below a distributional network); the distributional network, never best on any statistical measure, earns most under the two most cautious quantile-bidding settings; the best strategy captures 83 to 93 % of perfect-foresight profit.

**Conformal sets in storage decisions**: Yeh et al. and Cheng et al. in section 3.

**Intraday updating.** Not searched (budget). From Part C: Tankov and Tinsi (2021), "Decision making with dynamic probabilistic forecasts", arXiv 2106.16047, is one of the few papers where the forecast-revision process itself is modelled and the optimal strategy depends on forecast updates (wind trading) `[C]`. The martingale model of forecast evolution (Heath and Jackson 1994) is the inventory-theory classic `[M]`.

Reading for peak shaving. Arbitrage needs the ordering of prices within a day and reaches 83 to 93 % of perfect foresight. Peak shaving needs the level and the time of a maximum and reaches roughly a third to a half (Logan et al.; the team's own estimate; Kodaira's 40 to 56 % of a normalising constant). The published timing skill (section 2.2) is close to zero. That is where the missing value plausibly sits, and no paper decomposes it.

### 5.5 Theory of forecasts for all downstream decision makers (synthesis of Part C)

Part C has about 115 entries. The points that bear on a paper:

1. **One-shot decisions are settled for scalar targets.** Every proper score is a mixture of cost–loss problems (Schervish 1989; Ehm, Gneiting, Jordan, Krüger 2016, arXiv 1503.08195 `[T, C]`); dominance for every decision maker is dominance on every elementary score (Murphy diagrams). Under misspecification or non-nested information proper scores rank forecasters inconsistently (Patton 2020) `[C]`. No analogue exists for functionals of a path.
2. **Calibration for decisions** (Zhao et al. 2021; Gopalan et al. 2022 omnipredictors; Kleinberg et al. 2023 U-calibration; Noarov et al., ICML 2025; Roth and Shi 2024; Hu and Wu 2024) gives forecasts every best-responding agent can trust at √T-type rates. Almost all sharp results are for binary outcomes `[C]`.
3. **Vector outcomes.** Guarantees are either for utilities linear in the outcome (Noarov et al.; Rivkin et al., EC 2026, arXiv 2606.29533) or exponential in dimension for non-linear losses, including min-type utilities (Lu, Roth, Shi, arXiv 2502.12564; Hu, Tian, Yang, COLT 2026, arXiv 2602.17577: ε^−(k+1)). Decision calibration is dimension-free only under smooth best response (Tang et al., arXiv 2504.15615) `[C]`.
4. **"Sequential" means repeated one-shot** in every result opened (Noarov et al.; Rivkin et al.; Wang, Zhou, Dobriban). No decision-calibration or omniprediction result exists for a decision maker who acts on a whole path or re-plans inside the horizon `[C]`.
5. **The mathematics for re-planning exists elsewhere.** The adapted (nested) Wasserstein topology is the coarsest that makes optimal stopping continuous; two path laws close in the ordinary Wasserstein distance can give very different multistage values (Pflug and Pichler 2012; Backhoff-Veraguas, Bartl, Beiglböck, Eder 2020, arXiv 1901.07450 and 1905.00368) `[C]`. It has not been connected to scoring rules or calibration.
6. **2026 limits.** Omniprediction for all bounded proper losses is impossible against two context-dependent comparators (regret at least T/12; Liu, Luo, Ratliff, arXiv 2610.41023); omniprediction does not imply accuracy in expectation (Casacuberta et al., NeurIPS 2026, arXiv 2610.07374); a calibration measure that is both testable and actionable for swap regret now exists for binary outcomes (Bairaktari et al., NeurIPS 2026 oral, arXiv 2605.17749) `[C]`.
7. **Elicitability.** The law of the path maximum is elicitable from realised paths (it is a scalar observable). The obstacle is identification from the report, not elicitation. The mode (most likely peak time), the copula alone, and tail indices are not elicitable (Heinrich 2014; Fissler and Hoga 2024; Brehmer and Strokorb 2019) `[C]`.
8. **Dependence uncertainty.** Section 8.

---

## 6. Evaluation

### 6.1 What the community accepts for probabilistic TSFM comparisons

- **fev-bench** (Shchur et al., NeurIPS 2026 Evaluations and Datasets track; arXiv 2509.26468 v5) `[T, A, S]`: 100 tasks; scaled quantile loss and MASE; skill is one minus the geometric mean of the loss relative to seasonal naive; win rates with bootstrap intervals.
- **GIFT-Eval** (Aksu et al., arXiv 2410.10393) `[A]`: CRPS approximated by weighted quantile loss, and MASE, as geometric means relative to seasonal naive.
- **TIME** (Qiao et al.): 50 fresh datasets, 98 tasks, strict zero-shot `[S: 01]`.
- Leaderboards and their statistical resolution are in `01_tsfm_frontier.md`, section 3.
- **Coverage is not reported** on any of the three; it exists only through Decker and Tresp, Adler et al. and the Chronos-2 extended paper `[A]`.

### 6.2 Critiques

- Weighted quantile loss, CRPS and MSIS mix calibration with sharpness and can misrank calibration (Adler et al.) `[A]`.
- Marginal scores are constant across all joint laws with the same marginals, so they cannot reward dependence `[C]`.
- The energy score is insensitive to dependence; the variogram score is blind to level (section 1.4).
- Finite-sample power of multivariate scores is low (Marcotte et al., ICML 2023) `[V]`.
- Proper scores rank misspecified forecasters differently, "neither surprising nor avoidable" (Waghmare and Ziegel 2025 review, arXiv 2504.01781, citing Patton 2020) `[C]`.
- Scoring only extreme outcomes is improper (Lerch et al.) `[V]`.

### 6.3 Decision-based and deployment-style benchmarks

**Piao, Chen, Matsubara, Sakurai (2026).** "Are time series foundation models ready for real-world deployment? A benchmark of real-world laws, paths and events" (UseCast). arXiv 2612.07139 (4 Dec 2026); code "will be released". `[V, abstract and first half of HTML]`
- Design: 55 public tasks with evaluation windows in 2026, after every tested model's release, plus the 100 fev-bench tasks and 32 synthetic tasks. A window succeeds only if documented laws hold (facts such as non-negativity; relations such as parts summing to totals), a threshold call is right (will the series exceed its recent 95th percentile; "yes" if at least half the paths do), paths pass a roughness-and-spike realism gate, and quantile loss is at most 1.1 times seasonal naive.
- Numbers: five quantile-only TSFMs reach 0.48 to 0.59 of seasonal-naive quantile loss and succeed on 15 to 21 % of windows as delivered (seasonal naive 21 %, block bootstrap 30 %). A rule-based fix (round, clip, reconcile) lifts this to 33 to 41 %. A broken law is the first failure in 54 % of windows.
- Disagreement between measures (share of system pairs with different winners): quantile loss against success 33 %; energy score against success 31 %; variogram score against success 25 %; quantile loss against MASE 8 %; success against itself on two halves 6 %.
- Ten priced actions, post hoc: four amounts (order for the horizon total; storage for the largest cumulative excess; reserve for the largest shortfall), four threshold actions, capacity for the peak and for the largest one-step change. Rank correlation with action cost: quantile loss 0.64 to 0.75 for amounts; for a 10 % alarm the threshold call 0.56 against quantile loss 0.38; for the largest jump the realism check 0.52 against quantile loss 0.22. Every quantile-only TSFM costs 0.20 to 0.86 times seasonal naive on every action.
- Limits: pass/fail scoring; quantile-only systems judged on paths built by the authors' Schaake wrapper; action pricing added after the results; no calibration metric; Chronos-3 and TimesFM-3 not tested.

**fps-bench** (in PathFM, section 1.3) `[V]`: CRPS of total, maximum and first-passage time as "downstream metrics". No decision or cost.

**Chin, Cheng, Gunawan (2026).** "Accuracy is not service: a decision-aware benchmark for intermittent-demand forecasting." ICDM 2026; arXiv 2609.13840. `[V]` 38 methods; accuracy rank and order-service rank correlate at −0.555 over 20,330 multi-item orders; service depends on the direction of cumulative bias; a training-free fix to Chronos-2's instance normalisation raises the fill proxy from 77.5 to 92.0 % at a 90 % target and complete-order fill from 54 to 63 %.

**Others** `[cited in UseCast or Part C, abstracts at most]`: Kim (2026), fail-closed certification protocol, arXiv 2606.24996; TSAIA (Ye et al. 2025, arXiv 2509.01822), constrained forecasts scored pass/fail; Context is Key (Williams et al. 2025, arXiv 2410.18959), penalises paths that violate stated constraints; CaFE (arXiv 2610.26251), capability-focused resampling of GIFT-Eval `[S]`; the IEEE-CIS predict-plus-optimise competition (Bergmeir et al., arXiv 2212.10723) `[S]`.

What is missing: a benchmark with a storage or peak-reduction decision, a perfect-foresight normalisation, and re-planning inside the horizon. UseCast's "capacity for the peak" and "storage for the largest cumulative excess" are sizing actions scored by pinball loss on a path functional, not scheduling decisions.

---

## 7. Where reported gains are large and where they are small

Effect sizes as reported by the sources; the comparison baseline is part of each entry because it decides the size.

**Large (tens of per cent)**

| Setting | Effect | Baseline | Source |
|---|---|---|---|
| Any history-based temporal coupling of TSFM quantiles | +0.05 path skill (0.47 → 0.52); +20 to 22 % variogram skill; +26 % CRPS skill on the path maximum | Independent sampling per step | PathFM; Choi et al. `[V]` |
| Forecast-aware coupling from a second query, short history | CRPS of path maximum −30 % | History AR(1) copula, 96 points of history | AskTwice `[V]` |
| Direct aggregate head on intermittent totals | Quantile loss −43 % (0.2846 against 0.4961); "up to 30 %" on fev-bench | Sum of per-step quantiles | Chronos-3 `[V, B]` |
| Decision-aligned post-training of a quantile TSFM, decision rule fed the median trajectory | Decision cost −26 % (staffing), −45 to −51 % (cloud) | Pretrained model; predictive fine-tuning gives −7 to −19 % | DARL `[V]` |
| Robust action from prediction sets when the predictor over-states the adverse event | Decision loss −3.6 to −42 % | Best response to the predicted probabilities | Wang, Zhou, Dobriban `[A]` |
| Uncertainty set over the 24-step vector trained on the decision loss | Up to 42 % better | Best box set, estimate-then-optimise | Yeh et al. `[A]` |
| Enforcing documented constraints on delivered forecasts | Deployment success 15–21 % → 33–41 % | As delivered | UseCast `[V]` |
| Marginalising an exact forecast to nine quantiles and rebuilding paths | Success 78 % → 54 % (loss, not gain) | Exact paths | UseCast `[V]` |
| Training-free bias fix in instance normalisation | Fill proxy 77.5 → 92.0 % | Chronos-2 as delivered | Chin et al. `[V]` |
| Policy learned directly from history for peak shaving | "1.3 times" | Forecast-then-optimise | Logan et al. `[V]` |
| Destroying dependence at fixed marginals (team's earlier draft) | Capacity used for peak reduction 28.6 % → 23.3 % | Original trajectories, 20 dates | internal |

**Small (single digits), zero or negative**

| Setting | Effect | Source |
|---|---|---|
| Trained 300M path model against a quantile model plus AR(1) copula | 0.5458 against 0.5446 path skill, not significant | PathFM `[V]` |
| Forecast-aware coupling with long history; any coupling for totals | 7.4 % at 511 points, nothing at 8,096; totals 2 % | AskTwice `[B, S]` |
| Better shuffle once a shuffle is in place | Energy score 1 to 4 %, variogram 4 to 8 % | Lakatos `[V]` |
| Estimating the copula parameter against a fixed high value | No clear gain | Choi et al. `[V]` |
| Training a path model on the energy score | +0.00002 path skill | PathFM `[V]` |
| Conformal wrappers on strong TSFM quantiles | Interval score 1 to 3 % worse; width +17 to +50 % | Part A |
| Recalibration of well-calibrated TSFMs | 0 to 13 % of coverage error; nothing on conditional error | Decker and Tresp `[A]` |
| Reconciliation with decent base forecasts | +0.4 to +4.4 %; often negative at top or bottom level | Part B |
| Reconciling TSFM output | 0.3 to 4.2 % MAE | Part B |
| Decision-focused against two-stage under correct specification | Two-stage best or tied | Mandi et al. `[V]`; Elmachtoub et al. `[C]` |
| Decision-aligned post-training, third task of the same paper | −3 % | DARL, generator commitment `[V]` |
| Scenario optimisation against deterministic | At least 2 % | IEEE-CIS competition `[S]` |
| More accurate model in a peak-day decision | +1.8 % or −28 % depending on the rule | Kodaira `[V]` |
| Conformal bounds inside model predictive control | Cost +1.19 % (risk exposure −31 %) | Cheng et al. `[A]` |
| Peak timing from any path method | 19.9 % against 18.4 % within two steps | AskTwice `[B]` |

**Pattern.**

1. Large effects come from removing a gross mismatch between what the forecast delivers and what the decision consumes: no dependence at all, a median trajectory fed to a cost-sensitive rule, a sum of quantiles used as a quantile of a sum, constraints ignored, an over-stated event probability acted on at face value.
2. Once the gross mismatch is removed by a simple device (a one-parameter copula, a higher quantile, a clip), refinements are worth single digits.
3. Every large effect in the table is either against a deliberately naive baseline or in a setting where the simple fix was not run. The two earlier drafts hit point 2.

---

## 8. Theory that could carry a clean general result

Items 8.1 and 8.4 to 8.6 rest on the literature in Part C. The sketches labelled T1 to T8 are the Part C reader's own; 8.2 and 8.3 are mine. None has had a proper novelty search. The operations-research literature on critical paths and persistency models (Meilijson and Nádas; Natarajan, Song, Teo 2009) may contain some of them in other notation.

### 8.1 What per-step marginals determine about the peak

- For any joint law with margins F_t and M = max_t Y_t: with p_t = P(Y_t > x), P(M > x) lies in [max_t p_t, min(1, Σ_t p_t)]. Both ends are attained for all x at once, by the comonotone coupling and by the "maximally dependent" coupling (Lai and Robbins 1976, DOI 10.1073/pnas.73.2.286; Meilijson and Nádas 1979, DOI 10.2307/3213097) `[C]`.
- Expected maximum: E max_t F_t⁻¹(U) ≤ E[M] ≤ min_c { c + Σ_t E(Y_t − c)⁺ }.
- Width in units of the forecast standard deviation, Gaussian marginals (Part C's calculation; I re-derived the equal-mean upper bound as n·φ(Φ⁻¹(1 − 1/n)), 2.14 at 24 steps and 2.41 at 48):

| Marginals | Comonotone (lower) | Independent | Maximally dependent (upper) |
|---|---|---|---|
| 48 steps, equal means | 0.00 | 2.23 | 2.41 |
| 24 steps, sinusoidal mean of amplitude 4σ | 4.00 | 4.97 | 5.20 |
| 48 steps, sinusoidal mean of amplitude 4σ | 4.00 | 5.34 | 5.55 |

- Independence sits within about 0.2σ of the worst case. If forecast errors along a real load path are strongly positively dependent, the truth sits toward the lower end and sampling steps independently from marginal quantiles overstates the expected peak by a large part of the interval. This is a prediction that needs data; in the AR(1) simulation of 8.2 with correlation 0.9 and mean amplitude 2σ the expected daily peak is 2.93σ against 3.69σ under independence.
- Pairwise information helps the worst case little: exact pairwise independence tightens the union bound by at most 4/3 (Ramachandra and Natarajan, arXiv 2006.00516) `[C]`. With lag-one joint exceedance probabilities the Hunter–Worsley chain bound applies: P(M > x) ≤ Σ_t p_t − Σ_t p_{t,t+1} `[C, from memory]`.
- In forecasting and machine learning the non-identifiability is stated only qualitatively (Perez-Diaz et al., Proposition 2). No identified-set or minimax-regret analysis of marginal-only forecast formats was found `[C; one or two searches]`.

### 8.2 What a few aggregate queries add (own derivation and simulation)

Setting: a discharge of power p on a window W. Let A = max_{t∈W} Y_t, B = max_{t∉W} Y_t, and δ(x) = P(max(A, B) ≤ x), the law of the day's maximum. The post-action peak is Z = max(A − p, B), so P(Z ≤ x) = P(A ≤ x + p, B ≤ x). From monotonicity and the rectangle inequality of a bivariate distribution function:

max( δ(x), δ(x + p) − [F_B(x + p) − F_B(x)] ) ≤ P(Z ≤ x) ≤ min( F_B(x), δ(x + p) ).

So three window-maximum laws (inside the window, outside it, whole day) bound the whole distribution of the post-action peak without any path sampler. The laws of window maxima are what an aggregation head of the Chronos-3 kind returns. Sharp bounds for a bivariate law with given margins and given diagonal exist in the copula literature (copulas with a prescribed diagonal section) `[M, not opened]`; the display above is elementary and may not be sharp.

Simulation (`03_probabilistic_and_decisions_data/aggregate_query_band.py`; 48 steps, sinusoidal mean, unit-variance Gaussian AR(1) errors with correlation ρ, 400,000 paths, laws of the maxima taken from the truth, that is, a perfect head). Values in units of the per-step standard deviation:

| ρ | Mean amplitude | Window, power | True expected reduction | Interval for E[Z] from marginals only | Its width | Interval from three maxima | Its width |
|---|---|---|---|---|---|---|---|
| 0.9 | 4 | 16 steps, 2σ | 1.076 | 3.064 to 4.416 | 1.352 | 3.604 to 3.906 | 0.302 |
| 0.9 | 4 | 8 steps, 2σ | 0.352 | 3.759 to 5.203 | 1.445 | 4.375 to 4.460 | 0.085 |
| 0.9 | 4 | 8 steps, 1σ | 0.327 | 3.759 to 5.293 | 1.534 | 4.375 to 4.572 | 0.197 |
| 0.9 | 2 | 4 steps, 1σ | 0.074 | 1.970 to 3.754 | 1.784 | 2.852 to 2.892 | 0.040 |
| 0.6 | 4 | 16 steps, 2σ | 1.248 | 3.064 to 4.416 | 1.352 | 3.921 to 4.203 | 0.282 |
| 0.0 | 4 | 8 steps, 2σ | 0.534 | 3.759 to 5.203 | 1.445 | 4.988 to 5.032 | 0.044 |

Over all 32 configurations run: the marginal-only interval for the expected post-action peak is 1.35 to 1.78σ wide, larger than the reduction it is meant to measure in every case (0.05 to 1.31σ). Three window-maximum laws shrink it to 0.02 to 0.31σ, a factor of 4 to 90. With strong positive dependence the truth sits at the lower end of the three-query interval.

What this does and does not show. It shows that the expected value of a schedule is essentially unidentified by marginals and nearly identified by a handful of aggregate laws, on a synthetic process with a perfect head. It says nothing about whether the real Chronos-3 head is calibrated for maxima on site-level demand, or whether its answers for A, B and the whole day are mutually compatible. AskTwice's finding that frozen models answer sum queries incoherently in 51 to 72 of 92 windows is a warning.

### 8.3 Compatibility conditions as a free test (own derivation)

Any model that reports both per-step quantiles and window-maximum laws must satisfy, for every window W and level x:

max_{t∈W} P(Y_t > x) ≤ P(max_W Y > x) ≤ min(1, Σ_{t∈W} P(Y_t > x)), and δ(x) ≤ min(F_A(x), F_B(x)), δ(x) ≥ F_A(x) + F_B(x) − 1.

Violations cost nothing to measure and have not been reported for any model. Part B derives the quantile form: the α-quantile of the maximum lies between max_t q_α(Y_t) and max_t q_{1−(1−α)/H}(Y_t) `[B, the reader's derivation]`.

### 8.4 Format sufficiency and robust decisions from marginals (Part C sketches)

- **T1.** Marginals determine every expected-loss difference between two actions, for all path laws, if and only if the loss is additively separable across steps (plus a term free of the action). k-wise marginals suffice if and only if loss differences have interaction order at most k. Peak and ramp losses fail for every k below the horizon.
- **T2, T3.** The worst-case expected post-action peak over all couplings is W(a) = min_c { c + Σ_t E(Y_t − a_t − c)⁺ }, convex in the schedule a and computable from marginal quantiles alone. Minimising it under an energy budget gives a_t = (Q_t(1 − μ) − c)⁺: the robust plan flattens one marginal quantile curve to a level. Checked numerically on one instance by the Part C reader (`check_t2_t3.py`).
- **T4.** A two-point argument over the Fréchet class should give a minimax-regret lower bound for any rule that sees only marginals, proportional to the width in 8.1.
- **T5.** A hierarchy "marginals, then lag-one pairs, then aggregates, then the full joint" with sharp constants at each level.

### 8.5 Evaluation and calibration for path decisions

- The copula can be scored only jointly with, and conditional on, correct marginals (Fissler and Hoga) `[C]`.
- **T7, path Murphy diagrams.** Applying the Schervish and Ehm et al. mixture representation to the events {max_t (y_t − a_t) > x} gives elementary scores indexed by schedule and threshold; dominance for every peak-threshold decision maker is dominance on each. The new content is which forecast formats let the elementary scores be computed at all.
- **T6, decision calibration for a schedule family.** For all schedules and thresholds the relevant events are all lower orthants, so decision calibration is joint-distribution calibration and inherits exponential lower bounds. For a k-parameter family (one contiguous window with a start, a length and a power) only a k-parameter family of orthant probabilities is needed, and the finite-class machinery of Zhao et al. (2021) and Noarov et al. should give sample complexity polynomial in the log of the family size and independent of the horizon. Marginal-only formats cannot satisfy it; trajectory formats can be post-processed to satisfy it.
- Multivariate rank histograms with the path maximum as pre-rank (Allen, Ziegel, Ginsbourger) are the off-the-shelf diagnostic `[C]`.

### 8.6 Open loop against closed loop

- For a decision fixed at the start of the horizon the value gap is controlled by a Wasserstein-type distance between joint laws.
- For a decision revised inside the horizon it is controlled by the adapted Wasserstein distance and by no function of the ordinary one (Pflug and Pichler; Backhoff-Veraguas et al.) `[C]`.
- **T8.** A proper score that metrises the adapted topology, or a proof that no kernel score on paths does, would connect that theory to forecast evaluation. No calibration or scoring notion for re-planning decision makers was found.

### 8.7 Summaries cannot be made coherent; distributions can

- Quantiles add up only under comonotonicity; means stay coherent only under affine constraints (Hu and Kang, Propositions 3 and 7) `[B]`.
- A calibrated mean forecast satisfies E[max] ≥ max E, so projecting reported means onto the constraint "aggregate equals maximum" damages a correct forecast `[B, the reader's inference]`.
- Levels plus adjacent differences do not determine the law of the horizon sum (a proposition in AskTwice) `[S]`.

---

## 9. Honest negative evidence (ledger)

1. **Decision-focused training does not beat a well-specified probabilistic forecast.** Estimate-then-optimise dominates in the regret distribution under correct specification (arXiv 2304.06833); plug-in has faster rates (arXiv 2011.03030); under decision calibration best response is minimax optimal (arXiv 2510.23471) `[C]`. In the standard benchmark the two-stage baseline is best or tied where the model is well specified and beats four of eleven decision-focused methods on portfolio optimisation, at one hundredth of the training cost (arXiv 2307.13565) `[V]`.
2. **Its largest recent win has an untested simple competitor.** DARL's −26 to −51 % is against decision rules fed a median trajectory; no quantile-selection baseline was run; the third task gains 3 % `[V]`.
3. **A trained path generator does not beat a one-parameter copula on a quantile model.** PathFM-300M against TimesFM-3 with an AR(1) copula: not significant `[V]`.
4. **Native paths of older generative TSFMs are worse than rebuilt ones.** Realism pass rates 13 to 31 % native against 39 to 52 % after a Schaake wrapper `[V]`.
5. **The energy score cannot see dependence errors of practical size.** 2.65 % against 21.6 % for the same change; training on it has no effect; a real joint failure is invisible to it `[V, C]`.
6. **Path scores do not track decisions either.** Energy and variogram scores disagree with deployment success on 31 % and 25 % of system pairs `[V]`.
7. **More accuracy can mean less value.** −28 % (Kodaira); rank correlation −0.555 (Chin et al.); CRPS winner is not the profit winner (Lipiecki and Weron); most accurate team not cheapest (IEEE-CIS) `[V, S]`.
8. **Conformal and recalibration do not improve proper scores of strong TSFMs.** Section 3, points 3 and 4.
9. **Reconciliation does not help strong base forecasts.** Section 4, point 2.
10. **Peak timing is barely forecastable with current tools.** Section 2.2.
11. **Queries beyond the model's training distribution are incoherent.** Sum-series variance outside the feasible range in 51 to 72 of 92 windows; a lag-2 query changes path skill by −0.0006 (AskTwice) `[S]`.
12. **Forecast-then-optimise can lose to a direct policy for peak shaving.** Logan et al. `[V abstract]`.
13. **Vector decision calibration is exponentially expensive for non-linear losses** (arXiv 2502.12564, 2602.17577), and omniprediction for all bounded proper losses is impossible with context-dependent comparators (arXiv 2610.41023) `[C]`.

---

## 10. Gaps: what has not been done

Each "not found" is bounded by the search limits in section 13.

1. **No quantitative theory of forecast formats.** Nobody has computed the identified set for a decision value from marginal-only forecasts, the regret it implies, or how fast it shrinks as aggregates or pairwise laws are added (8.1 to 8.4).
2. **The Chronos-3 aggregation head is unevaluated for maxima.** No calibration check, no comparison with path-based maxima (copula, AskTwice, PathFM), no compatibility check against per-step quantiles, no use in a decision. It was released 13 days before this survey. An Amazon paper is likely to follow.
3. **No published decision outcome for any path method.** Choi et al., PathFM, CPSS and AskTwice stop at scores of functionals. UseCast prices sizing actions post hoc with a pass/fail core.
4. **No forecast of peak timing with usable skill, and no TSFM output for it.**
5. **No decision maker who re-plans inside the horizon** in the calibration, omniprediction or conformal-decision literature; no score or calibration notion built on the adapted topology.
6. **No decision calibration for path outcomes with max-type losses at cost polynomial in the horizon.**
7. **No decision-aligned adaptation for rules that consume a distribution or a set of scenarios.** DARL excludes them; Yeh et al. need end-to-end training; nothing exists for a frozen model.
8. **No decomposition of lost decision value.** For peak reduction roughly half of the perfect-foresight value is lost and nobody has attributed it to marginal error, dependence, timing, the open-loop information set, or the decision rule.
9. **No peer-reviewed comparison of native and conformalised TSFM quantiles with proper scores; over-wide intervals and lower/upper asymmetry are essentially unstudied** (Part A, gaps 1 to 3).
10. **No conformalisation of a path functional on TSFM output, no conformal risk control with an operational loss on TSFM output** (Part A, gaps 5 and 8).
11. **No reconciliation for a maximum or its timing; no principled way to fuse a directly forecast aggregate with per-step quantiles** (Part B, gaps 1, 4, 5).
12. **No benchmark with a scheduling decision, a perfect-foresight normalisation and closed-loop operation.**
13. **No Murphy-diagram theory for path functionals** (Part C, gap 4).

---

## 11. Ideas worth testing

Ordered by my estimate of the chance of a large, defensible effect. Each has the baseline that would kill it, because the two earlier drafts were stopped by simple baselines.

### 11.1 First, attribute the lost half (a diagnostic, one to two weeks, decides everything else)

- **What.** On public half-hourly data with a simulated battery, measure the share of perfect-foresight peak reduction captured, then replace one ingredient at a time by an oracle:
  - true marginals with the model's coupling;
  - model marginals with the realised rank path (a perfect copula);
  - the true time of the peak with the model's level;
  - day-ahead information against re-forecasts every half hour (closed loop);
  - risk-neutral against tuned-quantile decision rules.
- **Why.** Sections 5.4 and 7 say arbitrage reaches 83 to 93 % of perfect foresight and peak shaving about half, and nobody has said where the other half goes. UseCast's one data point (an exact forecast loses 24 points of success when marginalised) suggests dependence matters; the timing evidence in 2.2 suggests timing matters more; the team's own finding that same-day data cut two-hour error by 30 % suggests the information set matters most.
- **Outcome.** If one component carries most of the loss, the paper should attack that component and say so with numbers. If the loss is spread evenly, no single method will give a step change and the paper should be about the decomposition and its theory.
- **Kill criterion.** None; this is the measurement that prevents a third weak reject.

### 11.2 Decision-sufficient queries: identified sets, a robust schedule, and the aggregation head

- **What.** (i) Theory: the identified set of a schedule's value under marginals only (8.1), under marginals plus a few window-maximum laws (8.2), and the minimax-regret price of each format (T1, T4). (ii) Method: choose schedules from bounds built with per-step quantiles and three head calls per candidate window, with the closed-form Fréchet-robust schedule (T3) as the marginal-only reference. (iii) Audit: compatibility of the head with the per-step quantiles (8.3), calibration of the head's maximum (pre-rank histogram), and a projection of incompatible answers onto the compatible set.
- **Why it could be large.** In the synthetic check the marginal-only interval is wider than the effect in every configuration and three aggregate laws shrink it 4 to 90 times. Published evidence that direct aggregate forecasts beat combinations of step forecasts is 30 to 43 % for sums; nothing exists for maxima. The result is general (any model with aggregate outputs, any horizon), training-free, and uses a capability that is two weeks old.
- **Reasons for doubt.** The head may be poorly calibrated on site-level demand or incompatible with the marginals. With strongly dependent paths a Schaake shuffle or AR(1) copula already recovers most of the path information, so the decision gain over those baselines may be single digits. This is close in spirit to the earlier peak-spans draft, which was judged to have small empirical gains.
- **Kill criterion.** On two public datasets the schedule chosen from head-based bounds must beat schedules from Schaake paths and from AR(1)-copula paths in realised peak reduction by a margin whose interval excludes zero. The T3 schedule must be reported as the marginal-only floor.
- **Scooping risk.** High. Five papers in this cluster in twelve weeks; the vendor has the head and a path benchmark.

### 11.3 Closed-loop theory: evaluating forecasts for decision makers who re-plan

- **What.** A theorem that closeness in the energy score (or any score continuous in the weak topology) does not control the regret of a re-planning decision maker, with a constructive counterexample in forecast terms; a score or calibration notion on the forecast-revision process that does (T8); an experiment where the ranking of forecasters flips between day-ahead scheduling and half-hourly re-planning.
- **Why.** Every "sequential" result in the 2021 to 2026 calibration-for-decisions literature is repeated one-shot. Rolling re-query is how zero-shot models are actually used. The mathematics exists in stochastic optimisation and has not been connected to scoring or calibration. No competitor was found.
- **Reasons for doubt.** Heavy theory with an uncertain route to a practical method. If re-planning erases most differences between forecasters (model predictive control is forgiving), the empirical section shows a null.
- **Kill criterion.** If, in simulation with intraday updates, forecaster rankings by closed-loop regret agree with rankings by the energy score on more than about 90 % of pairs, the phenomenon is too small to carry a paper.

### 11.4 Peak timing as the target

- **What.** Forecast the distribution of the time of the daily maximum directly (a categorical outcome, so proper scores apply), or bound P(peak falls in W) = P(A ≥ B) from the same three aggregate laws as in 8.2. Compare with the argmax frequency of coupled paths and with a seasonal profile.
- **Why.** Timing skill is near zero in every source (2.2), no TSFM offers a timing output, and for a battery with limited duration timing drives value.
- **Reasons for doubt.** It may be near zero because the timing of a site's peak is close to unpredictable beyond its daily profile. A clean demonstration of that limit, with the robust schedule of T3 as the rational response, is still a result, but a negative one.
- **Kill criterion.** A hazard or classification baseline on calendar and recent history (Gilbert et al.) that matches the new method.

### 11.5 Decision-aligned adaptation with honest baselines

- **What.** For a path-dependent stochastic rule (scenario-based peak scheduling), tune the few parameters that matter (copula persistence, tail scale, a risk quantile) on realised decision regret over a validation window, with no gradient through the model. Report against a tuned-quantile rule, a Schaake scenario programme, the robust schedule of T3 and DARL-style post-training.
- **Why.** DARL's gains range from 3 to 51 % for rules fed a median trajectory, and it excludes distribution-consuming rules. Yeh et al. show up to 42 % from decision-trained joint sets but need end-to-end training. Wang, Zhou, Dobriban show that best response loses when the adverse event is over-predicted, which is what over-wide intervals do.
- **Reasons for doubt.** Under correct specification plug-in wins (section 9, item 1). Gains may be what recalibration would have given. This is the direction in which earlier work found small effects.
- **Kill criterion.** The tuned-quantile rule within a few per cent.

### 11.6 Functional-level calibration for the peak

- **What.** Treat the day's maximum as a scalar target: calibrate it directly (split or online with a one-day delay), with predictors from (a) the Chronos-3 head, (b) coupled paths, (c) the marginal-implied bounds. Then apply the Wang–Dobriban robust action to a threshold-type storage decision.
- **Why.** Joint regions are 1.4 to 3.7 times wider than per-step intervals; conformalising the functional avoids that. Nobody has done it on a TSFM (Part A, gap 5).
- **Reasons for doubt.** A calibration paper with modest score gains, by the evidence of section 3.

### 11.7 Cheap checks that should be run regardless

1. Signed coverage of lower and upper quantiles by horizon and by predicted level, to see whether "too wide, misses low" is one error or two that cancel (Decker and Tresp's pattern).
2. Decompose CRPS into miscalibration, discrimination and uncertainty with isotonic fits on a chronological split; the miscalibration share is the ceiling for any monotone recalibration (Part A, idea 1).
3. Dependence position index: where the realised decision value falls between the comonotone and maximally dependent values implied by the marginals (Part C, idea 1).
4. Rank agreement between quantile loss, variogram score, CRPS of the maximum and realised decision regret across models and sites; UseCast's 33 % is the reference.

### 11.8 What I would not build

- Another coupling, shuffle or rank-revision method scored on path metrics. The copula baseline is within noise of a trained model, and AskTwice took the training-free position two days ago.
- A conformal wrapper on TSFM quantiles as the main contribution.
- Reconciliation as the main contribution.
- A benchmark whose message is that accuracy and decision value differ.

---

## 12. Where knowledge that stops in mid-2026 is out of date

- **"TSFMs emit only per-step marginals."** Chronos-3 (4 Dec 2026) forecasts quantiles of the sum, maximum and minimum over any window and has 103 quantile levels. PathFM (Oct 2026) is a pretrained path generator from the same group.
- **"Turning quantiles into paths is open."** Five papers since September 2026; a history AR(1) copula is the accepted baseline; fps-bench is the accepted benchmark.
- **"Nobody has shown that accuracy and decision value differ for TSFMs."** UseCast, Chin et al. (ICDM 2026), Lipiecki and Weron, Kodaira, DARL.
- **"Decision-focused training of TSFMs is untried."** Beichter et al. (2025, −9.45 %) and DARL (Dec 2026, −25.8 %).
- **"TSFMs are well calibrated."** Qualified by Decker and Tresp (NeurIPS 2026): horizon-wise and conditional miscalibration hidden by pooled metrics.
- **Model names.** TimesFM-3, TiRex-2 (NeurIPS 2026 oral), Toto 2.0, TabPFN-3 and Timestral are current; Chronos-2 has an extended paper (arXiv 2610.41956), which is not Chronos-3.
- **Decision-theoretic conformal.** Wang and Dobriban is an ICML 2026 oral with an online follow-up (27 Nov 2026).
- **Calibration for decisions.** Testable and actionable calibration (NeurIPS 2026 oral); impossibility of omniprediction for all proper losses with context-dependent comparators (Oct 2026); improved multi-dimensional swap regret (EC 2026). Details in Part C, section 10.
- **Reconciliation.** Hu and Kang (Sep 2026) on what coherence cannot deliver; non-linear probabilistic reconciliation (Apr 2026) for smooth constraints only.
- **fev-bench** is a NeurIPS 2026 Evaluations and Datasets paper (v5, Nov 2026).

---

## 13. Not verified, and searches that did not run

**Read only as abstracts or through one extraction.** Every `[V]` item is an extraction by the fetch tool. For PathFM, Choi et al., CPSS, DARL, UseCast, Kodaira and the Mandi et al. benchmark I read parts of the HTML; tables were not seen as images. AskTwice details beyond the abstract come from two other readers of its HTML (Part B and note 01), who agree.

**Vendor-only.** Chronos-3: blog, model card and notebook; no paper; all numbers self-reported.

**Grey or single-author sources used for a headline.** Kontogeorgis manuscript (conformal on TSFMs); Simeone (arXiv 2602.10848); Kodaira (arXiv 2612.06888).

**From memory, not re-verified.** Pinson et al. 2009; Pinson and Tastu 2013; Aas et al. 2009; Alexander et al. 2022; Koochali et al. 2022; Gneiting and Ranjan 2011; Gasthaus et al. 2019; Wen et al. 2017; DeepAR; GP-copula; TSDiff; Lag-Llama, Moirai, Toto, Chronos v1 identifiers; Ding et al. 2019; Galib et al. 2022; Donti et al. 2017; Wilder et al. 2019; Bertsimas and Kallus 2020; Carriere and Kariniotakis 2019; Stratigakos et al. 2022; Murphy 1993; Heath and Jackson 1994; venues of Sundial, Cameron et al., Lerch et al. and Park et al.; the copula-with-given-diagonal literature in 8.2.

**Cited by a paper I opened, not opened themselves.** TimeMCL; TimePrism; Werling et al. 2023; Maciejowska et al. 2026; TSAIA; Context is Key; Kim 2026.

**Internal.** The 28.6 % against 23.3 % figure is from the team's earlier draft.

**Searches not run because the budget was exhausted.**

- Decision-focused learning in 2026 beyond DARL, including ICML and NeurIPS 2026 accepted papers.
- Value-oriented forecasting from the Pinson, Kariniotakis and Morales groups in 2025 and 2026.
- Stochastic against deterministic model predictive control for demand-charge management, and the value of intraday re-forecasting.
- Peak-time and peak-shape forecasting after 2024.
- Extreme-value heads and tail-aware training for TSFMs.
- Independent evaluations of the Chronos-3 aggregation head.
- Forward citations of PathFM, fps-bench and UseCast.
- Whether sharp bounds for a bivariate law with given margins and diagonal have been used for max-type decisions (section 8.2).
- Parts A to C list their own unrun searches.


---

# Appendices: detailed notes by sub-area

The three parts below were written by delegated readers on 17 December 2026 and are included unedited apart from file paths. Each has its own verification tags, defined at its head. Statements marked there as the reader's own calculation, inference or sketch are not literature. Part C, sections 7 and 9, and Part B, "Ideas worth testing", contain such material.

---

# Part A — Calibration and conformal prediction for multi-step time series

Literature notes, compiled 17 December 2026. Scope: zero-shot time-series foundation models (TSFMs) that emit per-step marginal quantiles over a multi-step horizon; calibration, conformal wrappers, joint coverage, decision-oriented conformal.

## How to read these notes

Status tags on every entry:

- **[V]** — opened at a primary source in this session (arXiv abstract/HTML/PDF, PMLR, NeurIPS/ICLR proceedings, publisher page). Numbers come from that source.
- **[V-abs]** — only the arXiv abstract page was opened; no numbers beyond the abstract.
- **[BIB]** — bibliographic details confirmed in the reference list or arXiv comments of another primary source opened here; the paper itself was not opened.
- **[M]** — stated from memory, not re-verified in this session.
- **UNVERIFIED** — no primary source for the paper itself could be opened.

Three caveats that apply to the whole file:

1. Pages were read through an automated page reader that reports tables in its own words. Numbers below are transcribed from those reports. Spot-check any number against the PDF before it goes into a manuscript.
2. The shared web-search budget ran out part-way through. Coverage of June–December 2026 is good for TSFM calibration and online conformal, thinner for decision-oriented follow-ups. Searches that were not run are listed at the end.
3. Venue labels marked [M] (for example "NeurIPS 2021" for ACI) are from memory; the arXiv pages often do not print the venue.

## Ten-line summary

1. Peer-reviewed evidence on TSFM calibration now exists in two layers. Adler et al. (ICLR 2026) say TSFMs are roughly calibrated on pooled metrics. Decker and Tresp (NeurIPS 2026 E&D) show pooled coverage hides horizon-wise and conditional error (horizon-wise error exceeds pooled in 98 % of model–dataset pairs).
2. Direction of miscalibration is dataset-specific. Multi-dataset studies mostly find slight under-coverage of native intervals. Over-coverage (intervals too wide) is reported for Chronos-2 on hourly grid load (95.1 % at 90 % nominal) and in scattered cells elsewhere.
3. Post-hoc recalibration of TSFM quantiles reduces pooled coverage error by 37 % on average under a chronological split, but only 19 % horizon-wise and 15 % conditionally; a random split would have claimed 67 %.
4. No peer-reviewed paper was found that conformalises the native quantiles of Chronos-2 / TiRex / TimesFM-2.5 and reports weighted quantile loss or CRPS before and after. The closest are VCPI (Oct 2026, preprint) and an unreviewed manuscript in a GitHub repository.
5. Where numbers exist, conformal wrappers on strong TSFMs fix marginal coverage at the price of 17–50 % wider intervals and no gain in interval score (scaled Winkler 1.01–1.03 against native 1.00).
6. Outside TSFMs the same pattern holds: conformal recalibration fixed coverage but not the interval score on GB day-ahead prices (Winkler 51.2 to 51.7), and post-hoc methods gave higher CRPS than regularisation across 57 regression datasets.
7. Joint (whole-path) conformal methods need many exchangeable series for a finite-sample guarantee. From a single series only asymptotic or long-run guarantees are available. Joint regions are 1.4–3.7 times wider than per-horizon online intervals in the one benchmark that compares them.
8. Marginal quantiles do not identify any path-functional probability (Perez-Diaz et al., Proposition 2). Nobody has published the quantitative identification bounds for the horizon maximum or time-above-threshold from TSFM marginals. But Chronos-3 (released 4 December 2026, model card and blog only, no paper) now ships an aggregation head that forecasts the sum, maximum or minimum over the horizon directly, with no published calibration evaluation of those outputs (Section 5.10).
9. Decision-theoretic conformal has moved fast: Kiyani et al. (ICML 2025), Wang and Dobriban (ICML 2026), and a sequential version (Wang, Zhou, Dobriban, Nov 2026). All are for finite label sets with one decision per round; none handles a multi-step continuous path.
10. Two late-2026 papers show accuracy and decision value coming apart for TSFMs: best CRPS is not best battery-arbitrage profit (Lipiecki and Weron), and weighted quantile loss and usage success rank systems differently on a third of system pairs (UseCast).

---

## 1. Online / adaptive conformal

### 1.1 Adaptive conformal inference (ACI) [V-abs; venue M]
- **Title:** Adaptive Conformal Inference Under Distribution Shift. **Authors:** Isaac Gibbs, Emmanuel Candès. **Venue:** NeurIPS 2021 [M]. arXiv 2106.00170 (v1 1 Jun 2021, v3 28 Oct 2021). https://arxiv.org/abs/2106.00170
- **Method:** treats the miscoverage level as one online parameter, updated after each outcome by a step proportional to (target minus observed miss). Wraps any point or quantile predictor.
- **Guarantee:** long-run average miscoverage converges to the target for any sequence, at rate of order 1/(step × T) [M]. Nothing per time step, nothing conditional.
- **Limitations:** step size must be chosen; can emit infinite or empty sets; long-run average only.

### 1.2 DtACI [V-abs; venue BIB]
- **Title:** Conformal Inference for Online Prediction with Arbitrary Distribution Shifts. **Authors:** Isaac Gibbs, Emmanuel Candès. JMLR 2024 (per the O²CP reference list). arXiv 2208.08401 (v1 17 Aug 2022, v3 5 Oct 2023). https://arxiv.org/abs/2208.08401
- **Method:** runs several ACI learners with different step sizes and aggregates them online, so the step size adapts to the size and type of shift. Tested on stock volatility and COVID-19 case counts.
- **Limitations:** still long-run guarantees; in the Wang–Zhou–Dobriban decision experiments DtACI was the worst or second-worst method on decision loss (Section 6.5).

### 1.3 Conformal PID control [V-abs; venue M]
- **Title:** Conformal PID Control for Time Series Prediction. **Authors:** Anastasios N. Angelopoulos, Emmanuel J. Candès, Ryan J. Tibshirani. NeurIPS 2023 [M]. arXiv 2307.16895 (31 Jul 2023). https://arxiv.org/abs/2307.16895
- **Method:** quantile tracking (online subgradient descent on the pinball loss of the score threshold) as the P term, an error integrator as the I term, and a "scorecaster" that forecasts the next score as the D term.
- **Headline (abstract):** on 4-week-ahead US COVID-19 death forecasts, improved coverage over the CDC ensemble; also electricity demand, market returns, temperature.
- **Limitations:** long-run coverage; a poor scorecaster adds variance (noted by later work such as AcMCP).

### 1.4 Online conformal with decaying step sizes [V-abs; venue M]
- **Title:** Online conformal prediction with decaying step sizes. **Authors:** Anastasios N. Angelopoulos, Rina Foygel Barber, Stephen Bates. ICML 2024 [M]. arXiv 2402.01139 (v1 2 Feb 2024, v2 28 May 2024). https://arxiv.org/abs/2402.01139
- **Method/guarantee:** step sizes that shrink over time keep the retrospective coverage guarantee for arbitrary sequences and also converge to the population quantile when one exists, so coverage is near target at each time under a stable distribution, not only on average.

### 1.5 Bellman conformal inference (BCI) [V-abs]
- **Title:** Bellman Conformal Inference: Calibrating Prediction Intervals For Time Series. **Authors (arXiv page, v3):** Zitong Yang, Yu Ming Huang, Emmanuel Candès, Lihua Lei. arXiv 2402.05203 (v1 7 Feb 2024, v3 14 Oct 2026). https://arxiv.org/abs/2402.05203
- **Method:** at each step solves a one-dimensional stochastic control problem by dynamic programming, using the forecaster's multi-step-ahead intervals to trade interval length against future coverage debt.
- **Guarantee:** long-run coverage under shift and dependence; near-optimal length "when the raw intervals are roughly calibrated" (abstract).
- **Relevance:** the only classic online method that explicitly consumes multi-step nominal intervals, which is what a TSFM provides.

### 1.6 Strongly adaptive online conformal (SAOCP) [V-abs; venue M]
- **Title:** Improved Online Conformal Prediction via Strongly Adaptive Online Learning. **Authors:** Aadyot Bhatnagar, Huan Wang, Caiming Xiong, Yu Bai. ICML 2023 [M]. arXiv 2302.07869 (15 Feb 2023). https://arxiv.org/abs/2302.07869
- **Method/guarantee:** minimises strongly adaptive regret (worst case over all sub-intervals of each length), near-optimal for all interval lengths, with approximately valid coverage.

### 1.7 EnbPI and SPCI [V-abs]
- **EnbPI.** Chen Xu, Yao Xie. "Conformal prediction interval for dynamic time-series", ICML 2021 long talk (arXiv comments); journal version "Conformal prediction for time series". arXiv 2010.09107. Bootstrap ensembles with leave-one-out residuals; bounds on conditional and marginal coverage gaps that vanish under assumptions on the errors.
- **SPCI.** Chen Xu, Yao Xie. "Sequential Predictive Conformal Inference for Time Series." ICML 2023 [M]. arXiv 2212.03463. Quantile regression on past residuals to predict the next residual quantile; asymptotic conditional coverage.
- **Limitation seen repeatedly in 2026 comparisons:** SPCI under-covers. Delta-coverage −0.110 on an air-quality set and −0.106 on a solar set (Lee, Lee, Xie 2026); largest under-coverage among eight methods (Sabashvili 2026); under-covers at every horizon on two real sets (Wang and Hyndman).

### 1.8 Other established methods [V-abs unless stated]
- **NexCP.** Barber, Candès, Ramdas, Tibshirani. "Conformal prediction beyond exchangeability." Annals of Statistics 2023 [M]. arXiv 2202.13415. Weighted quantiles with a coverage-gap bound in terms of total-variation drift.
- **AgACI.** Zaffran, Dieuleveut, Féron, Goude, Josse. "Adaptive Conformal Predictions for Time Series." ICML 2022 [M]. arXiv 2202.07282. Parameter-free aggregation of ACI learners; day-ahead electricity prices.
- **HopCPT.** Auer, Gauch, Klotz, Hochreiter. "Conformal Prediction for Time Series with Modern Hopfield Networks." NeurIPS 2023. arXiv 2303.12783. Retrieves errors from similar regimes.
- **KOWCPI.** Lee, Xu, Xie. "Kernel-based Optimally Weighted Conformal Time-Series Prediction." ICLR 2025. arXiv 2405.16828.
- **ECI.** Wu, Hu, Bao, Xia, Zou. "Error-quantified Conformal Inference for Time Series." ICLR 2025. arXiv 2502.00818. Smooths the quantile loss so the update reacts to the size of a miss, not only its occurrence.
- **Neural conformal control.** Ruipu Li, Alexander Rodríguez. "Neural Conformal Control for Time Series Forecasting." AAAI 2025 [BIB]. arXiv 2412.18144.

### 1.9 Theory linking online learning and coverage
- **Gradient equilibrium [V-abs].** Angelopoulos, Jordan, Tibshirani. "Gradient Equilibrium in Online Learning: Theory and Applications." arXiv 2501.08330 (v3 18 Feb 2025). Average gradient along the iterates goes to zero; constant-step gradient descent achieves it; quantile calibration and debiasing of black-box predictions are special cases. This is the cleanest statement of "online quantile tracking = online gradient descent on pinball loss".
- **No-regret versus coverage [V-abs].** Ramalingam, Kiyani, Roth. "The Relationship between No-Regret Learning and Online Conformal Prediction." arXiv 2502.10947 (16 Feb 2025). Standard regret bounds imply coverage only in i.i.d. settings; the tight link is between threshold-calibrated coverage and swap regret.
- **Blackwell approachability [V-abs].** Principato, Stoltz. "Adaptive Conformal Inference through the Lens of Blackwell Approachability." arXiv 2510.15824 (v2 15 Jul 2026). Validity plus efficiency, "best of many worlds" from exchangeable to adversarial data.
- **[BIB]** Podkopaev, Xu, Lee. "Adaptive conformal inference by betting." ICML 2024, PMLR 235:40886–40907. Zhang, Bombara, Yang. "Discounted adaptive online learning: Towards better regularization." ICML 2024, PMLR 235:58631–58661. Areces et al. "Online conformal prediction via online optimization." ICML 2025. Liu, Dobriban, Orabona. "Online conformal prediction via universal portfolio algorithms." ICML 2026 (step-size-free update).
- **Optimal online recalibration [V-abs].** Hu, Tian, Yang. "Optimal Recalibration of an Online Predictor." arXiv 2607.19689 (22 Jul 2026). Recalibrates arbitrary "hint" forecasts online while staying close in proper loss; (ε, ε²)-recalibration in about ε⁻³ rounds with a matching lower bound for squared loss; gives calibration and calibeating together.

### 1.10 Successors from 2026
- **BC-ACI [V-abs].** Lade, Sai Krishna J., Kumar. "Bias-Corrected Adaptive Conformal Inference for Multi-Horizon Time Series Forecasting." arXiv 2604.13253 (14 Apr 2026). ACI cannot move the interval centre, so persistent bias makes it widen symmetrically. Adds an online bias estimate with a dead zone. 688 runs: Winkler score −13 to −17 % under mean and compound shift, ratio 1.002 on stationary data. Preprint; ridge/ARIMA bases only.
- **OLCP [V-abs].** Lai, Raskutti. "Online Localized Conformal Prediction." arXiv 2605.05497 (May 2026). Online adaptation plus covariate-dependent localisation; bandwidth chosen by expert aggregation.
- **Nested multi-level sets [V-abs].** Ochoa Rivera, Tewari. "Online Conformal Prediction: Enforcing monotonicity via Online Optimization." arXiv 2605.12668 (12 May 2026). Joint online estimation of several quantile levels with nested sets. Directly relevant when a whole quantile grid is recalibrated online.
- **Corrupted feedback [BIB].** Wang, Zecchin, Simeone. "Online conformal prediction with corrupted feedback." arXiv 2605.20515 (2026).
- **Delayed feedback [V-abs].** El Halabi, Brandt. "Adaptive Conformal Inference Under Delayed Feedback: Coverage Guarantees and a Delay-to-Memory Diagnostic." arXiv 2609.07251 (7 Sep 2026). An h-step-delayed ACI recursion splits into h interleaved ACI sequences, giving a finite-sample long-run bound that depends explicitly on the delay. Introduces a delay-to-memory ratio that predicts performance under AR(1) dependence, less well under GARCH or regime switching.
- **PID-Expert [V-abs].** Liu, Kang, Miao, Wang. "Efficient conformal prediction intervals for time series: Online PID-Expert aggregation." arXiv 2610.02777 (2 Oct 2026). Different PID settings reach the same coverage with different widths; aggregates a set of PID calibrators with weights on width and miscoverage; regret bound and pathwise miscoverage bound.
- **DDCI [V-abs].** Du, Luo, Aickelin. "Dynamic Dual-Feedback Conformal Inference for Time Series Forecasting." NeurIPS 2026 (arXiv comments). arXiv 2610.26987 (19 Oct 2026). Adds the empirical conformal threshold as a second feedback signal to damp over-widening and over-narrowing.
- **RCCP [V].** Jin, Kim, Lee, Lee. "Retrieval-Corrected Conformal Prediction for Time Series." CIKM 2026. arXiv 2608.10553. Retrieves 64 similar contexts, builds asymmetric one-sided residual quantiles, applies one scalar conformal correction. Winkler 4–33 % better than the strongest baseline (ResCP) and 12–58 % better than split conformal over eight settings. LSTM and Transformer bases only, single step; several gaps are within one standard deviation.
- **Deep sequence models for conformal [V, PDF].** See 3.5.
- **Instance-dependent plus temporal [V-abs].** Aviv, Shavit, Goldberger. arXiv 2612.15806 (9 Dec 2026, submitted to ICASSP 2027). Residuals scaled by model-predicted variance plus a rolling calibration window; about 30 % narrower than CQR at target coverage.
- **Software [V-abs].** Wang, Girolimetto. "conformalForecast: An R package for sequential conformal prediction in time series." arXiv 2610.21648 (15 Oct 2026). Multi-step, horizon-specific states, incremental updates; case study on Australian electricity prices.
- **Time-uniform validity [V-abs].** Scharfstein, Kuchibhotla. "Time-uniform conformal and PAC prediction." arXiv 2602.06297 (6 Feb 2026). Coverage valid at data-dependent stopping times.

### 1.11 Dependence theory for split conformal on a single series
- **[V-abs]** Chernozhukov, Wüthrich, Zhu. "Exact and Robust Conformal Inference Methods for Predictive Machine Learning With Dependent Data." COLT 2018, PMLR 75:732–749. arXiv 1802.06300. Block permutations; exact under exchangeability, approximately valid under mixing.
- **[V-abs]** Oliveira, Orenstein, Ramos, Romano. "Split Conformal Prediction and Non-Exchangeable Data." JMLR 25(225), 2024. arXiv 2203.15885. Split conformal stays valid for many dependent processes up to a small coverage penalty; competitive with specialised methods.

---

## 2. Multi-step and joint coverage over a horizon

### 2.1 CF-RNN [V]
- **Title:** Conformal Time-series Forecasting. **Authors:** Kamile Stankeviciute, Ahmed M. Alaa, Mihaela van der Schaar. NeurIPS 2021 (vol. 34). https://proceedings.neurips.cc/paper/2021/hash/312f1ba2a72318edaaa995a67835fad5-Abstract.html
- **Method:** inductive conformal per horizon step with a Bonferroni split of the error budget across the H steps; any multi-horizon predictor.
- **Guarantee:** finite-sample joint coverage, but exchangeability is across independent series, not within one series.
- **Limitations (from later papers):** over-covers and is wide. 95–99 % at a 90 % target in JANET's and CopulaCPTS's tables.

### 2.2 Copula conformal (CopulaCPTS) [V]
- **Title:** Copula Conformal Prediction for Multi-step Time Series Forecasting. **Authors:** Sophia Sun, Rose Yu. ICLR 2024. arXiv 2212.03281 (v4 18 Mar 2024). https://arxiv.org/abs/2212.03281
- **Method:** two calibration halves. The first gives per-step conformal CDFs of the scores; the second gives an empirical copula of the per-step levels; the per-step levels are then chosen to minimise total size subject to joint level 1 − α.
- **Guarantee:** finite-sample joint coverage when whole series are i.i.d. or exchangeable. No whole-horizon guarantee for a single long series (listed by the authors as future work).
- **Headline (90 % target, area against CF-RNN):** particle σ=.01 91.3 %/1.08 against 97.3 %/1.97; drone 90.0 %/17.12 against 91.6 %/32.18; COVID 90.5 %/408.6 against 95.4 %/610.2; Argoverse 90.2 %/126.8 against 98.8 %/396.9. Area reductions of roughly 9–68 %, part of which is CF-RNN's over-coverage.
- **Limitations:** needs abundant calibration series (one of three COVID trials invalid with 100); the proof is for the empirical copula only; the search uses a relaxed optimiser, so the constraint is checked empirically.

### 2.3 JANET [V]
- **Title:** JANET: Joint Adaptive predictioN-region Estimation for Time-series. **Authors:** Eshant English, Eliot Wong-Toi, Matteo Fontana, Stephan Mandt, Padhraic Smyth, Christoph Lippert. Accepted to the ECML journal track of Machine Learning (arXiv comments). arXiv 2407.06390 (v2 29 May 2025). https://arxiv.org/abs/2407.06390
- **Method:** score is the K-th largest scaled absolute residual over the H steps; the region is a rectangle of per-step intervals. Controls K-familywise error (at least K of H steps outside), so K>1 buys tighter regions.
- **Guarantee:** exact finite-sample for exchangeable independent series; approximate for a single series under mixing, via non-overlapping block permutations (Chernozhukov et al.).
- **Headline:** quarterly GDP, H=4, 80 % target: Bonferroni 83 %, Scheffé 63 %, bootstrap joint region 78–80 % at about 13 times the compute, JANET 78–81 %. COVID, 90 % target: CF-RNN 92.5 %/width 921, CopulaCPTS 85.0 %/655, CAFHT 92.5 %/742, JANET 88.75 %/682; with K=3 width falls to 468 at 91.25 %.
- **Limitations:** some settings under-cover (85.8 % at 90 %); single-series experiments use ARIMA only; no foundation models in the main text.

### 2.4 Conformal bands for functional data [V-abs]
- Diquigiovanni, Fontana, Vantini. "The Importance of Being a Band: Finite-Sample Exact Distribution-Free Prediction Sets for Functional Data." arXiv 2102.06746 (2021). Sup-norm-type nonconformity measures with a modulation function give exact finite-sample simultaneous bands.
- Diquigiovanni, Fontana, Vantini. "Conformal Prediction Bands for Multivariate Functional Data." arXiv 2106.01792 (3 Jun 2021); Journal of Multivariate Analysis 2022 [M]. Closed-form simultaneous bands around any regression estimator.
- **Relevance:** a 48-step daily profile is a discretised function. These bands are exact only when whole curves (days) are exchangeable.

### 2.5 Trajectory regions for planning and verification [V-abs]
- **Lindemann, Cleaveland, Shim, Pappas.** "Safe Planning in Dynamic Environments using Conformal Prediction." IEEE RA-L 2023 [M]. arXiv 2210.10254. Per-step conformal regions with a union bound, fed to model predictive control.
- **Cleaveland, Lee, Pappas, Lindemann.** "Conformal Prediction Regions for Time Series using Linear Complementarity Programming." AAAI 2024 [M]. arXiv 2304.01075. States that union-bounding (each step at 1 − δ/T) is overly conservative; instead learns a weighted maximum of per-step errors as one score, with the weights optimised on a separate set.
- **Zhou, Lindemann, Sesia.** "Conformalized Adaptive Forecasting of Heterogeneous Trajectories" (CAFHT). ICML 2024 [M]. arXiv 2402.09623. Bands that cover the whole path of a new trajectory, combining online conformal within a trajectory and split conformal across trajectories; finite-sample simultaneous coverage across trajectories.
- **Lindemann, Qin, Deshmukh, Pappas.** "Conformal Prediction for STL Runtime Verification." ICCPS 2023 [M]. arXiv 2211.01539. Two routes to a guarantee for a path functional (the robustness of a temporal-logic specification): the **direct** route conformalises the scalar functional itself; the **indirect** route builds state regions first and propagates them. This is the clearest precedent for "guarantee for a path functional".
- **Dietterich, Hostetler.** "Conformal Prediction Intervals for Markov Decision Process Trajectories." arXiv 2206.04860 (2022). Quantile regression plus conformal correction so the whole trajectory lies in the band with probability 1 − δ.
- **Survey.** Lindemann, Zhao, Yu, Pappas, Deshmukh. "Formal Verification and Control with Conformal Prediction." arXiv 2409.00536 (v3 15 Aug 2025).
- **Wang, Ning.** "Conformal Prediction in The Loop: A Feedback-Based Uncertainty Model for Trajectory Optimization." NeurIPS 2025. arXiv 2510.16376. Realised trajectories update the allowable risk and re-allocate it over future steps; coverage preserved.

### 2.6 Multi-step online methods (per-horizon guarantees)
- **Szabadváry [V-abs].** "Adaptive Conformal Inference for Multi-Step Ahead Time-Series Forecasting Online." COPA 2024, PMLR 230:250–263. arXiv 2409.14792. ACI per step with step-specific targets and learning rates; guarantee per step and for the overall error rate without exchangeability.
- **AcMCP [V].** Xiaoqian Wang, Rob J Hyndman. "Online conformal inference for multi-step time series forecasting." arXiv 2410.13115 (v1 17 Oct 2024, v3 5 Nov 2026). https://arxiv.org/abs/2410.13115
  - **Structural result:** the h-step error is approximately a moving average of order h−1 in future innovations and approximately linear in the shorter-horizon errors from the same origin (exact for linear autoregressions).
  - **Method:** per horizon, quantile tracking plus integrator plus a scorecaster built from those two representations; lower and upper tails calibrated separately at α/2 each; delayed feedback handled.
  - **Guarantee:** for each fixed h, long-run coverage at least 1 − α minus a term of order (g(T−h)+h)/(T−h). The paper states it does **not** give simultaneous coverage across horizons, conditional coverage at an origin, or coverage in every local window.
  - **Headline:** on daily electricity demand (H=7), 18.9 % narrower than the PID variant at h=3 and 22.3 % at h=7; plain multi-step split, weighted and adaptive conformal under-cover after a level shift. A learning rate tuned after the fact makes plain ACI comparable.
  - **Limitations:** coverage and width only, no proper score; explicit warning against using the intervals for reserve setting.
- **O²CP [V].** Ruipu Li, Daniel Menacho, Alexander Rodríguez. "Optimization-based Online Conformal Prediction for Multi-step Forecasting." arXiv 2508.13362 (v1 18 Aug 2025, v3 7 Aug 2026). https://arxiv.org/abs/2508.13362
  - **Method:** shows ACI, DtACI, conformal PID and BCI share one coverage-state update; builds an admissible set around each method's control value such that any selection keeps long-run coverage; then optimises across horizons inside those sets using a kernel estimate of the joint distribution of per-horizon PIT values.
  - **Guarantee:** per-horizon long-run marginal coverage. No joint claim.
  - **Headline:** strongly adaptive regret reduced 4–27 % over the base methods across five datasets; width changes from −16 % to +2 %. Joint-coverage baselines are much wider: CF-RNN and CopulaCPTS widths are 1.4–3.7 times the best O²CP width (flu hospitalisations 36,891 and 29,315 against 9,906; electricity 0.476 and 0.366 against 0.236).
  - **Diagnostic:** uncalibrated Gaussian base forecasts at 90 % nominal cover 69.8 % and 61.1 %.
  - **Limitations:** no foundation models; freezing the online update gives similar scalar metrics in the ablation.
- **DSCP [V-abs].** Yu, Cao, Wang, Yang, Deng, Hu, Luo, Zhou. "Dual-Splitting Conformal Prediction for Multi-Step Time Series Forecasting." Applied Soft Computing 184 (Dec 2025) 113825. arXiv 2503.21251. Winkler improvement up to 23.59 % over prior conformal variants.
- **TRACK [V].** Siyuan He, Yuhong Yang. "Conformal Prediction for Multi-Step Forecasting: Conditional Coverage and Sharp Score Calibration Rates." arXiv 2611.12004 (9 Nov 2026). https://arxiv.org/abs/2611.12004
  - **Method:** kernel-weighted residual quantiles from a single stationary series; the joint version (TRACK-J) averages normalised squared errors over the H steps into one score, giving a joint region for the path.
  - **Theory:** under stationarity and polynomial β-mixing, conditional coverage error is of order n^(−ζ/(2ζ+d)) + sqrt(D/n), where D is the span of the score window and grows linearly in H; a matching minimax lower bound. So long horizons cost effective sample size at a square-root rate, and conditioning costs the usual nonparametric rate in the covariate dimension d.
  - **Limitations:** asymptotic rates, unspecified constants, stationarity; experiments (wind, bike sharing) not read in this session.
- **Path-ACI — UNVERIFIED paper.** Only the Zenodo reproducibility record was opened: Idriss Dagal, "Reproducibility Package for Path-Adaptive Conformal Inference for Neural Multi-Step Forecasting Under Distribution Drift and Delayed Feedback", DOI 10.5281/zenodo.24801155 (3 Dec 2026). One adaptive threshold on the horizon-normalised maximum error; claims a long-run bound on path miscoverage. Reported: median simultaneous path coverage 89.2 % (IQR 87.8–90.6 %) on ten US series; Bonferroni-adaptive calibration gives infinite bands at 37 % of origins. The article itself, its venue and its horizon lengths were not found.

### 2.7 Aggregates and benchmarks
- **SA-MSCP [V-abs].** Andro Sabashvili. "Simulation-Augmented Multi-Step Split Conformal Prediction for Aggregated Forecasts." ICML 2026 workshop "Forecasting as a New Frontier of Intelligence". arXiv 2606.16356 (15 Jun 2026). Intervals for annual totals and growth rates from block-bootstrapped residual paths; better empirical coverage than a simulated-path baseline. One of the few papers aimed at a path functional (the sum).
- **Benchmark [V].** Andro Sabashvili. "Conformal Prediction Algorithms for Time Series Forecasting: Methods and Benchmarking." arXiv 2601.18509 (v2 30 Jan 2026). AutoARIMA base, more than 3,000 monthly sales series, H=12, 90 % target. Multi-step split conformal, a parametric interval, ACI, a global method and AcMCP reach coverage; Nixtla's conformal, EnbPI and SPCI do not. Multi-step split conformal has the best Winkler score; ACI is last of the top three. Numbers are only in figures. Single dataset, single base model.

### 2.8 What marginal quantiles cannot say
- **Perez-Diaz, Loach, Toutoungi, Middleton [V].** "Foundation Model Forecasts: Form and Function." arXiv 2510.19345 (22 Oct 2025). https://arxiv.org/abs/2510.19345
  - **Proposition 2:** for h ≥ 2 and continuous marginals there exist distinct joint distributions with those marginals that assign different probabilities to a path-dependent event (sum, maximum, threshold crossing). Proof by Sklar's theorem, comparing the comonotonic and independence copulas.
  - **No quantitative bounds are derived.** The Fréchet–Hoeffding bounds are invoked only qualitatively.
  - Maps six tasks to the minimal forecast type. Pathwise bands, event probabilities, threshold crossing and persistence, and window aggregates all need joint paths. States that conformal methods give coverage bands, not calibrated event probabilities, and that an independence copula underestimates persistence.
  - No experiments.
- **Baron, Oreshkin, Ma, Zhang, Torkkola, Mahoney, Wilson, Konstantinova [V].** "Efficiently Generating Correlated Sample Paths from Multi-step Time Series Foundation Models." NeurIPS 2025 workshop oral (per search listing). arXiv 2510.02224 (2 Oct 2025). Gaussian copula with an AR(1)-type correlation taken from the context autocorrelation, applied to the per-horizon quantiles of TimesFM, Chronos-Bolt Tiny, TiRex. Comparable or better variogram score than autoregressive sampling, 3.7 to 100 times faster. **Does not evaluate any path functional** (no sums, no maxima) and no calibration of such functionals.
- **UseCast (Section 5.8)** rebuilds paths from quantiles with a Schaake-shuffle wrapper and scores threshold events; it reports the wrapper beats the sample-path models' own paths on a realism check (39–52 % of tasks against 13–31 %).
- **Chronos-3 (Section 5.10)** forecasts the horizon sum, maximum and minimum with a dedicated aggregation head, sidestepping the identification problem for those three functionals by training on them. No calibration results published.

### 2.9 Theory box — what coverage is possible for path functionals

Statements here are standard results or direct consequences of the sources above; the bounds in point 1 are textbook [M].

1. **Marginals bound, but do not identify, the horizon maximum.** With p_h = P(Y_h > c), every joint distribution with the given marginals has max_h p_h ≤ P(max_h Y_h > c) ≤ min(1, Σ_h p_h). The lower bound is attained by the comonotone coupling (the exceedance events are then nested); the upper bound by a coupling that makes the exceedance events mutually exclusive. For 48 steps the interval is typically very wide. No paper found reports these bounds for TSFM quantiles.
2. **Any scalar path functional can be conformalised directly.** g(Y_1..Y_H) is a scalar response. Split conformal over forecast origins gives finite-sample marginal coverage if origins are exchangeable, approximate coverage under mixing (Chernozhukov et al.; Oliveira et al.), and long-run coverage for arbitrary sequences with an online update (ACI family), with feedback delayed by H steps (El Halabi and Brandt). This is the "direct method" of Lindemann et al.
3. **Bands imply functionals, at a price.** A simultaneous band over the horizon implies an interval for any monotone functional (maximum, time above threshold). Finite-sample simultaneous bands require exchangeable whole paths (CF-RNN, CopulaCPTS, JANET multi-series, CAFHT, functional bands). From one series the guarantee is asymptotic (JANET single-series, TRACK-J) or long-run (Path-ACI, unverified).
4. **Conditional coverage is impossible distribution-free.** Barber, Candès, Ramdas, Tibshirani, "The limits of distribution-free conditional predictive inference", arXiv 1903.04684 [V-abs]; Vovk, "Conditional validity of inductive conformal predictors", ACML 2012, arXiv 1209.2673 [V-abs]. Achievable relaxations: group-conditional or shift-class coverage (Gibbs, Cherian, Candès, "Conformal Prediction With Conditional Guarantees", JRSS-B 2025 [BIB], arXiv 2305.12616 [V-abs]); asymptotic conditional coverage under smoothness and mixing (TRACK, KOWCPI, SPCI).
5. **Online guarantees are averages.** Long-run coverage does not protect a given window; Wang and Hyndman say so explicitly, and Cho and Matteson show ACI and quantile tracking have worse 100-step rolling coverage error than native TSFM intervals.

---

## 3. Conformal prediction and recalibration applied to TSFMs

### 3.1 Achour et al. — split conformal around TSFM point forecasts [V]
- **Title:** Foundation models for time series forecasting: Application in conformal prediction. **Authors:** Sami Achour, Yassine Bouher, Duong Nguyen, Nicolas Chesneau. arXiv 2507.08858 (9 Jul 2025), preprint. https://arxiv.org/abs/2507.08858
- **Method:** split conformal with absolute residuals at a 90 % target on point forecasts from Lag-Llama, Chronos (T5 small), TimesFM 1.0, Chronos-Bolt, TimesFM 2.0, against naive, a statistical ensemble and LightGBM. ERCOT hourly, NN5 daily and weekly, M3 monthly.
- **Headline:** with 2,232 hourly points, Chronos-Bolt reaches 91.3 % coverage at scaled width 0.312 (LightGBM 80/20: 89.0 % at 0.428). The argument is that zero-shot models leave more data for calibration.
- **Negative result inside the paper:** with 8,760 points, TSFM coverage falls below target — Chronos 81.7 %, Chronos-Bolt 83.8 %, TimesFM 2.0 83.2 %, TimesFM 87.4 % at the medium horizon. The authors attribute this to violated exchangeability. On M3 monthly every TSFM interval is wider than naive (scaled width above 1) even with MASE below 1.
- **Limitations:** the models' **native quantiles are never used or compared**; split conformal only; four datasets; 20 windows on ERCOT.

### 3.2 Cho and Matteson — VCPI [V]
- **Title:** Volatility-Corrected Prediction Intervals: Locally Adaptive Uncertainty Quantification for Probabilistic Time-Series Forecasting. **Authors:** Jason B. Cho, David S. Matteson. arXiv 2610.31621 (22 Oct 2026), preprint. https://arxiv.org/abs/2610.31621
- **Method:** fits a Gaussian scale to each forecast's deciles, models standardised residuals with a GARCH-family model on a 256-point window, multiplies the interval by the forecast volatility ratio. Theory covers only the first step after an upward volatility jump (closer to oracle width than quantile tracking); not a coverage guarantee.
- **Setup:** Chronos, Moirai (Moirai 2), TimesFM (2.5); bike rentals, river flow, NYISO electricity demand, NO2; horizons 1–16; 80 % nominal; context 256. Baselines ACI, quantile tracking (QT), EnbPI, SPCI.
- **Native TSFM intervals (marginal coverage / median width, 80 % nominal):**
  - Electricity demand, horizons 1–4: Chronos 0.762 / 56,320; Moirai 0.779 / 59,617; TimesFM 0.721 / 49,137. Horizons 9–16: 0.771, 0.792, 0.664.
  - River flow, 9–16: 0.704, 0.684, 0.781. Bike, 9–16: 0.819, 0.809, 0.803. NO2, 9–16: Chronos 0.833.
  - So both directions occur; under-coverage dominates on demand and river flow.
- **Online conformal on top (electricity, 1–4):** ACI gives 0.795 / 76,405 for Chronos (+36 % width), 0.802 / 76,552 for Moirai (+28 %), 0.789 / 73,913 for TimesFM (+50 %). QT is similar (+22 to +46 %). Where native over-covers slightly (bike, 9–16, Chronos 0.819), ACI returns to 0.803 with about 10 % less width.
- **Local stability (rolling 100-step root-mean-square coverage error, RMSCE):** electricity 1–4, Chronos: native 0.080, ACI 0.154, QT 0.119, EnbPI 0.159, SPCI 0.133, VCPI 0.057. River 9–16, Chronos: native 0.147, ACI 0.210, QT 0.188, EnbPI 0.263, SPCI 0.272, VCPI 0.116. In nearly every cell read, the conformal wrappers are **less** locally stable than the native TSFM interval.
- **Learning-rate sensitivity:** larger ACI/QT rates lower RMSCE (bike: 0.105 to 0.093 for ACI) and widen intervals.
- **Limitations:** the correction fades beyond 4–8 steps because GARCH forecasts mean-revert; parametric; lower and upper tails not separated; how exactly the conformal baselines wrap the TSFM (median plus residual, or native interval) is in an appendix not read here.

### 3.3 Decker and Tresp — recalibration of 14 TSFMs [V]
- Full entry in 5.2. Recalibration part: isotonic, Platt, histogram-binning and KDE recalibration maps fitted on the earliest 20 % of windows.
- **Effect of isotonic recalibration, averaged over models:** pooled coverage error −37 %, horizon-wise −19 %, conditional −15 %; the horizon gap **rises** 24 %; the conditioning gap is unchanged.
- **By model (pooled error):** Chronos-T5-Base −62 %, Sundial-Base −58 %, TimesFM-2.5 −51 %, Moirai-Base −13 %, Chronos-Bolt-Base −12 %. Moirai-Large horizon-wise error −0.52 % (Platt: +0.95 %).
- **Protocol effect:** with random instead of chronological calibration windows the pooled gain is 67 % instead of 37 %.
- **Tails:** fitting isotonic maps on 0.1–0.9 only makes the 0.01 and 0.99 levels worse (0.077 to 0.103, 0.053 to 0.106); Platt scaling extrapolates and roughly halves them.
- **Not reported:** CRPS, weighted quantile loss, interval width after recalibration; no conformal methods; no horizon-conditional recalibration (named as future work).

### 3.4 Kontogeorgis — conformal against native TSFM quantiles [V, grey literature]
- **Title:** Conformalized Zero-Shot Forecasting. **Author:** Nikolaos Kontogeorgis. Unreviewed, undated manuscript; LaTeX source read at https://github.com/NikosKont/timecp (folder `paper/`). No institution or date in the source. Treat as grey literature.
- **Setup:** Chronos-2, TimesFM-2.5, TiRex, FlowState; fev-bench mini; 80 % nominal; split conformal, ACI, DtACI, weighted conformal, AcMCP with several scores computed from the native quantiles.
- **Native 80 % coverage (task-weighted):** Chronos-2 0.746, TimesFM 0.766, TiRex 0.783, FlowState 0.605.
- **Best conformal variants (coverage / width relative to native / Winkler relative to native):** Chronos-2 split 0.821 / 1.19 / 1.011, DtACI 0.840 / 1.27 / 1.028; TimesFM 0.831 / 1.21 / 1.016; TiRex 0.839 / 1.17 / 1.010; FlowState 0.709 / 1.27 / 0.958.
- **Reading:** coverage is repaired, intervals widen 17–28 %, and the interval score is 1–3 % **worse** than native for the three strong models; only the weakest model gains (about 4 %). Static split conformal matches or beats adaptive methods. Some combinations fail outright (AcMCP with a CQR score: TiRex width 3.6 times native; ACI with an IQR-scaled score: astronomically wide).
- **Limitations:** nine of 398 configurations shown; 5–20 test windows per task; no uncertainty estimates; no weighted quantile loss; internal inconsistencies noted by the reader.

### 3.5 Lee, Lee, Xie — Chronos-2 as a base predictor [V, PDF]
- **Title:** Conformal Prediction for Time Series with Deep Sequence Models. **Authors:** Junghwan Lee, Jonghyeok Lee, Yao Xie. arXiv 2610.02357 (1 Oct 2026), preprint. https://arxiv.org/abs/2610.02357
- **Method:** three ways to use a sequence encoder on the calibration stream — quantile-regression heads, a quantile-function head, and representation-based localisation — each with asymptotic conditional coverage.
- **TSFM use:** Chronos-2 zero-shot, window 100, **median only** ("we use the median prediction"); native quantiles not used. One-step-ahead only. Zero-shot Chronos-2 without features is the weakest base here (MAE 39.7 against 17.2 for an LSTM on the air-quality set).
- **Headline (90 % target, Chronos base, Winkler):** air: split conformal 315.6, NexCP 286.0, quantile-head method 125.5, localised method 160.7. Solar: 270.4 against 82.4. So learned, context-dependent calibration cuts the Winkler score by more than half when the base is weak and split conformal is the comparison.
- **Limitations:** single step; three datasets; the quantile-function variant under-covers by 6–14 points.

### 3.6 Liang et al. — δ-Adapter [V]
- **Title:** The Forecast After the Forecast: A Post-Processing Shift in Time Series. **Authors:** Daojun Liang, Qi Li, Yinglong Wang, Jing Chen, Hu Zhang, Xiaoxiao Cui, Qizheng Wang, Shuo Li. ICLR 2026 (proceedings listing). arXiv 2601.20280 (28 Jan 2026).
- **Uncertainty parts:** a quantile calibrator (bounded offsets from the frozen point forecast, pinball loss plus a coverage or PIT regulariser, no guarantee) and a conformal calibrator (learned residual scale, then a split-conformal constant; marginal guarantee under exchangeability). Backbones in the paper include Sundial-S and TTM-R2.
- **Numbers:** none in the text read; coverage comparisons against CQR, EnbPI, SPCI are shown only as a figure.

### 3.7 Martinez Gil et al. — conformal anomaly detection on TSFM forecasts [V, proceedings page]
- **Title:** Adaptive Conformal Anomaly Detection with Time Series Foundation Models for Signal Monitoring. **Authors:** Natalia Martinez Gil, Fearghal O'Donncha, Wesley Gifford, Nianjun Zhou, Dhaval Patel, Roman Vaculin. ICLR 2026 poster. https://www.iclr.cc/virtual/2026/poster/10011253
- Weighted-quantile conformal bounds on TSFM predictions with weights learned from past predictions; anomaly score readable as a false-alarm rate. No numbers on the page.

### 3.8 Faghih Niresi, Cicirello, Fink — a tabular foundation model as the calibrator [V]
- **Title (v2):** In-Context Residual Calibration for Uncertainty Quantification of Energy Time Series over Graphs. TMLR (arXiv comments). arXiv 2606.31804 (v1 30 Jun 2026, v2 7 Oct 2026).
- **Method (STOIC):** residuals of a graph forecaster are tabularised (lags, rolling statistics, neighbour summaries) and TabPFN predicts the α/2 and 1 − α/2 residual quantiles in context. The authors call it conformal-inspired; no finite-sample guarantee; the optional split-conformal correction was not run.
- **Headline (90 % target, one day ahead, five energy datasets):** lowest Winkler score on all five (Portuguese electricity load 1674.85 against 1783.94–1929.06 for split conformal, ACI, SPCI and two spatial methods).
- **Limitations:** high-load coverage 84.8 % and 77.2 %, high-volatility coverage 44.6 % and 38.9 % at a 90 % target; single horizon.

### 3.9 Other TSFM-related items
- **Lipiecki and Weron (Section 6.9) [V]:** conformal prediction with a one-year rolling window is used to make the tabular model Mitra and the LEAR benchmark probabilistic. Mitra+CP has CRPS 12.08 / 11.33 / 9.66 against Chronos-2's native 11.80 / 10.74 / 9.46 and TabPFN-3's native 9.15 / 9.61 / 8.15 (Germany / Poland / Spain). A conformalised point model does not beat models with native distributions.
- **Xie et al. [V].** "A Survey of Post-Training in Time Series Foundation Models." arXiv 2607.20002 (v4 8 Nov 2026). Section 7.2 lists only two TSFM-specific calibration works (Achour et al.; the ICLR 2026 anomaly paper) and states that temporal conformal, bias-corrected ACI and JANET have **not** been evaluated on TSFMs. Open problems named: coverage under multi-horizon error correlation, calibration-data efficiency, stale calibration after test-time adaptation.
- **Software (not peer reviewed) [V].** TimeCopilot `foundationforecast` pull requests 83 and 102 (the latter merged 19 Nov 2026) add cross-validation conformal intervals and a PID method around TSFM point forecasts. In the first small hold-out table the conformal wrapper on Chronos-2 covers less than Chronos-2's native quantiles (80 %: 0.719 against 0.729; 90 %: 0.815 against 0.865). Under a synthetic 2.5-fold error shift PID covers 0.657 / 0.835 against 0.491 / 0.697 for 20-window split conformal at 80 / 95 %. Chronos-Bolt's native grid stops at 0.1–0.9, so its "95 %" interval equals its 80 % interval.
- **TimeGPT-1 [V-abs for bibliographic data; conformal claim M].** Garza, Challu, Mergenthaler-Canseco. arXiv 2310.03589. From memory, its intervals come from conformal prediction on historical errors; the abstract page does not say so. In the Sabashvili benchmark "Nixtla-CP" did not reach 90 % coverage.

---

## 4. Recalibration of probabilistic forecasters, and negative evidence

### 4.1 Core methods
- **Quantile recalibration [V-abs].** Kuleshov, Fenner, Ermon. "Accurate Uncertainties for Deep Learning Using Calibrated Regression." ICML 2018. arXiv 1807.00263. Learns a monotone map from predicted to empirical CDF levels on held-out data; calibrated in the limit of enough data. Marginal (probabilistic) calibration only.
- **Calibration then sharpness [BIB].** Gneiting, Balabdaoui, Raftery. "Probabilistic forecasts, calibration and sharpness." JRSS-B 69(2):243–268, 2007. The paradigm "maximise sharpness subject to calibration". Kuleshov, Deshpande. "Calibrated and sharp uncertainties in deep learning via density estimation." ICML 2022, pp. 11683–11693 [BIB].
- **Isotonic distributional regression [V-abs].** Henzi, Ziegel, Gneiting. "Isotonic Distributional Regression." JRSS-B 2021, DOI 10.1111/rssb.12450. arXiv 1909.03725. Nonparametric conditional distributions under an order constraint; calibrated in-sample, optimal for a broad class of losses.
- **Quantile regression averaging [M].** Nowotarski, Weron. "Computing electricity spot price prediction intervals using quantile regression and forecast averaging." Computational Statistics 30(3), 2015, DOI 10.1007/s00180-014-0523-0. The DOI resolves to Springer; the page could not be opened.
- **Conformalised quantile regression [V-abs].** Romano, Patterson, Candès. "Conformalized Quantile Regression." NeurIPS 2019 [M]. arXiv 1905.03222.
- **Beyond pinball loss [V-abs].** Chung, Neiswanger, Char, Schneider. "Beyond Pinball Loss: Quantile Methods for Calibrated Uncertainty Quantification." NeurIPS 2021. arXiv 2011.09588. Pinball loss alone often fails to give calibrated quantiles; proposes losses with an explicit calibration–sharpness trade-off.
- **Distribution calibration [BIB].** Song, Diethe, Kull, Flach. "Distribution calibration for regression." ICML 2019.
- **Conditional calibration and score decompositions.** Gneiting, Resin. "Regression diagnostics meets forecast evaluation: conditional calibration, reliability diagrams, and coefficient of determination." Electronic Journal of Statistics 17(2):3226–3286, 2023 [BIB]. Arnold, Walz, Ziegel, Gneiting. "Decompositions of the mean continuous ranked probability score." arXiv 2311.14122 (23 Nov 2023) [V-abs]; Electronic Journal of Statistics 2024 [M]. Mean CRPS = miscalibration − discrimination + uncertainty, all terms non-negative (abstract). From memory, not re-verified: the miscalibration term is the score reduction achieved by isotonic recalibration of the forecasts.
  - **Possible consequence, my inference rather than a claim quoted from these papers:** because the isotonic fit is the best order-preserving recalibration in-sample, the score that an order-preserving post-hoc recalibration can recover is bounded by the miscalibration component. If that component is a small share of the pinball loss, recalibration cannot change the ranking of models or the decision value much. The exact class of recalibration maps covered (per-level maps of the quantile value, maps of the probability level, per-horizon maps) needs to be checked against the papers before this is stated as a theorem.

### 4.2 Negative or mixed evidence (the honest ledger)

| Source | Setting | What recalibration / conformal did | What it did not do |
|---|---|---|---|
| Dheur and Ben Taieb, ICML 2023 [V, PDF] | 57 tabular regression sets, neural nets | Post-hoc recalibration and CQR give significantly better calibration error than regularisation | Post-hoc methods have **higher CRPS** than regularisation (except for the quantile base model); a linear recalibration map significantly increases NLL |
| Decker and Tresp, NeurIPS 2026 [V] | 14 TSFMs, 42 GIFT-Eval configurations | Pooled coverage error −37 % | Horizon-wise −19 %, conditional −15 %, horizon gap +24 %; good models gain 0–13 %; improvement in only 62 % of model–dataset pairs |
| Cho and Matteson, Oct 2026 [V] | 3 TSFMs, 4 datasets, online conformal | Marginal coverage to 0.79–0.80 | +22 to +50 % width on demand data; local coverage error worse than native |
| Kontogeorgis, undated manuscript [V, grey] | 4 TSFMs, fev-bench mini | Coverage 0.75–0.78 to 0.82–0.86 | Width +17–28 %; Winkler 1–3 % worse for Chronos-2, TimesFM-2.5, TiRex |
| Agrawal and O'Sullivan, 2026 [V] | GB day-ahead prices, quantile LSTM, asymmetric CQR | 90 % coverage 0.895 to 0.900; tails balanced (5.8 / 4.7 % to 4.8 / 5.2 %) | Winkler 51.2 to 51.7 (90 %), 39.5 to 39.8 (80 %); coverage above 200 GBP/MWh only 0.12 to 0.19. Model combination did what recalibration could not: CRPS 5.59 to 5.14, Winkler 51.2 to 44.1, spike coverage 0.65 at equal width |
| Aich, Aich, Jain, v7 Sep 2026 [V-abs] | 13 financial series, rolling conformal at 95 % | Coverage near target (95.23 % S&P 500) | In 42 of 52 interval-score comparisons, volatility models beat the conformal method; 10 ties |
| Sabashvili, Jan 2026 [V] | 3,000+ monthly series, AutoARIMA | Simple multi-step split conformal reaches 90 % | ACI, AcMCP no better; EnbPI, SPCI, Nixtla's conformal miss coverage |
| Achour et al., 2025 [V] | TSFM point forecasts, split conformal | Fine with short calibration | Coverage 82–87 % with a one-year calibration set |
| Wang and Hyndman, v3 Nov 2026 [V] | Multi-step online | Per-horizon long-run coverage | No simultaneous, conditional or local guarantee; tuned ACI comparable |
| Li, Menacho, Rodríguez, v3 Aug 2026 [V] | Multi-step, joint baselines | — | Joint-coverage regions 1.4–3.7 times wider |
| Cheng et al., Energies 2026 [V] | PV–battery–EV scheduling with ACI bounds | Event-period coverage 91.2 to 95.0 % | Event-period width +19 %; total cost **+1.19 %** against point-forecast control (buys 31 % less low-state-of-charge time) |
| Adler et al., ICLR 2026 [V] | 5 TSFMs, 6 datasets | — | TSFMs already near-calibrated on pooled metrics (PCE 0.01–0.05), leaving little for recalibration to fix |

Details of the three most informative entries:

- **Dheur and Ben Taieb.** "A Large-Scale Study of Probabilistic Calibration in Neural Network Regression." Victor Dheur, Souhaib Ben Taieb. ICML 2023, pp. 7813–7836. arXiv 2306.02738. Also shows quantile recalibration is a special case of conformal prediction. Tabular regression, not time series.
- **Agrawal and O'Sullivan.** "Tail reliability in probabilistic electricity price forecasts: comparing model combination and conformal prediction in the GB day-ahead market." Anirudh Agrawal, Aidan O'Sullivan. arXiv 2611.03661 (submission history reads 22 Sep 2026; the identifier is from November, consistent with a moderation hold). Test year 2025, 8,759 hours. Rolling 60-day asymmetric CQR, one lower and one upper correction pooled over hours. The authors' conclusion: recalibration and combination fix different failures and are not substitutes. Spike evidence rests on 52 hours; no CRPS after recalibration.
- **Aich, Aich, Jain.** "Temporal Conformal Prediction (TCP): Rolling Calibration for Financial Risk Forecasting." arXiv 2507.05470 (v1 7 Jul 2025, v7 20 Sep 2026). The tests are not corrected for multiplicity.

### 4.3 Post-processing in electricity price forecasting (where gains are real)
- **Lipiecki, Uniejewski, Weron [V-abs].** "Postprocessing of point predictions for probabilistic forecasting of day-ahead electricity prices: The benefits of using isotonic distributional regression." Energy Economics (2024) 107934, DOI 10.1016/j.eneco.2024.107934. arXiv 2404.02270. QRA, conformal prediction and IDR on point forecasts; the combination of the three beats distributional neural networks over two 4.5-year tests. Starting point is a **point** forecaster.
- **Kath, Ziel [V-abs].** "Conformal Prediction Interval Estimations with an Application to Day-Ahead and Intraday Power Markets." International Journal of Forecasting, DOI 10.1016/j.ijforecast.2020.09.006. arXiv 1905.07886.
- **Dutot, Zaffran, Féron, Goude [V-abs].** "Adaptive probabilistic forecasting of French electricity spot prices." arXiv 2405.15359 (24 May 2024). On 2020–2021 French prices, state-of-the-art probabilistic models behave very differently and "none of them is reliable"; an online sequential split conformal step per horizon plus online aggregation is the recommended pipeline. No numbers in the abstract.
- **O'Connor, Bahloul, Rossi, Prestwich, Visentin [V-abs].** "Conformal Prediction for Electricity Price Forecasting in the Day-Ahead and Real-Time Balancing Market." arXiv 2502.04935 (7 Feb 2025). EnbPI and SPCI plus a quantile-regression ensemble; the ensemble improves returns in a simulated battery trading strategy. No numbers in the abstract.

---

## 5. Studies of TSFM calibration quality

### 5.1 Adler et al. [V]
- **Title:** Beyond Accuracy: Are Time Series Foundation Models Well-Calibrated? **Authors:** Coen Adler, Yuxin Chang, Felix Draxler, Samar Abdi, Padhraic Smyth. ICLR 2026. arXiv 2510.16060 (v1 17 Oct 2025, v2 27 May 2026). https://arxiv.org/abs/2510.16060
- **Setup:** Chronos-Bolt, TimesFM, Moirai 2.0, TiRex, YingLong against ARIMA and N-BEATS; six real datasets and two synthetic controls; prediction length 64; context 512 or 128. Quantiles 0.1–0.9 only.
- **Metrics:** probabilistic calibration error (PCE, mean absolute gap between level and empirical frequency); centred calibration error (CCE, nominal minus observed coverage of central intervals; positive means over-confident); scaled interval width.
- **Findings:** TSFM PCE mostly 0.01–0.05. CCE within about ±0.05, so no systematic over- or under-confidence, except on a monthly patents set where all models are over-confident (PCE 0.154–0.259). YingLong is the most over-confident TSFM (+0.105, +0.201). **ARIMA is strongly under-confident** (CCE −0.24 to −0.41; scaled width 1.14 against 0.18–0.25 for TSFMs). Wider intervals go with lower CCE.
- **Heads and roll-outs:** quantile, Student-t and mixture heads calibrate alike; Gaussian heads are under-confident. Autoregressive roll-outs in short blocks become over-confident (CCE above 0.15 at blocks of 16 or 32).
- **Argues** that weighted quantile loss, CRPS and MSIS mix calibration with sharpness and can misrank calibration.
- **Limitations:** zero-shot univariate only; no tails beyond 0.1/0.9; no recalibration; distribution shift left to future work. The reader noted that N-BEATS is over-confident on three sets, against the text's "consistently under-confident".

### 5.2 Decker and Tresp [V]
- **Title:** Evaluating Uncertainty Calibration in Probabilistic Time Series Foundation Models. **Authors:** Thomas Decker, Volker Tresp. NeurIPS 2026, Evaluations and Datasets track. arXiv 2611.03592 (2 Nov 2026). https://arxiv.org/abs/2611.03592
- **Setup:** 14 zero-shot models in four output families — parametric (five Moirai variants), discretised (Chronos-T5 base and small, TabPFN-TS), direct quantile (Chronos-2, Chronos-Bolt base and small, TiRex, TimesFM-2.5-200M), generative (Sundial). 55 GIFT-Eval short-term configurations.
- **Metric hierarchy (proved):** pooled error ≤ mean horizon-wise error ≤ mean conditional error ≤ worst-horizon conditional error. Conditional error conditions on the model's own predicted quantile value, estimated by isotonic regression.
- **Findings:**
  - Horizon-wise error exceeds pooled in 98 % of model–dataset pairs, by about 40 % on average. The horizon gap is significant in 86 % of pairs and the conditioning gap in 69 %.
  - Moirai-Large has the lowest pooled error (0.048); TiRex the lowest conditional error (0.116; horizon-wise 0.080). Sundial is worst (0.147 / 0.168 / 0.196): its nominal 80 % interval covers 40 %.
  - Longer horizons: pooled / horizon-wise / worst-horizon error 0.056 / 0.073 / 0.130 for short tasks (mean H 49), 0.097 / 0.144 / 0.297 for long tasks (mean H 737).
  - Tails: Chronos-2 and Moirai-Base have absolute coverage error of about 0.010 at the 0.01 and 0.99 levels and about 0.03 at 0.05 and 0.95. That is small in absolute terms but as large as the nominal tail mass at 0.01. Chronos-T5 and Sundial are off by more than ten times the nominal tail mass (0.13–0.15 at the 0.01 level).
  - **Sign structure:** errors have opposite signs for low and high predicted values and cancel in marginal coverage. Example: Moirai-Base on daily electricity puts 8 % (lowest quintile of predictions) and 17 % (highest quintile) of outcomes below the 10 % quantile.
  - Case studies show intervals that are too **narrow**: Chronos-2 90 % intervals on a daily traffic set cover 77 % (91 % after isotonic recalibration).
- **Limitations:** horizon-wise marginal calibration only, nothing joint across steps; no sharpness or proper-score reporting; only global recalibration maps.

### 5.3 Ansari et al. — Chronos-2, extended version [V]
- **Title:** Chronos-2: A foundation model for multivariate time series forecasting. 25 authors, first Abdul Fatir Ansari, last Michael Bohlke-Schneider. arXiv 2610.41956 (30 Oct 2026); extended version of the technical report arXiv 2510.15821, adding a calibration analysis.
- **Output:** 21 quantiles (0.01, 0.05, 0.1, …, 0.9, 0.95, 0.99), pinball loss summed over levels; the 0.01 and 0.99 levels were added to improve coverage of rare events.
- **Calibration claim:** using weighted interval score and mean absolute coverage error at the 90, 95 and 98 % intervals on fev-bench, Chronos Benchmark II and GIFT-Eval, Chronos-2 has "the best calibration on 23 out of 24 metric-interval pairs" among models that support extreme quantiles.
- **Limitations of this entry:** per-model numbers, the direction of miscoverage and the composition of the 24 pairs are in an appendix figure not read here. This is the developers' own evaluation.

### 5.4 Simeone [V]
- **Title:** Time Series Foundation Models for Energy Load Forecasting on Consumer Hardware: A Multi-Dimensional Zero-Shot Benchmark. **Author:** Luigi Simeone. arXiv 2602.10848 (11 Feb 2026), single-author preprint.
- **Setup:** ERCOT hourly load 2020–2024; context 512 h, horizon 24 h; 90 % interval.
- **Numbers:** Chronos-2 coverage 95.1 % (CRPS 1,071 MW, Winkler 7,934); Chronos-Bolt 86.1 % (CRPS 1,007, Winkler 8,302); Moirai-2 71.0 % (Winkler 10,784); Prophet 69.7 %.
- **Asymmetry:** in extreme periods Chronos-2 covers about 100 % of extreme highs and about 95 % of extreme lows; Chronos-Bolt and Moirai-2 drop below 90 % for extreme lows; Prophet about 65 %. This is the only source found that reports misses concentrating on the low side for a TSFM on load data.
- **Decision side:** the three best TSFMs are statistically indistinguishable on point accuracy; an illustrative battery case has negative net benefit on a synthetic price series; the author says the value of probabilistic forecasts "remains to be quantified".
- **Limitations:** one dataset; intervals built from samples of a fitted Gaussian for the Chronos models (the author flags this as a possible artefact); no recalibration run.

### 5.5 Michael, Symeonides, Trihinas [V]
- **Title:** Evaluating Accuracy and Probabilistic Reliability of Zero-Shot Time Series Foundation Models. ADBIS 2026. arXiv 2609.25788 (22 Sep 2026).
- **Setup:** Chronos-2, TiRex, Moirai-2.0, Sundial, TimesFM, Toto; traffic (1 s), Polish grid load (hourly), SPY (daily). Metric: absolute miscoverage of the 80 % interval.
- **Numbers:** at very long horizons TimesFM and Moirai reach absolute miscoverage error 0.73 and 0.56 (H=1800 on traffic); Chronos-2 and TiRex stay below 0.06; TiRex 0.01–0.04 on grid load; Chronos-2 improves from 0.17 to 0.04 as context grows from 120 to 624 hours.
- **Limitations:** the metric is unsigned; one nominal level; tables are in an external repository.

### 5.6 Choi, Jang, Lee, Kim [V]
- **Title:** When Time Series Foundation Models Fail Under Cross-Channel Dependence. arXiv 2611.39397 (29 Nov 2026), preprint.
- **Models:** Chronos-2, TimesFM-3, TiRex-2, t0, CITRAS-FM. Tasks from fev-bench with covariates.
- **Numbers (80 % nominal):** direct multivariate forecasting covers 69.4–71.4 % on a load set with temperature for the first four models. Feeding the model's own **median** covariate forecast back as if known drops coverage in all 15 cases, by 7–54 points (TiRex-2 84.1 to 30.5; TimesFM-3 71.8 to 25.5 on a wind set). Propagating 100 covariate paths from a Gaussian copula restores most of it (+0.6 to +49 points).
- **Lesson:** conditioning a TSFM on point forecasts of covariates silently destroys interval calibration.

### 5.7 Evidence on native intervals from method papers
- **Cho and Matteson (3.2):** native 80 % intervals cover 0.66–0.83 depending on model, dataset and horizon; local coverage swings below 0.60 in some periods.
- **Kontogeorgis (3.4):** 0.61–0.78 at 80 % on fev-bench mini.
- **Li et al. (2.6):** Gaussian (non-TSFM) base forecasters at 90 % nominal cover 61–70 %.

### 5.8 Piao, Chen, Matsubara, Sakurai — UseCast [V]
- **Title:** Are Time Series Foundation Models Ready for Real-World Deployment? A Benchmark of Real-World Laws, Paths and Events. arXiv 2612.07139 (4 Dec 2026), preprint.
- **Setup:** 55 tasks with 2026 evaluation windows (after all models were released) plus 100 fev-bench tasks and 32 synthetic. Quantile-only models (nine quantiles): Chronos-2, Chronos-Bolt, TiRex, TimesFM-2.5, FlowState. Sample-path models: Moirai-1.1, Sundial, Toto.
- **Numbers:** quantile-only TSFMs reach 0.48–0.59 of seasonal-naive weighted quantile loss, yet succeed on 15–21 % of windows as delivered (seasonal naive 21 %, block bootstrap 30 %). After a rule-based fix (rounding, clipping, reconciling) 33–41 %. A wrong threshold call is then the most common first failure (28–31 % of windows).
- **Metric disagreement:** weighted quantile loss and usage success rank systems differently on 33 % of system pairs (weighted quantile loss against MASE: 8 %). On synthetic tasks, impostor forecasts with identical weighted quantile loss succeed on 7 % and 2 % of windows against 78 % for the exact forecast.
- **Which metric tracks which action (rank correlation, post hoc):** order amounts — weighted quantile loss 0.64–0.75; a 10 % alarm — threshold call 0.56, weighted quantile loss 0.38; capacity for the largest jump — realism check 0.52, weighted quantile loss 0.22.
- **Limitations:** no calibration or coverage metric at all; quantile-only models are judged on paths built by the authors' wrapper; action costing was added after seeing results.

### 5.9 Benchmarks
- **GIFT-Eval [V-abs].** Aksu et al. arXiv 2410.10393. **fev-bench [V-abs].** Shchur et al. NeurIPS 2026 Evaluations and Datasets track (arXiv comments), arXiv 2509.26468 (v5 4 Nov 2026). Neither abstract mentions coverage or calibration; headline metrics are scaled or weighted quantile loss and MASE [M]. Coverage on GIFT-Eval exists only through Decker and Tresp; on all three major benchmarks only through the Chronos-2 extended paper's mean absolute coverage error.

### 5.10 Chronos-3 — released 4 December 2026, no paper [V: model card and vendor blog]
- **Sources:** Hugging Face model card https://huggingface.co/amazon/chronos-3-base and Amazon Science blog "Introducing Chronos-3: Steering forecasts with natural language" (4 Dec 2026, by the Chronos team, 17 contributors) https://www.amazon.science/blog/introducing-chronos-3-steering-forecasts-with-natural-language. No arXiv paper is linked from either. All numbers are self-reported by the developers.
- **What changed for calibration work:**
  - **103 quantile levels from 0.001 to 0.999** (Chronos-2: 21 levels from 0.01 to 0.99). Quantiles are non-crossing by construction (median plus or minus cumulative sums of non-negative increments).
  - **An aggregation head forecasts the sum, the maximum or the minimum over the forecast horizon** directly, "along with a measure of forecast uncertainty" (blog). Requested through an `aggregation` argument (for example `aggregation="max"`), one row per series. The blog reports error "reduced by up to 30 %" on fev-bench against naively combining per-step forecasts. The card does not say in what form the aggregate's uncertainty is returned.
  - Text steering through a frozen text encoder; five sizes from 25M (tiny) to 1.5B (large); base is 473M; training data cut-off 15 Jan 2025.
- **What is missing:** no statement on calibration, coverage or interval width for either the per-step quantiles or the aggregates; no evaluation of threshold or time-above-threshold functionals; no peer review.
- **Why it matters here:** the leading open TSFM family no longer only emits per-step marginals. A claim that "TSFMs cannot say anything about the horizon maximum" is out of date as of this month. Whether the native maximum forecast is calibrated, and how it compares with a conformalised functional or with copula paths built from the marginals, is untested.

---

## 6. Decision-oriented conformal

### 6.1 Conformal risk control [V-abs; venue M]
- **Title:** Conformal Risk Control. **Authors:** Angelopoulos, Bates, Fisch, Lei, Schuster. ICLR 2024 [M]. arXiv 2208.02814 (v4 13 Jun 2025).
- Controls the expectation of any **monotone** loss, tight up to O(1/n); extensions to distribution shift, quantile risk, adversarial risk. The natural tool when the target is a loss such as unserved peak energy as a function of one tuning parameter.

### 6.2 Conformal decision theory [V-abs; venue BIB]
- Lekeufack, Angelopoulos, Bajcsy, Jordan, Malik. "Conformal Decision Theory: Safe Autonomous Decisions from Imperfect Predictions." ICRA 2024, pp. 11668–11675. arXiv 2310.05921. Calibrates the decision directly (an ACI-style update on a conservativeness parameter) with long-run risk guarantees under adversarial data; no prediction sets needed.

### 6.3 Kiyani et al. [V]
- **Title:** Decision Theoretic Foundations for Conformal Prediction: Optimal Uncertainty Quantification for Risk-Averse Agents. **Authors:** Shayan Kiyani, George Pappas, Aaron Roth, Hamed Hassani. ICML 2025, PMLR 267:30943–30965 [BIB]. arXiv 2502.02561 (4 Feb 2025).
- **Results:** for an agent maximising a quantile (value at risk) of utility, prediction sets are a sufficient statistic; given a set with marginal coverage, the minimax-optimal policy is max–min over the set (for α < 0.5); the optimal sets are utility sublevel sets with a per-input coverage level set by one dual scalar; generally not nested in α.
- **Algorithm (RAC):** finite-sample marginal coverage under exchangeability, hence a utility certificate holding with probability 1 − α.
- **Headline:** chest X-ray diagnosis: best response takes "no action" on more than 60 % of COVID cases; RAC at α = 0.02 brings that below 10 % for under 5 % loss of average utility. Recommendations: 75 % fewer critical errors for about 15 % less utility.
- **Limitations:** finite label sets; one decision per input; nothing sequential.

### 6.4 Wang and Dobriban [V]
- **Title:** Optimal Decision-Making Based on Prediction Sets. **Authors:** Tao Wang, Edgar Dobriban. ICML 2026, PMLR 306:125896–125918 (listed as an oral on the ICML site per search results). arXiv 2602.00989 (v3 8 Feb 2026). https://proceedings.mlr.press/v306/wang26ar.html
- **Results:** minimises **expected** loss under the worst distribution consistent with coverage. For a fixed set S the worst-case loss of action a is ℓ_in(a) + α·(ℓ_out(a) − ℓ_in(a))₊, where ℓ_in and ℓ_out are the largest losses inside and outside S. The optimal action minimises this. The max–min rule of Kiyani et al. is the α = 0 case. Then derives the risk-optimal set under a coverage constraint and a conformal algorithm (ROCP) with finite-sample marginal coverage.
- **Headline:** medical diagnosis and a driving-hazard toy task; with ten-fold larger penalties for severe mismatches the earlier method degrades as α grows while ROCP stays stable. No precise numbers in the text read.
- **Limitations:** the oracle assumes conditional coverage; ROCP's optimality relative to the oracle is not proved; **no sequential, multi-step or regression setting**.

### 6.5 Wang, Zhou, Dobriban — the sequential version [V]
- **Title:** Online Conformal Prediction Methods for Sequential Loss Minimization. **Authors:** Tao Wang, Tony Zhou, Edgar Dobriban. arXiv 2611.38217 (27 Nov 2026), 51 pages, preprint.
- **Method (DCP):** candidate sets over a grid of levels with an ACI-style offset for long-run coverage; out-of-set label masses estimated from the predictor plus a learned correction; the action minimises the robust loss of 6.4; two surrogates combined by AdaHedge.
- **Guarantees:** time-averaged miscoverage within O(1/T) of α on every stream; regret bounded by the surrogate error, sublinear when that is; within O(√T) of the better surrogate.
- **Headline (decision loss, 90 % coverage target):** South Australian price-spike curtailment 0.055 against best response 0.094, ACI 0.138, DtACI 0.131; flood stage 0.769 against 0.834, 2.849, 3.665. Gains over best response 3.6–42 %; over plain ACI 5–73 %.
- **Why best response fails:** the predictor over-states the adverse event (mean predicted 4.2 % against observed 1.8 % on the price-spike task), so best response protects too often. A direct analogue of acting on over-wide intervals.
- **Limitations:** classification-type labels (a spike indicator, four ordered levels); one prediction per round in the theory; delayed and grouped feedback only in an appendix without numbers; at a different cost ratio best response wins on one dataset; plain ACI and DtACI sets are often **worse** than best response for decisions.

### 6.6 Predict-then-optimise with conformal sets
- **Patel, Rayan, Tewari [V-abs].** "Conformal Contextual Robust Optimization." AISTATS 2024 [M]. arXiv 2310.10003. Non-convex conformal regions from generative models as uncertainty sets.
- **Sun, Liu, Li [V-abs].** "Predict-then-Calibrate: A New Perspective of Robust Contextual LP." NeurIPS 2023 [M]. arXiv 2305.15686. Fit any predictor, then calibrate its uncertainty on a split; guarantees for robust and distributionally robust programmes.
- **Yeh, Christianson, Wu, Wierman, Yue [V].** "End-to-End Conformal Calibration for Optimization Under Uncertainty." TMLR, December 2025. arXiv 2409.20534 (v2 1 Feb 2026). The uncertainty set over the **whole 24-step price vector** is trained on the decision loss with a differentiable conformal layer; coverage is joint over the horizon. On battery storage arbitrage it beats estimate-then-optimise at every α, by up to 42 % over the best box set and up to 209 % over the best ellipsoid. Coverage degrades under shift, most for the expressive sets. This is the closest published design to a multi-step battery decision.
- **Cortes-Gomez, Patiño, Byun, Wu, Horvitz, Wilder [V-abs].** "Utility-Directed Conformal Prediction: A Decision-Aware Framework for Actionable Uncertainty Quantification." ICLR 2025 [BIB]. arXiv 2410.01767.
- **Zhao, Jiang, Qi [V-abs].** "Conformal Robustness in Prediction-Driven Decision-Making." arXiv 2609.23170 (19 Sep 2026). Conformal scores as the unit of robustness; "conformal robust satisficing" and a fragility measure; reliability-based and target-based formulations trace the same frontier under convexity. Inventory case study.
- **Bao, Min, Ren, Zou [V-abs].** "Conformalized Safe Feasible Sets in Uncertain Decision Systems." arXiv 2609.24496 (21 Sep 2026). Calibrates inclusion of a safe subset of the feasible set directly.

### 6.7 Calibration for decisions
- **Zhao, Kim, Sahoo, Ma, Ermon [V-abs].** "Calibrating Predictions to Decisions: A Novel Approach to Multi-Class Calibration." NeurIPS 2021 [M]. arXiv 2107.05719. Decision calibration: predicted and true outcome distributions indistinguishable to a class of decision makers with bounded action sets.
- **[BIB]** Noarov, Ramalingam, Roth, Xie. "High-dimensional prediction for sequential decision making." ICML 2025, PMLR 267:46762–46783. Okoroafor, Kleinberg, Kim. "Near-optimal algorithms for omniprediction." FOCS 2025. A FOCS 2024 paper whose full version is titled "Calibration Error for Decision Making" (authors not visible in the list read).
- **[M]** Sahoo, Zhao, Chen, Ermon. "Reliable Decisions with Threshold Calibration." NeurIPS 2021. Calibration at the thresholds a decision maker uses. Not re-verified.

### 6.8 Sequential and staged decisions, 2026
- **Li, Qiao, Guo, Sun [V-abs].** "COINS: Any-Stage-Valid and Utility-Oriented Sequential Conformal Prediction." arXiv 2609.07112 (v2 7 Oct 2026). Sequences of sets valid at every stage, optimised for a utility with stopping and acquisition costs.
- **Kiyani, Noorani, Pappas, Hassani [V-abs].** "Strategic Decision Support for AI Agents." arXiv 2606.12587 (10 Jun 2026). Online threshold policy with a controlled "missed-support" error. Not time series.
- **Cheng, Yan, Nan, Sun [V].** "Risk-Aware Rolling-Horizon Scheduling of a PV–Battery–EV Charging Station via Adaptive Conformal Prediction." Energies 19(17):4093, 31 Aug 2026, DOI 10.3390/en19174093. One-sided ACI upper bound on net load per lead (96 steps of 15 minutes) inside model predictive control. Numbers in the table of 4.2.
- **Alghumayjan, Yi, Xu [V-abs].** "Conformal Uncertainty Quantification of Electricity Price Predictions for Risk-Averse Storage Arbitrage." arXiv 2412.07075 (10 Dec 2024). Conformal price intervals drive a risk-averse storage policy; trades in under 35 % of periods.
- **Wu, Yi, Xu, Anderson [V-abs].** "Online Energy Storage Arbitrage under Imperfect Predictions: A Conformal Risk-Aware Approach." arXiv 2511.01032 (v1 2 Nov 2025, v2 8 Dec 2025); an ACM version exists (DOI 10.1145/3744255.3798116, per search listing, not opened). A conformal controller tunes how conservative the storage decisions are. Realised profit loss is not observable online, so a temporal-difference error stands in for it. Two calibrations: one tuned to forecast accuracy, one to decision quality. Claims bounded long-run risk. No numbers in the abstract.
- **Stepwise conformal for multi-step microgrid net load (May 2026) — UNVERIFIED.** Seen only as a listing in search results.

### 6.9 Accuracy against decision value for TSFMs
- **Lipiecki, Weron [V].** "Foundation models for electricity price forecasting and battery arbitrage: Can they replace market-specific forecasting models?" arXiv 2609.00089 (31 Aug 2026), preprint.
  - **Setup:** nine zero-shot variants (Chronos-2, a synthetic-only Chronos-2, Chronos-2-small, Moirai-2, TimesFM-2.5, TabPFN-2, TabPFN-3, TabPFN-TS-3, Mitra+CP) against LEAR+CP and a distributional neural network; Germany, Poland, Spain, 2021–2025. A 1 MWh battery; either unlimited bids or limit prices set at forecast quantiles (a risk dial).
  - **Statistical ranking:** TabPFN-3 has the lowest CRPS in all three markets (9.15 / 9.61 / 8.15), 12–15 % below the distributional network.
  - **Economic ranking:** TabPFN-TS-3 out-earns TabPFN-3 under every quantile-based setting. The distributional network, never best on MAE, RMSE or CRPS, earns the most at the two most cautious settings in all three markets. The best strategy captures 83–93 % of perfect-foresight profit.
  - **Limitations:** no coverage or calibration reporting; profit is not a proper score; some rank gaps are tiny; pretraining contamination cannot be excluded for models trained on real series.
- **UseCast (5.8)** and **Simeone (5.4)** make the same point from other angles.
- **Montero-Manso, Scharth [V-abs].** "The Simulacrum: Decision-Theoretic Pretraining for Near-Optimal Time-Series Forecasting and Inference." arXiv 2606.27711 (26 Jun 2026). Pretrains on a simulated world **for a stated decision objective**, targeting risk, minimax performance and calibration directly. The upstream alternative to post-hoc calibration.

---

## Where reported gains are large and where they are small

**Large gains from conformal or recalibration**
- Base forecaster has no valid uncertainty: point forecasters, Gaussian heads (nominal 90 % covering 61–70 %), ARIMA (strongly under-confident).
- TSFMs whose miscalibration is mostly a uniform offset: Chronos-T5 and Sundial lose 58–62 % of pooled coverage error and TimesFM-2.5 loses 51 %; FlowState is the only model whose interval score improves under conformalisation (about 4 %).
- Learned, context-dependent calibration against plain split conformal on a weak base: Winkler score more than halved (Lee, Lee, Xie); 4–33 % against the best baseline (RCCP); lowest Winkler on five energy sets (STOIC).
- Regime change with persistent bias: 13–17 % Winkler (bias-corrected ACI).
- Joint regions against Bonferroni: 9–68 % smaller area (copula), tighter still with K-familywise error (JANET).
- Decisions when the predictor is miscalibrated near the action threshold: 3.6–42 % lower decision loss than best response (DCP); up to 42 % over the best box set when the set is trained end to end (Yeh et al.).
- Model combination, not recalibration: CRPS −8 %, Winkler −14 %, spike coverage 0.12 to 0.65 (Agrawal and O'Sullivan).

**Small, zero or negative gains**
- TSFMs that are already well calibrated on pooled metrics (Moirai family, Chronos-Bolt): pooled coverage error −12 to −13 % for the two values read directly (a search-result summary of the same paper gives a 9–24 % range for these families); horizon-wise change close to zero for the best model (Moirai-Large −0.5 %).
- Interval score after conformalising strong TSFMs: 1–3 % worse; widths +17 to +50 %.
- Local (rolling-window) coverage: online conformal is worse than the native interval.
- Horizon-wise and conditional calibration: global maps move all horizons the same way and cannot fix them; the horizon gap grows.
- Tail events: one pooled correction does not know when spikes occur.
- CRPS: post-hoc methods trail regularisation on 57 regression sets.
- Honest evaluation: a chronological split roughly halves the gain a random split would show.
- Decisions: plain ACI and DtACI sets give worse decision loss than best response in four tasks; conformal bounds in battery scheduling raise cost by about 1 % while reducing risk exposure; the CRPS winner is not the profit winner.
- Whole-path coverage: 1.4–3.7 times wider than per-horizon intervals; Bonferroni-adaptive bands infinite at 37 % of origins (unverified source).

**One reading that fits all of this (an interpretation, to be tested):** an order-preserving recalibration can recover at most the miscalibration component of the score. For the better-calibrated current TSFMs that component is small on pooled metrics, so the remaining error sits in resolution (what the model knows) and in structure that a single map cannot touch (horizon, level-dependent sign flips, regime).

---

## Gaps: what has not been done

Each "not found" is limited by the searches listed at the end.

1. **No peer-reviewed head-to-head of native TSFM quantiles against conformalised native quantiles with proper scores.** Achour et al. and Lee et al. use the median only. VCPI reports coverage and width but no pinball loss. Decker and Tresp report no sharpness or score. The only study with an interval score (Kontogeorgis) is an unreviewed manuscript with 5–20 windows per task.
2. **Over-dispersed TSFM intervals are barely studied.** Almost every case study is about under-coverage. Over-coverage appears for Chronos-2 on grid load (one single-author preprint) and in a few cells of VCPI. No paper asks whether shrinking over-wide TSFM intervals improves the pinball loss or a decision, and none reports the lower-versus-upper split of misses except Simeone (qualitatively) and Agrawal and O'Sullivan (for an LSTM).
3. **Asymmetric, per-quantile-level recalibration of a TSFM quantile grid** (separate treatment of lower and upper levels, per horizon) has not been evaluated. The ingredients exist: separate tail calibration in AcMCP, nested multi-level online sets (Ochoa Rivera and Tewari), signed errors.
4. **Horizon-conditional recalibration for TSFMs** is named as future work by Decker and Tresp and has not been done. The small-sample problem (48 horizons times a quantile grid times short calibration history) is unaddressed.
5. **Path functionals from marginal-quantile TSFMs.** The non-identifiability is proved qualitatively only. No paper gives the identification bounds for the horizon maximum, time above threshold or energy above threshold from TSFM marginals, tests copula or Schaake paths on those functionals, or conformalises the functional directly on TSFM output. Baron et al. stop at the variogram score. UseCast scores a threshold call but not its calibration. Chronos-3's aggregation head (5.10) now forecasts the horizon sum, maximum and minimum natively, but its calibration is unevaluated and it does not cover time above a threshold or exceedance energy.
6. **Joint coverage from a single series with a foundation model.** JANET, CopulaCPTS, CAFHT and TRACK-J have no TSFM experiments; the survey by Xie et al. says so explicitly for JANET.
7. **Decision-theoretic conformal for multi-step continuous decisions.** Kiyani et al., Wang and Dobriban, and DCP all assume finite labels and one decision per round. A storage problem with state coupling across 48 steps is outside all three. Yeh et al. is the only joint-over-horizon design and it requires training the forecaster end to end, which is not available for a frozen TSFM.
8. **Conformal risk control with an operational loss on TSFM forecasts** (for example peak exceedance energy as a monotone function of a safety margin) was not found. The nearest work is a conformal controller for storage arbitrage with a monotone step loss (Wu, Yi, Xu, Anderson, Section 6.8), which uses price forecasts from ordinary models and targets arbitrage, not peak reduction.
9. **Calibration under covariate uncertainty.** Choi et al. show that conditioning on point covariate forecasts collapses coverage; no conformal or recalibration fix has been tested.
10. **Calibration after test-time adaptation or fine-tuning** is flagged as open by the Xie et al. survey.
11. **A decomposition of TSFM pinball loss into miscalibration and discrimination** (Gneiting–Resin or Arnold et al.) has not been reported for any TSFM, although Decker and Tresp already compute the isotonic fits needed.
12. **Benchmarks do not report coverage.** GIFT-Eval and fev-bench headline metrics are quantile losses; coverage exists only in the two calibration papers and the Chronos-2 extended paper.

---

## Ideas worth testing

1. **Bound the prize before chasing it.** Decompose the pinball loss (or CRPS) of the TSFM into miscalibration, discrimination and uncertainty, by horizon and by quantile level, with isotonic fits on a chronological split. The miscalibration share is the ceiling for any monotone recalibration. A small share turns "recalibration does not help" from an empirical accident into a stated bound. Sources: Arnold et al.; Gneiting and Resin; Decker and Tresp's hierarchy.
2. **Report calibration at three resolutions.** Pooled, horizon-wise and conditional on the predicted quantile value, with signed errors for lower and upper levels separately. This alone would show whether "too wide, misses at the lower bound" is one phenomenon or two errors of opposite sign that partly cancel (the pattern Decker and Tresp document).
3. **Asymmetric, horizon-aware recalibration with honest protocol.** Separate lower and upper corrections, shared across neighbouring horizons to save data, fitted chronologically. Compare against a single global map, split conformal on the native quantiles, ACI/quantile tracking and conformal PID. Report pinball loss and interval score, not just coverage. Expect coverage to move and the score not to; that is a publishable negative if bounded by idea 1.
4. **Quantify what marginals cannot tell.** For the daily maximum and time above a threshold, compute the Fréchet-type bounds implied by the TSFM marginals and compare with the realised frequency and with copula, Schaake-shuffle and autoregressive paths. The width of the identification interval at 48 steps is a clean, general result that Perez-Diaz et al. leave open.
5. **Conformalise the functional, not the path.** Treat the horizon maximum (or exceedance energy) as a scalar target with a TSFM-derived predictor and calibrate it directly, split or online with an H-step delay. Compare set size with what a simultaneous band implies (JANET-type score with K-familywise error, copula conformal). Lindemann et al.'s direct-versus-indirect distinction is the precedent. Since 4 December 2026 the natural extra comparator is Chronos-3's native maximum forecast: its calibration has not been evaluated by anyone, and a first independent check of it against the marginal-implied bounds, copula paths and a conformalised functional would be timely.
6. **Decision-aware use of intervals.** Apply the Wang–Dobriban robust action rule (in-set worst case plus α times the out-of-set excess) to a threshold-type storage decision and compare with best response on the TSFM quantiles and with plain ACI sets. DCP's finding that best response over-protects when adverse events are over-predicted maps onto over-wide intervals.
7. **Risk control on the operational loss.** Use conformal risk control (or its online form) to choose a safety margin that bounds expected exceedance energy, instead of targeting interval coverage.
8. **Test metric–decision agreement explicitly.** Following UseCast and Lipiecki–Weron, measure rank agreement between weighted quantile loss, a threshold-call score, a path-realism score and the realised decision cost across models and sites. A third of system pairs disagreeing is the published reference point.
9. **Local rather than long-run calibration.** Compare rolling-window coverage error of native intervals, online conformal and a volatility-scaled correction (VCPI-style); the published evidence says online conformal loses to native here.
10. **A foundation model as the calibrator.** In-context residual-quantile prediction with a tabular foundation model (STOIC) is a zero-training recalibrator that can condition on horizon, calendar and recent errors; it has not been tried on TSFM forecast errors.

---

## Appendix A — items not verified at a primary source

- Path-ACI article (only the Zenodo record 10.5281/zenodo.24801155 was opened).
- "Stepwise Conformal Prediction for Multi-Step Net Load Forecasting in Microgrids Under Renewable Energy Variability" (May 2026) — search listing only.
- A GitHub project on French electricity consumption reporting that native 80 % bands of Chronos-Bolt and TimesFM 2.5 cover 68–77 % at seven days — search snippet only, not opened.
- Nowotarski and Weron 2015 (QRA) — from memory; publisher page not reachable.
- Sahoo et al. 2021 (threshold calibration) — from memory.
- Liu, Dobriban, Orabona (ICML 2026); Areces et al. (ICML 2025); Wang, Zecchin, Simeone (arXiv 2605.20515); Podkopaev et al.; Zhang et al.; Noarov et al.; Okoroafor et al. — bibliographic entries only.
- Venues marked [M] throughout.
- The Kontogeorgis manuscript was opened (LaTeX source) but is unreviewed, undated and without affiliation.
- "Oral" status of Wang and Dobriban at ICML 2026 comes from a search-result listing of the ICML site; the PMLR page does not state it.

## Appendix B — searches not run (budget exhausted)

- Independent evaluations of Chronos-3 (released 4 Dec 2026; only the model card and vendor blog were found, Section 5.10). Other post-mid-2026 model names seen in the sources: TimesFM-3, TiRex-2, TabPFN-3, TabPFN-TS-3, t0, CITRAS-FM. Their own papers were not searched for calibration statements.
- TabPFN-TS-specific calibration or conformal work beyond its inclusion in Decker and Tresp.
- Forward-citation searches on Kiyani et al. and Wang and Dobriban beyond what their own follow-up cites.
- Conformal risk control applied to time series or storage.
- NeurIPS 2026 and ICML 2026 accepted-paper lists for "conformal" + "time series".
- Whether the Path-ACI and timecp manuscripts have been published.


---

# Part B: Probabilistic hierarchical forecasting and forecast reconciliation

Survey notes compiled 17 December 2026. Sub-area only: hierarchical / temporal-aggregation methods and
their combination with time-series foundation models (TSFMs).

## How to read these notes

Verification labels used on every entry:

- **VERIFIED**: opened at a primary source (arXiv abstract or HTML page, PMLR page, publisher or Crossref
  record, author-hosted PDF, official blog/repository). Numbers quoted are from that source.
- **PARTLY VERIFIED**: bibliographic record opened at a primary source, but the content summary comes from the
  abstract only, or from a verified description in another paper (stated in the entry).
- **UNVERIFIED**: could not be opened at a primary source (paywall, 403, or only seen in a reference list or a
  search snippet). Treat as a lead, not as evidence.

"My calculation" marks a percentage I derived from numbers in a table. "My inference" marks a conclusion that
is mine and is not stated in any cited paper.

Search coverage caveat: the web-search budget for this session (shared with other agents) ran out twice. 33
searches went through and 5 were refused; for long stretches I could only open pages whose address I already
had (arXiv ids, DOIs, reference lists of the 2026 papers). Refused and never re-run: a 2026 title "Billions-Scale
Forecast Reconciliation" seen in a listing (not found, not included below); a second pass on TSFM forecasts of
a coarser frequency against aggregated fine-grained forecasts; the thesis lead on "peak-informed updating"
(3.12); and a lookup of the Nystrup et al. abstract. The single search for multi-resolution TSFMs that are
coherent by design returned nothing relevant. The 2025-2026 coverage is good for the reconciliation-theory
groups (Corani/Zambon, Girolimetto/Di Fonzo, Panagiotelis, Kang) and thinner for ML-venue work. The cluster on
sample paths from quantile forecasters (4.8) surfaced in the last search that went through; it is covered at
abstract level only (two papers read in HTML) and probably belongs to another part of the survey.

Trap found while searching: a page titled "Coherent Probabilistic Forecasting in Large-Scale Hierarchical Time
Series" (bohan-zhang.com/quarto-reviewer-test/, dated 2 December 2026) looks like a paper with strong numbers
(about 10-15 % CRPS gains, an energy case study). It is a placeholder manuscript for testing a publishing
tool: author "Example Author", lorem-ipsum passages, inconsistent tables. Do not cite it.

---

## 1. Classics and reconciliation theory

### 1.1 MinT
- **Title**: Optimal forecast reconciliation for hierarchical and grouped time series through trace minimization
- **Authors**: Shanika L. Wickramasuriya, George Athanasopoulos, Rob J. Hyndman
- **Venue**: Journal of the American Statistical Association 114(526), 804-819, 2019
- **Id**: DOI 10.1080/01621459.2018.1448825; https://robjhyndman.com/publications/mint/
- **Status**: VERIFIED (author publication page)
- **Method**: Reconciled forecasts are S G ŷ with G chosen to minimise the trace of the reconciled error
  covariance under unbiasedness; closed form G = (S'W⁻¹S)⁻¹S'W⁻¹ with W the covariance of base forecast
  errors. OLS, WLS (structural or variance scaling) and shrinkage are special cases of the choice of W.
- **Numbers**: none in the abstract; simulations and Australian domestic tourism.
- **Limitations**: needs W, estimated from in-sample one-step residuals; assumes unbiased base forecasts;
  point forecasts only. Optimality is for total squared error across the whole hierarchy, in expectation, with
  W known (see 1.6, 1.7, 6.2).

### 1.2 Coherent probabilistic forecasts (ICML 2017)
- **Title**: Coherent Probabilistic Forecasts for Hierarchical Time Series
- **Authors**: Souhaib Ben Taieb, James W. Taylor, Rob J. Hyndman
- **Venue**: ICML 2017, PMLR 70:3348-3357
- **Id**: https://proceedings.mlr.press/v70/taieb17a.html
- **Status**: VERIFIED (PMLR page, abstract level)
- **Method**: first probabilistic treatment: a sparse forecast combination for the means plus a "probabilistic
  hierarchical aggregation" (bottom-up sampling with reordering to restore dependence; details in the journal
  version, 5.1).
- **Numbers**: abstract claims consistent gains on simulated and UK smart-meter data; no figures on the page.
- **Limitations**: superseded by the JASA 2021 version (5.1), which reports no gain at the bottom level.

### 1.3 Probabilistic reconciliation: definitions, evaluation, score optimisation
- **Title**: Probabilistic forecast reconciliation: Properties, evaluation and score optimisation
- **Authors**: Anastasios Panagiotelis, Puwasala Gamakumara, George Athanasopoulos, Rob J. Hyndman
- **Venue**: European Journal of Operational Research 306(2), 693-706, April 2023
- **Id**: DOI 10.1016/j.ejor.2022.07.040; https://robjhyndman.com/publications/coherentprob/
- **Status**: VERIFIED (Crossref record and author page, abstract level)
- **Method**: defines a coherent distribution (support on the coherent subspace) and reconciliation as a
  push-forward of the base distribution through a map onto that subspace; reconciles samples; learns the
  reconciliation weights by stochastic gradient descent on the energy or variogram score.
- **Theory**: in the elliptical case reconciliation can recover the true predictive distribution even when
  location and scale of the base forecasts are arbitrary; the log score is improper when comparing
  unreconciled with reconciled forecasts (proved), hence energy/variogram score.
- **Numbers**: none in the abstract. Stated finding: gains are large when base models are seriously
  misspecified; with mild misspecification, simple extensions of point methods do about as well as score
  optimisation.
- **Limitations**: linear constraints; needs a joint sample from the base forecasts.

### 1.4 Probabilistic reconciliation for temporal hierarchies (wind)
- **Title**: arXiv version "Reconciliation of probabilistic forecasts with an application to wind power";
  journal title as cited elsewhere "Probabilistic forecast reconciliation with applications to wind power and
  electric load"
- **Authors**: Jooyoung Jeon, Anastasios Panagiotelis, Fotios Petropoulos
- **Venue**: European Journal of Operational Research 279(2), 364-379, 2019
- **Id**: arXiv 1808.02635; DOI 10.1016/j.ejor.2019.05.020; https://arxiv.org/abs/1808.02635
- **Status**: VERIFIED (arXiv abstract page with journal reference)
- **Method**: adjusts samples from base predictive distributions so temporal aggregation constraints hold;
  variants use all levels (ranked/stacked samples) and a cross-validation choice of weights.
- **Numbers**: abstract states point and probabilistic accuracy improve on two Cretan wind farms; no figures.
- **Limitations**: two wind farms; heuristic sample reordering.

### 1.5 Probabilistic MinT
- **Title**: Probabilistic forecast reconciliation under the Gaussian framework
- **Author**: Shanika L. Wickramasuriya
- **Venue**: Journal of Business & Economic Statistics 42(1), 272-285, 2024 (online 15 March 2023)
- **Id**: DOI 10.1080/07350015.2023.2181176; arXiv 2103.11128; https://arxiv.org/abs/2103.11128
- **Status**: VERIFIED (Crossref and arXiv)
- **Theory**: (a) if the incoherent base predictive distribution is Gaussian, MinT minimises the logarithmic
  score among linear reconcilers; (b) for each marginal density, the log score of MinT is no worse than OLS.
- **Limitations**: Gaussian only; covariance treated as known. The 2024 review (1.12) states this is the only
  optimality result for probabilistic reconciliation.

### 1.6 Properties of point reconciliation
- **Title**: Properties of point forecast reconciliation approaches
- **Author**: Shanika L. Wickramasuriya
- **Venue**: arXiv 2103.11129, 20 March 2021; https://arxiv.org/abs/2103.11129
- **Status**: VERIFIED (arXiv abstract)
- **Theory**: on average, total MSE ordering MinT-U < MinT < OLS < base; per-series MSE of MinT below OLS and
  base. "On average" and with known covariance.

### 1.7 Geometric view (the pathwise guarantee)
- **Title**: Forecast reconciliation: A geometric view with new insights on bias correction
- **Authors**: Anastasios Panagiotelis, George Athanasopoulos, Puwasala Gamakumara, Rob J. Hyndman
- **Venue**: International Journal of Forecasting 37(1), 343-359, 2021 (volume and pages from memory, not
  re-verified)
- **Status**: PARTLY VERIFIED (content as described in the 2024 review, which I opened)
- **Theory, quoted from the review**: with loss ℓ(y, x) = (y − x)'Ψ(y − x) for any symmetric positive definite
  Ψ, the projection ỹ = S(S'ΨS)⁻¹S'Ψŷ "will always improve upon the base forecast in the sense that
  ℓ(y, ỹ) ≤ ℓ(y, ŷ)", strictly if ŷ is incoherent. Second, MinT optimises the loss in expectation for any Ψ.
- **Limitations, quoted from the review**: the second result "does not consider the estimation uncertainty in
  G_h ... explaining cases in the literature where this result seems to be violated". The first result is for
  the whole vector in one fixed norm: it does not imply improvement per series, per level, or in another
  loss such as pinball loss.

### 1.8 Reconciliation via conditioning (Bayes)
- **Title**: proceedings title "Probabilistic reconciliation of hierarchical forecast via Bayes' rule";
  arXiv title "Reconciling Hierarchical Forecasts via Bayes' Rule"
- **Authors**: Giorgio Corani, Dario Azzimonti, João P. S. C. Augusto, Marco Zaffalon
- **Venue**: ECML PKDD 2020, pp. 211-226
- **Id**: arXiv 1906.03105; DOI 10.1007/978-3-030-67664-3_13; https://arxiv.org/abs/1906.03105
- **Status**: VERIFIED (arXiv abstract with journal reference)
- **Method**: bottom-level base forecasts are the prior; upper-level base forecasts are treated as noisy
  observations of sums; Bayes' rule gives the reconciled bottom distribution; closed form in the Gaussian
  case; link to MinT and to the Kalman filter.

### 1.9 Conditioning for any distribution (BUIS)
- **Title**: Efficient probabilistic reconciliation of forecasts for real-valued and count time series
- **Authors**: Lorenzo Zambon, Dario Azzimonti, Giorgio Corani
- **Venue**: Statistics and Computing 34(1), 21, 2024 (journal details from the reference list of 3.10)
- **Id**: arXiv 2210.02286; https://arxiv.org/abs/2210.02286
- **Status**: VERIFIED (arXiv abstract)
- **Method**: reconciled distribution defined as the base bottom distribution conditioned on the hierarchy
  constraints; Bottom-Up Importance Sampling draws bottom samples and re-weights them by the upper-level
  base densities. Accepts discrete, continuous or sample-based base forecasts.
- **Numbers**: "significant improvement" on temporal hierarchies; none in the abstract.
- **Why it matters here**: importance re-weighting of sampled paths needs no linearity. It is the natural
  template for a non-linear aggregate such as a daily maximum (see "Ideas worth testing").

### 1.10 Properties of the conditioned distribution
- **Title**: Properties of the reconciled distributions for Gaussian and count forecasts
- **Authors**: Lorenzo Zambon, Arianna Agosto, Paolo Giudici, Giorgio Corani
- **Venue**: International Journal of Forecasting 40(4), 1438-1448, 2024 (journal details from the reference list of 3.10)
- **Id**: arXiv 2303.15135; https://arxiv.org/abs/2303.15135
- **Status**: VERIFIED (arXiv abstract)
- **Theory**: formal analysis of the variance of the reconciled distribution, and of the reconciled upper mean
  in one-level hierarchies, for Gaussian and for count forecasts separately. From memory, not re-verified:
  for counts the reconciled variance can exceed the base variance and the reconciled mean can fall outside
  the range spanned by the base and bottom-up means.

### 1.11 Mixed-type and count reconciliation (reference-list entries)
- Zambon, Azzimonti, Rubattu, Corani (2024), "Probabilistic reconciliation of mixed-type hierarchical time
  series", UAI 2024, PMLR 244:4078-4095.
- Corani, Azzimonti, Rubattu (2024), "Probabilistic reconciliation of count time series", International
  Journal of Forecasting 40(2), 457-469.
- Zhang, Panagiotelis, Kang (2024), "Discrete forecast reconciliation", European Journal of Operational
  Research 318(1), 143-153.
- **Status**: UNVERIFIED content (bibliographic details taken from the reference list of 3.10, not opened).

### 1.12 The review
- **Title**: Forecast reconciliation: A review
- **Authors**: George Athanasopoulos, Rob J. Hyndman, Nikolaos Kourentzes, Anastasios Panagiotelis
- **Venue**: International Journal of Forecasting 40(2), 430-456, April 2024
- **Id**: DOI 10.1016/j.ijforecast.2023.10.010; author PDF https://robjhyndman.com/papers/hf_review.pdf
  (version dated 11 December 2023, read in full text)
- **Status**: VERIFIED
- **Key statements (quoted)**:
  - "Most empirical work to date shows that even where reconciliation improves forecast accuracy, these
    improvements do not occur across all levels of the hierarchy."
  - GEFCom2012 and GEFCom2017 "included hierarchical electricity load data, although none of the participants
    took advantage of the hierarchical structure to improve their forecasts."
  - The gap between evaluation metrics and operational needs "may explain why hierarchical methods have not
    been popular in forecasting competitions such as the M5".
  - Open questions: "what are the coverage properties of prediction intervals derived from reconciled
    forecasts ... and does reconciliation even improve coverage relative to base forecasts?"
  - Optimality results for probabilistic reconciliation "have not been derived ... with the exception of
    Wickramasuriya (2023)" (Gaussian case).
  - Temporal hierarchies: only N = T/m observations of the complete hierarchy, which "significantly affects any
    estimation" of the covariance; this motivated structural scaling, which needs no estimation.
- **Limitations**: predates all TSFM work; the only non-additive case discussed is mortality rates handled by
  a re-defined aggregation matrix.

### 1.13 Covariance uncertainty gives a multivariate t
- **Title**: Modeling uncertainty in the covariance matrix for probabilistic forecast reconciliation
- **Authors**: Chiara Carrara, Dario Azzimonti, Giorgio Corani, Lorenzo Zambon
- **Venue**: International Journal of Forecasting 43(1), 117-133 (January 2027 issue)
- **Id**: arXiv 2506.19554 (v1 24 June 2025, v5 3 September 2026); DOI 10.1016/j.ijforecast.2026.07.003
- **Status**: VERIFIED (arXiv and Crossref)
- **Method**: Bayesian reconciliation with an Inverse-Wishart prior on the residual covariance; the reconciled
  predictive distribution is a closed-form multivariate t instead of the Gaussian of MinT.
- **Numbers**: abstract: "consistently improves prediction intervals" over MinT on three tourism datasets;
  no figures in the abstract.
- **Limitations**: Gaussian residuals; tourism data only.

### 1.14 MinT is a set of Bates-Granger combinations (August 2026)
- **Title**: A Forecast Combination Framework for Hierarchical and Grouped Time Series Reconciliation
- **Authors**: Xixi Li, Zijia Chen, James W. Taylor, Xiaojie Mao
- **Venue**: arXiv 2608.13886 (v1 14 August 2026, v2 17 August 2026); https://arxiv.org/abs/2608.13886
- **Status**: VERIFIED (abstract and full HTML, results section read)
- **Theory**: every unbiased linear reconciliation equals a combination of hierarchy-induced candidate forecasts
  for each bottom series (Theorem 3.1); the MSE-optimal weights separate across bottom series and each is a
  Bates-Granger optimal combination; together they equal MinT (Propositions 3.2-3.4).
- **Numbers (RMSE skill against base, ARIMA base forecasts)**:
  - Australian electricity generation, 23 daily series: bottom-up −4.7 %, OLS +1.6 %, MinT-sample +3.6 %,
    MinT-shrink +4.2 %, best proposed +4.4 %. Top-level gains 0.3-0.9 %.
  - Australian labour force, 63 monthly series: bottom-up −27.1 %, MinT-shrink +0.4 %, MinT-sample +2.8 %, OLS
    +7.6 %, best proposed +10.1 %. At the top level every method is worse than base: −9 % for the best
    penalised variant, −21 % MinT-sample, −29 % MinT-shrink, −71 % bottom-up. Quoted: "no reconciliation method
    improves on the unreconciled Base forecast at Level 1".
  - Tables 2 and 3 were read directly from the PDF.
- **Limitations**: no significance tests; two small datasets; one base-model family; one-step covariance used
  for all horizons. The authors state that the value of the framework lies "not in guaranteeing uniform
  dominance at every aggregation level".

### 1.15 General linear constraints
- **Title**: Point and probabilistic forecast reconciliation for general linearly constrained multiple time
  series
- **Authors**: Daniele Girolimetto, Tommaso Di Fonzo
- **Venue**: Statistical Methods & Applications 33(2), 581-607, 2024; arXiv 2305.05330;
  DOI 10.1007/s10260-023-00738-6
- **Status**: VERIFIED (arXiv abstract)
- **Method**: replaces bottom/upper by free/constrained variables so that any linear constraint set can be
  reconciled, point and probabilistic. This free/constrained notation is the one extended to non-linear
  constraints in 3.8 and 3.10.

### 1.16 Conformal prediction with a projection step
- **Title**: Conformal Prediction for Hierarchical Data
- **Authors**: Guillaume Principato, Gilles Stoltz, Yvenn Amara-Ouali, Yannig Goude, Bachir Hamrouche,
  Jean-Michel Poggi
- **Venue**: arXiv 2411.13479 (v1 20 November 2024, v4 27 May 2026); https://arxiv.org/abs/2411.13479
- **Status**: VERIFIED (abstract and HTML)
- **Theory**: adding a projection to split conformal prediction keeps finite-sample coverage (i.i.d. scores) and
  gives ellipsoidal regions whose volume is no larger than without projection, pointwise in x, under an
  elliptical-residual assumption (Theorem 1). For component-wise intervals, the expected weighted sum of squared
  lengths does not increase (Theorem 3), and the oracle minimum-trace projection is best for all weightings
  (Theorem 4).
- **Numbers (synthetic only)**: joint volumes about 5 % smaller (17.4 → 16.5); component-wise total length 15-65 %
  smaller with WLS; estimated MinT is worse than no reconciliation in one large configuration (10,613 vs 10,424).
- **Limitations**: i.i.d. data, no real data, no time-series dependence; gains vanish when base forecasts are
  already coherent. This is the closest existing result to "reconciliation provably tightens calibrated
  intervals".

### 1.17 Other 2025-2026 reconciliation papers (short entries)
- **Robust reconciliation**: Aikawa, Suzuki, Yoshitake, Teshigawara, Iwabuchi, Kobayashi, Nakata,
  "Hierarchical Time Series Forecasting with Robust Reconciliation", arXiv 2510.20383 (v2 5 February 2026),
  Transactions on Machine Learning Research 2026 (venue per the ML Anthology listing). Worst-case over an
  uncertainty set around the estimated covariance; a semidefinite programme. VERIFIED (abstract); no numbers
  in the abstract.
- **RoME**: Wang, Wang, Cao, Yang, "Robust optimal reconciliation for hierarchical time series forecasting
  with M-estimation", arXiv 2602.22694 (26 February 2026). VERIFIED (abstract); no numbers.
- **Hierarchical Bayes**: Nugteren, Abolghasemi, Mengersen, Drovandi, "Hierarchical Bayes meets hierarchical
  forecasting: A flexible framework for level-focused forecasts", arXiv 2606.23009 (v2 11 November 2026). Soft
  coherence penalty and focus on the levels that matter for decisions. VERIFIED (abstract); no numbers.
- **Very short series**: Steinmeister, Pauly, "Iterative Trace Minimization for the Reconciliation of Very
  Short Hierarchical Time Series", arXiv 2409.18550 (v2 19 March 2025). VERIFIED (abstract).
- **Network flow**: Sharma, Estella Aguerri, Guimarans, "Hierarchical Forecast Reconciliation on Networks: A
  Network Flow Optimization Formulation", arXiv 2505.03955 (6 May 2025). Claims 3-40x faster than MinT.
  VERIFIED (abstract).
- **Discrete and bounded data**: Comiskey, "Coherent Hierarchical Forecasting for Proportion and Discrete Time
  Series", arXiv 2609.17918 (15 September 2026). Convolution plus exponential tilting. The arXiv comment says
  it is a working paper not to be circulated; do not build on it.
- **Software**: Girolimetto, Rombouts, Wilms, Yang, "FoReco and FoRecoML: A Unified Toolbox for Forecast
  Reconciliation in R", arXiv 2604.27696 (v2 25 June 2026). VERIFIED (abstract).
- **Quantile reconciliation**: Nam Ho-Nguyen, Hossein Alipour, Anastasios Panagiotelis, George Athanasopoulos
  (2026), "Optimal Forecast Reconciliation for Quantiles", Monash Econometrics and Business Statistics Working
  Paper 4/26 (RePEc:msh:ebswps:2026-4; https://ideas.repec.org/p/msh/ebswps/2026-4.html). PARTLY VERIFIED
  (abstract on the RePEc page; the Monash PDF refused the request). Chooses the reconciliation map by
  minimising expected pinball loss at a given quantile level: the expectation is estimated by sampling from
  the base forecasts (any distributional form), the pinball loss is smoothed for first-order optimisation, and
  the minimiser of the approximation is proved to converge to the true one. Abstract: "statistically
  significant" gains over MinT on simulated and real data; no figures. Paper 3.11 notes that the marginal
  quantiles of the resulting coherent distribution still need not add up. Needs a joint sample from the base
  forecasts, which quantile-only TSFMs do not provide (see 4.8).
- **Where gains come from**: Minh Nguyen, Farshid Vahid, Shanika L. Wickramasuriya, "Hierarchical forecasting:
  The role of information", arXiv 2605.29611 (28 May 2026). VERIFIED (abstract). Argues that the usual
  attribution of gains to the aggregation constraints is confounded, because base forecasts at different levels
  use different information sets; reconciliation mixes constraint and information effects. Proposes a
  regression-based information-combination method (IComb); simulations separate the two effects. No numbers in
  the abstract. Relevance: a TSFM that sees all series of a group in context already shares information, which
  is one reason to expect little from reconciliation afterwards (my inference).
- **Perspective**: West (2024), "Perspectives on constrained forecasting", Bayesian Analysis 19(4),
  1013-1039. UNVERIFIED (reference list of 3.11).

---

## 2. End-to-end coherent neural models

### 2.1 HierE2E
- **Title**: End-to-End Learning of Coherent Probabilistic Forecasts for Hierarchical Time Series
- **Authors**: Syama Sundar Rangapuram, Lucien D. Werner, Konstantinos Benidis, Pedro Mercado, Jan Gasthaus,
  Tim Januschowski
- **Venue**: ICML 2021, PMLR 139:8832-8843; https://proceedings.mlr.press/v139/rangapuram21a.html
- **Status**: VERIFIED (PMLR page and full PDF, Table 3 read)
- **Method**: DeepVAR produces a joint Gaussian; reparameterised samples are projected onto the coherent
  subspace by a closed-form (OLS) projection inside the training loop; loss on the projected samples.
- **Numbers (CRPS, Table 3; lower is better)**:

  | Method | Labour | Traffic | Tourism | Tourism-L | Wiki |
  |---|---|---|---|---|---|
  | best classical in the table | 0.0393 (PERMBU-MinT) | 0.0466 (ARIMA-ERM) | 0.0771 (PERMBU-MinT) | 0.1609 (ARIMA-MinT-shr) | 0.2206 (ARIMA-ERM) |
  | DeepVAR, no reconciliation | 0.0382 | 0.0400 | 0.0925 | 0.1581 | 0.2294 |
  | DeepVAR+ (projection after training) | 0.0433 | 0.0434 | 0.0958 | 0.1882 | 0.2439 |
  | Hier-E2E | 0.0340 ± 0.0088 | 0.0376 ± 0.0060 | 0.0834 ± 0.0052 | 0.1520 ± 0.0032 | 0.2038 ± 0.0110 |

  My calculation: end-to-end against unreconciled DeepVAR is 4-11 % better; projection as post-processing is
  4-19 % worse than no reconciliation on all five datasets.
- **Limitations**: the paper itself says reconciliation as a post-processing step "can worsen the forecasts".
  Unreconciled DeepVAR beats the best classical reconciliation method on three of the five datasets (my reading
  of Table 3). Run-to-run standard deviation on Labour (0.0088) is larger than the gain (0.0042); small public
  datasets; Gaussian outputs only.

### 2.2 DPMN
- **Title**: Probabilistic Hierarchical Forecasting with Deep Poisson Mixtures
- **Authors**: Kin G. Olivares, O. Nganba Meetei, Ruijun Ma, Rohan Reddy, Mengfei Cao, Lee Dicker
- **Venue**: International Journal of Forecasting, hierarchical forecasting special issue (arXiv lists 2023; later
  papers cite 2024); arXiv 2110.13179 (v8 11 April 2023); https://arxiv.org/abs/2110.13179
- **Status**: VERIFIED (arXiv abstract)
- **Method**: a neural network parameterises a finite Poisson mixture for the joint distribution of the bottom
  series; aggregation rules for mixtures give coherent distributions by construction.
- **Numbers**: CRPS 11.8 % better on Australian tourism, 8.1 % on Favorita; "no significant difference from
  statistical baselines" on Traffic, where the hierarchy was assigned at random.
- **Limitations**: count data; one mixture shared across the hierarchy.

### 2.3 HINT
- **Title**: v1 "HINT: Hierarchical Mixture Networks For Coherent Probabilistic Forecasting"; current v2
  "Hierarchically Coherent Multivariate Mixture Networks"
- **Authors**: Kin G. Olivares, David Luo, Cristian Challu, Stefania La Vattiata, Max Mergenthaler, Artur Dubrawski
- **Venue**: arXiv 2305.07089 (v1 11 May 2023, v2 16 October 2023); https://arxiv.org/abs/2305.07089
- **Status**: VERIFIED (arXiv abstract, both versions)
- **Method**: any neural forecaster with a multivariate mixture head, composite likelihood, and bootstrap sample
  reconciliation.
- **Numbers**: "13.2 % average accuracy improvement" on most datasets. In the 2026 e2eTD comparison (2.9) HINT
  is clearly beaten on M5 and Favorita.

### 2.4 SHARQ
- **Title**: Simultaneously Reconciled Quantile Forecasting of Hierarchically Related Time Series
- **Authors**: Xing Han, Sambarta Dasgupta, Joydeep Ghosh
- **Venue**: AISTATS 2021, PMLR 130:190-198; arXiv 2102.12612
- **Status**: VERIFIED (PMLR and arXiv)
- **Method**: quantile regression loss plus regularisers that pull quantile forecasts toward coherence; soft
  coherence, any differentiable model.
- **Limitations**: enforcing additive quantiles conflicts with the result of 3.11 that true marginal quantiles
  are additive only under comonotonicity.

### 2.5 Dirichlet proportions
- **Title**: Dirichlet Proportions Model for Hierarchically Coherent Probabilistic Forecasting
- **Authors**: Abhimanyu Das, Weihao Kong, Biswajit Paria, Rajat Sen
- **Venue**: UAI 2023, PMLR 216:518-528; arXiv 2204.10414
- **Status**: VERIFIED (PMLR and arXiv)
- **Method**: probabilistic top-down: learn the root distribution and time-varying Dirichlet proportions for
  each parent's children.
- **Numbers**: "up to 26 %" better on most datasets; a theoretical argument for top-down over bottom-up.

### 2.6 CLOVER
- **Title**: CLOVER: Probabilistic Forecasting with Coherent Learning Objective Reparameterization
- **Authors**: Kin G. Olivares, Geoffrey Négiar, Ruijun Ma, O. Nangba Meetei, Mengfei Cao, Michael W. Mahoney
- **Venue**: arXiv 2307.09797 (v1 19 July 2023, v4 21 December 2024); no journal listed
- **Status**: VERIFIED (arXiv abstract)
- **Method**: MQ-forecaster network with a multivariate Gaussian factor model that is coherent by construction;
  differentiable samples allow training on quantile loss or scaled CRPS.
- **Numbers**: 15 % better scaled CRPS on average over six public datasets.

### 2.7 PROFHiT (soft coherence)
- **Title**: When Rigidity Hurts: Soft Consistency Regularization for Probabilistic Hierarchical Time Series
  Forecasting
- **Authors**: Harshavardhan Kamarthi, Lingkai Kong, Alexander Rodríguez, Chao Zhang, B. Aditya Prakash
- **Venue**: KDD 2023 (arXiv comment); arXiv 2206.07940
- **Status**: VERIFIED (arXiv abstract)
- **Numbers**: accuracy 41-88 % better; robust with up to 10 % of series missing.
- **Note**: argues that real data often deviate from the hierarchy, so hard coherence can hurt.

### 2.8 Learned oblique projection
- **Title**: Learning Optimal Projection for Forecast Reconciliation of Hierarchical Time Series
- **Authors**: Asterios Tsiourvas, Wei Sun, Georgia Perakis, Pin-Yu Chen, Yada Zhu
- **Venue**: ICML 2024, PMLR 235:48713-48727; https://proceedings.mlr.press/v235/tsiourvas24b.html
- **Status**: VERIFIED (PMLR abstract); no numbers on the page.

### 2.9 e2eTD (June 2026)
- **Title**: End-to-end probabilistic hierarchical forecasting of large hierarchies via probabilistic top-down
- **Authors**: Lorenzo Zambon, Dario Azzimonti, Giorgio Corani
- **Venue**: arXiv 2606.26774 (v1 25 June 2026, v2 30 July 2026); https://arxiv.org/abs/2606.26774
- **Status**: VERIFIED (abstract and HTML)
- **Method**: forecast only about 0.3 % of the hierarchy (smooth upper series, ETS with regressors), reconcile
  those, then push samples down a binary tree with count marginals and a Plackett copula for each split.
- **Numbers (mean weighted scaled pinball loss)**: M5 0.164 against 0.215 (Long 2025), 0.283 (HINT), 0.300 (WLS on
  seasonal naive); Favorita 0.183 against 0.196-0.277. Would rank 11th of 892 in M5 Uncertainty. Runs in 5-20
  minutes on a laptop.
- **Limitations**: manual choice of upper series; proportions nearly time-invariant; removing regressors costs
  18.3 % on M5; neural end-to-end methods and MinT not run; no TSFM base forecaster.

### 2.10 Sparse hierarchical loss
- **Title**: Hierarchical Forecasting at Scale
- **Authors**: Olivier Sprangers, Wander Wadman, Sebastian Schelter, Maarten de Rijke
- **Venue**: International Journal of Forecasting 2024; arXiv 2310.12809 (v2 26 February 2024)
- **Status**: VERIFIED (arXiv abstract and HTML)
- **Method**: one bottom-level LightGBM trained with a loss that sums errors over all aggregations; coherent
  without post-processing.
- **Numbers**: up to 10 % RMSE on M5; 2 % at product level in production. Negative result for post-hoc
  reconciliation in 6.6.

### 2.11 Temporal hierarchies, neural
- **Coherent Probabilistic Forecasting of Temporal Hierarchies**: Rangapuram, Kapoor, Nirwan, Mercado,
  Januschowski, Wang, Bohlke-Schneider, AISTATS 2023, PMLR 206:9362-9376. Global model with joint embeddings of
  aggregation levels plus temporal reconciliation. VERIFIED (PMLR abstract); no numbers on the page.
- **GMP-AR**: Zhou et al., "GMP-AR: Granularity Message Passing and Adaptive Reconciliation for Temporal
  Hierarchy Forecasting", arXiv 2406.12242, AAAI 2024 (DOI 10.1609/aaai.v38i8.28795). VERIFIED (abstract).
- **Latent mean encoding**: Salatiello, Birr, Kunz, "Hierarchical Time Series Forecasting Via Latent Mean
  Encoding", arXiv 2506.19633 (24 June 2025). Modules per temporal level; M5. VERIFIED (abstract).

### 2.12 2026 benchmark of deep models with reconciliation
- **Title**: Probabilistic and Point Reconciliation in Deep Learning-Based Hierarchical Forecasting for Retail
- **Authors**: José Gomes, José Manuel Oliveira, Patrícia Ramos
- **Venue**: Sustainability 18(17), 8746, 26 August 2026; DOI 10.3390/su18178746
- **Status**: VERIFIED (publisher page)
- **Numbers**: on M5, MinT-type methods help at aggregate levels against bottom-up (PatchTST total MASE 2.473 →
  0.537) and hurt at product-store level (1.367 bottom-up against 1.483-1.752); MinT-shrink is worst.
- **Limitations**: no unreconciled base in the tables, so no gain over base is measured; no TSFM.

### 2.13 Neural reconciler for transit
- Nguyen, Fazlagic, Loft, Rodrigues, "Hierarchical Forecast Reconciliation for Urban Rail Transit Demand
  Prediction under Operational Disruptions", arXiv 2606.07044 (v2 29 September 2026). Larger cross-level
  disagreement goes with larger reconciliation gains. VERIFIED (abstract).

---

## 3. Temporal hierarchies, cross-temporal reconciliation, non-linear aggregation

### 3.1 THieF
- **Title**: Forecasting with temporal hierarchies
- **Authors**: George Athanasopoulos, Rob J. Hyndman, Nikolaos Kourentzes, Fotios Petropoulos
- **Venue**: European Journal of Operational Research 262(1), 60-74, October 2017
- **Id**: DOI 10.1016/j.ejor.2017.02.046; https://robjhyndman.com/publications/temporal-hierarchies/
- **Status**: VERIFIED (Crossref and author page)
- **Method**: build non-overlapping temporal aggregates of one series, forecast each level, reconcile; structural
  scaling needs no residuals. Model-free: forecasts from any source can be combined.
- **Numbers**: none in the abstract; gains "especially when modelling uncertainty is high" and at more aggregate
  levels (review).
- **Limitations**: sums only; few complete observations of the hierarchy for covariance estimation.

### 3.2 Cross-temporal point reconciliation
- **Title**: Cross-temporal forecast reconciliation: Optimal combination method and heuristic alternatives
- **Authors**: Tommaso Di Fonzo, Daniele Girolimetto
- **Venue**: International Journal of Forecasting 39(1), 39-57, 2023 (volume and pages from memory);
  arXiv 2006.08570; DOI 10.1016/j.ijforecast.2021.08.004
- **Status**: VERIFIED (arXiv abstract)
- **Method**: closed-form optimal combination under joint cross-sectional and temporal constraints, plus an
  iterative heuristic; 95 quarterly Australian GDP series.

### 3.3 Cross-temporal probabilistic reconciliation
- **Title**: Cross-temporal probabilistic forecast reconciliation: Methodological and practical issues
- **Authors**: Daniele Girolimetto, George Athanasopoulos, Tommaso Di Fonzo, Rob J. Hyndman
- **Venue**: International Journal of Forecasting 40(3), 1134-1151, 2024; arXiv 2303.17277 (v3 27 October 2023)
- **Status**: VERIFIED (arXiv HTML; results tables not legible in the extraction, so no numbers quoted)
- **Method**: draw a joint sample of base forecasts (Gaussian, or a cross-temporal joint block bootstrap) and
  project each draw; four covariance approximations cut parameters by 86-94 %; multi-step and overlapping
  residuals, because one-step residuals are "not suitable" for temporal dependence.
- **Limitations**: continuous data; negatives possible; needs in-sample residuals at every level.

### 3.4 Related cross-temporal work (short entries)
- Di Fonzo, Girolimetto, "Enhancements in cross-temporal forecast reconciliation, with an application to solar
  irradiance forecasts", arXiv 2209.07146 (15 September 2022): sequential spatial-then-temporal reconciliation
  can give negative and incoherent forecasts; simultaneous reconciliation fixes this. VERIFIED (abstract).
- Girolimetto, Di Fonzo, "Insights into regression-based cross-temporal forecast reconciliation",
  arXiv 2410.19407 (25 October 2024): conditions under which sequential, iterative and optimal approaches
  coincide; hourly PV data. VERIFIED (abstract).
- Abolghasemi, Girolimetto, Di Fonzo, "Balancing Accuracy and Costs in Cross-Temporal Hierarchies:
  Investigating Decision-Based and Validation-Based Reconciliation", arXiv 2412.11153 (15 December 2024): wind
  power; covariance from validation errors; evaluation by decision cost. VERIFIED (abstract); no numbers.

### 3.5 Temporal hierarchies for load
- **Title**: Temporal hierarchies with autocorrelation for load forecasting
- **Authors**: Peter Nystrup, Erik Lindström, Pierre Pinson, Henrik Madsen
- **Venue**: European Journal of Operational Research 280(3), 876-888, February 2020; DOI 10.1016/j.ejor.2019.07.061
- **Status**: PARTLY VERIFIED (Crossref record; content as described in the review: covariance estimators that
  use the autocorrelation of forecast errors, demonstrated on short-term electricity load; numbers not checked)

### 3.6 Temporal aggregation for intermittent series
- Kourentzes, Athanasopoulos (2021), "Elucidate structure in intermittent demand series", European Journal of
  Operational Research (title and journal from memory, not re-verified). PARTLY VERIFIED via the review, which
  describes Kourentzes and Athanasopoulos (2021) on aerospace spare parts: temporal hierarchies expose
  seasonality and trend at aggregate levels and reconciled forecasts "dominate the base forecasts on a variety
  of metrics".
- This is the regime where the Chronos-3 aggregation head reports its largest gain (4.2).

### 3.7 Updating with real-time data
- Neubauer, Filzmoser, "Enhancing Forecasts Using Real-Time Data Flow and Hierarchical Forecast Reconciliation,
  with Applications to the Energy Sector", arXiv 2411.01528 (3 November 2024): temporal hierarchy with
  partially observed periods; pruning then reconciliation. VERIFIED (abstract); no numbers.
- Rønlev-Knudsen, Madsen, Møller, "Online forecast reconciliation using linear models", arXiv 2606.23326
  (22 June 2026): recursive, adaptive reconciliation; district heating load in a temporal hierarchy.
  VERIFIED (abstract); no numbers.

### 3.8 Non-linear constraints, point forecasts
- **Title**: Forecast reconciliation with non-linear constraints
- **Authors**: Daniele Girolimetto, Anastasios Panagiotelis, Tommaso Di Fonzo, Han Li
- **Venue**: arXiv 2510.21249 (24 October 2025); https://arxiv.org/abs/2510.21249
- **Status**: VERIFIED (abstract)
- **Method**: project forecasts onto a non-linear surface by constrained optimisation (NLCR); sufficient
  conditions for guaranteed improvement; ratios (mortality, unemployment rates).

### 3.9 Error-reduction theorems for non-linear constraints
- **Title**: Nonlinear reconciliation: Error reduction theorems
- **Authors**: Lorenzo Nespoli, Anubhab Biswas, Roberto Rocchetta, Vasco Medici
- **Venue**: Transactions on Machine Learning Research 2026 (OpenReview id dXRWuogm3J, per ML Anthology);
  arXiv 2507.22500 (v1 30 July 2025, v2 14 January 2026)
- **Status**: VERIFIED (arXiv HTML)
- **Theory**: for a C² hypersurface with convex sub- or super-level sets, orthogonal projection reduces the
  Euclidean error for every true point on the manifold when the forecast lies on the favourable side
  (Theorem 1); extension to several constraints (Theorem 2); otherwise only an empirical probability of
  improvement with Clopper-Pearson bounds (Theorem 3).
- **Numbers (simulated)**: RMSE fell in about 34 % of cases on a paraboloid and 87 % on an exponential manifold;
  always reconciling made RMSE worse on a Rastrigin surface. Example 1: by Jensen's inequality the optimal mean
  forecast lies on the side where the guarantee does not apply.
- **Limitations**: smooth constraints only. The maximum and other non-smooth aggregates are outside the
  assumptions and are not mentioned.

### 3.10 Non-linear probabilistic reconciliation (named in the brief)
- **Title**: Nonlinear Probabilistic Forecast Reconciliation
- **Authors**: Anubhab Biswas, Lorenzo Zambon, Lorenzo Nespoli, Giorgio Corani
- **Venue**: arXiv 2604.26668 (v1 29 April 2026, v2 14 September 2026, v3 17 September 2026), stat.ME
- **Status**: VERIFIED (abstract and HTML)
- **Method**: (i) project each base sample onto the non-linear manifold (Newton-Raphson per sample, OLS/WLS/
  full weights); (ii) conditioning with an unscented Kalman filter, assuming Gaussian marginals and
  independence between free and constrained base forecasts.
- **Constraints covered**: ratios and products, smooth synthetic surfaces. Continuity is assumed. No maximum.
- **Numbers (relative CRPS against base, one-step horizon; Tables 3 and 6 read directly from the PDF)**: UKF
  0.91 (Swiss immigration rates), 0.96 (citizenship), 0.97 (Australian tourism shares); full projection 0.93,
  0.97, 1.02; WLS projection 0.94, 0.99, 1.02; OLS projection 1.21, 1.36, 1.09 (worse than base, attributed to
  scaling); probabilistic bottom-up 0.95, 1.00, 1.03. On tourism the UKF is "the only reconciliation method
  that improves the score against the base forecast" (2.6 %). Synthetic: UKF 0.94-0.96, projections 0.95-0.99.
  UKF is 6-7x to about 1000x faster than projection. With 50 free series UKF is worse than base (1.01; from
  the HTML extraction).
- **Limitations (authors)**: guarantees "are currently limited to point forecasts"; establishing them for
  probabilistic reconciliation "remains an important open problem"; the mean of a non-linearly coherent
  distribution is generally not coherent; discrete data not handled; horizon 1 only; base forecasts are
  auto.arima.
- **Future work named by the authors**: conditioning is defined for arbitrary base forecasts, and going beyond
  the Gaussian approximation "would require replacing the UKF with sample-based approximations, for example via
  importance sampling or MCMC". This has not been done.

### 3.11 "Coherence is not enough" (named in the brief)
- **Title**: Coherence is not enough: Aggregation constraints across predictive distributions, forecasts and
  decisions
- **Authors**: Shun Hu, Yanfei Kang
- **Venue**: arXiv 2609.15167 (v1 14 September 2026), stat.ME; code at
  https://github.com/Eurekacoding/coherence-is-not-enough
- **Status**: VERIFIED (abstract and HTML)
- **Theory**:
  - Theorem 4 / Corollary 5: for an affine map, marginal quantiles at a level other than 1/2 commute with the map
    over a class containing all diagonal Gaussians only if every row of the matrix has at most one non-zero,
    positive entry. In a genuine hierarchy with two or more free bottom series this fails for OLS, WLS and MinT.
  - Proposition 6: for Gaussians the quantile gap equals the sum of component standard deviations minus the
    standard deviation of the sum, times z_α (a diversification benefit); zero only under comonotonicity.
  - Proposition 7: true marginal quantiles are additive at every level if and only if the variables are
    comonotonic.
  - Proposition 3: the mean of a distribution on a curved constraint surface is displaced from the surface by
    about half the trace of curvature times covariance. Means stay coherent only for affine constraints.
  - Proposition 1: conditioning on a zero-probability non-linear constraint is not unique; it depends on how the
    residual is written (rate residual and count residual give different laws).
  - Corollary 8 / Proposition 9: under Bregman losses the constrained decision depends only on the mean; under
    quantile or expectile losses it does not, and no mean-based rule recovers it.
- **Numbers**: Australian tourism, 85 series, 28 origins: the two ways of building the national 0.95 quantile
  differ by a median of 159.9 % of the reconciled 90 % interval width (bottom-up) and 115.3 % (MinT-shrink); the
  mean report wins on squared error at 19 of 28 origins while the 0.8-quantile action wins on 4:1 asymmetric
  loss at all 28.
- **Limitations (authors)**: population-level results; one dataset; "commutation results for learned or
  nonlinear maps, expectiles and path summaries are left open". Maxima are not analysed.

### 3.12 Peak load in temporal hierarchies
- **Bahman, Zareipour (2025)**, "Long-Term Multi-Resolution Probabilistic Load Forecasting Using Temporal
  Hierarchies", Energies 18(11), 2908, DOI 10.3390/en18112908. VERIFIED (publisher page). Hourly-daily-
  monthly-yearly hierarchy for Alberta; daily, monthly and yearly peaks are read off the reconciled hourly
  forecast, not reconciled as nodes (handling under-specified). Hourly RMSE +4.7 to +5.0 % (structural WLS, two
  cities), +27.5 % (OLS, province); daily-peak pinball +7.3 % and +5.3 %. "No clear winner"; bottom-up and
  variance-scaled WLS often degrade aggregated and peak forecasts.
- **Debnath, Ghosh, De La Ree, Freeman, Jones (2026)**, "Long-Term Operational Planning Using Scenario-Based
  System Load Forecasting", arXiv 2609.34140 (28 September 2026). VERIFIED (PDF text). States that for peaks the
  "temporal hierarchy is inherently non-additive" because weekly and monthly peaks are maxima, and handles it
  by "applying the maximum operator" to daily point forecasts. No comparison with a direct forecast of the
  monthly peak; the maximum of point forecasts is biased low for the expected maximum (my inference).
- **Kim, Jeon, Choi (2026)**, "Cross-temporal probabilistic reconciliation for monthly peak electricity demand
  under climate scenarios", SSRN preprint, DOI 10.2139/ssrn.7532227 (deposited 27 September 2026). PARTLY
  VERIFIED: abstract from the Crossref record; SSRN page refused. Joint cross-sectional and cross-temporal
  reconciliation "under non-linear constraints" for monthly peaks, with STL; South Korea; base models include
  Chronos-2. No numbers in the abstract. This is the only item found that claims probabilistic reconciliation
  of peaks with a TSFM; obtain the full text.
- **Gonzalez-Sierra, Vélez, Arango-Manrique (2026)**, "Shape-preserving minimum trace (SP-MinT): a regularized
  forecast reconciliation method for hierarchical time series", Scientific Reports 16, 32957, 19 July 2026,
  DOI 10.1038/s41598-026-61641-0. PARTLY VERIFIED (Crossref abstract; article page not opened). Adds a
  day-of-week shape prior to MinT; Victorian electricity demand; RMSE −31.94 % and DTW shape error −43.16 %
  against MinT-WLS. One dataset, comparison is with a reconciliation method, not with base forecasts.

- **Unverified lead**: a University of Calgary thesis on long-term probabilistic load forecasting across
  temporal resolutions (author not confirmed; the repository refused the request). A search snippet says it
  treats the relation between an hourly trajectory and a daily peak as non-additive and proposes "peak-informed
  updating" as an extension of reconciliation beyond additive constraints. UNVERIFIED; worth obtaining.

### 3.13 Coherent aggregates over windows of the horizon (pre-TSFM precedent)
- **Title**: Coherent Probabilistic Aggregate Queries on Long-horizon Forecasts
- **Authors**: Prathamesh Deshpande, Sunita Sarawagi
- **Venue**: arXiv 2111.03394 (v1 5 November 2021, v2 25 May 2022); cited elsewhere as IJCAI 2022 (venue not
  re-verified)
- **Status**: VERIFIED (arXiv abstract)
- **Method**: a model forecasts base-level values and aggregates over windows; an inference step based on
  Kullback-Leibler divergence, with a closed-form solution, makes base-level and aggregate predictive
  distributions agree.
- **Numbers**: abstract claims better accuracy for base values and for aggregates not used in inference; none
  given.
- **Why it matters here**: this is the closest precedent for reconciling a directly forecast window aggregate
  with per-step forecasts. It is for linear aggregates with a trained model; the same idea has not been applied
  to a maximum or to a zero-shot aggregation head.

### 3.14 Peripheral
- Moreira (2026), "The Granularity Paradox: How Temporal Disaggregation Inflates In-Sample Fit and Compounds
  Out-of-Sample Error", arXiv 2607.05450: pointwise metrics can hide cumulative error; single procurement
  dataset. VERIFIED (abstract). Weak evidence, cited only for the idea of evaluating on cumulative targets.

---

## 4. Reconciliation combined with foundation models and zero-shot forecasters

### 4.1 Chronos-2, hierarchical case study (October 2026)
- **Title**: Chronos-2: A foundation model for multivariate time series forecasting (extended version of the
  technical report "Chronos-2: From Univariate to Universal Forecasting", arXiv 2510.15821, 17 October 2025)
- **Authors**: Abdul Fatir Ansari, Oleksandr Shchur, and 23 others
- **Venue**: arXiv 2610.41956 (30 October 2026), 41 pages
- **Status**: VERIFIED (abstract and HTML, section 6.5 and appendix). Note: this is not the Chronos-3 paper.
- **Setup**: Tourism-Q (89 series, horizon 8) and Tourism-M (555 series, horizon 12). Chronos-2 run univariate (U)
  or with all series of the hierarchy as one group (ICL).
- **Numbers**: mean coherence error falls from 3.8 % to 2.0 % (Tourism-Q) and from 15.2 % to 4.4 % (Tourism-M) with
  ICL and no reconciliation. After bottom-up, median scaled quantile loss 0.56 and 0.60, the lowest among
  HierE2E, ETS and ARIMA with the same procedure (figures for the baselines are only in a plot).
- **How the coherent distribution is built** (appendix, read directly from the PDF): 100 samples from the
  bottom-level predicted quantiles by inverse-CDF interpolation, "for each sample, a uniform random variable"
  is drawn and mapped through the quantile function; samples are summed with the summing matrix. The text does
  not say whether the uniform draw is shared across series and steps or independent, and no copula is mentioned.
  Shared draws would make all series comonotone (aggregate intervals too wide); independent draws would ignore
  positive dependence (too narrow). Either way the dependence between bottom series is not modelled.
- **Limitations (authors)**: the model "does not provide a joint predictive distribution and cannot natively
  generate sample trajectories with coherent dependence across dimensions and time". Bottom-up only "for
  simplicity"; "more sophisticated reconciliation methods could also be applied" but were not tried; two tourism
  datasets. Practical limits stated: pretrained with groups of at most 32 series, cross-learning benefits
  observed up to roughly 256 series, lead-lag relations captured within about 30 time steps.

### 4.2 Chronos-3 aggregation layer (December 2026)
- **Sources**: Amazon Science blog "Introducing Chronos-3: Steering forecasts with natural language", 4 December
  2026 (https://www.amazon.science/blog/introducing-chronos-3-steering-forecasts-with-natural-language); the
  repository README lists the release as 6 December 2026; Hugging Face model card amazon/chronos-3-base;
  quick-start notebook notebooks/chronos-3-quickstart.ipynb.
- **Status**: VERIFIED at those primary sources. No paper, arXiv id or citation exists on any of them. No
  description of the architecture or training of the aggregation head.
- **What it does**: `predict_df(..., aggregation="sum" | "max" | "min", aggregation_indices=...)` returns
  quantiles of the sum, maximum or minimum over the whole horizon or over a chosen window of steps (default:
  whole horizon). The notebook says it "forecasts the quantiles of the sum, maximum or minimum directly". Models:
  tiny 25M to large 1.5B parameters; 103 quantile levels; context up to 32K steps.
- **Numbers**: blog: error on fev-bench reduced "by up to 30 % relative to naïvely combining the per-step
  forecasts". Notebook: 400 intermittent M5 products, 28-day totals, weighted quantile loss 0.2846 (aggregation
  head) against 0.4961 (sum of per-step quantiles), 43 % lower by my calculation; 7 % of true totals fall below
  the summed median against 49 % for the aggregation head.
- **Limitations**:
  - The only baseline is the sum of per-step quantiles, which the notebook itself says "assumes that all steps
    are low or high together" (comonotone). No comparison with sampling paths through a copula or with a
    forecast of the pre-aggregated series.
  - All published numbers are for sums. No evaluation of "max" or "min" was found anywhere.
  - No output for the timing of the maximum.
  - Nothing ensures that the aggregate quantiles agree with the per-step quantiles, or with each other across
    windows (sum of two half-day totals against the day total). Coherence is not claimed.
  - Aggregation is over time within one series; sums across series are not covered.
  - One secondary article attributes the 30 % figure differently; the blog wording above is the primary one.

### 4.3 Forecast form limits what can be derived
- **Title**: Foundation Model Forecasts: Form and Function
- **Authors**: Alvaro Perez-Diaz, James C. Loach, Danielle E. Toutoungi, Lee Middleton
- **Venue**: arXiv 2510.19345 (22 October 2025); https://arxiv.org/abs/2510.19345
- **Status**: VERIFIED (abstract and HTML)
- **Content**: survey of 53 TSFMs: about two-thirds give only point or parametric forecasts. In the table:
  Chronos and Sundial give trajectories; Chronos-Bolt, Chronos-2 and TiRex give quantiles; Moirai, Lag-Llama and
  Toto are parametric; TimesFM is listed as point (the table predates later versions).
- **Theory**: Proposition 2: for horizon two or more and continuous marginals there are at least two joint
  distributions with the same marginals and different probabilities for some path-dependent event. Sums, maxima,
  threshold crossing and scenario generation need joint paths; only the mean of a window sum follows from
  marginals.
- **Limitations**: no experiments; non-identifiability is shown, not its practical size; no bounds for the
  maximum or the sum.

### 4.4 Temporal reconciliation of a TSFM for PV
- **Title**: Temporal hierarchical forecast reconciliation of photovoltaic power generation from heterogeneous
  base models
- **Authors**: Harold Felipe Calderón González, Alberto Gudiño-Ochoa
- **Venue**: Measurement: Energy 10, 100094, June 2026; DOI 10.1016/j.meaene.2026.100094
- **Status**: PARTLY VERIFIED (Crossref record; publisher page refused; numbers below are from a search
  snippet and are UNVERIFIED)
- **Reported**: Belgian PV; TBATS, LightGBM, KAN, NHITS, NBEATSx and TimeGPT. Deep and foundation models gain
  mainly from variance-based reconciliation; simpler estimators often degrade. TimeGPT about 4 % globally; deep
  models 6-17 %; LightGBM stays best overall.

### 4.5 Learned reconciliation on frozen Chronos-2
- **Title**: Residual-Preserving Reconciliation and Seasonal Uncertainty in Foundation-Model Forecasts of Surface
  Heat Fluxes at a Tibetan Plateau Alpine Site
- **Authors**: Qingjie Liu, Shanshan Li, Zhian Pan, Huanzhi Gao, Guan Li
- **Venue**: Atmosphere 17(10), 1013, 15 October 2026; DOI 10.3390/atmos17101013
- **Status**: VERIFIED (publisher page)
- **Method**: frozen Chronos-2 forecasts four linked energy-balance variables; a small local network sets
  state-dependent weights of a linear projection onto the balance constraint.
- **Numbers**: MAE gains 2.7-4.2 % for sensible heat and 0.3-3.9 % for latent heat; forcing the residual to zero
  is clearly worse; XGBoost and a GRU beat the reconciled TSFM in several comparisons.
- **Limitations**: one station; not zero-shot; cross-variable constraint, not a temporal hierarchy.

### 4.6 Practitioner evidence (not peer reviewed)
- **Roque, "Forecast Reconciliation on the Australian Tourism Hierarchy: MinT, Bias and Chronos-Bolt"**, ZAAI
  blog, 10 September 2026 (https://zaai.ai/blog/forecast-reconciliation-where-it-helps-and-hurts). VERIFIED (blog
  opened). 415 monthly series, four rolling folds. With AutoETS base: MinT 0.8 % better overall, total 12 % worse
  (3-25 % by fold); bottom-up total 24 % worse. With Chronos-Bolt-small zero-shot: medians biased −4.7 % at the
  total and −15.8 % at the bottom; bottom-up makes the total 50 % worse than the raw Chronos total; structural
  WLS 16 % worse. Zero-shot models give no in-sample residuals for MinT; residuals from three backtests gave a
  total 13 % worse. Advice: measure and correct bias by level first; never sum quantile-model medians.
- **Nixtla documentation, "Temporal Hierarchical Forecasting with TimeGPT"**
  (https://www.nixtla.io/docs/forecasting/special-topics/temporal_hierarchical). VERIFIED (page opened). One
  German hourly electricity series, one 48-hour window, hourly and 2-hourly levels, structural WLS: MAE 18.5 →
  6.16 (hourly) and 25.2 → 12.0 (2-hourly). A 61 % gain from combining two forecasts of the same model is not
  plausible as a general effect; single window, treat as an illustration.
- **The Forecasting Company, "Coherent hierarchical forecasting with a foundation model: forecasts that add
  up"**, 12 November 2026 (https://www.theforecastingcompany.com/blog/hierarchical-forecasts/). VERIFIED (blog
  opened). Claims an internal, unreleased TSFM whose forecasts and uncertainty ranges are coherent at every
  level; M5 WRMSSE 0.5169 (would rank first; winner 0.5204) and weighted scaled pinball loss 0.1468 (winner
  0.1542). Mechanism not disclosed; one dataset and window; results cannot be checked. Also reports that the
  public model's independent forecasts disagree with the sum of product forecasts by 9-20 %.

### 4.7 Other TSFM items touching hierarchies
- Yang, Cao, Liu, "Foundation Models for Demand Forecasting via Dual-Strategy Ensembling", arXiv 2507.22053
  (29 July 2025): fine-tuning and inference partitioned by hierarchy level plus model ensembling; M5.
  VERIFIED (abstract); no reconciliation, no numbers in the abstract.
- Iyer, Dabbeeru, "Forecasting Retail Sales at Every Grain: Trees, Foundation Models, Transformers and World
  Models Compared on Four Public Data Sets", arXiv 2610.25170 (v3 17 November 2026): one forecast at the finest
  grain summed to all grains; TimesFM and Chronos-Bolt among the models; the average of a tuned world model and
  LightGBM is best in 22 of 27 cases. VERIFIED (abstract).
- **Multi-resolution TSFM that is coherent by design**: none found in the literature I could open. Multi-scale
  patching (for example TimeFound, arXiv 2503.04118; seen only in a search result) is an architecture choice
  and does not enforce coherence across resolutions.

### 4.8 Adjacent late-2026 cluster: sample paths from quantile forecasters
Found in the last search that went through; abstract level only unless stated. These papers address path
functionals (maximum, total, first-passage time) by building a joint distribution over the horizon, not by
reconciliation. They are the main competitors to any reconciliation-based route.

- **PathFM**: Jiachen Yao, Xiyuan Zhang, Annan Yu, Boran Han, Abdul Fatir Ansari, Shuai Zhang, Michael
  Bohlke-Schneider, Bernie Wang, "PathFM: Fast Generative Forecasting of Multivariate Trajectories",
  arXiv 2610.22358 (v1 15 October 2026, v2 27 November 2026). VERIFIED (abstract). A pretrained flow-matching
  model that generates whole trajectories, distilled to one or two sampling steps; motivated by "cumulative
  demand, peak load, and event timing". Introduces fps-bench (fev-bench tasks with energy and variogram scores
  and downstream metrics; according to the AskTwice paper below, the sub-scores include the CRPS of the total, of
  the maximum and of the first-passage time). No numbers in the abstract. Same group as Chronos.
- **AskTwice**: Vladimir Poludnyakov, Alexey Zaytsev, "Ask Twice: Turning a Frozen Quantile Forecaster into a
  Path Generator", arXiv 2612.23306 (14 December 2026). VERIFIED (abstract and HTML). Training-free: query the
  frozen model on the series and on its first differences; the two spreads give a target correlation for each
  pair of neighbouring steps; a Gaussian chain with a Student-t scale is mapped through the model's own
  quantile functions, so marginals are preserved. CRPS of the path maximum 30.4 % lower than a historical AR(1)
  copula with 96 observations of history (7.4 % with 511, not significant with 8096); 15.5 % lower than the same
  sampler with historical correlation. CRPS of the total only 2.0 % lower; peak timing within two steps 19.9 %
  against 18.4 %; a 95 % interval for the maximum covers 88 %. Limits stated: cannot identify longer-lag
  dependence such as the law of the horizon sum; on a synthetic daily-cycle process with 96 observations of
  history the maximum is 10 % worse than the AR(1)-copula baseline; channels sampled independently. Forecasters: TimesFM-3, Chronos-2, Timestral-209M,
  Chronos-Bolt, TiRex. Chronos-3 and its aggregation head are not mentioned.
- **Baron et al.**: Ethan Baron, Boris Oreshkin, Ruijun Ma, Hanyu Zhang, Kari Torkkola, Michael W. Mahoney,
  Andrew Gordon Wilson, Tatiana Konstantinova, "Efficiently Generating Correlated Sample Paths from Multi-step
  Time Series Foundation Models", arXiv 2510.02224 (2 October 2025), NeurIPS 2025 workshop. VERIFIED (abstract).
  Copula-based paths from one forward pass; the AR(1)-copula baseline in AskTwice.
- **Choi et al.**: Jinmyeong Choi, Jinkwan Jang, Seul Lee, Taesup Kim, "Interweaving Marginals into Multivariate
  Sample Paths: Training-Free Dependence Construction for Probabilistic Time Series Foundation Models",
  arXiv 2609.25980 (v2 21 November 2026). VERIFIED (abstract). Holds marginals fixed and compares couplings;
  historical temporal and cross-channel relations "substantially" improve dependence diagnostics.
- **CPSS**: Anurup Naskar, Pritthijit Nath, Paramita Koley, Niloy Ganguly, "Conditional Projective Scenario
  Systems for Long-Horizon Joint Forecasting", arXiv 2612.00100 (30 November 2026). VERIFIED (abstract). Turns
  TimesFM-2.5 marginals into 64 weighted trajectories that share prefixes; on a 12-domain, 128-step benchmark
  trajectory error falls 6.80 % and error on path-dependent quantities 16.80 % against a matched baseline.
- **UseCast**: Xihao Piao, Zheng Chen, Yasuko Matsubara, Yasushi Sakurai, "Are Time Series Foundation Models
  Ready for Real-World Deployment? A Benchmark of Real-World Laws, Paths and Events", arXiv 2612.07139
  (4 December 2026). VERIFIED (abstract and HTML). 55 tasks with 2026 evaluation windows. Laws are documented
  facts (non-negativity, integers, bounds, running totals) and relations (parts summing to totals,
  inequalities). Five quantile-only TSFMs halve the weighted quantile loss of seasonal naive yet succeed on only
  15-21 % of windows as delivered; a post-processor that clips, rounds, makes running totals monotone and
  "makes parts add up to their totals" raises this to 33-41 % (Chronos-2 18 → 34 %, TiRex 19 → 41 %,
  TimesFM-2.5 21 → 33 %). After that fix a wrong threshold decision (will the series exceed its recent 95th
  percentile) is the most common first failure, 28-31 % of windows. Reducing an exact forecast to nine quantiles
  and rebuilding paths with a Schaake-style wrapper lowers its success from 78 % to 54 %. Limits: the fix was
  added after seeing results; the reconciliation method is not named; pass/fail scoring; Chronos-3 and
  TimesFM-3 not tested.
- **Relevance to this part**: (i) UseCast is the first benchmark evidence that enforcing documented relations on
  TSFM output changes a deployment-style score materially, although it does not separate aggregation coherence
  from clipping and rounding. (ii) None of these papers compares path-based maxima or totals with a direct
  aggregate forecast such as the Chronos-3 head, and none reconciles the two.

---

## 5. Energy applications

### 5.1 Smart-meter hierarchy (the closest classical precedent)
- **Title**: Hierarchical probabilistic forecasting of electricity demand with smart meter data
- **Authors**: Souhaib Ben Taieb, James W. Taylor, Rob J. Hyndman
- **Venue**: Journal of the American Statistical Association 116(533), 27-43, 2021
- **Id**: DOI 10.1080/01621459.2020.1736081; PDF https://souhaib-bentaieb.com/papers/2020_jasa_hts_prob.pdf
- **Status**: VERIFIED (author page and full PDF)
- **Setting**: 1578 UK residential meters, half-hourly, day-ahead (48 lead times), five levels, 1633 series, 92
  test days.
- **Method**: MinT (shrinkage) revises the means; bottom-level marginals are kept non-parametric; dependence is
  restored by empirical-copula permutations estimated among the children of each aggregate, then summed up the
  tree.
- **Numbers and statements**: plain bottom-up is worse than base at intermediate and large aggregations. The
  proposed method beats base "at almost all aggregations and times of the day". At the bottom level: "The
  negative skill scores for all methods at the bottom level suggests that the mean forecast combination does not
  improve the CRPS with respect to the base forecasts at that level."
- **Limitations**: gains only above the meter level; residential meters; no peak or timing target.

### 5.2 GEFCom2017
- **Title**: Global energy forecasting competition 2017: Hierarchical probabilistic load forecasting
- **Authors**: Tao Hong, Jingrui Xie, Jonathan Black
- **Venue**: International Journal of Forecasting 35(4), 1389-1399, October 2019; DOI 10.1016/j.ijforecast.2019.02.006
- **Status**: PARTLY VERIFIED (Crossref record; article not opened)
- **Evidence**: the 2024 review states that no participant used the hierarchical structure to improve forecasts.
  Follow-ups named in the review: Roach (2019) reconciled quantile forecasts from boosted models and beat the
  benchmark; Zhao, Wang, Zhang (2019) a simpler variant of 1.2 on ISO New England and Irish meters.

### 5.3 Daily peaks at low voltage
- **Title**: Probabilistic load forecasting for the low voltage network: forecast fusion and daily peaks
- **Authors**: Ciaran Gilbert, Jethro Browell, Bruce Stephen
- **Venue**: arXiv 2206.11745 (v2 9 January 2023); journal version in Sustainable Energy, Grids and Networks
  (per the repository file name; not opened)
- **Status**: VERIFIED (arXiv HTML)
- **Method**: a distributional regression for the daily peak size and a discrete-hazard model for its timing over
  48 half-hours; the half-hourly predictive distribution is mixed with the peak-size distribution using the
  timing probabilities as weights. Not a reconciliation; coherence across the hierarchy is not enforced.
- **Numbers (Table 1, read directly from the PDF; mean test CRPS, 742 Low Carbon London households in a
  synthetic network)**: fusion against the advanced half-hourly model: all periods 0.2 %, 0.2 %, 0.0 %, 0.4 %
  (primary, secondary, feeder, household); peak periods 5.7 %, 9.0 %, 8.2 %, 6.0 %. The paper's summary: the
  improvement "ranges from 6% to 9%" with "no penalty to overall performance, which is also improved but only
  marginally". The "exceeds 10 %" of the abstract is the comparison with the simple autoregressive benchmark.
- **Side result worth noting**: in peak periods the advanced half-hourly model is no better than the simple one
  (CRPS 8.80 against 8.94, 3.09 against 3.08, 1.53 against 1.54, 0.47 against 0.47), although it is about 10 %
  better over all periods. A better general-purpose forecast did not carry over to the peak half-hours.
- Timing skill at household level is below 0.5 % (from the HTML extraction).
- **Limitations**: one year; synthetic topology; right-tail calibration weak.

### 5.4 Other energy items
- Benedikt Kaas, Manuel Treutlein, Hannes Benedikt Gerber, Oliver Neumann, Cheewan Phatthanakhuha, Oliver
  Resch, Ralf Mikut, Veit Hagenmeyer, "Probabilistic Low-Voltage Peak Load Forecasting with Time Series
  Foundation Models Evaluated on Application-Oriented Metrics", arXiv 2607.01966 (2 July 2026); poster abstract
  at the DACH+ Energy Informatics conference 2026. VERIFIED (abstract). Net load of 200 real low-voltage
  feeders; Chronos-Bolt, Chronos-2 and TabPFN-TS against six baselines, Chronos-2 best; a new metric tying peak
  prediction to the cost-against-failure-risk trade-off of grid assets. The abstract does not say whether peaks
  are forecast directly or taken from sub-daily forecasts, and gives no numbers. No hierarchy.
- Rubattu, Maroni, Corani, "Electricity Load and Peak Forecasting: Feature Engineering, Probabilistic LightGBM
  and Temporal Hierarchies", arXiv 2305.05575 (9 May 2023): a high-ranked BigDEAL Challenge 2022 entry; temporal
  hierarchies "further improve" accuracy. VERIFIED (abstract); no numbers.
- As described in the review (not opened individually): Brégère and Huard (2022) online aggregation before OLS
  reconciliation on the same UK meter data; Nespoli et al. (2020) probabilistic methods on 24 meters;
  Bergsteinsson et al. (2021) adaptive temporal hierarchies for heat load; Yang et al. (2017) and Yagli et al.
  (2019-2020) solar hierarchies.
- Wen, Pinson (2026), "Value-oriented forecast reconciliation for renewables in electricity markets", European
  Journal of Operational Research 332(2), 492-504. UNVERIFIED (reference list and text of 3.11, which describes
  it as selecting a coherent combination function by Nash bargaining over trading profits). Obtain if the
  paper frames reconciliation by battery value.
- Peak-aware items are under 3.12; electricity results of 1.14 show MinT gains of about 4 % with ARIMA base.

---

## 6. Honest negative evidence

1. **Not all levels gain** (review, 1.12, quoted there). Usually either the top or the bottom loses.
2. **Estimated weights add variance**. Pritularga, Svetunkov, Kourentzes (2021), "Stochastic Coherency in
   Forecast Reconciliation", International Journal of Production Economics (preprint PDF opened; volume 240,
   108221 from memory). VERIFIED quotes: "we cannot say that forecast reconciliation improves the accuracy
   consistently all the time"; with adequate bottom-level models "the bottom-up approach is sufficient, and
   reconciliation will not add value"; "When the modelling uncertainty is limited, we obtain limited gains";
   simple fixed weights (OLS, structural scaling) are "immune to modelling uncertainty".
3. **Post-hoc projection on a strong global neural model is worse than nothing** (Rangapuram et al. 2021, 2.1):
   4-19 % worse CRPS on five datasets (my calculation from their Table 3).
4. **No gain at the meter level** in the smart-meter hierarchy (5.1, quoted).
5. **Small or negative gains with decent base forecasts** (1.14): MinT +0.4 to +4.2 % overall; every method
   −10 to −29 % at the top level of the labour hierarchy; bottom-up −4.7 % and −27.1 %.
6. **Reconciliation after LightGBM on M5** (Sprangers et al., 2.10; Tables 4 and 5 read directly from the PDF).
   Relative error on all series, baseline = bottom-up from one bottom-level LightGBM = 1.00.
   RMSE: separate models per level, unreconciled 1.35; after OLS 1.30, ERM 1.26, WLS-struct 1.23, MinT-shrink
   1.15, WLS-var 1.12. One global model on all levels: unreconciled 1.46, MinT-shrink 1.30, WLS-var 1.48.
   MAE: separate models unreconciled 1.02; WLS-struct 0.98, WLS-var 0.96, MinT-shrink 0.96, ERM 1.18.
   Reading: reconciliation improves incoherent per-level forecasts by 15-17 % in RMSE (1.35 → 1.12-1.15), yet in
   RMSE nothing beats plain bottom-up of a good bottom-level model; in MAE the two best variants are 4 % better
   than bottom-up. Random hierarchies are about 20 % worse than the true one (as reported by the extraction of
   the HTML; not re-read in the PDF).
7. **Local against global base models** (Zhao, Abolghasemi, "Local vs. Global Models for Hierarchical
   Forecasting", arXiv 2411.06394, 10 November 2024; VERIFIED, HTML): for a global LightGBM with full features,
   MinT changes average MASE by −0.4 % and bottom-up by +1.5 %; top-down is worse everywhere; all three methods
   hurt local LightGBM.
8. **Deep models on M5** (2.12): MinT hurts at the finest level; MinT-shrink worst.
9. **TSFM, practitioner evidence** (4.6): Chronos-Bolt medians summed bottom-up make the total 50 % worse; MinT has
   no residuals to work with; AutoETS + MinT gains 0.8 % overall while the total loses 12 %.
10. **TSFM with in-context grouping already nearly coherent** (4.1): incoherence 2.0 % and 4.4 %. The headroom for
    a projection shrinks as the base model gets more coherent (the conformal result 1.16 states gains vanish when
    base forecasts are coherent).
11. **Non-linear case**: OLS projection 9-36 % worse than base; only the UKF variant improves on tourism shares,
    by 2.6 % (3.10). Always reconciling can raise RMSE on non-convex surfaces (3.9).
12. **Coherence does not imply a good distribution or decision** (3.11): six outputs that all satisfy the same
    total give inventory regret from 0 to 61.3 %; forecast rankings reverse under asymmetric loss.
13. **Point-forecast functionals do not add up**. Kolassa (2023), "Do we want coherent hierarchical forecasts,
    or minimal MAPEs or MAEs? (We won't get both!)", International Journal of Forecasting 39(4), 1512-1517.
    UNVERIFIED (reference list of 3.11; summary from memory): MAE- and MAPE-optimal point forecasts are medians
    and similar functionals, which are not additive, so coherent forecasts cannot be optimal for them.
14. **Evaluation**. Athanasopoulos, Kourentzes (2023), "On the evaluation of hierarchical forecasts",
    International Journal of Forecasting 39(4), 1502-1511, DOI 10.1016/j.ijforecast.2022.08.003. PARTLY VERIFIED
    (Crossref; the review endorses its view that evaluation "must be integrated with the decisions made by agents
    at different levels"). Hollyman, Petropoulos, Tipping (2021), "Understanding forecast reconciliation",
    European Journal of Operational Research 294(1), 149-160, DOI 10.1016/j.ejor.2021.01.017. PARTLY VERIFIED
    (Crossref; review: reconciliation as forecast combination, including variants that keep the top-level
    forecast fixed).
15. **Benchmark datasets**. DPMN finds no significant difference on Traffic, whose hierarchy is random (2.2).
    The standard set (Labour, Traffic, Tourism, Tourism-L, Wiki) has 57 to a few hundred series, often one test
    window, and run-to-run noise of the size of the reported gains (2.1). A dedicated critique paper was not
    found; a search for one could not be completed.
16. **Aggregates and global tree models**. Islam, Mohammed, "Global tree forecasters collapse at the hierarchical
    aggregate: a five-panel failure characterization", arXiv 2609.27912 (21 August 2026). VERIFIED (abstract). A
    tree model trained on bottom series and asked for the aggregate under-predicts by up to 496x on M5, because
    trees cannot extrapolate beyond the training range. A warning for any re-trained tree baseline evaluated on
    group totals; not relevant to zero-shot TSFMs.
17. **Competitions**: GEFCom2012 and GEFCom2017 participants did not use the hierarchy; hierarchical methods were
    not popular in M5 (review, quoted in 1.12).
18. **Gains may come from pooled information, not from the constraint** (Nguyen, Vahid, Wickramasuriya 2026,
    1.17). If so, a model that already pools information across the hierarchy leaves less to gain.
19. **Enforcement strength should match the data**. Bum Jun Kim, "Exactness Matters for Physical Rule
    Enforcement", arXiv 2605.08285 (8 May 2026). VERIFIED (abstract). Across flow simulations and a hierarchical
    forecasting task: exact reconciliation is a stable baseline; a tuned blend toward top-down proportions is
    "dataset-dependent" (from harmful to dominant, per a search snippet of the full text); where only an
    approximate repair operator exists, stronger enforcement can worsen error.
20. **Peak half-hours do not follow average skill** (5.3): a half-hourly model that is about 10 % better over all
    periods is no better than the simple model in the peak half-hours.

---

## Where reported gains are large vs small

**Large (tens of per cent)**
- Totals of intermittent series against a naive combination of per-step quantiles: 43 % lower weighted quantile
  loss in the Chronos-3 notebook, "up to 30 %" on fev-bench in the blog (4.2). The baseline is the weakest
  possible one.
- Aggregate levels against plain bottom-up when the bottom series are noisy (2.12, 5.1): this measures how bad
  bottom-up is, not what reconciliation adds to a direct forecast of the aggregate.
- New coherent-by-construction models against older coherent models on the usual public datasets: 8-26 %
  (DPMN, HINT, CLOVER, Dirichlet proportions), 41-88 % (PROFHiT), 24-42 % for e2eTD against Long (2025) and
  HINT on M5 (my calculation). These compare coherent methods with each other.
- Single-dataset or single-window reports: SP-MinT 32 % against MinT-WLS; TimeGPT tutorial 61 %.
- Weak or misspecified base forecasts (1.3, 6.2).
- Path functionals from better-coupled sample paths (4.8, not reconciliation): CRPS of the path maximum 30 %
  lower than an AR(1) copula with short history, shrinking to 7 % and then to nothing with long history;
  16.8 % on path-dependent quantities for CPSS; deployment-style success roughly doubled by enforcing documented
  facts and relations (UseCast).

**Small (0-5 %) or negative**
- MinT over reasonable statistical base forecasts: +0.4 to +4.4 % overall RMSE (1.14); +0.8 % (4.6).
- Global machine-learning base models: about ±1 % (6.7); negative against bottom-up LightGBM (6.6).
- Finest level of a smart-meter hierarchy: negative (5.1).
- Non-linear probabilistic reconciliation: 3-9 % CRPS, one-step horizon (3.10).
- TSFM base forecasts: 0.3-4.2 % MAE with a learned projection on Chronos-2 (4.5); about 4 % for TimeGPT with
  temporal reconciliation (4.4, unverified); negative with bottom-up of medians (4.6).
- Peak fusion: 0.0-0.4 % overall CRPS, 6-9 % in peak periods only (5.3).
- Window totals from better-coupled paths: 2 % (AskTwice, 4.8). The large coupling gains are for the maximum,
  not for sums.
- Top level of a hierarchy after reconciliation: often worse (1.14, 4.6).

**Pattern**: gains scale with the disagreement between levels and with base-forecast weakness (2.13, 6.2). The
largest credible effect in the TSFM setting is not reconciliation but getting the distribution of a path
functional right, where marginal quantiles alone are insufficient by construction (4.2, 4.3, 3.11).

---

## Gaps: what has not been done

1. **The maximum as an aggregation constraint.** No paper found treats z = max_t y_t in probabilistic
   reconciliation. The non-linear theory (3.8-3.10) requires smooth constraints; "Coherence is not enough" leaves
   "path summaries" open; the applied papers take the maximum of point forecasts (3.12). The one preprint that
   claims non-linear constraints for monthly peaks (Kim, Jeon, Choi) could not be read. The late-2026 path
   generators (4.8) score the maximum of sampled paths, which is coherent by construction, but none of them
   combines it with a direct forecast of the maximum.
2. **Timing of the maximum.** No reconciliation method and no direct TSFM head covers the argmax. Path generators
   give it implicitly, with little skill so far (AskTwice: modal peak within two steps in 19.9 % of windows
   against 18.4 % for the baseline; 4.8). The only dedicated model is the discrete-hazard model of 5.3, whose
   household-level timing skill is below 0.5 %.
3. **A peer-reviewed study of reconciling TSFM forecasts.** Evidence consists of one section in the Chronos-2
   paper (bottom-up only, tourism), two application papers with gains of 0.3-4 %, and blog posts. No study with
   probabilistic scores across several TSFMs, with MinT weights from backtest residuals, on site-level energy
   data.
4. **Chronos-3 aggregation head.** No paper; no evaluation of "max"; no comparison with copula-coupled sample
   paths, with trained path generators such as PathFM, or with forecasting the pre-aggregated series; no check of
   agreement between the head and per-step quantiles; no energy data. The path papers of 4.8 do not mention it
   (the head was released on 4-6 December 2026, AskTwice appeared on 14 December).
5. **Coherence between a direct aggregate forecast and per-step quantiles.** Nobody has defined or tested what
   it means for a directly forecast quantile of a maximum (or window sum) to be compatible with the per-step
   marginal quantiles of the same model.
6. **Guarantees for proper scores.** Improvement is proved pathwise for weighted squared error of the whole
   vector (1.7), for the log score under Gaussianity (1.5), and for conformal region volume under i.i.d.
   elliptical residuals (1.16). Nothing for CRPS, pinball loss per series, energy score, or coverage; the review
   lists coverage as open.
7. **Zero-shot covariance.** MinT needs residuals; zero-shot models have none in sample. No principled
   treatment of weights from rolling backtests of a TSFM, or of weights predicted by the TSFM's own quantile
   spread.
8. **Half-hourly to daily temporal hierarchies with sub-daily peaks** for individual sites rather than systems.
9. **Decision-based evaluation** of hierarchical forecasts for storage scheduling; only wind-market examples
   (3.4, Wen and Pinson).

---

## Ideas worth testing

1. **Three-way comparison for path functionals** (daily maximum, its timing, window sums) on the same model:
   (a) the Chronos-3 aggregation head; (b) per-step quantiles coupled into sample paths, with an empirical copula
   from past days (Schaake shuffle or ensemble copula coupling), with a forecast-aware coupling such as AskTwice,
   or from a trained path generator such as PathFM (4.8), then the functional of each path; (c) a direct
   forecast of the pre-aggregated daily series. Score with CRPS of the functional, timing accuracy and decision
   regret. Sections 4.2 and 4.8 show nobody has published (a) against (b). A synthetic daily-cycle process with
   short history is one of the cases where AskTwice reports a loss against the simple copula, so the outcome for
   strongly diurnal load is not obvious.
2. **Reconciliation by re-weighting sampled paths** (the conditioning template of 1.9, applied to a non-linear
   aggregate). Draw paths as in 1(b); weight each path by the ratio of the directly forecast density of the
   maximum to the density implied by the paths. The weighted paths are a joint distribution over the day in
   which the maximum has the directly forecast law, so all functionals are coherent by construction, including
   timing. No smoothness is needed, which sidesteps the limits of 3.9-3.10. Proposition 1 of 3.11 warns that
   conditioning on a zero-probability set is not unique; re-weighting to a target marginal (a minimum
   Kullback-Leibler tilt) avoids that ambiguity. Precedents: a closed-form Kullback-Leibler step that makes
   window aggregates and base forecasts agree for linear aggregates and a trained model (3.13); and the authors
   of 3.10 name sample-based conditioning by importance sampling as future work for smooth constraints.
   Applying it to the maximum, with a zero-shot aggregation head as the target and coupled TSFM paths as the
   proposal, is my inference and was not found in the literature.
3. **A compatibility band from marginals alone.** For any dependence, the α-quantile of the maximum lies between
   max_t q_α(Y_t) (attained under comonotonicity) and max_t q_{1−(1−α)/H}(Y_t) (union bound). This follows from
   elementary probability and is my derivation, not a cited result. It gives a zero-cost test of whether an
   aggregation head is compatible with the per-step quantiles, and a clean statement of what marginal quantiles
   do and do not determine. Analogous bounds for sums exist in the risk-aggregation literature (Embrechts,
   Puccetti, Rüschendorf 2013, cited in 3.11; not opened). Paper 3.11 gives a worked case for two gamma
   marginals: the 0.95 quantile of the sum can lie anywhere in 114.01 to 166.41; independence gives 140.72 and
   the sum of marginal quantiles 154.88, so the comonotone value is neither bound. It also notes that summed
   quantiles are not always conservative (two independent Bernoulli(0.04): both 0.95 quantiles are 0, the 0.95
   quantile of the sum is 1), which is the intermittent-demand failure shown in the Chronos-3 notebook.
4. **State the general result that summaries cannot be reconciled.** Means are coherent only for affine
   constraints (3.11, Proposition 3); quantiles are additive only under comonotonicity (Proposition 7). For the
   maximum, a calibrated mean forecast satisfies E[max] ≥ max E, so it lies strictly inside the convex set
   {z ≥ max_t y_t}; projecting it onto the constraint surface would damage a correct forecast (my inference,
   parallel to Example 1 of 3.9). Coherence for non-linear aggregates has to be imposed on distributions or
   sample paths, not on reported summaries.
5. **Cross-sectional test with honest expectations.** Sites to organisational groups: compare univariate
   forecasts, in-context grouping (4.1), bottom-up by sampling with and without dependence, and MinT with
   structural weights and with weights from rolling backtests. Prior evidence predicts gains at group level and
   none at site level (5.1, 6.3, 6.6). A clean negative result with intervals would itself be publishable given
   gap 3.
6. **Temporal hierarchy with weights that need no residuals** (structural scaling, 3.1) on half-hourly, 2-hourly,
   6-hourly and daily forecasts of the same TSFM. Cheap; expected effect small with a strong base model (6.2).
7. **Bias before variance.** Check median-versus-mean bias by level before any reconciliation; quantile models
   report medians, and summed medians are biased for skewed series (4.6, 6.13).
8. **Conformal intervals with a projection step** (1.16) as a route to a provable statement about interval width
   under coherence, extended from i.i.d. to time series.


---

# Part C — Theory of decision-oriented forecast evaluation and calibration

Survey date: 17 December 2026. Sub-area only: scoring rules and decisions, elicitability limits, dependence uncertainty (Fréchet-class bounds), calibration for decision making, prediction sets for decisions, negative results.

## How to read these notes

**Verification tags** (every entry carries one):

- `[FULL]` full text opened (arXiv HTML or publisher page) and the relevant statements read.
- `[ABS]` primary abstract or landing page opened (arXiv abs page, journal page, PMC).
- `[REF]` not opened; seen in the reference list or text of another primary paper that I did open (named).
- `[SNIPPET]` search-result snippet only. Treat as UNVERIFIED.
- `[MEM]` from memory, not re-verified. Treat as UNVERIFIED until checked.

**Two caveats that apply to everything below.**

1. The fetch tool returns a model-written extraction of each page, not raw text. Theorem numbers, constants and exponents reported here came through that extraction. Re-read the source before quoting any number in a paper.
2. The shared web-search budget ran out about a third of the way through. After that I worked by opening known primary sources and by following reference lists of 2026 papers. Three planned searches were therefore run only once or not at all: (i) 2026 work on elicitability of path functionals, (ii) explicit use of Fréchet-class bounds in forecasting or machine learning, (iii) decision calibration for trajectory or MDP-style decisions. "Not found" in those three places is weaker evidence than elsewhere.

Sections 7 and 9 contain my own derivations. They are sketches, not literature, and are marked as such.

---

## 0. Synthesis in ten lines

1. For one-shot decisions, "good for every decision maker" has a settled meaning: every proper score is a mixture of elementary cost-loss problems (Schervish 1989; Ehm et al. 2016), and for calibrated forecasters uniform dominance is Blackwell sufficiency (DeGroot and Fienberg 1983). All of this is for scalar targets.
2. Under misspecification, estimation error or non-nested information, proper scores do not rank forecasters consistently (Patton 2020). Only dominance on every elementary score does.
3. The calibration-for-decisions literature (2021–2026) gives forecasts that every best-responding agent can trust, at √T-type rates, by asking only for the unbiasedness that decisions need. Almost all sharp results are for binary outcomes.
4. For vector outcomes the known guarantees are either for utilities linear in the outcome (Noarov et al. 2025; Rivkin et al. 2026; Kiyani et al. 2025b) or pay exponentially in the dimension (Lu, Roth, Shi 2025; Hu, Tian, Yang 2026; Fishelson et al. 2025).
5. "Sequential decision making" in that literature means repeated one-shot decisions over rounds. I found no decision-calibration or omniprediction result for a decision maker who acts on a whole future path or re-plans within the horizon.
6. The right mathematics for re-planning decision makers exists elsewhere: comparison of sequential experiments (Greenshtein 1996) and adapted (nested) Wasserstein distances (Pflug and Pichler 2012; Backhoff-Veraguas et al. 2020). It has not been connected to scoring rules or calibration.
7. Given only per-step marginals, the law of the path maximum is pinned to an explicit interval in stochastic order. Both ends are attained, by the comonotone coupling and by the Lai–Robbins "maximally dependent" coupling. For 24 steps with equal Gaussian marginals the expected maximum ranges over [0, 2.14σ].
8. Pairwise information helps the worst case very little: even exact pairwise independence tightens the union bound by at most a factor 4/3 (Ramachandra and Natarajan).
9. In forecasting and machine learning I found the non-identifiability stated only qualitatively (Perez-Diaz et al. 2025) and handled empirically (Schaake shuffle; Choi et al. 2026). I found no identified-set or minimax-regret analysis of marginal-only forecast formats.
10. By December 2026 the empirical claim "accuracy and decision value come apart for time-series foundation models" is published at scale (Piao et al. 2026; Chin et al. 2026). A new paper needs the theory, not the observation.

---

## 1. Scoring rules and decisions

### 1.1 Classical representation results

**Savage (1971).** "Elicitation of personal probabilities and expectations." *JASA* 66(336):783–801. `[REF: Waghmare and Ziegel 2025 review]`
Proper scoring rules on a finite outcome space correspond to convex functions on the simplex (the score is the supporting hyperplane of the convex expected-score function). Limitation: finite outcome spaces.

**Schervish (1989).** "A general method for comparing probability assessors." *Ann. Statist.* 17(4):1856–1879. DOI 10.1214/aos/1176347398. `[REF: Waghmare and Ziegel 2025 review; publisher page returned empty]`
Every proper scoring rule for a binary event is a mixture, over a cost threshold c in (0,1), of two-action cost-loss problems. Consequence: forecaster A is at least as good as B for every proper score if and only if A is at least as good for every cost-loss decision maker. Limitation: binary events only.

**Grünwald and Dawid (2004).** "Game theory, maximum entropy, minimum discrepancy and robust Bayesian decision theory." *Ann. Statist.* 32(4):1367–1433. arXiv math/0410076. https://arxiv.org/abs/math/0410076 `[ABS]`
For any decision problem with loss L(y, a), the generalised entropy is H(P) = inf_a E_P L(Y, a), and scoring a forecast Q by the loss of its Bayes act, S(Q, y) = L(y, a_Q), is proper. Maximum entropy and robust Bayes acts are dual solutions of a zero-sum game. The abstract confirms the duality; the Bayes-act construction is from memory of the body.

**Dawid (2007).** "The geometry of proper scoring rules." *Ann. Inst. Statist. Math.* 59:77–93. DOI 10.1007/s10463-006-0099-8. `[REF: Waghmare and Ziegel 2025 review]`
Decision geometry: every decision problem induces a proper score, an entropy and a divergence. Converse direction: a proper score is the Bayes-act score of the decision problem whose actions are the forecasts themselves.

**Gneiting and Raftery (2007).** "Strictly proper scoring rules, prediction, and estimation." *JASA* 102(477):359–378. DOI 10.1198/016214506000001437. `[REF: Waghmare and Ziegel 2025 review]`
General characterisation (Savage representation on general spaces), CRPS, energy score, kernel scores. The CRPS is the integral of Brier scores over thresholds and of pinball losses over levels, which is the continuous-outcome version of the Schervish mixture.

**Gneiting (2011).** "Making and evaluating point forecasts." *JASA* 106(494):746–762. arXiv 0912.0902. https://arxiv.org/abs/0912.0902 `[ABS]`
A point forecast is meaningful only if either the scoring function is disclosed, so the forecaster reports the Bayes act, or an elicitable functional is requested and scored consistently. Means, ratios of expectations, quantiles and expectiles are elicitable. Expected shortfall alone is not.

**Ehm, Gneiting, Jordan, Krüger (2016).** "Of quantiles and expectiles: consistent scoring functions, Choquet representations and forecast rankings." *JRSS-B* 78(3):505–562. arXiv 1503.08195. https://arxiv.org/abs/1503.08195 `[ABS]`
Every scoring function consistent for a quantile or an expectile is a mixture of one-parameter elementary scores, each with a betting or cost-loss interpretation. Forecast A dominates B under every consistent score if and only if it does so under every elementary score. Murphy diagrams plot the elementary scores. Limitation: scalar functionals. No analogue for functionals of a vector or a path.

**Krüger and Ziegel (2021).** "Generic conditions for forecast dominance." *JBES* 39(4):972–983 (journal details from memory). arXiv 1805.09902. https://arxiv.org/abs/1805.09902 `[ABS]`
Characterises when one mean forecast dominates another under all consistent scores, including non-nested information sets and uncalibrated forecasts. Dominance is a partial order and often fails.

**DeGroot and Fienberg (1983).** "The comparison and evaluation of forecasters." *The Statistician* 32:12–22. `[MEM]`
Among well-calibrated probability forecasters, A is preferred by every proper score if and only if A is sufficient for B in Blackwell's sense (A's forecast distribution is a mean-preserving spread of B's).

**Blackwell (1953).** "Equivalent comparisons of experiments." *Ann. Math. Statist.* 24:265–272. `[MEM]`
An experiment is better for every decision problem if and only if the other is a garbling of it.

**Waghmare and Ziegel (2025).** "Proper scoring rules for estimation and forecast evaluation." *Annual Review of Statistics and Its Application*. arXiv 2504.01781. https://arxiv.org/abs/2504.01781 `[FULL, first half]`
Current review. Confirms the Savage, McCarthy and Schervish characterisations and states that different proper rules rank imperfect forecasters differently even with infinite data (citing Patton 2020), "neither surprising nor avoidable".

### 1.2 Weighted, tailored and threshold-weighted scores

**Johnstone, Jose, Winkler (2011).** "Tailored scoring rules for probabilities." *Decision Analysis* 8(4):256–268. `[MEM]`
Builds the proper score that equals a specific decision maker's realised utility loss, so the score ranks forecasters by economic value for that user. The tailored score depends on the user's utility and action set.

**Gneiting and Ranjan (2011).** "Comparing density forecasts using threshold- and quantile-weighted scoring rules." *JBES* 29(3):411–422. `[MEM]`
Weighting the threshold or quantile decomposition of the CRPS keeps propriety while emphasising a region, where naive weighting of the outcome does not.

**Holzmann and Klar (2017).** "Focusing on regions of interest in forecast evaluation." *Ann. Appl. Statist.* 11(4):2404–2431. `[MEM]`
General construction of proper weighted scores by censoring.

**Allen, Ginsbourger, Ziegel (2023).** "Evaluating forecasts for high-impact events using transformed kernel scores." *SIAM/ASA J. Uncertainty Quantification* 11(3):906–940 (journal from memory). arXiv 2202.12732. https://arxiv.org/abs/2202.12732 `[ABS]`
Threshold-weighted CRPS is a kernel score, which gives threshold-weighted energy and variogram scores for multivariate forecasts. This is the nearest existing tool for scoring a path forecast on a region such as "some step exceeds x". Limitation: the weight is chosen by the analyst, not derived from a decision problem.

**Pic, Dombry, Naveau, Taillardat (2025).** "Proper scoring rules for multivariate probabilistic forecasts based on aggregation and transformation." *ASCMO* 11:23. arXiv 2407.00650. https://arxiv.org/abs/2407.00650 `[ABS]`
Any proper score applied to a transformation of the outcome (for example the maximum, a sum, or an exceedance indicator) is a proper score for the multivariate forecast. Recommends several targeted scores rather than one strictly proper one.

**Allen, Ziegel, Ginsbourger (2024).** "Assessing the calibration of multivariate probabilistic forecasts." *QJRMS* (journal from memory). arXiv 2307.05846. https://arxiv.org/abs/2307.05846 `[ABS]`
Multivariate rank histograms through a pre-rank function chosen for the aspect of interest (location, scale, dependence). A pre-rank equal to the path maximum gives a calibration check for the peak.

### 1.3 Scoring rules designed from a downstream decision, 2025–2026

**Plaud, Perez-Lebel, Saillenfest, Bonald, Le Morvan, Varoquaux, Labeau (2026).** "Tailoring strictly proper scoring rules for downstream tasks: an application to causal inference." ICML 2026. arXiv 2606.03332. https://arxiv.org/abs/2606.03332 `[ABS]`
Derives a task-specific strictly proper rule by matching the local curvature of the downstream error metric. Closed form for inverse-probability weighting. Limitation: binary probabilities, one task.

**Flores, Deshpande, Brea, Wilson (2026).** "Pandora's Regret: a proper scoring rule for evaluating sequential search." arXiv 2605.01936 (3 May 2026). https://arxiv.org/abs/2605.01936 `[ABS]`
Strictly proper multiclass rule derived as the expected excess cost of optimal sequential search. Proves that log loss, accuracy and macro-F1 correspond to decision models that do not match search. A current example of the Bayes-act construction for a sequential decision. Limitation: classification.

**Shahroudi, Komisarenko, Kull (2025).** "Aligning the evaluation of probabilistic predictions with downstream value." arXiv 2508.18251. https://arxiv.org/abs/2508.18251 `[ABS]`
Learns the weight function of a weighted proper score with a neural network so the score tracks downstream performance. Limitation: univariate regression; no guarantee on alignment.

**Foster and Hart (2026).** "Proper calibeating." arXiv 2605.26703 (v3, 12 September 2026). https://arxiv.org/abs/2605.26703 `[FULL, sections 1–5]`
Requires guarantees uniformly over all bounded proper scoring rules. Calibration is equivalent to no regret for every bounded utility; complete calibeating is equivalent to that plus subsuming the reference forecaster for every utility. Example 9: a forecaster can beat another on refinement under the quadratic score and lose under the spherical score. Limitation: finite state space; no rates in the abstract.

**Chen, Huang, Jordan, Luo (2026).** "Calibeating made simple." arXiv 2603.22167. https://arxiv.org/abs/2603.22167 `[ABS]`
Calibeating is minimax-equivalent to regret minimisation. Optimal rates for mixable and for bounded proper losses; O(log T) for Brier and log loss.

**Feng, Qian, Tang (2025, revised February 2026).** "Is this predictor more informative than another? A decision-theoretical comparison." arXiv 2507.12094. https://arxiv.org/abs/2507.12094 `[ABS]`
Informativeness gap: the largest normalised payoff advantage of one predictor over another across all decision tasks, without assuming calibration. Contains U-calibration and calibration decision loss as special cases and reduces to Blackwell informativeness when both are calibrated. Dual form is a relaxed earth mover's distance. This is the most direct recent "compare forecasters uniformly over decision makers" result. Limitation: binary events.

**Montero-Manso and Scharth (2026).** "The Simulacrum: decision-theoretic pretraining for near-optimal time-series forecasting and inference." arXiv 2606.27711. https://arxiv.org/abs/2606.27711 `[ABS]`
Pretrains a network on simulated worlds to approximate the Bayes decision rule for a stated objective. No rates in the abstract.

**Wright (2026).** "Utility-weighted forecasting and calibration for risk-adjusted decisions under trading frictions." arXiv 2601.07852. https://arxiv.org/abs/2601.07852 `[ABS]`
Single-author preprint. Claims sufficient conditions under which calibrated predictive distributions weakly dominate. Conditions not stated in the abstract. Low weight.

**Ahmadian (2026).** "Minimal superior penalties: characterising and calibrating decision-aware proper scoring rules." arXiv 2611.03734. https://arxiv.org/abs/2611.03734 `[ABS]`
Classification only; the author's own experiment cannot attribute the effect. Low weight.

### 1.4 Sequential and path-dependent decision makers

**Greenshtein (1996).** "Comparison of sequential experiments." *Ann. Statist.* 24(1):436–448. DOI 10.1214/aos/1033066220. `[DOI resolves to this title; content MEM]`
Extends Blackwell's comparison to sequential decision problems. What must be compared is the whole information process, not the terminal signal.

**Pflug and Pichler (2012).** "A distance for multistage stochastic optimization models." *SIAM J. Optim.* 22(1):1–23. `[REF: Backhoff-Veraguas et al. 2020]`
The nested distance between scenario processes. The optimal value of a multistage stochastic programme is Lipschitz in the nested distance and is not continuous in the ordinary Wasserstein distance.

**Backhoff-Veraguas, Bartl, Beiglböck, Eder (2020a).** "Adapted Wasserstein distances and stability in mathematical finance." *Finance and Stochastics* 24(3):601–632. arXiv 1901.07450. https://arxiv.org/abs/1901.07450 `[ABS]`
Two path laws that are close in Wasserstein distance can give very different hedging and utility-maximisation answers. Under the adapted distance, which respects the flow of information, the answers are Lipschitz, and the result is sharp.

**Backhoff-Veraguas, Bartl, Beiglböck, Eder (2020b).** "All adapted topologies are equal." *Probab. Theory Related Fields* 178. arXiv 1905.00368. DOI 10.1007/s00440-020-00993-8. https://arxiv.org/abs/1905.00368 `[ABS]`
In finite discrete time the topologies of Aldous, Hellwig, Pflug–Pichler and others coincide. This weak adapted topology is the coarsest one that makes optimal stopping problems with bounded continuous rewards continuous. That is a characterisation of "close for every sequential decision maker".

**Xu, Wenliang, Munn, Acciaio (2020).** "COT-GAN: generating sequential data via causal optimal transport." NeurIPS 2020 (venue from memory). arXiv 2006.08571. https://arxiv.org/abs/2006.08571 `[ABS]`
The one use of causal transport I verified in machine learning, as a training loss for sequence generators. Not used for forecast evaluation.

**Tankov and Tinsi (2021).** "Decision making with dynamic probabilistic forecasts." arXiv 2106.16047. https://arxiv.org/abs/2106.16047 `[ABS]`
Models the evolution of the predictive distribution itself and derives optimal strategies that depend on forecast updates (wind energy trading). One of the few papers where the forecast-revision process is the object.

Relevance. For an open-loop decision on a path, the joint law is what matters. For a closed-loop decision with intraday updates, closeness of joint laws in any weak-topology score such as the energy score does not control the value gap; closeness of conditional laws along the path does. I found no paper that turns this into a scoring rule or a calibration notion.

---

## 2. Elicitability and identifiability limits

**Osband (1985).** "Providing incentives for better cost forecasting." PhD thesis, UC Berkeley. `[REF: Fissler and Hoga 2024b]`
Convex level sets are necessary for elicitability; Osband's principle links scores to identification functions.

**Lambert, Pennock, Shoham (2008).** "Eliciting properties of probability distributions." ACM EC 2008. `[REF: Waghmare and Ziegel 2025]`
Characterises directly elicitable scalar properties and introduces indirect elicitation through several reports.

**Steinwart, Pasin, Williamson, Zhang (2014).** "Elicitation and identification of properties." COLT 2014. `[MEM]`
For continuous scalar properties, elicitable, identifiable and having convex level sets are equivalent under regularity.

**Heinrich (2014).** "The mode functional is not elicitable." *Biometrika* 101(1):245–251. `[REF: Fissler and Hoga 2024b]`
The mode is not elicitable on classes of continuous distributions. Consequence for this project: the most likely peak level or the most likely peak time has no consistent scoring function.

**Fissler and Ziegel (2016).** "Higher order elicitability and Osband's principle." *Ann. Statist.* 44(4):1680–1707. arXiv 1503.08123. https://arxiv.org/abs/1503.08123 `[ABS]`
Necessary and sufficient conditions for strictly consistent scores for vector-valued functionals. Non-elicitable components can be jointly elicitable: (VaR, ES), (mean, variance), spectral risk measures with finite support together with the relevant quantiles.

**Frongillo and Kash (2021).** "Elicitation complexity of statistical properties." *Biometrika* 108(4):857–879 (journal from memory; earlier version NeurIPS 2015). arXiv 1506.07212. https://arxiv.org/abs/1506.07212 `[ABS]`
Elicitation complexity is the smallest number of elicitable reports from which a property can be computed. Tight bounds for Bayes risks. This is the natural language for "how much must a forecast report so that a given decision maker can act optimally".

**Brehmer and Strokorb (2019).** "Why scoring functions cannot assess tail properties." *Electron. J. Statist.* 13(2):4015–4034. arXiv 1905.04233. https://arxiv.org/abs/1905.04233 `[FULL]`
A max-functional satisfies T(λF₁ + (1−λ)F₀) = max(T(F₀), T(F₁)); the extreme value index is one. Non-constant max-functionals are not elicitable (Cor. 3.4) and have infinite elicitation complexity under mild conditions (Thm 3.7). Thm 5.4: for any proper scoring rule and any ε there is a forecast with a different tail class, or a different max-functional value, whose expected score is within ε of the truth. Caution: "max" refers to the mixture property. The paper does not treat the maximum of a random vector.

**Fissler, Hlavinová, Rudloff (2021).** "Elicitability and identifiability of systemic risk measures." *Finance and Stochastics* 25(1):133–165. arXiv 1907.01306. https://arxiv.org/abs/1907.01306 `[ABS]`
Set-valued systemic risk measures of a random vector. Constructs oriented selective identification functions and a mixture representation of consistent scores, which the authors note gives a multivariate analogue of Murphy diagrams.

**Fissler and Hoga (2024a).** "Backtesting systemic risk forecasts using multi-objective elicitability." *JBES* 42(1) (issue from memory). arXiv 2104.10673. https://arxiv.org/abs/2104.10673 `[ABS]`
CoVaR, CoES and MES, which are functionals of a bivariate joint law defined by conditioning on one margin, are neither elicitable nor identifiable. They become comparable through two-dimensional scores with a lexicographic order.

**Fissler and Hoga (2024b).** "How to compare copula forecasts?" arXiv 2410.04165; published in *JBES*, DOI 10.1080/07350015.2025.2602855 (publisher page blocked; DOI from a search snippet). https://arxiv.org/abs/2410.04165 `[FULL]`
Prop. 4: the copula is not elicitable on its own, because two laws with the same copula can mix to a law with a different copula. Prop. 5: on a Fréchet class with known marginals the copula is elicitable. Prop. 8 and Thm 10: copula and marginals are jointly elicitable, and a lexicographic two-component score separates them, but the copula component is consistent only when the marginals are right (Remark 11). This is the sharpest existing statement of what can be evaluated about dependence.

**Noarov and Roth (2023).** "The scope of multicalibration: characterizing multicalibration via property elicitation." ICML 2023. arXiv 2302.08507. https://arxiv.org/abs/2302.08507 `[ABS]`
A continuous scalar property can be multicalibrated if and only if it is elicitable. For a non-elicitable property there are simple distributions on which even the true distributional predictor is not calibrated. A property that is elicitable conditionally on another can be calibrated jointly with it. This bridges sections 2 and 4.

**Hu, Schneider, Wu (2026).** "Near-optimal swap regret minimization for convex losses." arXiv 2602.08862. https://arxiv.org/abs/2602.08862 `[ABS]`
Õ(√T) swap regret for adaptively chosen Lipschitz convex losses on [0,1], improving Õ(T^{2/3}). Corollary: online calibration for general elicitable properties without a Lipschitz identification function, including the first Õ(√T) bound for median calibration.

**Fissler, Liu, Wang, Wei (2025).** "Elicitability and identifiability of tail risk measures." arXiv 2404.14136. `[SNIPPET]` UNVERIFIED. Snippet says a necessary convex-level-set condition is not sufficient for multivariate functionals.

What this section implies for path functionals (my reading, not a cited result):

- The law of the path maximum M = max_t Y_t is the law of an observable scalar. It is elicitable from realised paths by any strictly proper score applied to M, and E[M] by any Bregman loss. Non-elicitability is not the obstacle for the peak.
- The obstacle is identification from the report: M's law is not a function of the marginals (section 3).
- Any score that is a sum over horizons of per-step scores has an expected value that depends on the forecast and on the truth only through marginals. It is constant across the Fréchet class of the forecast and cannot reward correct dependence.
- Peak timing as a mode, the copula alone, expected shortfall of the peak alone, and tail indices are not elicitable.

---

## 3. Dependence uncertainty: what marginals do and do not determine

### 3.1 Classical bounds, stated precisely

**Fréchet–Hoeffding bounds.** For any joint distribution function H with margins F₁,…,F_d: max(0, Σᵢ Fᵢ(xᵢ) − d + 1) ≤ H(x) ≤ minᵢ Fᵢ(xᵢ). The upper bound is a distribution function (comonotone coupling). The lower bound is one only for d = 2 in general, but it is pointwise sharp for every d (Rüschendorf 1981, "Sharpness of Fréchet-bounds", *Z. Wahrsch. verw. Gebiete* 57:293–302). `[MEM]`

**Lai and Robbins (1976).** "Maximally dependent random variables." *PNAS* 73(2):286–288. DOI 10.1073/pnas.73.2.286. PMCID PMC335891. https://pmc.ncbi.nlm.nih.gov/articles/PMC335891/ `[ABS, on PMC]`
X₁,…,Xₙ with arbitrary common marginal F and Mₙ = max Xᵢ. Then E[Mₙ] ≤ mₙ = aₙ + n∫_{aₙ}^∞ (1 − F(x)) dx with aₙ = F⁻¹(1 − 1/n). Equality holds for the maximally dependent coupling, P(Mₙ > x) = min{1, n(1 − F(x))} for all x. For thin-tailed F the bound, aₙ, and the expected maximum under independence are asymptotically equivalent. Limitation: identical marginals.

**Meilijson and Nádas (1979).** "Convex majorization with an application to the length of critical paths." *J. Appl. Probab.* 16(3):671–677. DOI 10.2307/3213097. `[ABS]`
For given, possibly different, marginals and index sets I₁,…,I_k, computes the supremum in convex order of M = max_j Σ_{i∈I_j} Xᵢ over all joint laws, with the "bottleneck probability" of each path. For the plain maximum this gives E φ(M) bounds for convex increasing φ; the mean case is E[M] ≤ inf_c { c + Σᵢ E(Xᵢ − c)⁺ } (formula from memory; the abstract's formulas did not render). Uses the Hardy–Littlewood maximal function.

**Meilijson (1991).** "Sharp bounds on the largest of some linear combinations of random variables with given marginal distributions." *Probab. Engrg. Inform. Sci.* 5(1):1–14. DOI 10.1017/S0269964800001856. `[ABS]`
Sharp bounds on E φ(max coordinate of AX) for convex increasing φ, with the attaining joint laws and the joint law of the maximum and its argmax under the worst case.

**Makarov (1981)**, "Estimates for the distribution function of a sum of two random variables when the marginal distributions are fixed", *Theory Probab. Appl.* 26(4):803–806 `[MEM]`; **Rüschendorf (1982)**, "Random variables with maximum sums", *Adv. Appl. Probab.* 14(3):623–632, DOI 10.2307/1426677 `[ABS]`.
Sharp bounds on P(X₁ + X₂ ≤ s): sup_x max(F₁(x) + F₂(s − x) − 1, 0) from below and inf_x min(F₁(x) + F₂(s − x), 1) from above. For d ≥ 3 sharp bounds for sums are not explicit in general.

**Embrechts, Puccetti, Rüschendorf (2013).** "Model uncertainty and VaR aggregation." *J. Banking & Finance* 37(8):2750–2764. DOI 10.1016/j.jbankfin.2013.03.014. `[ABS, via RePEc]`
Rearrangement algorithm for sharp bounds on a quantile of a sum in hundreds of dimensions. The comonotone sum is not the worst case for a quantile. Positive-dependence side information narrows the upper bound little; higher-order marginal information narrows it a lot. The width of the bounds is proposed as a measure of model uncertainty.

**Puccetti and Wang (2015).** "Extremal dependence concepts." *Statistical Science* 30(4):485–517. arXiv 1512.03232. DOI 10.1214/15-STS525. https://arxiv.org/abs/1512.03232 `[ABS]`
Review. Extremal positive dependence is unambiguous in any dimension; extremal negative dependence has several non-equivalent notions for d ≥ 3.

**Bartl, Kupper, Lux, Papapantoleon, Eckstein (2017).** "Marginal and dependence uncertainty: bounds, optimal transport, and sharpness." arXiv 1709.00641. https://arxiv.org/abs/1709.00641 `[ABS]`
Optimal-transport duality for Fréchet classes with side information. Improved Fréchet–Hoeffding bounds are pointwise sharp when the marginals are themselves uncertain and are not sharp with fixed marginals, even for d = 2.

**Natarajan, Song, Teo (2009).** "Persistency model and its applications in choice modeling." *Management Science* 55(3):453–469. DOI 10.1287/mnsc.1080.0951. `[MEM; DOI resolves, page blocked]` UNVERIFIED.
Distributionally robust expected maximum over a Fréchet class as a convex programme; "persistency" is the probability that each alternative attains the maximum under the extremal law. This is the operations-research form of Meilijson–Nádas.

**Ramachandra and Natarajan (2020, revised 2022).** "Tight probability bounds with pairwise independence." arXiv 2006.00516 (published in *SIAM J. Discrete Math.*, from memory). https://arxiv.org/abs/2006.00516 `[ABS]`
Closed-form tight upper bound on the probability of a union of n pairwise independent events with arbitrary marginal probabilities. The ratio of the Boole union bound to the tight bound is at most 4/3, attained.

**Natarajan, Ramachandra, Tan (2022).** "Probability bounds for n random events under (n−1)-wise independence." arXiv 2211.01596. https://arxiv.org/abs/2211.01596 `[ABS]`
Characterises all (n−1)-wise independent laws and gives sharp, polynomial-time bounds on the probability that at least k of n events occur.

**Hunter (1976)**, "An upper bound for the probability of a union", *J. Appl. Probab.* 13:597–603; **Worsley (1982)**, "An improved Bonferroni inequality and applications", *Biometrika* 69:297–302. `[MEM]` (a DOI I tried for Hunter was wrong).
With pairwise intersection probabilities on a spanning tree T: P(∪Aᵢ) ≤ Σᵢ P(Aᵢ) − Σ_{(i,j)∈T} P(Aᵢ ∩ Aⱼ). For a time series the chain tree uses only lag-one joint exceedance probabilities.

**Hobson (1998)**, "Robust hedging of the lookback option", *Finance and Stochastics* 2:329–347 `[MEM]`; **Henry-Labordère, Obłój, Spoida, Touzi (2016)**, "The maximum maximum of a martingale with given n marginals", *Ann. Appl. Probab.* 26(1):1–44, arXiv 1203.6877, https://arxiv.org/abs/1203.6877 `[ABS]`.
Sharp bounds on the law of the running maximum of a martingale with marginals fixed at n intermediate times, attained by an n-marginal Skorokhod embedding. Relevant when the path is a forecast-revision or price process, since the martingale constraint tightens the plain Fréchet bound.

**Pass (2015).** "Multi-marginal optimal transport: theory and applications." *ESAIM: M2AN* 49(6):1771–1790. arXiv 1406.0026. `[MEM]`
Survey. The maximum is not supermodular, so the comonotone coupling minimises rather than maximises the expected maximum.

### 3.2 How wide are the bounds for the maximum?

For any joint law with margins F₁,…,F_d and M = max_t X_t:

- (Σ_t F_t(x) − d + 1)⁺ ≤ P(M ≤ x) ≤ min_t F_t(x). Equivalently, with p_t = P(X_t > x), P(M > x) lies in [max_t p_t, min(1, Σ_t p_t)].
- Both ends are attained for all x at once, so the path maximum has a stochastically smallest version (comonotone) and a stochastically largest version (maximally dependent). The second claim for unequal continuous marginals follows from an elementary construction that I checked by hand: choose a* with Σ_t P(X_t > a*) = 1, split the probability space into d pieces of mass P(X_t > a*), and on piece t let X_t exceed a* while all others stay below.
- Expected maximum: E max_t F_t⁻¹(U) ≤ E[M] ≤ min_c { c + Σ_t E(X_t − c)⁺ }.

Own illustration (script `03_probabilistic_and_decisions_data/max_bounds.py`, Gaussian marginals with unit standard deviation, expected maximum in units of σ):

| Marginals | Lower (comonotone) | Independent | Upper (max. dependent) |
|---|---|---|---|
| d = 2, equal means | 0.00 | 0.57 | 0.80 |
| d = 12, equal means | 0.00 | 1.63 | 1.84 |
| d = 24, equal means | 0.00 | 1.95 | 2.14 |
| d = 48, equal means | 0.00 | 2.23 | 2.41 |
| d = 96, equal means | 0.00 | 2.49 | 2.65 |
| d = 24, sinusoidal mean, amplitude 2σ | 2.00 | 3.17 | 3.39 |
| d = 24, sinusoidal mean, amplitude 4σ | 4.00 | 4.97 | 5.20 |
| d = 24, sinusoidal mean, amplitude 8σ | 8.00 | 8.76 | 8.99 |
| d = 48, sinusoidal mean, amplitude 4σ | 4.00 | 5.34 | 5.55 |

Exceedance probability with per-step probability p over k competing steps: p = 0.05, k = 12 gives the range [0.05, 0.60] (independence 0.46); p = 0.05, k = 24 gives [0.05, 1.00] (0.71); p = 0.01, k = 24 gives [0.01, 0.24] (0.21).

Three readings. The interval is one to two forecast standard deviations wide even with a strong daily profile. Independence sits within about 0.2σ of the worst case, which matches the Lai–Robbins asymptotic equivalence. Where real paths are strongly positively dependent they lie toward the lower end, and sampling steps independently from marginal quantiles then overstates the expected peak by most of the width. The last point is a prediction from the table, not a finding; it needs data.

### 3.3 Has anyone used these bounds in forecasting or machine learning?

**Perez-Diaz, Loach, Toutoungi, Middleton (2025).** "Foundation model forecasts: form and function." arXiv 2510.19345 (22 October 2025). https://arxiv.org/abs/2510.19345 `[FULL]`
The closest prior statement of the project's premise. Proposition 2: for horizon h ≥ 2 and continuous marginals there are at least two joint laws with those marginals that give different probabilities to path-dependent events; proof by the comonotone and countermonotone copulas, extended to h > 2 by assertion. Maps six tasks to minimal sufficient forecast types; survey finds about two thirds of recent models emit only point or parametric forecasts. Limitations: no quantitative bound of any kind, no explicit event probability computed, no decision-theoretic statement, no experiments. Fréchet–Hoeffding appears only as the two extremal copulas.

**Choi, Jang, Lee, Kim (2026).** "Interweaving marginals into multivariate sample paths: training-free dependence construction for probabilistic time series foundation models." arXiv 2609.25980 (22 September 2026, revised 21 November). https://arxiv.org/abs/2609.25980 `[ABS]`
Couples frozen per-coordinate marginals into paths without training, holding the marginal sample multiset fixed so only the coupling varies. Empirical; the abstract reports no theory and no bounds.

**Piao, Chen, Matsubara, Sakurai (2026).** "Are time series foundation models ready for real-world deployment? A benchmark of real-world laws, paths and events." arXiv 2612.07139 (4 December 2026). https://arxiv.org/abs/2612.07139 `[FULL, first half]`
Quantile-only models are turned into paths with the Schaake shuffle; independent ranks and identical ranks are reported as comparisons. On synthetic data exact quantiles through the wrapper reach 54% success against 78% for exact paths. Weighted quantile loss and deployment success choose different winners on 33% of system pairs (95% interval 28–39%); the energy and variogram scores disagree with success on 31% and 25% of pairs. Ten priced actions include storage for the largest cumulative excess and capacity for the peak. States no Fréchet or Bonferroni bound. Cost results are post hoc and not pre-registered.

**Howard and Barnes (2026).** "Do AI forecast ensembles sample the correct conditional distribution?" arXiv 2608.08954 (revised 9 December 2026). https://arxiv.org/abs/2608.08954 `[ABS]`
A diffusion forecaster with positive marginal skill everywhere has joint structure worse than climatological draws; the failure is "invisible to the energy score but detected by the variogram score".

**Hu and Kang (2026).** "Coherence is not enough: aggregation constraints across predictive distributions, forecasts and decisions." arXiv 2609.15167. https://arxiv.org/abs/2609.15167 `[ABS]`
Marginal quantiles of a coherent joint forecast need not be coherent; linear reconciliation generally cannot preserve non-median quantiles; identifies when the predictive mean suffices for a constrained decision. Rankings of mean-based and quantile-based forecasts reverse when squared error is replaced by an asymmetric inventory loss. A search snippet says the paper cites Embrechts et al. (2013) for the achievable range of a quantile of a sum; I did not confirm that in the text.

**Iskandar (2026).** "Probability bound analysis for dependence uncertainty in risk and decision models." arXiv 2606.19086. https://arxiv.org/abs/2606.19086 `[ABS]`
Propagates Fréchet-style admissible coupling sets through black-box risk models. Not a forecasting paper.

**Sun and Yu (2024).** "Copula conformal prediction for multi-step time series forecasting." ICLR 2024. arXiv 2212.03281. https://arxiv.org/abs/2212.03281 `[ABS]`
Joint coverage over the horizon through a copula on per-step conformal scores. The Bonferroni alternative (Stankevičiūtė et al., NeurIPS 2021, `[MEM]`) is exactly the Fréchet lower bound applied to coverage.

Related, not opened: Schaake shuffle (Clark et al. 2004) `[REF: Piao et al.]`; ensemble copula coupling (Schefzik, Thorarinsdottir, Gneiting 2013, *Statistical Science*) `[MEM]`; "Joint prediction regions for time-series models", arXiv 2405.12234 `[SNIPPET]`; partial identification of treatment-effect distributions with Makarov bounds (Fan and Park 2010, *Econometric Theory*) `[MEM]`, which is the same mathematics in causal inference.

Answer to the question. In operations research the bounds are standard (critical paths, choice models, distributionally robust optimisation). In forecasting I found the non-identifiability asserted and the dependence rebuilt empirically, and nowhere the width of the identified set computed or used as a decision bound. Subject to the search limit stated at the top.

---

## 4. Calibration for decision making

### 4.1 Foundations to 2024

**Foster and Vohra (1997, 1998).** "Calibrated learning and correlated equilibrium", *Games Econ. Behav.* 21:40–55 `[MEM]`; "Asymptotic calibration", *Biometrika* 85(2):379–390 `[REF: Dagan et al.]`.
Calibrated forecasts exist against any sequence; agents who best respond to them have no swap regret. Rate O(T^{2/3}) for binary calibration error.

**Zhao, Kim, Sahoo, Ma, Ermon (2021).** "Calibrating predictions to decisions: a novel approach to multi-class calibration." NeurIPS 2021 (venue from memory). arXiv 2107.05719. https://arxiv.org/abs/2107.05719 `[ABS]`
Decision calibration: predicted and true distributions are indistinguishable to a class of decision makers. Against all decision makers it equals distribution calibration, which needs samples exponential in the number of classes. Against decision makers with K actions it needs samples polynomial in K and the number of classes. Limitation: losses linear in the class-probability vector; batch setting.

**Dwork, Kim, Reingold, Rothblum, Yona (2021).** "Outcome indistinguishability." STOC 2021 (venue from memory). arXiv 2011.13426. https://arxiv.org/abs/2011.13426 `[ABS]`
A predictor is a generative model of outcomes that a class of tests cannot tell from nature. Hierarchy by the distinguisher's access.

**Gopalan, Kalai, Reingold, Sharan, Wieder (2022).** "Omnipredictors." ITCS 2022 (venue from memory). arXiv 2109.05389. https://arxiv.org/abs/2109.05389 `[ABS]`
One predictor whose simple, data-free post-processing competes with a hypothesis class for every loss in a family. Obtained from multicalibration. Binary labels.

**Gopalan, Hu, Kim, Reingold, Wieder (2023).** "Loss minimization through the lens of outcome indistinguishability." ITCS 2023 (venue from memory). arXiv 2210.08649. https://arxiv.org/abs/2210.08649 `[ABS]`
Loss outcome indistinguishability implies omniprediction and decomposes into calibration plus multiaccuracy over a derived class.

**Kleinberg, Paes Leme, Schneider, Teng (2023).** "U-calibration: forecasting for an unknown agent." COLT 2023. arXiv 2307.00168. https://arxiv.org/abs/2307.00168 `[ABS]`
U-calibration error is the largest regret over all bounded proper scoring rules. Sublinear U-calibration is necessary and sufficient for every agent to have sublinear regret. O(√T) is achievable, which beats what calibration allows. Optimising one scoring rule does not give low regret for all agents. Binary events.

**Noarov, Ramalingam, Roth, Xie (2023; ICML 2025).** "High-dimensional prediction for sequential decision making." arXiv 2310.17651. https://arxiv.org/abs/2310.17651 `[FULL, first part]`
Predictions of an adversarial state in a convex compact set in R^d that are unbiased conditional on any chosen collection of events E, with bias about ln(d|E|T)/√T_E, so logarithmic in dimension and in the number of events. Events are chosen as best-response regions, which gives polynomially many decision makers swap regret. Utilities must be linear in the state and Lipschitz. "Sequential" means repeated rounds against an adversary. Extensive-form games enter only by writing payoffs as linear in a leaf-reachability vector. The paper does not discuss predicting a future path.

**Roth and Shi (2024).** "Forecasting for swap regret for all downstream agents." EC 2024 (venue from the Rivkin et al. reference list). arXiv 2402.08753. https://arxiv.org/abs/2402.08753 `[ABS]`
Skips calibration and asks for unbiasedness on chosen events. O(√T) swap regret for all agents in one dimension; O(T^{2/3}) in higher dimension with an exponent independent of dimension, assuming agents smoothly best respond.

**Hu and Wu (2024).** "Calibration error for decision making." FOCS 2024. arXiv 2404.13503. https://arxiv.org/abs/2404.13503 `[ABS]`
Calibration decision loss: the largest payoff gain from recalibrating, over all payoff-bounded tasks. Online algorithm with expected value O(log T/√T), below the Ω(T^{−0.472}) lower bound for expected calibration error. Binary.

**Gopalan, Okoroafor, Raghavendra, Shetty, Singhal (2024).** "Omnipredictors for regression and the approximate rank of convex functions." COLT 2024 (venue from memory). arXiv 2401.14645. https://arxiv.org/abs/2401.14645 `[ABS]`
The fourth author is Abhishek Shetty, not "Sherry". Labels in [0,1]. Introduces sufficient statistics for loss minimisation over a loss family, tied to the family's approximate rank. The ε-approximate rank of convex Lipschitz functions on [0,1] is O(1/ε^{2/3}), tight up to logarithms. Limitation: scalar outcome.

**Haghtalab, Qiao, Yang, Zhao (2024).** "Truthfulness of calibration measures." NeurIPS 2024. arXiv 2407.13979. https://arxiv.org/abs/2407.13979 `[ABS]`
Existing calibration measures are far from truthful: on simple distributions a forecaster can get polylogarithmic or zero penalty by lying where truth costs a polynomial penalty. Subsampled smooth calibration error is truthful up to a constant.

**Marx, Kuleshov, Ermon (2024, revised 2025).** "Calibrated probabilistic forecasts for arbitrary sequences." arXiv 2409.19157. https://arxiv.org/abs/2409.19157 `[ABS]`
Blackwell approachability gives calibrated forecasts for outcomes in any compact space, including bounded regression, against arbitrary sequences, and can recalibrate an existing forecaster. Reports improved calibration and decisions for energy systems. No rates in the abstract.

Not opened: Błasiok, Gopalan, Hu, Nakkiran (2023), "A unifying theory of distance from calibration", STOC 2023 `[REF: Gopalan et al. 2026]`; Luo, Senapati, Sharan (2024), "Optimal multiclass U-calibration error and beyond", arXiv 2405.19374 `[MEM]`; Sahoo, Zhao, Chen, Ermon (2021), "Reliable decisions with threshold calibration", NeurIPS 2021 `[MEM]`, which is decision calibration for threshold decisions on a real outcome.

### 4.2 2025

**Okoroafor, Kleinberg, Kim (2025).** "Near-optimal algorithms for omniprediction." FOCS 2025, pp. 1595–1609 (venue from two reference lists). arXiv 2501.17205. https://arxiv.org/abs/2501.17205 `[ABS]`
Online omniprediction with Õ(√(T log|H|)) regret for Lipschitz losses, matching single-loss rates up to √log T. Offline omnipredictors for bounded-variation losses, which include all convex, all Lipschitz and all proper losses.

**Lu, Roth, Shi (2025).** "Sample efficient omniprediction and downstream swap regret for non-linear losses." COLT 2025. arXiv 2502.12564. https://arxiv.org/abs/2502.12564 `[FULL, first part]`
Decision swap regret generalises omniprediction and downstream swap regret. Outcomes in [0,1]^d, losses non-linear in the outcome. Method: approximate each loss as linear in a basis of statistics s(y), then run the linear machinery on the basis. General Lipschitz losses: bounds exponential in d. CES utilities: polynomial in d. Leontief utilities (a minimum of scaled coordinates, the closest relative of a peak loss): basis size about d⁴·c^d·polylog/δ^{(6d+8)/(d+2)}, still exponential in d. No lower bounds of their own.

**Tang, Wu, Wu, Zhang (2025).** "Dimension-free decision calibration for nonlinear loss functions." arXiv 2504.15615. https://arxiv.org/abs/2504.15615 `[FULL, first part]`
Outcomes in a compact convex subset of R^d; losses non-linear in the outcome, represented in a feature space of dimension m, possibly infinite (bounded-norm functions in an RKHS). Thm 4.1: under deterministic best response, even with two actions and linear losses on the unit ball, telling a decision-calibrated predictor from one with error ε needs Ω(√d) samples. Under smooth (softmax) best response, auditing and post-processing need poly(|A|, 1/ε) samples, independent of m, and post-processing does not worsen squared loss. Limitation: smooth response adds a (log|A| + 1)/β term; finite action sets; no path-type losses discussed.

**Fishelson, Golowich, Mohri, Schneider (2025).** "High-dimensional calibration from swap regret." NeurIPS 2025 (venue from reference lists). arXiv 2505.21460. https://arxiv.org/abs/2505.21460 `[ABS]`
Calibration of forecasts over any convex set in R^d under any norm: ε-calibration after T = exp(Õ(ρ/ε²)) rounds when online linear optimisation has regret O(√(ρT)); d^{Õ(1/ε²)} on the simplex. Lower bound: on the d-simplex with d ≥ poly(1/ε), any algorithm needs T ≥ exp(poly(1/ε)).

**Peng (2025).** "High dimensional online calibration in polynomial time." arXiv 2504.09096 (12 April 2025). https://arxiv.org/abs/2504.09096 `[ABS]`
ε-calibration over d outcomes after d^{O(1/ε²)} rounds, where earlier methods needed about exp(d). Lower bound d^{Ω(log(1/ε))}.

**Dagan, Daskalakis, Fishelson, Golowich, Kleinberg, Okoroafor (2024; STOC 2025).** "Breaking the T^{2/3} barrier for sequential calibration." arXiv 2406.13668. https://arxiv.org/abs/2406.13668 `[ABS]`
Calibration error O(T^{2/3−ε}) for some ε > 0 and lower bound Ω(T^{0.54389}), against an oblivious adversary.

**Luo, Senapati, Sharan (2025).** "Improved bounds for swap multicalibration and swap omniprediction." arXiv 2505.20885. https://arxiv.org/abs/2505.20885 `[ABS]`
O(T^{2/3}) swap omniprediction error for convex Lipschitz losses (previously T^{7/8}); ε⁻³ samples for an ε-swap omnipredictor.

**Qiao and Zhao (2025).** "Truthfulness of decision-theoretic calibration measures." COLT 2025. arXiv 2503.02384. https://arxiv.org/abs/2503.02384 `[ABS]`
Subsampled step calibration is both decision-theoretic and truthful up to O(1) on product distributions. Impossibility: without smoothing, any measure that is complete and decision-theoretic is discontinuous and not truthful.

**Rossellini, Soloff, Barber, Ren, Willett (2025).** "Can a calibration metric be both testable and actionable?" COLT 2025. arXiv 2502.19851. https://arxiv.org/abs/2502.19851 `[ABS]`
Expected calibration error is actionable but not testable; distance from calibration is testable but not actionable. Cutoff calibration error is both.

**Hartline, Wu, Yang (2025).** "Smooth calibration and decision making." FORC 2025. arXiv 2504.15582. https://arxiv.org/abs/2504.15582 `[ABS]`
A predictor at distance ε from calibration can be post-processed with noise to O(√ε) expected calibration error and calibration decision loss, and this is optimal.

**Hartline, Hu, Wu (2025, revised May 2026).** "A perfectly truthful calibration measure." arXiv 2508.13100. https://arxiv.org/abs/2508.13100 `[ABS]`
Averaged two-bin calibration error is exactly and strictly truthful in the batch setting, sound and complete, and gives a linear-time calibration test.

**Gibbs and Tibshirani (2025; COLT 2026).** "Sample-efficient omniprediction for proper losses." arXiv 2510.12769. https://arxiv.org/abs/2510.12769 `[ABS]`
Lower bounds show multicalibration is strictly harder than omniprediction, so the boosting route is sample-suboptimal. A direct, unrandomised algorithm for the set of proper losses.

**Balakrishnan, Haghtalab, Hsu, Lee, Zhao (2025; AISTATS 2026).** "Panprediction: optimal predictions for any downstream task and loss." PMLR 300 (venue from the Casacuberta et al. reference list and a search snippet). arXiv 2510.27638. https://arxiv.org/abs/2510.27638 `[ABS]`
One predictor for many losses and many tasks. Nearly lossless reduction to step calibration. About Õ(1/ε³) samples for deterministic and Õ(1/ε²) for randomised panpredictors, improving deterministic omniprediction by a factor 1/ε. Under mild assumptions, infinitely many losses on infinitely many tasks is statistically as easy as one loss on one task.

**Kiyani, Hassani, Pappas, Roth (2025b).** "Robust decision making with partially calibrated forecasts." arXiv 2510.23471. https://arxiv.org/abs/2510.23471 `[FULL]`
Outcomes in [0,1]^d, utilities linear in the outcome, finite actions. Thm 3.1 characterises the minimax-optimal policy over all distributions consistent with a given set of calibration constraints. Thm 4.1–4.2: under decision calibration or anything stronger, plain best response is minimax optimal. A regression model with a linear last layer trained by squared error satisfies some calibration moments automatically (Prop. 4.4). Experiments on bike sharing and housing data. Limitation: non-linear utilities need bases that are not low-dimensional.

**Gopalan, Stavropoulos, Talwar, Tankala (2025).** "Efficient calibration for decision making." arXiv 2511.13699. https://arxiv.org/abs/2511.13699 `[ABS]`
Calibration decision loss cannot even be weakly approximated offline with black-box access. Restricting post-processings to a structured family K gives a tractable relative measure, with upper and lower bounds for natural K.

**Bechavod, Lu, Roth (2025).** "Online omniprediction with long-term constraints." arXiv 2509.11357. https://arxiv.org/abs/2509.11357 `[ABS]`
One set of predictions lets every downstream agent get Õ(√T) regret and O(1) cumulative constraint violation, on every contextual subsequence. The only result I found where the agents' problem is coupled across rounds, through cumulative constraints.

Seen but not opened: Tang, Zhang, Fang, Wu, "Persuasive prediction via decision calibration", arXiv 2505.16141 `[SNIPPET]`; Casacuberta, Gopalan, Kanade, Reingold, "How global calibration strengthens multiaccuracy", FOCS 2025 `[REF]`; Hu, Tian, Yang, "Omnipredicting single-index models with multi-index models", STOC 2025 `[REF]`.

### 4.3 2026

**Hu, Tian, Yang (2026a).** "Simultaneous Blackwell approachability and applications to multiclass omniprediction." COLT 2026 (PMLR 336:3593–3634, from the Wang–Zhou–Dobriban reference list). arXiv 2602.17577 (19 February 2026). https://arxiv.org/abs/2602.17577 `[ABS]`
Extends the binary algorithm of Okoroafor et al. to k classes. Sample complexity or regret horizon about ε^{−(k+1)}: the number of classes is in the exponent.

**Gopalan, Stavropoulos, Talwar, Tankala (2026).** "The importance of being smoothly calibrated." arXiv 2603.16015 (16 March 2026). https://arxiv.org/abs/2603.16015 `[ABS]`
For all bounded proper losses, a noise-smoothed predictor has omniprediction error at most its smooth calibration error plus the earth mover's distance to the benchmark, and this cannot be improved in general. Smooth calibration error is the earth mover's distance to the nearest perfectly calibrated joint law. The upper distance to calibration cannot be estimated within a quadratic factor with sample size independent of the support.

**Bairaktari, Hu, Nguyen, Ullman (2026).** "Testable and actionable calibration for full swap regret." NeurIPS 2026 oral. arXiv 2605.17749 (18 May, revised 2 November). https://arxiv.org/abs/2605.17749 `[FULL, first half]`
Soft-binned calibration decision loss. Actionable for full swap regret (Thm 4.2: swap regret at most 2·SCDL + 2/m) and testable from T samples with error O(T^{−1/2} log^{3/2} T); lower bound Ω(T^{−1/2}) (Thm 8.1). Continuous (½-Hölder) and consistent with distance to calibration. Their table: calibration decision loss is not testable; smooth calibration error is not actionable; cutoff calibration covers only monotone swaps; binned expected calibration error is testable only at T^{−1/3}. Binary outcomes only.

**Foster and Hart (2026)**, **Chen, Huang, Jordan, Luo (2026)**: see 1.3.

**Frongillo, Luo, Mehta, Schneider (2026).** "Toward simultaneously optimal regret in U-calibration." COLT 2026. arXiv 2606.18527. https://arxiv.org/abs/2606.18527 `[ABS]`
One algorithm with Õ(√T) regret for every bounded proper loss and O(log T) for every bounded smooth proper loss, including some non-Lipschitz losses. Earlier U-calibration algorithms were stuck at √T even for squared loss.

**Noarov and Roth (2026).** "Optimal deterministic multicalibration and omniprediction." arXiv 2606.20557 (18 June 2026). https://arxiv.org/abs/2606.20557 `[ABS]`
A deterministic predictor attains the minimax-optimal sample complexity for multicalibration, and hence deterministic omnipredictors and panpredictors with optimal sample complexity. Closes the deterministic-versus-randomised gap left by Okoroafor et al. and by the panprediction paper.

**Rivkin, Deo-Campo Vuong, Kleinberg, Onyeze, Sinanaj, Tardos (2026).** "Improved multi-dimensional forecasting for swap regret." EC 2026. arXiv 2606.29533 (28 June 2026). https://arxiv.org/abs/2606.29533 `[FULL]`
Outcomes in a convex compact subset of [0,1]^d against an adaptive adversary; agents with at most k actions, utilities affine in the outcome, myopic best response. Thm 1: for fixed d, maximum downstream swap regret at most C_d·k^{⌈d/2⌉/2}·√(T ln(T/δ)) with per-round runtime T^{d³}; for d = 2 this is O(√(kT ln T)), improving Õ(kT^{5/8}). Thm 2: any d, O(d·L·√(kT ln T)) with k known, by an inefficient algorithm. Conditional hardness: removing the dependence on k would imply a large improvement in calibration error. Does not address contextual forecasting, multi-step outcomes or stateful agents.

**Hu, Tian, Yang (2026b).** "Optimal recalibration of an online predictor." arXiv 2607.19689 (22 July 2026). https://arxiv.org/abs/2607.19689 `[ABS]`
Recalibrates an arbitrary sequence of hint forecasts online: (ε, ε²)-recalibration for Lipschitz proper losses in about ε⁻³ rounds, with a matching lower bound for squared loss. Gives ε-calibration and ε²-calibeating together. Tested on classification with label drift.

**Casacuberta, Gopalan, Kanade, Reingold, Stavropoulos, Tankala (2026a).** "Multigroup fairness and omniprediction: separations and equivalences." NeurIPS 2026. arXiv 2610.07374 (5 October 2026). https://arxiv.org/abs/2610.07374 `[FULL]`
Thm 1.1: if the hypothesis class admits a function that is hard on average for it, there is an omnipredictor for all convex Lipschitz losses, and by Remark 3.6 for all bounded-variation losses including proper ones, whose expected accuracy error is at least 1/4. So omniprediction does not imply even accuracy in expectation. Thm 1.3: loss outcome indistinguishability is equivalent to a form of calibrated multiaccuracy. Binary labels.

**Casacuberta, Gopalan, Kanade, Reingold, Stavropoulos, Tankala (2026b).** "Agnostic learning by imitating." arXiv 2611.05346. https://arxiv.org/abs/2611.05346 `[ABS]`
Agnostic learning and multiaccuracy are computationally equivalent.

**Liu, Luo, Ratliff (2026).** "Omniprediction for all mixable proper losses and beyond." arXiv 2610.41023 (29 October 2026). https://arxiv.org/abs/2610.41023 `[FULL, first half]`
Thm 1.1: binary outcomes, two affine comparators on contexts in [0, 3/4]; for every forecaster and horizon there is a sequence and a proper loss with range [0,1] with expected regret at least T/12. Sublinear regret for all bounded proper losses is possible only in the context-free case, which is U-calibration. Thm 1.2: Õ(T^{1/3}(log|F|)^{2/3}) for all mixable proper losses at once; Thm 1.3: matching Ω(T^{1/3}/β). The infinite-class result does not extend to multiclass.

**Lu, Noarov, Roth (2026).** "Calibrated multiaccuracy: deterministic and randomized sample complexity." arXiv 2611.03305. https://arxiv.org/abs/2611.03305 `[ABS]`
Randomised: Θ̃(log|G|/ε² + 1/ε^{5/2}), strictly easier than multicalibration at Θ̃(log|G|/ε² + 1/ε³). Deterministic: Θ̃(log|G|/ε² + (log|G|)^{1/3}/ε^{8/3}), a real gap.

**Bateni, Hadizadeh, Hajiaghayi, JafariRaviz, Taherijam (2026).** "Omniprediction with the minimum number of linear scores." arXiv 2611.30625 (23 November 2026). https://arxiv.org/abs/2611.30625 `[ABS]`
One single-index model suffices for exact omniprediction with bounded actions. For K classes and d features, min{d, K−1} linear scores are necessary and sufficient in the worst case. Sample complexity Θ_K(1/ε²).

Cited in 2026 papers, not opened: Farina and Perdomo (2026), black-box multicalibration and omniprediction by online learning; Okoroafor (2026), swap omniprediction; Dewasurendra (2026), U-calibration `[REF: Liu, Luo, Ratliff]`. Fichtl, Guzmán, Mehta (2026), Bregman approach to calibeating `[REF: Foster and Hart]`. Roth (2026), lecture notes "Uncertain: modern topics in uncertainty estimation" `[REF: Rivkin et al.]`.

### 4.4 Time series, distribution shift and real forecasting tasks, 2026

**Resin, Yang, Gneiting (2026).** "Hierarchies of calibration: classification meets regression." arXiv 2606.03245 (2 June 2026). https://arxiv.org/abs/2606.03245 `[ABS]`
Unifies calibration notions across real-valued, count, nominal and binary outcomes and extends results on calibration defined through functionals (means, quantiles, event probabilities). Builds on Gneiting and Resin (2023), *Electron. J. Statist.* 17:3226–3286, arXiv 2108.03210 `[ABS]`, where auto-calibration implies calibration for every identifiable functional.

**Wessel and Allen (2026).** "Towards calibrated probabilistic forecasts for events of interest via outcome-conditional recalibration." arXiv 2610.10076 (7 October 2026). https://arxiv.org/abs/2610.10076 `[ABS]`
Recalibrates on user-chosen regions of the outcome space so event probabilities there match frequencies. Standard recalibration can hide miscalibration on extremes. Applied to negative day-ahead electricity prices. Univariate.

**Decker and Tresp (2026).** "Evaluating uncertainty calibration in probabilistic time series foundation models." NeurIPS 2026, Evaluations and Datasets track. arXiv 2611.03592. https://arxiv.org/abs/2611.03592 `[FULL, first half]`
Separates pooled, horizon-wise and quantile-conditioned calibration. Horizon-wise error exceeds pooled error in 98% of model–dataset pairs. Isotonic recalibration cuts pooled error 37% and leaves the conditioning gap. Calibration of the joint law across horizons is listed as future work. No decision analysis.

**Adler, Chang, Abdi, Draxler, Smyth (2026).** "Beyond accuracy: are time series foundation models well-calibrated?" ICLR 2026. arXiv 2510.16060 (id from the Piao et al. reference list). https://iclr.cc/virtual/2026/poster/10007492 `[ABS]`
Five foundation models are better calibrated than baselines and not systematically over- or under-confident. Marginal calibration only.

**Huang, Ma, Michailidis (2026).** "Model-agnostic online certificate-driven calibration for time series forecasting under distribution shift." UAI 2026 oral, PMLR 337:2244–2273. arXiv 2609.31960. https://arxiv.org/abs/2609.31960 `[ABS]`
Online martingale PAC-Bayes certificates under temporal dependence and shift, used to train a gated residual head on a frozen backbone. No decision guarantee.

**Chin, Cheng, Gunawan (2026).** "Accuracy is not service: a decision-aware benchmark for intermittent-demand forecasting." ICDM 2026. arXiv 2609.13840. https://arxiv.org/abs/2609.13840 `[ABS]`
Thirty-eight methods; on industrial data accuracy rank and service rank correlate at −0.555 over 20,330 orders.

**Kim (2026).** "From forecasting leaderboards to deployment decisions: a fail-closed certification protocol." arXiv 2606.24996. https://arxiv.org/abs/2606.24996 `[ABS]`
A protocol, not theory. Single author.

Piao et al. (2026) and Howard and Barnes (2026): see 3.3.

---

## 5. Decision-theoretic use of prediction sets

**Kiyani, Pappas, Roth, Hassani (2025a).** "Decision theoretic foundations for conformal prediction: optimal uncertainty quantification for risk-averse agents." ICML 2025, PMLR 267:30943–30965. arXiv 2502.02561. https://arxiv.org/abs/2502.02561 `[ABS]`
For an agent who optimises a quantile of utility (value at risk), prediction sets are the optimal form of uncertainty quantification and the max–min rule over the set is the optimal policy. Exact population characterisation of the optimal sets and a distribution-free finite-sample algorithm (risk-averse calibration).

**Wang and Dobriban (2026).** "Optimal decision-making based on prediction sets." ICML 2026 oral, PMLR 306. arXiv 2602.00989. https://arxiv.org/abs/2602.00989 `[FULL]`
Minimises expected loss under the worst distribution consistent with coverage 1 − α. Thm 2.2: for a fixed set S the minimax action minimises ℓ_in(a) + α·(ℓ_out(a) − ℓ_in(a))⁺, the worst loss inside the set plus an α-weighted penalty for worse losses outside. Thm 3.3: optimal sets are sublevel sets of the loss at the chosen action. Theory on general Borel spaces; experiments only with discrete outcomes. Differs from Kiyani et al. because expected loss makes the out-of-set mass matter. The oracle uses conditional coverage, the algorithm only marginal coverage. No sequential or time-series results.

**Wang, Zhou, Dobriban (2026).** "Online conformal prediction methods for sequential loss minimization." arXiv 2611.38217 (27 November 2026). https://arxiv.org/abs/2611.38217 `[FULL]`
Online prediction sets followed by the robust action rule. Long-run coverage as for adaptive conformal inference on every sequence. Regret bounds depend on surrogate accuracy; some approximation terms cannot be removed, and linear regret against a same-rule comparator is possible even with exact probabilities (their App. A.5). Lowest mean decision loss on four series: South Australian electricity prices, consumer complaints, Beijing air quality, Mississippi flood stages. Repeated one-shot decisions with finite labels.

**Andrews and Chen (2025, revised October 2026).** "Certified decisions." arXiv 2502.17830. https://arxiv.org/abs/2502.17830 `[ABS]`
Inference as a decision paired with a guarantee on its quality. It loses nothing to use minimax decisions over confidence sets.

Not opened: Cortes-Gomez et al. (2025), utility-directed conformal prediction, ICLR 2025 `[REF]`; Hullman et al. (2025), "Conformal prediction and human decision making", arXiv 2503.11709 `[SNIPPET]`.

Relevance. A joint prediction region for the path with the Wang–Dobriban rule is a route to path-dependent decisions that avoids specifying the dependence. A Bonferroni region rests on the same Fréchet lower bound as section 3. I found no paper that makes this link.

---

## 6. Negative and limiting results

Ranking and scoring:

- **Patton (2020).** "Comparing possibly misspecified forecasts." *JBES* 38(4):796–809 (journal details from memory). Working paper of 13 November 2017 opened: https://public.econ.duke.edu/~ap172/Patton_bregman_paper_nov17.pdf `[FULL, first pages]`. With correct models, no estimation error and nested information sets, the ranking under one consistent loss fixes the ranking under all, for mean, quantile and distribution forecasts. If any of the three conditions fails, rankings generally depend on the loss.
- **Holzmann and Eulert (2014).** "The role of the information set for forecasting, with applications to risk management." *Ann. Appl. Statist.* 8(1):595–621. arXiv 1404.7653. https://arxiv.org/abs/1404.7653 `[ABS]`. For ideal forecasts, a larger information set lowers the expected score under every strictly consistent or proper score.
- Kleinberg et al. (2023): optimising any single proper score does not give low regret to all agents.
- Foster and Hart (2026), Example 9: refinement comparisons flip between proper scores.
- Brehmer and Strokorb (2019): no proper score separates tail classes.
- Fissler and Hoga (2024b): the copula cannot be scored on its own, and its score is meaningful only with correct marginals.
- Howard and Barnes (2026), Piao et al. (2026): the energy score misses dependence failures in practice; path scores disagree with decision outcomes on a quarter to a third of pairs.

Rates and dimension:

- **Qiao and Valiant (2021).** "Stronger calibration lower bounds via sidestepping." STOC 2021. arXiv 2012.03454. https://arxiv.org/abs/2012.03454 `[ABS]`. Ω(T^{0.528}). Dagan et al.: Ω(T^{0.54389}).
- Full calibration in d dimensions needs exp(poly(1/ε)) rounds (Fishelson et al. 2025); distribution calibration needs samples exponential in the number of classes (Zhao et al. 2021).
- Multiclass omniprediction at ε^{−(k+1)} (Hu, Tian, Yang 2026a); general Lipschitz losses on [0,1]^d exponential in d (Lu, Roth, Shi 2025).
- Verifying decision calibration under deterministic best response needs Ω(√d) samples even for two actions (Tang et al. 2025).
- No sublinear regret for all bounded proper losses against two linear comparators (Liu, Luo, Ratliff 2026); Ω(T^{1/3}) for Lipschitz proper losses.
- Omniprediction does not imply accuracy in expectation (Casacuberta et al. 2026a).
- Calibration decision loss is not testable and not approximable offline (Bairaktari et al. 2026; Gopalan et al. 2025). Complete, decision-theoretic measures cannot be truthful without smoothing (Qiao and Zhao 2025).
- A non-elicitable property cannot be calibrated even by the true model (Noarov and Roth 2023).

Decision-specific training:

- **Elmachtoub, Lam, Zhang, Zhao (2023, revised 2025).** "Estimate-then-optimize versus integrated-estimation-optimization versus sample average approximation: a stochastic dominance perspective." arXiv 2304.06833. https://arxiv.org/abs/2304.06833 `[ABS]`. When the model class contains the truth, estimate-then-optimise asymptotically beats decision-integrated estimation in the whole regret distribution; the order reverses under misspecification.
- **Hu, Kallus, Mao (2022).** "Fast rates for contextual linear optimization." *Management Science* (from memory). arXiv 2011.03030. https://arxiv.org/abs/2011.03030 `[ABS]`. Plug-in prediction reaches faster regret rates than fitting to decision quality.
- Kiyani et al. (2025b): under decision calibration, best response is already minimax optimal.
- Classical: with the correct predictive density every expected-loss minimiser is served at once (Diebold, Gunther, Tay 1998, *Int. Econ. Rev.* 39:863–883) `[MEM]`.

My reading of these four together: under correct specification of the joint predictive law, decision-specific training cannot help, and a marginal-only output format is a misspecification that no training objective removes. None of the four papers states the second half.

---

## 7. What clean general theorems look feasible and are apparently NOT yet in the literature

All statements here are my own sketches. I checked the elementary steps by hand and found none of them in the sources above, within the search limits stated at the top. They need proofs written out and a proper novelty search. T2 and T3 were also checked numerically on one random instance with eight unequal Gaussian marginals: the constructed coupling reproduced the marginals and gave a simulated expected maximum of 2.3642 against the bound 2.3645, and the closed-form schedule matched a numerical optimiser to three decimals in every coordinate (script `03_probabilistic_and_decisions_data/check_t2_t3.py`). The operations-research literature on critical paths and persistency models (Meilijson and Nádas; Natarajan and co-authors) may contain T2 and T3 in another notation; I could not open those papers in full.

**T1. Sufficiency of forecast formats.** Marginal forecasts determine every expected-loss difference E ℓ(a, Y) − E ℓ(a′, Y) for all path laws if and only if ℓ(a, y) = Σ_t ℓ_t(a, y_t) + g(y). The "only if" follows by comparing two-point laws that swap one coordinate, which forces all mixed second differences of ℓ(a, ·) − ℓ(a′, ·) to vanish. The same argument gives: k-wise marginals suffice if and only if the loss differences have interaction order at most k. Peak and ramp losses fail for every k below the horizon. This is the format-level analogue of "sufficient statistics for loss minimisation" (Gopalan et al. 2024) and of elicitation complexity (Frongillo and Kash 2021). The weaker requirement that only the optimal action be determined is harder and should be stated separately.

**T2. Sharp identified set for peak decisions.** For per-step marginals F_t and any schedule a, the law of max_t (Y_t − a_t) ranges exactly over the stochastic-order interval between the comonotone and maximally dependent couplings, both attained (section 3.2). The worst-case expected post-action peak is W(a) = min_c { c + Σ_t E(Y_t − a_t − c)⁺ }, jointly convex in (a, c), computable from marginal quantile forecasts alone.

**T3. The Fréchet-robust schedule is water-filling on one quantile curve.** Minimising W(a) under an energy budget Σ_t a_t ≤ B, a_t ≥ 0, the first-order conditions give a_t = (Q_t(1 − μ) − c)⁺, where Q_t is the step-t quantile function and (μ, c) solve the budget equation and Σ_t P(Y_t > a_t + c) = 1. The robust discharge plan flattens a single marginal quantile profile to a level. It is closed-form, needs no dependence model, and has an exact dual in the Meilijson–Nádas bottleneck probabilities.

**T4. Minimax regret of marginal-only decisions.** By a two-point argument over the Fréchet class, any decision rule that sees only the marginals has worst-case regret bounded below by a constant times the width of the identified set in T2 for a suitable two-action problem. Together with T3 this prices what a marginal-only forecast cannot deliver.

**T5. Pairwise information barely moves the worst case.** From Ramachandra and Natarajan, even exact pairwise independence leaves the worst-case exceedance probability at no less than 3/4 of the union bound. With lag-one joint exceedance probabilities the Hunter–Worsley chain bound is the natural second-order certificate: P(max > x) ≤ Σ_t p_t − Σ_t p_{t,t+1}. A statement of the form "marginals, then lag-one pairs, then the full joint" with sharp constants at each level would be new in forecasting.

**T6. Peak-threshold decision makers are a complete class; restricted schedule families are not.** P(max_t (Y_t − a_t) ≤ x) = H(a + x·1). The cost-loss problems indexed by all schedules and thresholds are exactly the lower-orthant events, so decision calibration for all of them is calibration of the joint distribution function and inherits the exponential lower bounds of section 6. For the expected-peak loss with all schedules, the sufficient statistic appears to be the joint law of the increments (Y_t − Y_s) and the mean level, not the level distribution (for two steps, E max(Y₁ − a₁, Y₂ − a₂) = E(Y₁ − a₁) + E(Y₂ − Y₁ − (a₂ − a₁))⁺). For a k-parameter schedule family such as a single contiguous window, only a k-parameter family of orthant probabilities is needed, and the Noarov et al. and Zhao et al. machinery should give decision calibration with sample complexity polynomial in log of the family size and independent of the horizon. Marginal-only formats cannot satisfy it (T2); trajectory formats can be post-processed to satisfy it.

**T7. Path Murphy diagrams.** Applying Schervish and Ehm et al. to the binary events {max_t (y_t − a_t) > x} gives an elementary-score family indexed by (a, x). A forecast dominates another for all peak-threshold decision makers if and only if it dominates on every elementary score. The new content is which forecast formats allow the elementary scores to be computed at all.

**T8. Open-loop and closed-loop evaluation separate.** For decisions fixed at the start of the horizon the value gap is controlled by a Wasserstein-type distance between joint laws. For decisions revised within the horizon it is controlled by the adapted Wasserstein distance and by no function of the ordinary one (Pflug and Pichler; Backhoff-Veraguas et al.). A proper score that metrises the adapted topology, or a proof that no kernel score on paths does, would connect that theory to forecast evaluation. If the decision maker also sees information beyond the path, the comparison must be over the joint law of path and information process (Greenshtein).

---

## 8. Gaps: what has not been done

1. No decision-calibration, omniprediction or downstream-regret result for path-valued real outcomes with losses non-linear in the path and cost polynomial in the horizon. Existing results are linear in the outcome or exponential in dimension.
2. No treatment of a decision maker who acts within the horizon. Every "sequential" result I opened is repeated one-shot (Noarov et al.; Rivkin et al.; Wang, Zhou, Dobriban). The nearest are extensive-form games through linearisation and long-term constraints (Bechavod, Lu, Roth). Two searches for decision calibration or omniprediction with trajectories, multi-stage planning or Markov decision processes returned only applied papers on confidence calibration of language-model agents.
3. No quantitative dependence-uncertainty analysis of forecast formats. Perez-Diaz et al. prove non-identifiability with two copulas and stop. Benchmarks rebuild dependence with the Schaake shuffle and report outcomes.
4. No mixture representation or Murphy diagram for functionals of a path. The Ehm et al. theory is scalar; the systemic-risk extension (Fissler, Hlavinová, Rudloff) is for set-valued risk measures.
5. No scoring rule or calibration notion built on the adapted topology.
6. No calibration notion for the joint law across horizons in the foundation-model evaluations (Decker and Tresp list it as future work).
7. Elicitation complexity has not been asked for decision classes on paths, that is, the smallest report from which every decision maker in a class can act optimally.
8. Prediction sets for decisions have not been taken to path outcomes or to joint prediction regions.
9. Almost all sharp calibration-for-decisions results are for binary outcomes. The real-valued scalar case has the approximate-rank result and the convex-loss swap-regret result; the vector case has only the items in gap 1.

---

## 9. Ideas worth testing

1. **Dependence position index.** For each forecast origin compute the comonotone and maximally dependent values of the decision payoff from the marginal quantile forecasts, and report where the realised or sample-path value falls in that interval. One number per origin; shows how much of the decision value the marginals leave open.
2. **Four-way schedule comparison.** Fréchet-robust schedule (T3), independent sampling, Schaake shuffle, and a native trajectory model, all from the same marginals. T3 predicts that independent sampling behaves almost like the robust schedule.
3. **Chain bound.** Fit only lag-one joint exceedance probabilities from history and apply Hunter–Worsley. Measure how much of the interval in idea 1 closes.
4. **Decision-calibration audit for peak losses.** For a grid of schedules a, compare predicted and realised E max_t (Y_t − a_t), binned by the predicted value. Then recalibrate sample paths against that finite class in the manner of Zhao et al. and check that marginal scores do not degrade.
5. **Path Murphy diagram.** Plot elementary scores for the events {max_t (y_t − a_t) > x} over a one- or two-parameter schedule family, for each model.
6. **Orthant calibration along a schedule family.** Check calibration of H(a + x·1) only on the corners a decision family uses (T6), as a cheap substitute for joint calibration.
7. **Closed loop against open loop.** Test whether an adapted-distance estimate predicts intraday re-planning regret better than the energy or variogram score does.
8. **Path-maximum pre-rank histogram** (Allen, Ziegel, Ginsbourger) as the simplest peak-calibration diagnostic.
9. **Joint prediction region with the Wang–Dobriban rule** for the schedule, with Bonferroni and copula regions, against best response to sampled paths.

---

## 10. What someone whose knowledge stops in mid-2026 would likely get wrong

- That the decoupling of accuracy and decision value for time-series foundation models is unpublished. Piao et al. (December 2026), Chin et al. (ICDM 2026) and Kim (June 2026) document it; Perez-Diaz et al. (October 2025) state the marginal-versus-path point.
- That deterministic omnipredictors need more samples than randomised ones. Noarov and Roth (June 2026) close the gap; for calibrated multiaccuracy the gap is real (Lu, Noarov, Roth, November 2026).
- That omniprediction for all proper losses is possible with a context-dependent comparator class. Liu, Luo, Ratliff (October 2026) give linear regret with two comparators.
- That omniprediction implies calibration or multiaccuracy. Casacuberta et al. (NeurIPS 2026) separate them.
- That no calibration measure is both testable and actionable for full swap regret. Bairaktari et al. (NeurIPS 2026 oral).
- That two-dimensional downstream swap regret is stuck at T^{5/8}, or that high-dimensional results need smooth best response. Rivkin et al. (EC 2026).
- That U-calibration algorithms cannot adapt to smooth losses. Frongillo et al. (COLT 2026).
- That multiclass omniprediction is cheap. Hu, Tian, Yang (COLT 2026): ε^{−(k+1)}.
- That "sequential decision making" in Noarov et al. or in Wang, Zhou, Dobriban covers path-dependent decisions. It does not.
- Venues: Okoroafor, Kleinberg, Kim is FOCS 2025; Noarov et al. is ICML 2025; Fishelson et al. is NeurIPS 2025; Dagan et al. is STOC 2025; Gibbs and Tibshirani is COLT 2026; panprediction is AISTATS 2026. The regression omnipredictor paper's author is Shetty.

---

## 11. Items not verified at a primary source

From memory only: Savage 1971 and Schervish 1989 beyond their citation in the 2025 review; Dawid 2007; Gneiting and Raftery 2007; Johnstone, Jose, Winkler 2011; Gneiting and Ranjan 2011; Holzmann and Klar 2017; DeGroot and Fienberg 1983; Blackwell 1953; Steinwart et al. 2014; Heinrich 2014; Osband 1985; Lambert et al. 2008; Makarov 1981; Rüschendorf 1981; Hunter 1976; Worsley 1982; Hobson 1998; Pass 2015; Natarajan, Song, Teo 2009; Foster and Vohra 1997; Diebold, Gunther, Tay 1998; Stankevičiūtė et al. 2021; Schefzik et al. 2013; Fan and Park 2010; Luo, Senapati, Sharan 2024; Sahoo et al. 2021. Content of Greenshtein 1996 (title confirmed by DOI). The mean-case formula of Meilijson and Nádas (scope confirmed; formulas did not render).

Snippet or reference-list only: Fissler, Liu, Wang, Wei 2025; Tang et al. 2505.16141; Hullman et al. 2025; Cortes-Gomez et al. 2025; Farina and Perdomo 2026; Okoroafor 2026; Dewasurendra 2026; Fichtl, Guzmán, Mehta 2026; arXiv 2405.12234; journal details of several arXiv-verified papers where marked.

Publisher pages that refused the fetch: PNAS (used PMC instead), Taylor and Francis, INFORMS, Springer, ETH Research Collection, Project Euclid (empty body).
