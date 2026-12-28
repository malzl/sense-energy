# 02 — Adapting, conditioning and feeding time-series foundation models

Literature scout for the ICML 2027 scoping exercise. Compiled 17 December 2026.
Sub-area: everything done to a pretrained forecaster at inference time or with light training
(in-context learning, retrieval and context curation, test-time adaptation, covariates and events,
fine-tuning, steering, ensembling and routing, robustness to dirty context).

## How to read these notes

Verification tags on every entry:

- **[P]** primary source opened today (arXiv abstract page, official blog, model card or repository).
- **[P+]** full text read today (arXiv HTML or PDF); numbers come from the body, extracted with an automated page reader.
- **[P+, cross-checked]** as above, and the key numbers were checked a second time against the PDF text.
- **[S]** seen only in a search snippet or cited inside another paper; not opened. Treat as a lead.
- **[M]** from my own knowledge up to mid-2026, not re-opened today. Re-check the identifier before citing.

Caveats:

- The web-search budget (shared with the other scouts) ran out about two thirds of the way through. Topics
  searched less thoroughly than I wanted: multi-resolution / compressed context (topic 2), steering to inject
  side information (topic 6), ensembles on fev-bench specifically (topic 7), and cleaning of dirty context
  (topic 8). "Not found" in those places means "not found in a short search", not "does not exist".
- Several late-2026 items are vendor blog posts or model cards without a paper (Chronos-3, TimesFM-3).
  Benchmark claims there are self-reported.
- Many 2026 preprints are unreviewed. Venue is given where the arXiv page states one.
- No arXiv id below is invented. Where I did not see the id on a primary page it is marked [S] or [M].
- arXiv ids resolve at https://arxiv.org/abs/<id>. Sources that are not on arXiv are listed with URLs in
  section 15.
- "The brief" means the task description given to this scout. Its observations on the team's own data, referred
  to by number below: (i) zero-shot beats refitted boosted trees; (ii) fine-tuning gives small or unclear gains;
  (iii) blending does not beat the best single model; (iv) a known-future holiday flag helps on holidays only when
  the context contains labelled holidays, and hurts with a two-week context; (v) very long context helps
  increasingly at longer leads; (vi) conformal recalibration fixes coverage but barely improves CRPS; (vii) most
  remaining error comes from abrupt level shifts.

---

## 0. What changed in the model landscape after mid-2026 (only what matters for this sub-area)

| Model | Date | Size | Max context | Covariates | Cross-series / ICL | Other | Reported accuracy | Tag |
|---|---|---|---|---|---|---|---|---|
| Chronos-2 extended paper (Ansari et al., arXiv 2610.41956; TR 2510.15821) | 30 Oct 2026 | 120M | 8,192 | past + known-future, categorical | group attention; off by default | adds ablations, case studies | fev-bench SQL skill 47.3 | [P+] |
| TimesFM-3 (Google; blog 31 Aug 2026, no paper) | Aug 2026 | 330M | 15,360 (README) | past-only and past+future | variate attention across series at same time step | non-AR decoding, 9 quantiles; weights non-commercial | fev-bench skill 48.7 (table in t0 paper) | [P] |
| t0-alpha / t0-beta (Meyer et al., arXiv 2609.24559) | 21 Sep 2026 | 102M / 256M | 8,192 | past + known-future (numeric only) | variates packed together | t0-gamma appears in WhatIf-Bench | fev-bench skill 42.2 / 46.7 | [P+, cross-checked] |
| Timestral (Mistral; arXiv 2610.37585) | 15–27 Oct 2026 | 5M–209M | 32,768 | past, known-future, categorical; binary flags left unnormalised | multivariate targets | synthetic-only pretraining at 8,192, post-training at 32,768 | fev-bench SQL skill 50.39; GIFT-Eval WQL 0.4460 | [P] |
| Chronos-3 (Amazon; blog 4 Dec, repo 6 Dec 2026, no paper) | Dec 2026 | 25M–1.5B (base 473M) | 32,768 | yes | group attention in every layer | text steering, sum/max/min forecasts, 103 quantiles; **fine-tuning not yet supported** | base: fev-bench SQL skill 53.1 (Chronos-2 47.3); GIFT-Eval WQL skill 56.4 (51.5); TIME 48.4 (44.4) | [P] |
| TiRex-2 | 2026 | 82M (xLSTM) | — | past and future | — | bypasses instance scaling for binary variates (per Kreusel et al.) | fev-bench skill 45.5 | [details via Kreusel et al. and the t0 report; own paper not opened] |
| Toto 2.0 (Khwaja et al., arXiv 2605.20119) | 19 May 2026 | 4M–2.5B | trained at 4,096 | accepts but ignores them in one independent test | variate attention | FFORMA-style "FnF" ensemble and fine-tuned 2.5B | fev-bench skill 44.4 (1B) | [P+] |
| TabPFN-TS-3 (TabPFN-3 TR, arXiv 2605.13986) | May 2026 | 58M | rows, up to 1M | any tabular feature | none (regression on time features) | — | fev-bench skill 43.1 | [P] |
| TS-ICL / TS-ICL v2 (Le Naour et al., arXiv 2606.05878, 2612.13610) | Jun / Dec 2026 | 39M (v2) | — | synthetic causal covariate prior | time-indexed in-context regression | strong with missing history | fev-bench skill 43.1 (v1) | [P] |
| TimeH2O (Murray et al., arXiv 2612.13597) | 8 Dec 2026 | — | — | separate adapter for known-future covariates | — | — | claims first place on fev-bench | [P] |
| Baguan-TS (Yang et al., arXiv 2603.17439) | 18 Mar 2026 | 22.4M | — | yes | retrieved windows of the same series as in-context examples | — | fev-bench covariate subset: SQL 0.7997 vs TabPFN-TS 0.8404 | [P+] |
| CITRAS-FM (Yamaguchi et al., arXiv 2606.10798, EUSIPCO 2026) | Jun 2026 | 7M | — | known-future via shifted attention | — | — | fev-bench skill 41.2 | [P] |
| iAmTime (Saha, Shmakov, arXiv 2603.22586) | Mar 2026 | — | — | known-future | demonstrations (input-output examples) | instruction tokens | no numbers in abstract | [P] |

Consequences for scoping:

1. Covariates, multivariate input and 15k–32k contexts are now standard in the top models. "We add covariates
   / long context to a pretrained model" is no longer a contribution.
2. The fev-bench front moved from 47.3 (Chronos-2) to about 53 (Chronos-3 base) in fourteen months, through new
   pretrained models rather than through anything done at inference time. Any inference-time method has to be
   shown on the newest model that allows it.
3. Chronos-3 cannot yet be fine-tuned, so for the strongest open model only training-free methods apply today.
4. GIFT-Eval top of board (snapshot 16 Dec 2026, tsfm.ai mirror [P]): the first eight entries are agentic
   pipelines at MASE 0.62–0.64 / CRPS 0.42–0.43; Chronos-3 (Large) sits at 0.64 / 0.43. A leaderboard-resolution
   study (Sikder, Pillutla, arXiv 2611.31619, NeurIPS 2026 FMTS workshop oral [P]) finds GIFT-Eval can resolve only
   6.8 rank places while neighbours sit 0.91 apart; fev-bench, Chronos Benchmark II and TIME are similar. Small
   aggregate gains on these boards are not evidence.

---

## 1. In-context learning mechanisms

**In-Context Fine-Tuning for Time-Series Foundation Models (TimesFM-ICF)** — Das, Faw, Sen, Zhou; ICML 2025;
arXiv 2410.24087. [P for abstract; numbers via Google blog and a secondary article]
- Method: continued pretraining so the decoder accepts up to 50 example series (5 from the target's own history,
  45 from other series of the dataset) separated by a learned token.
- Numbers: 6.8% better than base TimesFM on the out-of-domain benchmark; matches per-dataset fine-tuning; about
  16x faster than fine-tuning (25 vs 418 minutes).
- Limits: needs retraining of the model; example selection is random; TimesFM-3 (Aug 2026) does not mention it.

**Chronos-2: a foundation model for multivariate time series forecasting** (extended version) — Ansari et al.
(25 authors); arXiv 2610.41956, 30 Oct 2026; original report arXiv 2510.15821. [P+]
- Method: alternating time attention and group attention; a "group" can be variates, covariates, or related series.
- Numbers: turning group attention on vs univariate inference on fev-bench: +10.7 points win rate, +4.1 skill
  points. Largest cross-learning effect on Chronos Benchmark II (short histories). Hydrology case: median NSE
  0.15 univariate, 0.68 with covariates. Hierarchical coherence error 3.8% to 2.0% (Tourism-Q).
- Ablations: long-context training stage (2,048 to 8,192) moves fev-bench SQL skill 0.469 to 0.473, GIFT-Eval WQL
  0.501 to 0.514; gains attributed to 1-minute and 5-minute data. Real-data-only training is clearly worse than
  synthetic-only (fev-bench 0.419 vs 0.449).
- User guide: cross-learning is off by default and may not help or may hurt for unrelated series; benefits seen up to about 256
  series though pretraining used groups of at most 32; lead-lag effects captured best within about 30 steps; for
  hourly data with annual seasonality the authors recommend fine-tuning with longer context or coarser aggregation.
- Limits: no statement on what the context must contain for a covariate to be usable; an unseen promotion gives a
  high forecast with wide intervals ("extrapolation").

**Pooling Helps, Learned Weighting Hurts In-Context: Decomposing Group Attention** — Fore, Inder, Nair,
Vaddamanu, Keshava; NeurIPS 2026 FMTS workshop; arXiv 2610.01831. [P+, cross-checked]
- Method: inference-time edits of Chronos-2's group-attention matrix, separating the pooled-summary pathway (V/O)
  from the learned weights (Q/K). In-context groups are eight non-overlapping windows of the same station; five
  sensor networks (two tide-gauge sets, USCRN climate, PJM load zones, Central-European national loads).
- Numbers (points of univariate MAE): the unmodified model with in-context groups averages -0.74 vs univariate
  inference (4 configurations better, 4 worse); on PJM and European load it is worse than univariate at both
  protocols (PJM -3.77 and -6.94; EU -7.02 and -15.39). Learned weighting alone averages -7.41. Forcing uniform
  attention in the first block only: improves all 10 in-context configurations, +7.20 MAE points and +7.59 WQL
  points on average, 80% coverage 0.716 to 0.770. Phase-locking the example windows (offsets of whole periods):
  +5.59 with the model unmodified; both together +8.19. For genuine multivariate groups the unmodified model is
  already +7.10 and the edit slightly hurts.
- Limits: five networks, one model, no retraining check; tides behave differently.
- Why it matters here: it is the only analysis I found of how to compose a group for Chronos-2, it uses load
  data, and it shows that naive "donor windows" hurt on load while a training-free edit turns the sign.

**TS-ICL** and **TS-ICL v2** — Le Naour, Nabil, Petralia / Vautier; arXiv 2606.05878 (4 Jun 2026) and
2612.13610 (8 Dec 2026). [P]
- Method: time-indexed in-context regression (forecasting and imputation as regression on timestamps), synthetic
  prior with a causal covariate generator; v2 is 39M parameters and attends across time and variates in each layer.
- Numbers: abstracts give none. In third-party tables: fev-bench skill 43.1; WhatIf-Bench Replay 80.4 / Novel
  23.6; Victoria load 358 MW MAE at 512 context but 365 at 8,192 (gets worse with more context).

**Baguan-TS** — Yang et al. (Alibaba); arXiv 2603.17439, 18 Mar 2026. [P+]
- Method: 3D transformer over time, variable and "context" axes; contexts are nearest past windows of the same
  series with their realised futures (retrieval in target space); a "context-overfitting" auxiliary task (copy a
  segment from a context into the query) to stop over-smoothing of spikes; inference ensemble of 2–9 configurations.
- Numbers: fev-bench covariate subset (30 tasks) SQL 0.7997 vs TabPFN-TS 0.8404 (-4.8%), but TabPFN-TS is better
  on WAPE and WQL; 27 proprietary city-level load and PV sets: SQL 0.3974 vs TabPFN-TS 0.4663.
- Limits: Chronos-2 not compared; proprietary evaluation; cost not reported.

**iAmTime** — Saha, Shmakov; arXiv 2603.22586 (v4 22 Sep 2026). [P] Demonstration-conditioned model
(input-output examples plus instruction tokens). A search snippet says demonstrations help univariate tasks more
than multivariate ones [S].

**TabPFN-TS** — Hoo, Müller, Salinas, Hutter; arXiv 2501.02945 (v5, 23 Nov 2026). [P+]
- Method: forecasting as tabular regression on a running index, 17 calendar features and FFT-derived seasonal
  features; no lags; covariates (including holidays) are just extra columns that must be known in the future; the
  most recent 4,096 rows are kept.
- Numbers: best overall on 28 fev-bench covariate tasks against models without covariate support (exact scores in
  a figure). fev-bench paper [P+]: covariates lift TabPFN-TS SQL skill from 34.1 to 42.5 on the 42 dynamic-covariate
  tasks.
- Limits (stated): interpolates within the observed target range, does not extrapolate trends; about 30x the
  inference time of Chronos-Bolt.

**Other PFN-style or in-context work**
- ApolloPFN, "Time-Aware Prior Fitted Networks for Zero-Shot Forecasting with Exogenous Variables" — Potapczynski
  et al.; TMLR 2026; arXiv 2603.15802. [P] Synthetic prior with structural changes and covariate dependencies;
  time-aware architecture; no numbers in abstract.
- "Zero-shot Multivariate Time Series Forecasting Using Tabular Prior Fitted Networks" — Jayawardhana et al.;
  arXiv 2604.08400. [P] Recasts multivariate forecasting as scalar regressions for any tabular model.
- COSMIC, "Zero-Shot Time Series Forecasting with Covariates via In-Context Learning" — Auer et al.; arXiv
  2506.03128. [P] "Informative Covariate Augmentation" to train covariate use without covariate datasets.
- ForecastPFN (Dooley et al., NeurIPS 2023), LaT-PFN (Verdenius et al., 2024), ICTSP (Lu et al., 2024). [M]
- "Estimating Time Series Foundation Model Transferability via In-Context Learning" — arXiv 2509.23695. [S]

**Theory and analysis of what the context does**
- "In-Context Learning Under Regime Change" — Dudley, Bi, Liu, Oymak; arXiv 2604.16988. [P+] See topic 8.
- "A Unified Scaling Law for Time Series Foundation Models" — Dai, Liu, Dong, Yang, Xu; arXiv 2610.05269,
  4 Oct 2026. [P] 18,768 cells over 21 checkpoints: context gains saturate; hypothesis that frozen models "extract
  information through activations" from history while trained models store it in weights.

**What is missing in topic 1**
- No study of *which* windows or donor series to place in a group or prompt beyond random sampling (TimesFM-ICF),
  nearest-neighbour windows (Baguan-TS, RAF) and the phase-alignment result above.
- No published use of the in-context slot for *event-matched* examples (previous occurrences of the same holiday,
  the same plant state, the same promotion type).
- No in-context mechanism has been shown to beat simply giving the model a longer context of the same series on
  fev-bench or GIFT-Eval.

---

## 2. Retrieval, context selection, long context and memory

### 2a. Retrieval-augmented forecasting

**Retrieval Augmented Time Series Forecasting (RAF)** — Tire, Taga, Ildiz, Oymak; arXiv 2411.08249 (v2 Apr 2026). [P]
- Method: retrieve the most similar past segments with their continuations and prepend them to the Chronos input.
- Numbers: none in abstract; larger Chronos models gain more. As a baseline in RACE (below): mostly small positive
  on web data but -5.3% MSE with Toto; +5–18% MSE on glucose data.

**TimeRAF** — Zhang, Xu, Zhang, Zhang, Wang, Bian, Tan; arXiv 2412.20810. [P] Learnable retriever plus
"channel prompting" over task-specific knowledge bases; needs training; no numbers in abstract.

**TS-RAG** — Ning et al.; arXiv 2503.07649 (v4 Nov 2025; reported as NeurIPS 2025 [S]). [P]
- Method: pretrained encoder retrieves segments; a learned mixer fuses them with the backbone representation.
- Numbers: "up to 6.84%" over foundation models on seven benchmarks; average -3.54% MSE vs Chronos-Bolt [S].
  As a baseline in RACE: pretrained TS-RAG -0.4% MSE on web data (i.e. worse than frozen), fine-tuned -20.7% on
  web but best MAE/CRPS on glucose.

**RAFT** — Han, Lee, Cha, Arik, Yoon; ICML 2025; arXiv 2505.04163. [P] Retrieval for a small trained model, not
a foundation model; win ratio 86% over ten benchmarks.

**ROAR** — Chi et al.; arXiv 2605.24911 (v2 8 Oct 2026). [P] Learns when retrieval offers an "opportunity":
weights queries by base-forecast difficulty and by how much retrieved candidates improve on the base; learned
gate; lowest average MSE on seven benchmarks.

**RAEF** — Villa Serna, Asthana, Belagiannis; arXiv 2608.14054, 14 Aug 2026 (6 pages). [P] Retrieval in input
space, retrieved segments are concatenated rather than averaged; MASE improvements of 11–16% over the frozen
models are quoted in a search snippet [S].

**RACE** — Shi, Wu, Sun, Jiang, Ye, Zhan; arXiv 2610.00405, 30 Sep 2026. [P+]
- Method: a library of completed windows from the same domain with the frozen model's residuals; retrieve K=60
  neighbours on normalised context plus forecast, rescale their residuals, drop outliers (MAD), add the consensus
  mean to the forecast (training-free "RACE-TF"); an XGBoost gate decides when to apply it.
- Numbers: glucose monitoring (109 public series plus four institutional collections as memory): about 20–23%
  lower MSE and about 10% lower CRPS for Chronos-2, Chronos-Bolt, TimesFM-2.5 and Toto-2.0. Web/cloud (15,541
  series): 1–2% MSE, CRPS sometimes worse without the gate. Across 34 GIFT-Eval subsets Chronos-2 CRPS -0.09%.
  Averaging all retrieved residuals without the consensus filter hurts web MAE by 5.8%.
- Limits: no comparison with placing neighbours in the model's context, with fine-tuning, or with ensembling.

**ECHO** — Zhang, Dai, Wang, Xu, Dong, He, Wu; arXiv 2610.16433, 12 Oct 2026. [P+]
- Method: black-box correction from (i) retrieved analogues scored against context and base forecast (a 42K
  parameter module pretrained across domains) and (ii) a per-series linear map of recent errors, updated only
  with matured labels.
- Numbers: macro MSE -9.26% over 45 backbone-dataset pairs (TimesFM-2.5 -6.6%, Chronos-2 -9.4%, Chronos-Bolt
  -14.4%, Moirai-2.0 -10.4%, Sundial -5.6%); gains grow with horizon (-6.9% at 96 to -8.5% at 720).
- Limits: nine classic long-horizon datasets, MSE only, context fixed at 512.

**FreshCast** — He et al.; arXiv 2610.07834 (v3 17 Oct 2026), "work in progress". [P]
- Method: streaming non-parametric memory with kernel-regression readout and a closed-form mixing weight.
- Numbers: average MSE -14.0% at input length 96 but only -5.7% at 720, across ten forecasters and seven datasets.
  Their analysis: periodic memory becomes redundant once the forecaster itself captures it.

**TS-Memory** — Lyu et al.; KDD 2026 (per survey); arXiv 2602.11550. [P] A kNN teacher built from retrieved
futures is distilled into a small adapter, so no retrieval at inference; under 6% overhead [S].
**MEMTS** — Yu et al.; arXiv 2602.13783 [S]. Latent prototypes that internalise domain patterns.
**Cross-RAG** (Lee et al., KDD 2026 MiLeTS workshop), **RAG4CTS** (Liang et al.; retrieval for covariate series with
Chronos-2 in predictive maintenance), **SpecReTF** (arXiv 2606.19412), **SARAF** (2606.04135), **SERAF**
(2606.14941). [S]
**Retrieval-Corrected Conformal Prediction** — Jin, Kim, Lee, Lee; CIKM 2026; arXiv 2608.10553. [P] Retrieves
similar past one-sided residuals to build asymmetric intervals, then a scalar conformal correction.

Classical ancestors [M]: analog ensembles in weather post-processing (Delle Monache et al., 2013), kNN and
similar-day methods in load forecasting, MQ-RetNN (Yang et al., 2022), ReTime (Jing et al., 2022), RATD
(retrieval-augmented diffusion, NeurIPS 2024).

### 2b. How much context, and which part

- **Chronos-2 ablation** [P+]: training for 8,192 instead of 2,048 context adds 0.004 fev-bench skill.
- **PaCTS** (below) reports zero-shot Chronos-2 on GIFT-Eval at 4,096 vs 8,192 context: MASE 0.708 vs 0.704.
- **t0 report** [P+, cross-checked]: within 5% of full-context CRPS from a 1,024-point cap and within 1% from
  4,096; at 64 points hourly series lose 42%, daily and slower lose 3.7%; truncation sometimes helps (one
  epidemic series 22% better from its last 64 points). Victoria load with temperature and a holiday flag as
  known-future covariates, MAE at 512 vs 8,192 hours of context: Chronos-2 348.9 to 324.2 (-7%), t0-beta 368.9 to
  334.9 (-9%), TabICL 463.1 to 394.2, TimesFM-2.5 476.6 to 453.7, TS-ICL 358.2 to 365.4 (worse).
- **FETS benchmark** — Obermeier, Pruckner, Haselbeck, Zeiselmair; Energy and AI 2026; arXiv 2604.22328. [P]
  54 energy datasets; covariate-informed zero-shot models best (Chronos-2 median NRMSE 0.472, TiRex-2 0.474,
  XGBoost 0.611); the abstract says performance levels off beyond a certain context length.
- **Buonanno et al.**, Electronics 15(15):3474, Aug 2026 [P+]: Chronos-2 on two buildings, context 7 to 28 days:
  CV-RMSE 18.7% to 14.6% without covariates.
- **Sikder and Pillutla** [P]: shortening history raised error for three of four open models, two by 15% (70
  configurations); leaderboards do not report how much history a model got.
- **"Retrieval Mechanisms Surpass Long-Context Scaling"** — Ahuja, Prateek, Singh, Kumar; arXiv 2605.08217. [P]
  PatchTST on ETTh1 gets 68% worse with a 3,000-step window. One dataset, a trained model; weak evidence.
- **Michael, Symeonides, Trihinas**, ADBIS 2026, arXiv 2609.25788 [P]: transformer models show context
  saturation points; xLSTM models keep calibration across horizons.
- **WhatIf-Bench appendix F** [P+, cross-checked]: on unseen covariate values, skill improves whenever the context
  holds more past events, whether because events are shorter or the context is longer.
- No public study yet of Chronos-3 or Timestral at 32,768 vs 8,192 context by lead time. The brief's observation
  (v) (long context helps increasingly at longer leads) is not contradicted and not reported anywhere I found.

### 2c. Compressing or transforming the context

**PaCTS, "Instance-Adaptive Prompts as Context"** — Xiao et al. (Huawei); arXiv 2609.34786, 28 Sep 2026. [P+]
- Method: ten latent prompt tokens generated from global and segment statistics of the *visible* context and
  prepended to a frozen model; 0.1% trainable parameters, trained on the GIFT-Eval training split.
- Numbers: Chronos-2 at 4,096 context: MASE 0.708 to 0.697 (-1.6%), CRPS 0.496 to 0.480 (-3.2%); PaCTS at 4,096
  beats zero-shot at 8,192 (0.697 vs 0.704) with half the FLOPs. Full fine-tuning in the same setting: -0.7% MASE,
  -1.8% CRPS; LoRA -0.7% / -0.6%. Out-of-distribution (TIME): -0.5%.
- Limits: the prompts summarise only what the model already sees; nothing from beyond the window.

**TATO** (Qiu et al., 2026; context transformation for frozen models) [S]. **δ-Adapter** input nudging (topic 3).
**Cisco Time Series Model** — Gou et al. (12 authors); arXiv 2511.19841, 25 Nov 2025. [P] An architectural change
that lets a TimesFM-style decoder take multiresolution input; trained on over 300 billion points, half from
observability; better on observability data, similar on GIFT-Eval, and the authors say the multiresolution
structure helps long-context prediction. A trained architecture, not an inference-time method.
**Reverso** — Fu, Li, Papaioannou, Kim; arXiv 2602.17634 [P]: small hybrid models; a snippet says the series is
downsampled by a factor k when the seasonal period exceeds the context, which helps medium and long horizons [S].
**"Towards Long-Context Time Series Foundation Models"** — Żukowska et al.; arXiv 2409.13530 [P]: compressive
memory for MOMENT. **"Memory in Deep Time-Series Models"** — Nguyen et al.; arXiv 2609.06006 [P]: survey and
taxonomy (internal memory, explicit modules, retrieval, agentic stores).

**What is missing in topic 2**
- Retrieval papers evaluate almost only on the classic long-horizon sets with MSE and short contexts (96–512).
  Reported gains shrink as the context grows (FreshCast 14% to 5.7%; MORA 21–29% to 6–8.5%, topic 3). Nobody
  shows a retrieval gain for a model that already sees 8k–32k steps, on fev-bench or GIFT-Eval, in CRPS.
- I found no method that feeds a foundation model a *mixed-resolution* context (recent steps at full resolution,
  older history aggregated) and no method that summarises history *beyond* the window into extra inputs. The
  nearest things are PaCTS (inside the window), calendar target encodings (topic 4) and Chronos-3 text statements.
- Retrieval is by shape similarity. Retrieval by *event identity* (same holiday, same regime, same covariate
  value) is absent.

---

## 3. Test-time adaptation, online correction, calibration

### 3a. Methods

**TAFAS, "Battling the Non-stationarity in Time Series Forecasting via Test-time Adaptation"** — Kim, Kim, Mok,
Yoon; AAAI 2025; arXiv 2501.04970. [P] Gated calibration modules trained at test time on partially observed
ground truth. Reported to improve Chronos on ETT sets [S].

**PETSA** — Medeiros, Sharifi-Noghabi, Oliveira, Irandoust; ICML 2025 TTA workshop; arXiv 2506.23424. [P]
Low-rank input/output calibration modules with a robust + frequency + patch-structure loss.

**ELF, "Lightweight Online Adaption for Time Series Foundation Model Forecasts"** — Lee, Toner, Singh, Joosen,
Asenov; ICML 2025; arXiv 2502.12920. [P+]
- Method: a linear forecaster in the Fourier domain refit in closed form every 200 steps (Woodbury identity),
  blended with the foundation model by fast and slow exponential weights. No gradients through the big model.
- Numbers: lower MASE in every model-dataset-horizon cell for Chronos-tiny, TTM, TimesFM, Moirai-small, VisionTS
  on the ETT/Weather/Solar/ECL/Traffic family; more than 10% on average for VisionTS; 0.38 s per update on two
  CPUs; 2,506x faster than continual fine-tuning of TTM and 5.9% better on ETT.
- Limits: old, small models; classic datasets; context 520.

**COSA** — Im et al.; ICLR 2026. [S, repository only] Context-aware output-space adapter updated on revealed
targets.
**DynaTTA** (Grover, Etemad, 2025) [S]. **FAC, "Towards Principled Test-Time Adaptation"** — Wang et al.; arXiv
2605.17250. [P+] Matured-label-only protocol; corrections parameterised in the frequency domain; gains about 3%
(ETTh1) to 6–8% (Weather) on DLinear/PatchTST-type backbones; no foundation model tested; argues that streaming
protocols such as COSA's may use labels that are not yet mature.
**FreTA** (arXiv 2612.18035) [S].

**ORCA, "Learning the Context of Errors"** — Dai et al.; NeurIPS 2026; arXiv 2606.14222. [P+]
- Method: black-box residual adapter conditioned on the input window *and* the base forecast, trained online from
  a replay buffer with matured labels only, plus a router that blends by recent error.
- Numbers: average MSE reduction 6.3% over five recent models and eight datasets (Chronos-2 -5.4%, Moirai-2
  -7.7%, TiRex -8.4%, TimesFM-2.5 -6.1%, Sundial -3.8%); improves 90% of 40 pairs; worst case +3.3%.
- Limits (as summarised from the paper): abrupt structural shifts and probabilistic metrics are not tested; the
  median of the model output is used.

**δ-Adapter, "The Forecast After the Forecast"** — Liang et al.; ICLR 2026; arXiv 2601.20280. [P] Bounded input
nudging and output residual modules plus quantile and conformal correctors; no numbers in abstract.
**TTC4TS** by the same group is in topic 7.

**EFC, "Look Back, Correct Forward"** — Yang, He, Li, Zhao, Tan; arXiv 2610.22872. [P] Transports errors of
overlapping earlier forecasts to the current one, with out-of-sample control of the correction strength.
**DRiC** — Fujimoto, Nishi; arXiv 2610.29604. [P] Recursive ridge on DCT coefficients under label delay: -14.6%
MSE over 126 conditions (ELF -13.0%), task-specific backbones only; a guard against outlier blocks is essential.

**MORA, "Correcting Time Series Forecasts with Coarse Future Signals"** — Li et al.; arXiv 2611.15413. [P+]
- Method: predicts segment-wise means of the future from history (simple extrapolation plus ridge) and corrects
  the backbone's coarse level, fitted offline on the training split.
- Numbers: foundation models at context 96: Chronos-2 -22.3% MSE, Sundial -20.8%, TimesFM-2.5 -28.8%; at context
  512: -6.3%, -6.0%, -8.5%. So the gain falls by a factor of three to four when the model gets a longer context.

**TFMAdapter** — Dange, Sarawagi; CIKM 2025; arXiv 2509.13906. [P] Instance-level covariate adapter without
fine-tuning: a Gaussian process on pseudo-forecasts, model forecasts and covariates; 24–27% over covariate-blind
base models (now superseded by native covariate support).

**DEFT, "Expert-Guided Forecast Editing"** — Le et al.; arXiv 2607.19659. [P] Edits frozen-model forecasts using
a small budget of expert evaluations; 78 datasets; no numbers in abstract.

Classical online wrappers [M]: FSNet (Pham et al., ICLR 2023), OneNet (Wen et al., NeurIPS 2023), adaptive
conformal inference (Gibbs, Candès, 2021), conformal PID control (Angelopoulos et al., 2023), online aggregation
of experts and Kalman-adapted GAMs for load (Gaillard, Goude et al.; Obst, de Vilmarest, Goude, 2021). I found no
2026 paper that wraps a current foundation model in expert aggregation or a Kalman filter and evaluates it on
fev-bench or GIFT-Eval.

### 3b. Audits of the area

**"Training on the Future: A Delay-Aware Audit of Test-Time Adaptation for Time-Series Forecasting"** — Fentazi,
Ameur, Ksentini; arXiv 2610.12232, 8 Oct 2026. [P]
- Method: leakage-free harness (the label of an H-step forecast is released only H steps later, plus delay)
  applied to TAFAS, COSA, PETSA and DynaTTA with their own checkpoints on five datasets, with two closed-form
  references (a bank of recursive-least-squares filters, an ELF-style linear corrector).
- Numbers: on ETTm1 the filter bank (56 microseconds per step) beats three of the four methods and the ELF-style
  corrector beats all four. On the other four datasets the largest significant gain of any published method over
  its frozen checkpoint is 0.5%, and on each at least one method is significantly worse than frozen. Leaky
  next-step updates inflate apparent gains by up to 110%. The backbone training recipe changes frozen online
  error by up to a factor of 25, more than any adaptation effect.

**"Severe but Harmless"** — Bishi, Okonkwo, Okunoye; IEEE BigData 2026; arXiv 2611.21562. [P] Three shift-severity
scores (including Wasserstein-1) do not predict how much frozen zero-shot models degrade across nine traffic
regime shifts (degradation 29% in the lowest-scoring regime).

**"A Survey of Post-Training in Time Series Foundation Models"** — Xie, Odonnat, Xiao, Zan, Tiomoko, Pan,
Palpanas, Oreshkin, Liu, Zhang; TMLR (11/2026); arXiv 2607.20002. [P+] Five families (parameters, context,
composition, outputs, compression). Notes that several conformal methods were built for other forecasters and
not yet tested on these models [S], calls for matched-budget comparisons of fine-tuning, adapters, calibration,
retrieval and in-context methods, and for test-time adaptation with rejection and rollback.

### 3c. Calibration
- Chronos-2 extended paper [P+]: best calibration on 23 of 24 metric-interval pairs across three benchmarks.
- Achour et al., arXiv 2507.08858 [P]: zero-shot models leave more data for conformal calibration, which matters
  when data are scarce.
- UseCast (topic 8) [P]: raw quantile forecasts break documented data laws; rounding, clipping and reconciliation
  roughly double "deployment success".
- I found no paper reporting a material CRPS gain from conformal recalibration of a current foundation model,
  consistent with the brief's observation (vi).

**What is missing in topic 3**
- Honest-delay evaluation of online correction for the 2026 generation with probabilistic scores on fev-bench or
  GIFT-Eval. Everything positive is MSE on the classic long-horizon sets.
- Any online method that is tested on abrupt shifts (ORCA says so itself).

---

## 4. Covariates, known-future information, events, text

### 4a. Native covariate support and adapters

- **fev-bench** — Shchur et al.; arXiv 2509.26468. [P+] 100 tasks, 46 with covariates. On the 42 tasks with
  dynamic covariates: Chronos-2 SQL skill 47.0 with covariates vs 40.9 without; TabPFN-TS 42.5 vs 34.1.
  Multivariate modelling adds only about 0.6 points on the 35 multivariate tasks. Confidence intervals come from a
  paired bootstrap over tasks; TiRex and TimesFM-2.5 overlap heavily.
- **t0 report** [P+, cross-checked]: same checkpoint with and without covariates: known-future covariates raise
  skill from 36.7 to 43.0 over 30 tasks, improving 19 and *worsening 11* (worst -15% on a 15-minute electricity
  series with weather); past-only covariates 32.9 to 35.6. Rossmann sales -43% quantile loss, German day-ahead
  prices -51%, M5 under 2% either way. Limitations section: "Does the model use every covariate that carries
  information? Does it ignore the ones that carry none? Answering these questions calls for benchmarks built for
  the purpose."
- **ChronosX** — Arango et al.; AISTATS 2025; arXiv 2503.12107. [P] Adapter blocks for past and future covariates.
- **UniCA** — Han et al.; ICLR 2026 (per survey); arXiv 2506.22039. [P] Covariate homogenisation plus attention fusion.
- **CoRA (covariate-aware adaptation)** — Qin et al.; arXiv 2510.12681. [S] Frozen backbone, zero-initialised
  adapter, Granger-causality embedding; MSE -3.3% to -14.2%. (A different "CoRA", a correlation-aware adapter by
  Cheng et al., is at ICLR 2026.)
- **TFMAdapter** (topic 3), **COSMIC** (topic 1), **CITRAS-FM** (section 0).
- Energy applications with covariates: Lipiecki and Weron, arXiv 2609.00089 [P] (electricity prices in three
  markets, only TabPFN models consistently beat both specialised benchmarks); Pan and Ezzat, ICML 2026 FMSD
  workshop, arXiv 2607.02623 [P] (results depend heavily on covariate support; simple ensembles of foundation and
  domain models look promising); Hertel et al., arXiv 2604.28149 [P] (SHAP for Chronos-2 and TabPFN-TS on TSO
  load; zero-shot competitive with a transformer trained on years of the operator's data).

### 4b. When can a pretrained forecaster use a covariate or an event flag?  (the question the brief stresses)

**WhatIf-Bench: Benchmarking Intervention-Aware Time Series Forecasting** — Ashok, Parmar, Goyal, Dalvi Mishra,
Li, Rish, Drouin, Yoon, Pfister (Google, Mila); arXiv 2610.26582, 19 Oct 2026; public leaderboard and code.
[P+, cross-checked]
- Method: 37,665 semi-synthetic tasks from simulators of data centres, power grids, road traffic and water
  networks. The context shows past "events" that set covariates; the forecast window contains a future event that
  either *replays* covariate values seen before or sets *novel* ones. Number of covariates, number of past events
  (1 to 64) and event length are varied.
- Numbers (wQL skill vs naive, Novel / Replay): Claude Opus 4.8 50.3 / 84.8; Gemini 3.1 Pro 42.6 / 84.3; t0-gamma
  44.5 / 77.3; TimesFM-3 41.4 / 74.8; Timestral 39.5 / 72.5; TiRex-2 28.1 / 60.4; Chronos-2 26.0 / 67.3; TS-ICL
  23.6 / 80.4; TabPFN-3.5 23.0 / 68.6; XGBoost 6.7 / 65.0; linear regression -6.7 / 49.0.
- Replay needs "as little as a single event" of history and is flat in the number of events. Novel skill rises
  steeply with the number of past events (Chronos-2 from 6% to 35%, Opus from 24% to 58%, between 1 and 64
  events) and whenever the context can hold more events. Novel skill falls as more covariates are set jointly
  (the LLMs go from 75% at one covariate to 15–19% at five; t0-gamma keeps 27%).
- Limits: semi-synthetic, simple hand-built relationships; a context with *zero* past events is not evaluated;
  LLMs need about 300 s per series and give only a median.

**"Forecasting Associations, Not Interventions: A Preregistered Causal Audit of Covariate-Aware Time Series
Foundation Models"** — Bai; arXiv 2610.31869, 22 Oct 2026. [P+, cross-checked]
- Method: exact-counterfactual grid; closed-form reference for what an in-context least-squares forecaster would
  answer; probes on embeddings; small interventional post-training.
- Numbers: Chronos-2, TiRex-2, TabPFN-TS and TimesFM-2.5 track the least-squares reference (R² 0.90–1.00).
  Proposition 2: with ridge-type regularisation the coefficient on a covariate is multiplied by v/(v + λ/L),
  where v is the covariate's (partial) variance in the context and L the context length; Chronos-2's sensitivity
  rises 0.77, 0.96, 0.99 for L = 128, 512, 2,048. Linear probes read the regime (94–96%) and the true effect (R²
  0.7–0.9) from embeddings that the forecast does not use. On two physical systems the models under-respond by
  2–5x. Post-training on 3,000 synthetic interventional series cuts the gap by up to 83%; with replay of the
  pretraining prior the forecasting cost falls from +47% to +10% MASE; a LoRA recipe gives 52–61% at +1–3%.
- Limits: linear-Gaussian theory; one author; forecasting cost measured on one benchmark. Steering the embeddings
  was not tried.
- My reading, not in the paper: for a binary flag that is on for k steps in the context, v is roughly k/L, so the
  factor becomes about k/(k + λ): the response depends on the *number of labelled event steps* the context holds,
  not on the context length as such, and is zero when the flag never fires in the context.

**"On the Encoding of Calendar Features in Covariate-Informed Time Series Foundation Models"** — Kreusel,
Beichter, Nikoltchovska, Schäfer, Mikut, Zahn, Hagenmeyer (KIT); arXiv 2610.13676, 9 Oct 2026. [P+, cross-checked]
- Method: seven encodings of hour, weekday and holiday for Chronos-2, TabPFN-TS-3, TiRex-2 and TimesFM-3 on nine
  hourly datasets (traffic, transit, TSO load, three low-voltage feeders, water, bike rental). Three conventional
  encodings carry a binary holiday flag. Four *target encodings* replace the calendar by the mean target value of
  that hour-weekday cell computed from the context, with holidays mapped to Sunday, treated as an eighth weekday,
  crossed with weekday, or given a separate profile.
- Numbers (holiday MASE, mean of nine datasets, context 8,192 hours): Chronos-2 2.23 without covariates, 1.56
  with ordinal + flag, 1.25 with the holiday-as-Sunday profile; TimesFM-3 2.12, 1.38, 1.00; TabPFN-TS-3 2.82, 1.30,
  1.16; TiRex-2 2.16, 2.08, 1.23. With context 2,048 hours: Chronos-2 2.37, 1.81, 1.52; TimesFM-3 2.30, 1.94,
  1.15. So the binary flag loses much of its value with the shorter context (TimesFM-3: -35% at 8,192, -16% at
  2,048) while the holiday-as-Sunday profile keeps it (-50% at 2,048). Non-holiday MASE moves by a few percent
  either way (Chronos-2 0.635 to 0.622 with the profile; 0.644–0.663 with conventional encodings, i.e. worse).
  Spread across encodings within one model: up to 83% on holidays, 9.9% on other days.
- Limits: hourly data only; two context lengths; contexts without any holiday are not isolated; the profile is
  computed from the context only; code promised.

**"The Impact of Covariates on Zero-Shot Building Energy Forecasting Using Chronos-2"** — Buonanno, Fabozzi,
Valenti, Graditi; Electronics 15(15):3474, 6 Aug 2026. [P+]
- Method: two office-type buildings, day-ahead, contexts of 7–28 days, weather and a day-type indicator (working
  day, weekend/holiday, site closure) as past and/or future covariates.
- Numbers: day type as past and future covariate is best at every context (28 days: CV-RMSE 14.6% to 10.4%). The
  gain sits on change-over days (7 days of context: 34.3% to 23.1%); on stable days nothing changes. Past-only day
  type does nothing or hurts at 7 days; the future value is what matters (50.5% vs 23.1%). A closure-to-work
  transition with no example in the window still improves from 86.9% to 22.2%. Weather adds nothing or hurts.
- Limits: two buildings, one site.

**"Attenuated in-context identification in time-series foundation models"** — Won; arXiv 2610.08118, 6 Oct 2026.
[P+]
- Numbers: on forced dynamical systems with exact counterfactuals, TimesFM-2.5 (XReg) and TabPFN-TS respond only
  to same-time input changes; Chronos-2 learns the dynamics in context but its predicted effect is 0.33–0.80 of
  the truth; more context helps only up to about 2,000 samples; the input must be persistently exciting in the
  context (a single sine fails). Training-free "context dither" (Gaussian noise of 0.5 output standard deviations
  added to the context target, four draws) lowers Chronos-2's what-if error on all six synthetic classes (for
  example 0.67 to 0.36). A 26-minute fine-tune restores sensitivity (0.83–0.96) but costs univariate skill
  (median MASE 0.69 to 0.89 on M4 hourly).

**"When Time Series Foundation Models Fail Under Cross-Channel Dependence"** — Choi, Jang, Lee, Kim; arXiv
2611.39397, 29 Nov 2026. [P+]
- Numbers and findings: Chronos-2 and TimesFM-3 use an event-response relation at zero lag, but the gain
  collapses at larger lags inside the history while a regression fitted on the same context keeps it. Irrelevant
  future covariate values change the forecasts of all five models tested. Feeding a model its own median forecast
  of a covariate as "known future" worsens quantile loss and coverage in every case (KDD Cup with TimesFM-3: SQL
  0.807 to 0.931, 80% coverage 71.8% to 25.5%); sampling covariate trajectories recovers part of it.

**"Investigating simple target-covariate relationships for Chronos-2 and TabPFN-TS"** — Berthelier et al.; ICLR
2026 TSALM workshop [S for venue]; arXiv 2605.12200. [P+] When the covariate fully determines the target
(identity, sums, a quadratic), TabPFN-TS becomes almost exact (normalised MSE around 0.001) while Chronos-2 keeps
a large error and in one construction gets slightly worse with covariates; Chronos-2 wins again once
autoregressive structure dominates.

**"Foundations without Fundamentals: Zero-Shot Blind Spots in Time Series FMs"** — Ghoroghchian, Zhang, Han,
Labach, Stein; arXiv 2610.02058, 1 Oct 2026. [P+] Unit tests (SimpleTimeBench). A leading-indicator covariate is
barely used: on a real river series with an upstream gauge, Chronos-2 improves 5.9% while a DLinear with about
840 parameters improves 24%. Fine-tuning Chronos-2 on the tests fixes some and degrades others.

**"Can a Time-Series Foundation Model See a Promotion Coming?"** — Kafritsas, AI Horizon Forecast, 28 Sep 2026
(blog, not reviewed). [P] Synthetic daily series with about 22–24 irregular promotions in a 736-day context:
event-window MSE falls from about 154 to 32 (TimesFM-3), 35 (t0-beta), 39 (Chronos-2), 55 (TiRex-2); Toto-2.0 is
unchanged even with a "perfect" covariate; a decoy flag is ignored by the four that work.

**"Do Time-Series Foundation Models Read Their Covariates?"** — repository ayuushmaan/tsfm-covariate-reliance
(workshop submission, no arXiv id). [P for the repository] "Swap gap": accuracy lost when a series' covariates are
replaced by another series' covariates, on 46 fev-bench covariate tasks; reliance varies widely and does not
track accuracy. Unreviewed.

**"Zero-Shot Long-Term Forecasting in Foundation Models for Non-Autonomous Dynamical Systems"** — Hemmer,
Plaswig, Durstewitz; arXiv 2611.41148. [P] Treats covariates as extra driving state variables; recovers forced
regime changes that standard models miss.

**"Time-series Foundation Models for Predictive Control: The Role of Excitation"** — Amria, Hoffmann, Bordne,
Rothenhäusler, Frison, Walnum, Gros, Bödecker; NeurIPS 2026 TS-LIMITS workshop; arXiv 2610.06447. [P] Heat-pump
control: the models recover the input-response relation only when the inference context contains enough
independent variation of the control input; fine-tuning and feature smoothing lessen but do not remove that need;
low forecast error does not guarantee correct intervention effects. No numbers in abstract.

**"Towards Reliable Zero-Shot Crowd Forecasting"** — Li, Xin, Comes, Hoogendoorn; arXiv 2607.17758. [P+] A
five-day festival held every five years, so no past occurrence exists; Chronos-2 and TimesFM-2.5 are run without
any event information (date and hour features only). An example of the zero-example case being side-stepped.

Summary of 4b. Three independent lines now say the same thing: pretrained forecasters use a covariate roughly
the way an in-context (regularised) regression would. They reproduce effects whose covariate values they have
seen labelled in the context, need many examples to extrapolate, respond in proportion to the covariate's
variation in the context, and are thrown off by covariates that are uninformative or uncertain. The brief's
observation (iv) is therefore expected, and partly published (Kreusel et al. for holiday flags at two context
lengths; WhatIf-Bench for replay vs novel). What is *not* published: the zero-example end of the curve on real
data, the reason a never-seen flag can actively hurt, and a training-free remedy that works across models.

### 4c. Text, context-aided forecasting, LLM hybrids

**Chronos-3 text steering** — Amazon Science blog, 4 Dec 2026; model card. [P]
- Method: an LLM rewrites free text into a restricted vocabulary of templated statements; a frozen text embedder
  (Qwen3-Embedding-0.6B) turns them into prefix tokens; binary event markers are placed on the time steps a
  statement refers to. Trained on synthetic series with injected spikes, level shifts and trends described by
  templates.
- Numbers (vendor): about 30% lower error on fev-text (44 tasks, 515 forecasts, seven families including planned
  events, capacity changes and irrelevant text); skill 59.1 with Opus 5.5 as translator vs 62.1 when the LLM
  revises forecasts directly, at about one fortieth of the cost. Showcases: Austrian Easter-Monday load -53% once
  the holiday *and the sizes of previous Easter-Monday dips* are stated; store opening -79%; traffic migration -92%.
- Independent check (small, one window, Tiny model; repository ashwithabathini/chronos-text-forecasting, 12 Dec
  2026 [P]): on M5 Thanksgiving with a 365-day context that already contains the previous Thanksgiving, text did
  not help (WAPE 0.337 without, 0.344 with a spike statement, 0.379 with a level-shift statement).
- Limits: no paper; fine-tuning not available; benchmark built by the vendor.

**Context is Key** — Williams, Ashok et al.; ICML 2025; arXiv 2410.18959. [P] Benchmark where text is necessary.
**"Beyond Naïve Prompting"** — Ashok et al.; TMLR; arXiv 2508.09904. [P] "Execution gap" (models explain the
effect of context correctly and then do not apply it); accuracy strategies +25–50%.
**DoubleCast, "Overcoming the Modality Gap in Context-Aided Forecasting"** — Zheng et al. (ServiceNow); arXiv
2603.12451. [P] CAF-7M semi-synthetic corpus; Chronos with text cross-attention; argues data quality, not
architecture, was the bottleneck.
**GIFT-Eval-CTX** — Liu et al. (Salesforce); arXiv 2610.17794 (v2 8 Dec 2026). [P+] 10,000 instances with
verified structured descriptions of the future ("macro" and "micro" effects). History-only models: TimesFM-3
0.780, Moirai-2 0.782, Chronos-2 0.795 MASE. Moirai-2 plus three deterministic rules that apply level range,
excursions and mean shifts: 0.608. Frontier LLMs with the effects: 0.47–0.57 (from 0.85–0.95 without). Mean
shifts are the easiest effect to exploit (MASE cut by about two thirds), seasonal changes the hardest (6–9%).
The effects are derived from the realised future, so this measures use of oracle information.
**Dr-CiK** — Tang et al.; arXiv 2605.27904. [P] When agents must find the context themselves, retrieved context
sometimes makes forecasts worse than none.
**CoCo, "TSFM Meets LLM: Context as Covariates"** — Ram, Narasimhan, Agarwal, Chinchali; arXiv 2611.05515. [P]
An LLM turns its reading of text into a numerical *forecast covariate* and a confidence covariate that are fed to
Chronos-2; the LLM is tuned with a reward for covariate usefulness; up to 12% MAE.
**LAFP, "LLM as Forecasting Planner"** — Nguyen et al.; arXiv 2607.24892. [P] Training-free tree search over
trajectories proposed by a frozen forecaster, with LLMs as policy and judge.
**ChronoSteer** — Wang et al.; arXiv 2505.10083 (v2 Sep 2026). [P] LLM converts text into revision instructions
for a frozen forecaster; +25.8% over the unimodal backbone.
**TimeWorld** — Ni, Zhang, Liu; arXiv 2610.34797. [P] Seven datasets with textual interventions; conventional
multimodal forecasters lose to history-only foundation models; simple text-prefix adaptation helps every backbone.
**CastWorld** (arXiv 2611.15262) [P], **OpenTSLM TeeMoE** (2609.40265), **TokenCast** (IJCAI 2026), **STRIDE**
(2605.08625) [S].

**What is missing in topic 4**
- A positive, general, training-free method for rare events. Existing remedies are fine-tuning on synthetic
  interventions (Bai; Won), a calendar-specific encoding (Kreusel et al.), a vendor text channel (Chronos-3),
  hand rules (GIFT-Eval-CTX), or an LLM in the loop.
- Uncertain future covariates (forecast weather, unknown plant schedule): only Choi et al., who show the harm.
- Whether target-unit "prior" covariates work beyond calendar effects, across benchmarks, has not been tested.

---

## 5. Fine-tuning and parameter-efficient adaptation

**"Foundation Models and Fine-Tuning: Toward a New Generation of Models for Time Series Forecasting"** — Laglil,
Pracca, Devijver, Gaussier; arXiv 2607.23146, 25 Jul 2026; repository MoradLaglil/tsfm-finetuning-gifteval. [P]
- Method: Chronos-2 and TTM-R3 on every GIFT-Eval configuration; zero-shot, full fine-tuning, LoRA on the full
  training split, LoRA on 20%; default hyperparameters.
- Numbers: gains mostly below 3% and at most 5–7%, larger at long horizons. Full fine-tuning of Chronos-2 is
  harmful in most settings (up to +36% error on small datasets). LoRA on the full split is the reliable option
  for Chronos-2, and helps when there are many series rather than long ones. For the small TTM, full fine-tuning
  is best.

**PaCTS baselines** [P+]: at 4,096 context on GIFT-Eval, full fine-tuning of Chronos-2 gives -0.7% MASE / -1.8%
CRPS and LoRA -0.7% / -0.6%.
**FETS** appendix [S]: LoRA on Chronos-2 helps only the hardest energy series and collapses coverage on easy
aggregated loads; 16 of 54 series improve.
**Aliullah et al.**, PESS 2026, arXiv 2610.28200 [P]: rank-16 LoRA on Moirai-1.0-Large -7.5% NMAE; Chronos-2
starts better and gains less.
**SimpleTimeBench** [P+]: fine-tuning Chronos-2 on all unit tests at once yields about 4.6%; targeted fine-tuning
fixes one family and degrades others.
**Karaouli et al., "Foundation vs. Specialized Models: Evaluating Catastrophic Forgetting in Continual Time
Series Forecasting"**; arXiv 2510.00809 (v3 Jun 2026). [P] TimesFM-2.0 and Chronos-2 forget under sequential
fine-tuning; larger models resist better; replay (DER) lets small models catch up.
**Won; Bai** (topic 4): fine-tuning for covariate response costs univariate accuracy unless the pretraining
prior is replayed.
**Toto 2.0** [P+]: a fine-tuned 2.5B model (10,000 steps on a mix including the GIFT-Eval training split) ranks
second on GIFT-Eval; the paper gives no zero-shot vs fine-tuned delta.
**TW3Cast** (topic 7): lightly fine-tuned experts admitted only if they win a tournament on a training-split
backtest.
**Kayaalp et al.** (topic 7): ensembling or selecting among small specialists is more compute-efficient than
test-time fine-tuning.
Kairos, "Toward Adaptive and Parameter-Efficient Time Series Foundation Models" (arXiv 2509.25826; marked as
NeurIPS 2026 on its arXiv page per a search snippet) [S].
Earlier method papers [S or M]: MSFT (Qiao et al., NeurIPS 2025), TRACE (Li, Zhu, Neurocomputing 2026), MixFT
(one LoRA per sub-domain), DualWeaver, AdaPTS, LoRA and FourierFT studies by Gupta et al. (2024), decision-focused
fine-tuning of Moirai (Beichter et al., Energy and AI 2025: 9.45% lower daily cost than prediction-focused).
**Chronos-3**: fine-tuning "coming soon" [P].

Reading: the published picture matches the brief's observation (ii). On a strong 2025–26 model, fine-tuning buys
a few percent, is unreliable on small data, and can cost calibration or general skill. A paper whose headline is
a fine-tuning recipe would be judged against these numbers.

---

## 6. Representations, interventions and steering

**"Exploring Representations and Interventions in Time Series Foundation Models"** — Wiliński, Goswami,
Potosnak, Żukowska, Dubrawski; ICML 2025; arXiv 2409.12915. [P] Block-like layer redundancy (pruning); concept
vectors (difference of median activations between classes of synthetic series) added to the latent state inject
a trend or a periodicity that the input does not have. Qualitative; no forecasting-accuracy use.

**"time2time: Causal Intervention in Hidden States to Simulate Rare Events in Time Series Foundation Models"**
— Sanyal, Nagpal, Kumar, Mandal, Deshpande; NeurIPS 2025 BERT2S workshop; arXiv 2509.05801. [P+]
- Method: "activation transplantation": at one layer, replace the time-averaged mean and standard deviation of the
  hidden states of the current context by those of a donor period (a market crash).
- Findings: a crash transplant makes Toto and Chronos-T5 forecast a downturn, a calm transplant suppresses one;
  stronger synthetic shocks give steeper forecasts. No error metric, no comparison with realised outcomes; it is a
  what-if tool.

**"Dissecting Chronos: Sparse Autoencoders Reveal Causal Feature Hierarchies in Time Series Foundation Models"**
— Mishra; ICLR 2026 TSALM workshop; arXiv 2603.10071. [P] TopK sparse autoencoders on six layers of
Chronos-T5-Large; all 392 single-feature ablations worsen CRPS; the most causally important features sit in the
mid-encoder and detect abrupt changes (largest single-feature effect 38.6 CRPS); the model leans more on
change detection than on periodicity; ablating the final encoder layer progressively *improves* forecasts.

**"On the Internal Semantics of Time-Series Foundation Models"** — Pandey, Neog, Jajoo; arXiv 2511.15324. [P]
Early layers encode AR(1), level shifts and trends; deeper layers dispersion and change time; probes degrade when
concepts are composed.

**"Dynamical Parameters: An Interpretability Framework for Time-Series Foundation Models"** — Yang, Dong, Han,
Srivastava; arXiv 2609.34316, 28 Sep 2026. [P] Nine frozen models, thirteen laws: 42 of 63 model-parameter cells
are linearly accessible above 0.95, yet the median forecast response to changing the parameter is 0.46 of the
reference. Editing the hidden state directly recovers the reference response. Information that is present does
not reach the forecast.

**Bai (topic 4)** [P+]: the data-generating regime and the true covariate effect are decodable from Chronos-2 and
TiRex-2 embeddings (94–96%; R² 0.7–0.9) but ignored by the forecast. No intervention tried.

**Fore et al. (topic 1)** [P+, cross-checked]: the only work I found where an inference-time edit of internals
*improves accuracy* (uniform attention in the first group-attention block; +7.2 MAE points on in-context groups).

**"A Unified Scaling Law" (topic 1)** [P]: parameter exchanges and activation interventions suggest
history-derived "rule information" is held in activations and reusable across queries.

Other sparse-autoencoder work: TSAE (Liu, Xie; arXiv 2610.04925; on a frozen PatchTST) [P]; Predictive Sparse
Autoencoders / JEPA-SAE (Zaouidi, Bouzeghoub, Chabridon; arXiv 2612.19921, 12 Dec 2026) [P]; TimeSAE (arXiv
2601.09776; appendix covers Chronos-2 and Toto), Temporal Island SAEs (2611.03420), a sparse-autoencoder study
of Chronos-2 by Divo et al. (2026), "What Does an Observability Foundation Model Know?" (2610.05577), and a
NeurIPS 2026 paper from Mila on layer-wise representation geometry and forecast decodability [all S].

**What is missing in topic 6**
- Nobody has used steering, activation edits or cached activations to *inject side information* (an event, a
  regime, a donor's response) and measured accuracy on a benchmark. The ingredients exist: information is
  decodable but unused (Bai; Yang et al.), direct edits recover the right response (Yang et al.), a first-block
  attention edit improves in-context learning (Fore et al.), and moment transplantation moves forecasts in the
  expected direction (time2time).
- All analyses are on Chronos-T5, Chronos-2, Toto or TimesFM-2.x; none on the December 2026 models.

---

## 7. Ensembling, routing, model selection, agents, test-time compute

### 7a. Multi-view and test-time compute on one model

**"A Verifier from the Past: Test-Time Compute for Time Series Foundation Models" (BGAA)** — Choudhry,
Narayanan, Mallampalli, Li, Narasimhan, Shah, Prakash, Agarwal; arXiv 2611.25171, 18 Nov 2026.
[P+, cross-checked]
- Method: build many "views" of the context (shorter look-backs, patch-phase offsets, differencing, smoothing and
  decomposition, rank-to-Gaussian transforms, recursive roll-out, jitter, cleaning), score each by rolling-origin
  backtests on the series' own history, drop every view that does worse than the untouched context, average the
  predictive distributions of the rest. Training-free, univariate.
- Numbers (MASE / probabilistic score): Chronos-2: GIFT-Eval -0.97% / -1.07%, fev-bench -5.02% / -4.32%, BOOM
  -4.39% / -3.38%. TiRex-2: -0.45 / -0.32, -1.26 / -1.59, -3.54 / -2.39. PatchTST-FM-R1: -0.49 / -0.19, -2.46 /
  -2.32, -5.91 / -4.58. Toto-2-313M: -0.69 / -0.66, -1.25 / -1.87, -1.67 / -0.89 (and it then beats the 1B and
  2.5B models of its family on BOOM). Cost 2.3x–9.5x a forward pass.
- Diagnostics: averaging all views *without* the gate worsens MASE by 5.0%; random selection of two views worsens
  CRPS by 10.7%; averaging jittered copies does nothing; "cleaning-only" views worsen MASE by 0.5%; look-back
  views alone recover about 30% of the gain. Oracle: best view per dataset configuration 1.4–4.1% CRPS; best view
  per forecast window 17–19% CRPS. The backtest's ranking correlates 0.63 with the realised ranking per
  configuration but only 0.25 per window.
- Reading: a large head-room exists in choosing the right view of the context per window, and the missing piece
  is a selection signal, not more views.

**TTC4TS, "Think Before You Forecast"** — Liang et al.; arXiv 2611.29566, 22 Nov 2026. [P+] Candidates from 11
augmentations (reflection, reversal, warping, smoothing, shifts, slope changes, spike injection), retrieval and
adapters; eight synthesizers. Learned weights: relative MSE 0.936 over six backbones and six datasets (Chronos-2
0.895, TimesFM 0.868); uniform averaging 0.965; a classifier that picks one candidate is harmful (1.228); the
oracle keeps improving with more candidates. Raw candidate spread covers only 31% at nominal 90%.

**"Diversified Scaling Inference in Time Series Foundation Models"** — Hua, Liu, Zhang, Yang; arXiv 2601.17376.
[P] Standard sampling does not scale with more samples; perturbation-diversified sampling does above a threshold.

**Chronos-3 aggregate forecasts** [P]: forecasting a sum, maximum or minimum directly cuts error by up to 30%
compared with adding up per-step forecasts (vendor figure on fev-bench).

Classical temporal-aggregation ensembles (MAPA, temporal hierarchies) [M]: I found no 2026 paper applying them
to a foundation model.

### 7b. Several models: ensembles, routers, portfolios

- **TimeCopilot** — Garza, Rosillo; arXiv 2509.00616. [P] Median ensemble of Chronos-2, TimesFM and TiRex with
  isotonic quantile repair topped GIFT-Eval in late 2025 for about 24 dollars of inference; the paper's text gives
  no delta over the best member.
- **Synapse** — Das, Goyal, Parmar, Song, Le, Miculicich, Yoon, Zhang, Palangi, Pfister; TMLR 2026. [S, via the
  survey's bibliography] Context-performance-weighted arbitration with sampling from member quantiles.
  **STRIDE** (arXiv 2605.08625) is reported to move the public Synapse ensemble from 0.699 / 0.479 to 0.625 /
  0.423 MASE / CRPS on GIFT-Eval [S].
- **Toto 2.0 "FnF" ensemble** [P+]: FFORMA-style XGBoost meta-learner over ten foundation models with twenty
  heads by frequency and horizon; first on every GIFT-Eval metric in mid-2026; delta over best member not stated.
- **TimeRouter** — Ning, Jiang, Rasul, Schneider, Nevmyvaka, Song; arXiv 2606.11625. [P] Routing head, selective
  gate, ensemble fall-back, no LLM; GIFT-Eval MASE 0.6765.
- **TW3Cast** — Thierry, Rochet; arXiv 2609.28506. [P] A routing table frozen on the training split over
  Chronos-2, TiRex and Toto, some lightly fine-tuned; mean MASE rank 19.4 vs 33.8 for the best base model alone;
  third of 130 entries in September 2026.
- **"Test-Time Efficient Pretrained Model Portfolios" (Chroma)** — Kayaalp, Turkmen, Shchur, Mercado, Ansari,
  Bohlke-Schneider, Wang; ICLR 2026; arXiv 2510.06419. [P+] Portfolios of small frequency specialists with greedy
  ensemble selection match much larger single models; simple averaging and performance-weighted averaging are
  clearly worse than greedy selection; selection is more compute-efficient than test-time fine-tuning.
- **The Complexity Router** — Soni, Guduguntla, Das; IEEE BigData 2026 workshop; arXiv 2605.24381. [P] Routing
  between a foundation model and a cheap specialist on four series features: M4 Daily MASE 1.179 vs 1.206.
- **SwiftTS** (ICLR 2026), **ZooCast** (arXiv 2509.04208), **TimeTic**, **SeqFusion**, **TSOrchestra** [S].
- **fev-bench**: the only ensemble rows I could find are a statistical ensemble (skill about 20, far below
  Chronos-2's 47.3) [P+]. I found no published ensemble of foundation models on fev-bench.
- **Pan and Ezzat** (topic 4): foundation model plus domain model ensembles help for electricity prices.

### 7c. Agentic wrappers

- **TimeRSI** — Liu, Fu, Fu, Jin, Qiang, Kamarthi, Prakash; arXiv 2610.19725. [P+] A coding agent rewrites the
  pipeline around a frozen model (transforms, calendar inputs, holiday zero-forecast rules, blends with simple
  predictors), tests each edit on backtests, and selects pipelines online. TimesFM 3.0: TIME MASE 0.640 to 0.630
  and CRPS 0.536 to 0.528; fev-bench MASE skill 37.8 to 40.6 and SQL skill 49.0 to 51.2. Non-iterative search with
  the same number of candidates is *worse* than the direct model (0.650).
- **FASE, "Self-Evolving Time-Series Forecasting Agents with Episodic Memory and Online Policy Learning"** — Wang,
  Wang, Wu, Zhang; arXiv 2609.32689. [P] 9.1% lower normalised MAE than the best single foundation model on 29
  GIFT-Eval configurations.
- **GIFT-Eval board** (16 Dec 2026 snapshot [P]): eight agentic entries at 0.62–0.64 / 0.42–0.43 ahead of
  Chronos-3 (Large) at 0.64 / 0.43; nine of the ten displayed top entries declare no reproduction code (Sikder,
  Pillutla [S for this detail]).
- **CastWorld** [P]: agents gather context poorly and their self-evaluation often fails to pick the best forecast
  version. **UseCast** [P]: see topic 8.

Reading: against the best single model of the day, published ensembles, routers and agents gain about 2–5% on
aggregate boards whose resolution is coarser than that. Plain averaging is at best mildly helpful and sometimes
harmful; the gains come from *selection* on backtests. This agrees with the brief's observation (iii).

---

## 8. Robustness to dirty context, regime changes, level shifts

**TS-Fault: Benchmarking Time Series Forecasters Against Structural Faults** — Zhao, Xu, Miao, Liu, Xue; arXiv
2606.18539, 16 Jun 2026. [P+]
- Method: four parameterised fault modes placed in the window that matters most: transient shocks (one series or
  several), "regime-transition missingness" (a switch that changes level, slope, seasonal amplitude and phase,
  with block gaps around it) and cascading sensor faults (drift, saturation, quantisation, stuck-at).
- Numbers: 21 models. Transient shocks degrade TimesFM, Chronos and Moirai by 0–8%; the two mechanism-level modes
  by 46,000–87,000% (regime transition) and 5,000–10,000% (cascading sensor faults) as reported, i.e. the
  forecasts collapse. Robustness ranks: TCN, LSTM, GRU and Naive first; Moirai 10th, Chronos 17th, TimesFM 18th of 21.
  Clean accuracy and robustness are anti-correlated (Spearman -0.54, p = 0.011).
- Limits: first-generation foundation models only; constructed faults; no mitigation tested; no stand-alone
  level-shift test.

**"In-Context Learning Under Regime Change"** — Dudley, Bi, Liu, Oymak; arXiv 2604.16988, 18 Apr 2026. [P+]
- Theory: for piecewise-linear regression with one change point, a transformer can approximate Bayesian model
  averaging over candidate change points (heads scale with the number of candidates); if the change point is
  known, a constant-size model suffices.
- Experiment with a pretrained model (TabPFN in the TabPFN-TS formulation): giving the position of the change
  point as a feature (plus direction) lowers MAE by about 25% at the forecast origins most affected, on Thai
  infectious-disease data; distance to the next central-bank meeting helps on rates (no number). Discarding the
  pre-change data is reported as sub-optimal.
- Limits: one change point, linear theory, no detection step on real data, two datasets.

**Future Internet 18(10):550** — Varverakis, Michael, Trihinas; 13 Oct 2026. [P+] Chronos-2, TimesFM-2.5, TiRex
on industrial sensors, 600-point context: random missingness up to 20% costs 1–3% RMSE; point spikes up to 5σ
0.5–2%; a contiguous 400-point gap 8–11% on average and up to 59% on one channel for TimesFM-2.5. No imputation
tested. Chronos-2 runs 3–4 points under nominal 80% coverage throughout.
**t0 report** [P+]: masking experiments on scattered points and contiguous blocks for t0-alpha, Chronos-2 and
TiRex (results in a figure; I did not extract values). **TS-ICL** [P]: strongest when the look-back is partially
observed.
**Li et al., arXiv 2607.17758** [P+]: Chronos-2 widens its intervals at the onset of a gap filled with zeros.
**BGAA** [P+]: "cleaning-only" views of the context make forecasts slightly worse on average.

**UseCast, "Are Time Series Foundation Models Ready for Real-World Deployment?"** — Piao, Chen, Matsubara,
Sakurai; arXiv 2612.07139, 4 Dec 2026. [P] 55 tasks with 2026 evaluation windows plus fev-bench and synthetic
tasks. Five quantile-only models halve seasonal-naive WQL but "succeed" (all event-threshold answers right, data
laws respected) on 15–21% of windows vs 21% for seasonal naive; rounding, clipping and reconciliation raise this
to 33–41%. WQL and deployment success disagree on a third of system pairs.

**Kaljevic, Arzola, Zhang, arXiv 2610.07232** (IEEE PES Grid Edge 2027) [P]: Chronos-2 is best for load when
future covariates are accurate and degrades as covariate forecasts get noisier; a trained TimesNet is more
robust under severe covariate noise.

Related statements: Toto 2.0 authors list regime shifts and tail behaviour as places where classical baselines
keep an advantage [P+]. ORCA does not test abrupt shifts [P+]. Shift-severity scores do not predict degradation
("Severe but Harmless") [P]. A TimesFM-2.0 example over-reads a sharp drop at the forecast origin as a regime
change (Complexity Router paper) [S]. GIFT-Eval-CTX: a mean shift that is *announced* is the easiest effect to
use; three hand rules on top of Moirai-2 cut MASE by 22% [P+]. Chronos-3 is trained with synthetic level shifts
described in text and lists "capacity changes" as a benchmark family; the one outside test found a level-shift
statement harmful for a holiday [P].

**What is missing in topic 8**
- No benchmark or method for *recurring* shifts between a small number of levels driven by a hidden discrete
  state (equipment on or off, a line open or closed), which is the pattern behind the brief's observation (vii).
  The literature treats a single permanent break or generic "distribution shift".
- No study of context curation after a shift for current models (truncate, re-level, mask, or label the regimes).
- Mechanism-level robustness of the 2026 generation is unmeasured.

---

## 9. Where reported gains are large and where they are small

| What is done | Typical reported gain | Evidence | Comment |
|---|---|---|---|
| Give a covariate-capable model an informative known-future covariate | Rossmann -43% and German prices -51% quantile loss; about +6 skill points on fev-bench covariate tasks | t0 report; fev-bench paper | 11 of 30 tasks get worse; weather often adds nothing |
| Calendar and holiday information, well encoded | holiday MASE -43% to -59% across four models; other days between -12% (TabPFN-TS-3) and +2% (TimesFM-3) | Kreusel et al. | spread between encodings up to 83% on holidays |
| Day-type flag for buildings | change-over days -33% to -38% CV-RMSE; nothing on stable days | Buonanno et al. | needs the future value |
| Sparse event flag with about 20 labelled examples in context | event-window MSE down 3–5x | Kafritsas blog | synthetic; one model ignores covariates entirely |
| Text or structured description of a future effect | about -30% (fev-text, vendor); LLMs with verified effects -30% to -45% MASE; three rules on Moirai-2 -22% | Chronos-3 blog; GIFT-Eval-CTX | oracle or vendor-built information |
| Residuals of same-domain neighbours from an external library | -20% MSE, -10% CRPS on glucose; 1–2% on web data | RACE | large only where neighbours add information |
| Fix of group attention for in-context example windows | +7.2 points of univariate MAE | Fore et al. | five sensor networks, workshop paper |
| Corrections when the model is handicapped by a short context | -21% to -29% MSE at context 96, -6% to -8.5% at 512; -14% at 96, -5.7% at 720 | MORA; FreshCast | disappears as context grows |
| Online residual correction with matured labels | -5% to -9% MSE on classic sets | ORCA; ECHO | MSE only; no abrupt shifts |
| Test-time adaptation under honest label delay | at most 0.5% on four of five datasets; often negative | delay-aware audit | leaky updates inflate gains by up to 110% |
| Fine-tuning a strong model | mostly under 3%; up to +36% error on small data | Laglil et al.; PaCTS baselines; FETS | LoRA safer than full fine-tuning for Chronos-2 |
| Backtest-gated test-time augmentation | 0.5–1% (GIFT-Eval), 1–5% (fev-bench), 2–6% (BOOM) | BGAA | ungated averaging -5%; oracle per-window choice 17–19% |
| Ensembles, routers, agents over several models | about 2–5% over the best single model | GIFT-Eval board; TimeRSI; TW3Cast | below board resolution; reproducibility poor |
| Longer context past a few thousand steps on standard tasks | under 1% | t0; Chronos-2 ablation; PaCTS table | larger for sub-hourly data and long seasonality (-7% to -9% on Victoria from 512 to 8,192 hours) |
| Multivariate modelling on fev-bench | +0.6 skill points | fev-bench paper | |
| Latent prompts summarising the visible context | -1.6% MASE, -3.2% CRPS | PaCTS | needs training on benchmark training split |
| Conformal recalibration | coverage fixed, sharpness unchanged | survey; UseCast | no CRPS evidence found |

Pattern. Gains are large where *new information* reaches the model (a future covariate, an announced event,
neighbours that know something the series does not) or where the baseline is handicapped (short context,
covariate-blind model). Gains are small where the *same* information is processed again (fine-tuning on the same
history, augmentation, averaging, online correction). The brief's observations (ii), (iii) and (vi) are the
published norm, not a local accident.

---

## 10. Direct answers to the four points of special interest

**(a) When can a pretrained forecaster use a covariate or event flag in context?**
- When the context contains labelled instances of the covariate taking the relevant values. One labelled event is
  enough to *replay* an effect; extrapolating to unseen values needs many and remains poor (WhatIf-Bench).
- In proportion to the covariate's variation inside the context: the models behave like a ridge-regularised
  in-context regression with shrinkage v/(v + λ/L) (Bai). For a rare binary flag this means the response is set by
  the number of labelled event steps, and is nil when there are none.
- More reliably for same-time effects than for lagged ones (Won; Choi et al.), and only if the future values are
  supplied (Buonanno et al.). Past-only covariates do little.
- With a strong dependence on encoding: a binary holiday flag is the weakest way to pass a holiday; a profile in
  target units is the strongest tested (Kreusel et al.).
- Not reliably when the covariate is uninformative or uncertain: irrelevant covariates still move forecasts (Choi
  et al.; t0 report), noisy covariate forecasts degrade Chronos-2 (Kaljevic et al.), and a model's own covariate
  forecast used as if known destroys calibration (Choi et al.).
- Open: the zero-example case on real data, why a never-seen flag can hurt (candidate mechanism to check: the
  covariate is standardised with context statistics, so a flag that is constant in the context becomes an extreme
  out-of-range input in the horizon; Timestral leaves binary flags unscaled, TimesFM-3 is reported to scale with
  context statistics only [S]), and a remedy.

**(b) Cheap ways to give a model rare-event history without a huge context**
1. Target-unit profile covariates (Kreusel et al.): replace the flag by "what this hour usually looks like on such
   a day", mapping the rare day to a frequent one (holiday as Sunday). Works at a quarter of the context. Computed
   from the context only in the paper; computing it from older history or from other sites is an obvious, untested
   step.
2. A text statement that names the event and the size of earlier occurrences (Chronos-3). Vendor evidence only;
   one outside test found no gain when the event was already in the context.
3. Event windows as in-context group members (Chronos-2/3 group attention), phase-aligned and with the first-block
   attention fix (Fore et al.). Shown for generic example windows, not for events.
4. Retrieved windows prepended or concatenated (RAF, RAEF), or used as contexts (Baguan-TS). Shape-based, not
   event-based.
5. Coarser sampling of old history (recommended in the Chronos-2 guide; Reverso). Loses the within-day shape of
   the event unless combined with 1 or 3.
6. Parametric memory: a small adapter distilled from a kNN teacher (TS-Memory) or latent prompts (PaCTS). Needs
   training.
7. Brute force: 32,768-step contexts (Chronos-3, Timestral). At half-hourly resolution that is about 1.9 years,
   i.e. one or two instances of each annual event, which by the shrinkage argument is still the steep part of the
   response curve.

**(c) Large, robust, training-free gains over the best single model**
- None of the general-purpose training-free wrappers reaches 10% on fev-bench or GIFT-Eval. Best documented:
  BGAA at 1–5% on fev-bench; agentic pipelines at 2–5%; ensembles similar.
- Training-free gains above 20% exist only on slices where information is added: holidays with profile
  covariates, announced effects, neighbour residuals on short physiological series, group-attention repair for
  example windows.
- The largest *measured head-room* for a training-free method is per-window selection among context views
  (17–19% CRPS in BGAA's oracle) and per-window candidate selection in TTC4TS; nobody has a selector that
  realises more than a small fraction of it.

**(d) Abrupt regime or level shifts**
- Known weak spot, not solved: mechanism-level faults collapse first-generation models (TS-Fault); online
  adapters are not tested on them (ORCA); Toto's authors concede it; severity scores do not predict the damage.
- Models do represent change: change-detection features are the most causally important in Chronos-T5
  (Mishra); level shifts are linearly decodable in early layers (Pandey et al.).
- Telling the model about the change helps a lot: change-point position as a feature -25% MAE at affected
  origins (Dudley et al.); announced mean shifts are the easiest contextual effect (GIFT-Eval-CTX); a closure
  flag gives large gains on transitions (Buonanno et al.; Chronos-2 store-closure example).
- Discarding pre-change history is reported as sub-optimal (Dudley et al.), and truncation sometimes helps a lot
  (t0: one series 22% better from its last 64 points). Nobody has a rule for when to do which.
- Nothing addresses recurring switches between a few levels with an unobserved driver.

---

## 11. Gaps: what has not been done (as far as this search shows)

1. **The zero-to-few-example regime for event covariates on real data.** WhatIf-Bench starts at one event and is
   semi-synthetic; Kreusel et al. use two context lengths; nobody isolates contexts with exactly k labelled
   occurrences, across models, with a prediction of the curve's shape.
2. **A training-free remedy for rare events that is model-agnostic and benchmarked.** Profile covariates are
   shown for calendar effects on nine hourly datasets with in-context statistics only. Event-matched in-context
   examples have not been tried. Text steering is vendor-only.
3. **History beyond the window as extra inputs.** No mixed-resolution context, no out-of-window summary
   covariates, no event memory, for any current model. (Search here was short; the Cisco model, arXiv 2511.19841
   [P], trains a multiresolution-input variant of TimesFM, which is a different thing.)
4. **Composition of in-context groups.** Which donors, how many, aligned how. One workshop paper.
5. **Uncertain or self-generated future covariates.** Only a negative result (Choi et al.) and a robustness
   benchmark (Kaljevic et al.). No method for marginalising over covariate scenarios inside a foundation model
   beyond sampling trajectories.
6. **Recurring regime switches.** No benchmark, no method.
7. **Steering for accuracy.** Interpretability papers stop at "the information is there" or at qualitative
   what-if plots.
8. **A selector that realises the per-window head-room** of context views or candidates.
9. **Honest evaluation of online correction for 2026 models** with probabilistic scores.
10. **Independent evaluation of Chronos-3's text channel**, and anything at all about adapting Chronos-3 (no
    fine-tuning yet, no paper).
11. **Matched-budget comparison** of long context vs retrieval vs covariate encoding vs LoRA for the same target
    (the survey asks for it).

---

## 12. Ideas worth testing, with reasoning

Ordered by my estimate of (size of effect on a meaningful slice) x (generality) x (not yet done). All are
hypotheses. Each has a cheap test that can end it.

### Idea A. An "event-shot" law for covariates in pretrained forecasters, and a training-free way round it
- Claim. The benefit of a known-future event flag follows the number k of labelled event steps in the context,
  roughly k/(k + λ), independently of context length; at k = 0 it is nil or negative. Long context helps event
  days only by raising k. Therefore one can replace context length by *event memory*.
- Why believe it. Bai's shrinkage proposition and the measured rise of sensitivity with L; WhatIf-Bench (replay
  from one event, extrapolation growing with the number of events and with anything that packs more events into
  the window); Kreusel et al. (from 8,192 to 2,048 hours the flag's gain halves for TimesFM-3 and shrinks for
  Chronos-2, while the Sunday-profile holds up better);
  Buonanno et al.; the brief's observations (iv) and (v).
- Remedies to compare, all training-free: (R1) profile covariates in target units built from history *outside*
  the window or from other series, tying the rare event to frequent day types; (R2) event-matched examples placed
  in the context or the group (older occurrences of the same event, with labels), using Fore et al.'s alignment
  and first-block fix where the model allows; (R3) a text statement with earlier magnitudes on Chronos-3;
  baselines: the plain flag, the best in-context encoding of Kreusel et al., the longest native context, LoRA.
- Public evidence available: the nine datasets of Kreusel et al.; fev-bench tasks with event-like covariates
  (retail promotions, closures, holidays); WhatIf-Bench (public leaderboard, 1–64 events, replay and novel);
  GIFT-Eval-CTX micro effects; fev-text.
- Expected size. On event windows 30–50% if the published holiday numbers carry over; aggregate effect small
  because events are rare, so the paper must be organised around event-conditional scores with intervals.
- Risks. Partly anticipated by Kreusel et al. (encoding), WhatIf-Bench (benchmark) and Chronos-3 (text); the
  contribution has to be the law, the zero-example end, and one remedy that works across models and benchmarks.
  With 32k contexts, sub-daily series already hold one or two past occurrences.
- Kill test (days). Chronos-2 and Chronos-3 on three of the public holiday datasets: contexts constructed to
  contain k = 0, 1, 2, 4, 8 labelled holidays; then R1 and R2 at k = 0 and at full context. Stop if R1/R2 do not
  beat the best published encoding at full context by a clear margin on holiday MASE, or if the k-curve is flat.

### Idea B. Prior forecasts as covariates ("in-context stacking")
- Claim. Any side information can be handed to a covariate-capable model as a cheap prior forecast in target
  units (seasonal profile, a boosted-tree model with calendar and weather, a physical model, another foundation
  model), provided the context carries that prior's *as-issued* past values, so the model can learn in context
  how far to trust it, per series and per regime. Static blending cannot do that.
- Why believe it. A covariate equal to the target is used almost perfectly (Berthelier et al.); profile
  covariates beat flags (Kreusel et al.); an LLM's numeric guess as a covariate gives up to 12% (CoCo); foundation
  plus domain-model combinations help for prices (Pan, Ezzat); the brief's observation that plain blending does not
  help while holiday information does.
- Why it may fail. Models over-trust covariates presented as known (Choi et al.: coverage 72% to 26% with the
  model's own covariate forecast); noisy covariates degrade Chronos-2 (Kaljevic et al.); 11 of 30 tasks get worse
  with covariates (t0). The as-issued-history condition is the untested part that could make the difference.
- Kill test. fev-bench covariate tasks: replace the raw covariates by a rolling boosted-tree forecast built from
  them and compare with raw covariates and with no covariates (reference: Chronos-2 47.0 vs 40.9). Stop if it does
  not beat raw covariates.

### Idea C. Regime-conditional forecasting for recurring level shifts
- Claim. For series that switch between a few levels, label the regimes in the context (from the series itself),
  pass the label as a covariate, forecast under each future regime scenario (which is a *replay* case, where
  current models are good), and mix the scenario forecasts with weights from a simple switching-hazard model.
  The output is a properly multi-modal predictive distribution.
- Why believe it. Replay skill 60–85% (WhatIf-Bench); closure and day-type transitions (Buonanno et al.;
  Chronos-2's store example); change-point features -25% (Dudley et al.), with the note that dropping pre-change
  data is sub-optimal; announced mean shifts are the easiest effect to exploit (GIFT-Eval-CTX); sampling covariate
  paths repairs calibration (Choi et al.); recalibration alone cannot sharpen (observation vi).
- Why it may fail. If switch times are unpredictable, only calibration and CRPS improve; the model may already
  re-level quickly once the switch is visible, leaving little to gain after the switch.
- Public evidence available: BOOM and cloud series, TS-Fault's regime-transition generator, GIFT-Eval-CTX
  mean-shift instances, store-closure tasks; then the private panel.
- Kill test. Oracle test first: give the true future regime as a covariate. Stop if the CRPS gain on shift
  windows is under 10%; if it is large with the oracle and small with a hazard model, it is a diagnostic result,
  not a method.

### Idea D. Composing the in-context group: event-matched members plus first-block attention repair
- Could be the implementation of remedy R2 in Idea A or stand alone. Evidence: Fore et al. (+5.6 from alignment,
  +7.2 from the edit, +8.2 together; naive example windows hurt on load data). Risk: one model family, workshop
  evidence, Chronos-3 internals unknown. Kill test: reproduce their PJM/European-load result, then swap random
  windows for event-matched ones.

### Idea E. A learned verifier for per-window context selection
- BGAA shows 17–19% CRPS head-room from choosing the context view per window and a selector that captures about
  1%. A panel of related series gives many more backtests per decision than one series, so cross-series
  verifiers are natural. History of meta-learned model selection says realised gains stay far below oracle;
  treat as a component, not a headline.

### Idea F. Steering as event memory (high risk)
- Store one activation-space direction or one set of layer moments per event type (from labelled occurrences in
  old history or in donors) and add it when the forecast window contains the event. Ingredients: Wiliński et al.,
  time2time, Yang et al., Bai's probes. No accuracy evidence exists; fragile across models. Worth a few days only
  because nobody has measured it.

### What I would not make the headline
Fine-tuning recipes, generic online correction, plain ensembling or routing, conformal recalibration,
shape-similarity retrieval. For each, 2026 papers already show small or delay-fragile gains on strong models
(sections 3, 5, 7, 9).

### Evaluation hygiene that reviewers will now expect
- Newest models (Chronos-3 where the method applies), with the context length stated.
- Event-conditional and aggregate scores, paired bootstrap over tasks (fev-bench protocol); a gain inside the
  leaderboard's resolution is not a result (Sikder, Pillutla).
- Matured labels only for anything online; as-issued covariates.
- Baselines: longest native context, best published encoding, native covariates, LoRA, and BGAA-style gated
  augmentation.

---

## 13. Where knowledge that stops in mid-2026 is out of date

- **Models.** Chronos-2 is no longer the reference. TimesFM-3 (Aug), t0 (Sep), Timestral (Oct), TiRex-2,
  TabPFN-TS-3, TS-ICL v2, TimeH2O and Chronos-3 (Dec) all post-date it; fev-bench skill went from 47.3 to about
  53; contexts of 15k–32k and native covariates are standard; Chronos-3 adds text steering and direct aggregate
  forecasts, and cannot yet be fine-tuned.
- **Covariate use became a research topic of its own** between May and November 2026: WhatIf-Bench, the causal
  audit, the calendar-encoding study, attenuated identification, cross-channel failures, SimpleTimeBench, the
  role of excitation, covariate-uncertainty benchmarks.
- **Context-aided forecasting matured**: CAF-7M/DoubleCast, GIFT-Eval-CTX, Dr-CiK, CastWorld, fev-text; LLMs with
  verified future effects beat every numeric model, and numeric models are now being given a text channel.
- **Test-time adaptation lost credibility** as a source of gains after the delay-aware audit; black-box
  correctors (ORCA at NeurIPS 2026, ECHO, MORA, EFC, DRiC) are the active line.
- **Test-time compute** arrived for forecasting (BGAA, TTC4TS, diversified sampling).
- **Leaderboards** are dominated by agentic pipelines and are statistically coarse (resolution study); BOOM, TIME,
  UseCast, TS-Fault and WhatIf-Bench joined GIFT-Eval and fev-bench.
- **A TMLR survey of post-training** (Nov 2026) now organises this whole sub-area and names its open problems.
- **Interpretability** moved from concept probes to sparse autoencoders and to inference-time edits that change
  accuracy (group attention).

---

## 14. Items to re-check before citing

- Everything tagged [S] or [M], in particular: TS-RAG's average gain and venue; RAEF's 11–16%; COSA's figures;
  Synapse and STRIDE numbers; TiRex-2's paper; the Chronos-2 sparse-autoencoder study by Divo et al.; the
  workshop paper on covariate "swap gaps"; whether WhatIf-Bench is a NeurIPS 2026 paper; TimeH2O's exact
  fev-bench score; TimesFM-3's covariate scaling.
- Chronos-3 and TimesFM-3 have no paper; numbers are from vendor pages. Chronos-3's release is dated 4 December
  (blog) and 6 December (repository).
- Numbers tagged [P+] without "cross-checked" were extracted by an automated reader from long pages; confirm in
  the PDF before they go into a manuscript.
- The arXiv ids of late-2026 papers have five digits after the dot and high running numbers; they were copied
  from arXiv pages, not reconstructed.

---

## 15. Sources that are not on arXiv

- Chronos-3 announcement (Amazon Science, 4 Dec 2026): https://www.amazon.science/blog/introducing-chronos-3-steering-forecasts-with-natural-language
- Chronos-3 model card: https://huggingface.co/amazon/chronos-3-base ; repository: https://github.com/amazon-science/chronos-forecasting
- Small outside test of Chronos-3 text steering: https://github.com/ashwithabathini/chronos-text-forecasting
- TimesFM-3 announcement (Google Research, 31 Aug 2026): https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/ ; repository: https://github.com/google-research/timesfm
- Timestral announcement (Mistral, 15 Oct 2026): https://mistral.ai/news/timestral/
- GIFT-Eval board mirror used for the 16 Dec 2026 snapshot: https://tsfm.ai/benchmarks/gift-eval
- Buonanno et al., Electronics 15(15):3474: https://www.mdpi.com/2079-9292/15/15/3474
- Varverakis et al., Future Internet 18(10):550: https://www.mdpi.com/1999-5903/18/10/550
- Kafritsas, "Can a Time-Series Foundation Model See a Promotion Coming?": https://aihorizonforecast.substack.com/p/can-a-time-series-foundation-model
- Covariate "swap gap" repository: https://github.com/ayuushmaan/tsfm-covariate-reliance
- Fine-tuning study repository: https://github.com/MoradLaglil/tsfm-finetuning-gifteval
- Synapse (TMLR 2026): https://openreview.net/forum?id=j3HqbsCwt1 (address taken from the survey's bibliography; page not opened)
