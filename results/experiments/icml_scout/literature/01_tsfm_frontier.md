# 01 — The time-series foundation model frontier and its benchmarks

Status as of 17 December 2026. Scout notes for the ICML 2027 main-track scoping (deadline 22 January 2027).

## How to read these notes

**Sources and verification marks.** Every item carries one of these marks.

- **[V]** verified at the primary source: arXiv abstract page or arXiv API record, Hugging Face model card, GitHub README, the publisher's own blog, the installed package source, or a leaderboard recomputed from the published result files.
- **[V-abs]** the paper exists and its metadata are verified, but numbers come from the abstract only. The full text was not read.
- **[L]** known only from leaderboard metadata (name, organisation, type flag, link). No paper or card was opened.
- **[S]** secondary source or search snippet only. Treat as unverified.

**Caveats that apply throughout.**

- Web pages were read through a fetch tool that summarises the page. Numbers taken from blog pages are as that tool extracted them. Numbers from arXiv API abstracts, locally cached model cards, package source and leaderboard files are verbatim.
- All benchmark numbers attributed to a vendor are self-reported unless marked "recomputed".
- The web-search budget ran out late in the survey. The topics most affected are named in "Limits of this survey" at the end.
- "Skill" means 1 minus the geometric mean of the error relative to seasonal naive, in percent. Higher is better. "CRPS rel." and "MASE rel." are geometric means relative to seasonal naive. Lower is better.

**Recomputed leaderboards.** Tables and scripts are in `01_tsfm_frontier_data/`:

- `fev_bench_standings_2026-12-15.csv` (72 entries, repository commit of 15 Dec 2026), script `fev_standings.py`
- `gift_eval_standings_2026-12-11.csv` (196 entries, Space commit of 11 Dec 2026), script `gift_standings.py`
- `time_standings_2026-12-16.csv` (results dataset last modified 16 Dec 2026), script `time_standings.py`

The fev-bench recomputation reproduces the published numbers to two decimals (Chronos-3 Large 53.50, Timestral-209M 50.39, t0-gamma 49.42, TimesFM-3 48.99, Chronos-2 47.28). The GIFT-Eval recomputation reproduces Timestral-209M 0.6575 / 0.4460 and TimesFM-3 0.6668 / 0.4557.

---

## 1. The five models asked about

### 1.1 Chronos-3 [V]

- **Who and when.** Amazon (the Chronos team: Abdul Fatir Ansari, Andreas Auer and 15 others named on the blog). Amazon Science blog post dated 4 December 2026, "Introducing Chronos-3: Steering forecasts with natural language". The GitHub README news entry is dated 6 December 2026. Package `chronos-forecasting` 3.0.0.
- **Paper.** None. No arXiv id exists as of 17 December 2026. The model card and README cite only Chronos (2403.07815) and Chronos-2 (2510.15821). No ablations are public.
- **Sizes and licence.** Five sizes: tiny 25M, mini 46M, small 156M, base 473M, large 1.5B. Apache-2.0. fev-bench metadata marks them commercially usable.
- **Architecture.** Encoder-only patch transformer. Input and output patch size 16. Up to 64 output patches (1,024 steps) per forward pass; longer horizons are rolled out autoregressively. Each layer has self-attention along time and group attention across related series and covariates.
- **Context.** Up to 32,768 steps (Chronos-2: 8,192).
- **Output.** Quantiles only: 103 levels from 0.001 to 0.999 (Chronos-2: 21 levels from 0.01 to 0.99), non-crossing by construction. No sample paths.
- **Aggregation head (new).** Forecasts the quantiles of the sum, maximum or minimum of the target over a set of forecast steps.
  - From the package source (`chronos3/aggregation.py`): the head takes K masks over forecast steps per forward pass and returns quantiles of mean, max and min for each mask. The steps in a mask can be any subset of the horizon (`aggregation_indices`), within one forward pass (at most 1,024 steps).
  - It starts from the aggregate of the per-step quantiles and adds a learned correction scaled by 1 − 1/k for k masked steps. The max is never below the per-step quantiles' max.
  - It aggregates over time only. There is no aggregation across series.
  - Blog claim: up to 30% lower error on fev-bench than "naïvely combining the per-step forecasts".
- **Covariates and multivariate.** Univariate, multivariate, past-only and known-future covariates, categorical covariates as strings.
- **Text steering (new).** An LLM translates free text into a restricted vocabulary of templated statements. A frozen Qwen3-Embedding-0.6B encodes them. A projection turns each into a prefix token, and binary event markers flag the affected steps. Trained on synthetic series with injected spikes, level shifts and trends and template text. Not combinable with the aggregation head.
- **Inference heuristics on by default (package source).** These change the baseline and should be reported in any comparison.
  - `cross_learning=True`: all series in a batch are forecast jointly, so a forecast depends on the other series in the batch and on the batch size.
  - `symmetric_averaging=True`: averages with the negated forecast of the negated series.
  - `context_upsampling=True`: series with at most 1,024 steps of history are upsampled four times.
  - Clip at zero for non-negative contexts; round for integer contexts.
  - Fine-tuning is not available ("coming soon").
- **Training data.** Real and synthetic. Training cutoff 15 January 2025. Every fev-bench and TIME series (train and test) was removed, matched by value. GIFT-Eval train portions of a few datasets were kept, no test portions. Listed sources: chronos_datasets, GiftEvalPretrain, BOOM, FreshRetailNet-50K, the Quito corpus.
- **Headline numbers (model card, reproduced on fev-bench and GIFT-Eval).**

| Model | fev-bench SQL skill | GIFT-Eval WQL skill | TIME WQL skill | fev-bench MASE skill |
|---|---|---|---|---|
| chronos-3-large | 53.5 | 56.9 | 48.5 | 43.0 |
| chronos-3-base | 53.1 | 56.4 | 48.4 | 42.6 |
| chronos-3-small | 52.6 | 55.9 | 48.1 | 41.9 |
| chronos-3-mini | 51.2 | 54.9 | 47.2 | 40.3 |
| chronos-3-tiny | 49.9 | 53.8 | 46.3 | 38.8 |
| chronos-2 | 47.3 | 51.5 | 44.4 | 35.5 |

- **fev-text (blog).** Text lowers error by about 30% on average. Examples: Easter Monday load −53%, store soft opening −79%, cloud migration −92%. Skill: Chronos-3 with Opus 5.5 as translator 59.1; Opus 5.5 revising a forecast 62.1; Opus 5.5 forecasting directly 61.7. Chronos-3 is about 12 times faster and about 98% cheaper than the LLM revision route.
- **Stated limitations.** None are stated. Implied: no fine-tuning yet, no sample paths, text training is synthetic and templated, a frontier LLM alone is 2 to 3 points better on fev-text.

### 1.2 Timestral [V]

- **Who and when.** Mistral AI. Blog post 15 October 2026. Technical report arXiv 2610.37585, "Timestral", 27 October 2026, about 356 authors (first listed: Adrien Petralia).
- **Sizes and licence.** 5M, 28M, 123M, 209M parameters. "Modified MIT" licence. fev-bench metadata marks it not commercially usable.
- **Architecture.** Patch transformer, patch size 32. The 209M model has 24 layers at width 768, with three time-attention blocks to one time-and-variate block (cached config).
- **Decoupled Horizon Forecasting.** Prediction tokens are separate from the causally encoded context, so no context is masked and each observed value is both target and context.
- **Context and horizon.** Context up to 32,768 steps. Up to 1,024 steps per forward pass; longer horizons block by block with each block's median fed back.
- **Output.** 21 quantiles from 0.01 to 0.99. No sample paths.
- **Covariates and multivariate.** Multivariate targets, past-only and known-future covariates, categorical covariates. Information flows only from covariates to targets.
- **Training.** Pre-training only on synthetic data at context 8,192, then a shorter post-training stage on real plus synthetic data at context 32,768. Real sources and mixture shares are not disclosed.
- **Headline numbers (self-reported, reproduced on fev-bench and GIFT-Eval).** Timestral-209M: GIFT-Eval MASE 0.6575, CRPS 0.4460; TIME MASE 0.6262, CRPS 0.5223; fev-bench SQL skill 50.39, MASE skill 39.49. The 28M model beats Chronos-2 (about four times larger) on GIFT-Eval and TIME. CPU inference: 17 ms (5M) to 113 ms (209M) for one day ahead from three weeks of 15-minute data.
- **What the report does not contain.** No ablations of context length, synthetic versus real data, or covariates. No calibration analysis. No accuracy by horizon. No limitations section.
- **Standing today.** First on all three benchmarks at release. Since overtaken by Chronos-3 and others (section 3).

### 1.3 T0 [V]

- **Who and when.** The Forecasting Company. arXiv 2609.24559, "t_0: A Time-Series Foundation Model for Forecasting with Context", 21 September 2026. Authors: Lucas Meyer, Claudio Sole, Huikan Xiang, Nicolas Li, Lucas Franceschino, Arnau Quera-Bofarull, Maarten P. Scholl, Joachim Fainberg, Geoffrey Négiar. 39 pages.
- **Family.** t0-alpha (102M) and t0-beta (256M) are in the paper. t0-gamma (about 256M) is the third iteration, described only on its Hugging Face card. It appeared between 21 September and 15 October 2026 (it is already in Mistral's comparison of 15 October).
- **Licence.** Apache-2.0. Also offered as a managed API (Retrocast).
- **Architecture.** Decoder-style patch transformer, patch size 32, 24 layers at width 1,024, two time-attention layers to one group-attention layer. Causal mean and standard deviation scaler with an arcsinh transform.
- **Output.** 21 quantiles (0.01, 0.05 to 0.95 in steps of 0.05, 0.99). Levels in between are interpolated; beyond them, exponential tails. No sample paths. Up to 1,024 steps in one pass, then autoregressive rollout.
- **Context.** No maximum stated on the card.
- **Covariates and multivariate.** Past covariates (forecast jointly with the target), known-future covariates, grouped variates through `group_ids`. `group_ids` cannot be combined with `future_covariates`.
- **Training data.** Curated public data plus synthetic generator families built to contain covariate-to-target dependence. Not disclosed in detail.
- **Headline numbers.**
  - t0-gamma (card): GIFT-Eval CRPS 0.4503, MASE 0.6580; fev-bench skill 49.40; TIME CRPS 0.5340, MASE 0.6370.
  - t0-gamma (recomputed): GIFT-Eval 0.4520 / 0.6608; fev-bench 49.42.
  - Paper: t0-beta GIFT-Eval CRPS 0.4738, fev-bench 46.7. Known-future covariates add 6.3 skill points for t0-alpha across 30 tasks. On 29 months of ERCOT hourly prices an independent evaluation reports 38% lower MAE than a lagged-price baseline.
- **Stated limitations.** The card recommends local backtests by frequency, horizon, history length and covariate availability. No specific failure modes are listed. The paper analyses calibration, rollout strategy on long horizons and missing data (not read in full).

### 1.4 EpICL [V] — a tabular model, not a time-series model

- **Who and when.** arXiv 2612.04473, "EpICL: Epistemic Tabular Foundation Models for Full Bayesian Inference", 2 December 2026. Sacha Braun, Michael I. Jordan, Francis Bach, David Holzmüller (INRIA, ENS, UC Berkeley, NVIDIA). Preprint. Code and weights at github.com/ElSacho/EpICL (licence not checked).
- **What it is.** A tabular foundation model that outputs an approximate posterior over the conditional law, not only its posterior mean. It therefore gives a joint law over several queries and splits uncertainty into an epistemic and an aleatoric part.
- **Method.** A warped Student-t process head conditioned exactly on the context labels. EpICL-Lat mixes such processes through a latent variable. Copula coupling transfers EpICL's dependence to the marginals of any other tabular foundation model without retraining either.
- **Headline numbers.** On BeyondArena its models hold the five highest Elo scores in joint likelihood and beat Kumo Tabular-L on up to 36 of 38 datasets. Batch active learning needs a median of 20 to 30% fewer labels. Group treatment-effect intervals are half as wide at the same coverage. Bayes-risk error is below 8% from 200 context rows.
- **Stated limitations.** The approach rests on Bayesian assumptions that real data may violate, so it is evaluated in a frequentist way.
- **Relevance.** It is the only released in-context model of dependence across queries. There is no time-series equivalent (section 7, gap 3).

### 1.5 PathFM [V]

- **Who and when.** arXiv 2610.22358, "PathFM: Fast Generative Forecasting of Multivariate Trajectories", 15 October 2026, revised 27 November 2026. Jiachen Yao, Xiyuan Zhang, Annan Yu, Boran Han, Abdul Fatir Ansari, Shuai Zhang, Michael Bohlke-Schneider, Bernie Wang (Caltech and AWS). Code and weights at github.com/autogluon/PathFM and Hugging Face `autogluon/pathfm-300m`. fev-bench metadata marks it not commercially usable.
- **What it is.** A generative model that samples whole future paths. It is the one frontier model that does not stop at per-step quantiles.
- **Method.**
  - Flow matching from Gaussian noise to the transformed future, on a T5-style backbone with temporal and cross-channel attention.
  - Reuses Chronos-2's input embeddings; transformer weights are trained from scratch. It is not built on Chronos-3.
  - The first blocks run without the noise, so the history cache is shared across sampled paths.
  - Parallel Decoding Distillation brings sampling down to one or two network evaluations. A fair-CRPS calibration loss over eight paths is trained through the one-step sampler.
- **Sizes and limits.** 126M and 300M parameters. Patch size 16. Trained with contexts up to 8,192 and horizons up to 480. Known-future covariates and joint multivariate paths are supported. No text.
- **fps-bench (introduced here).** 94 fev-bench tasks scored with the energy score, a differenced energy score, the variogram score, and the CRPS of the horizon total, maximum and first-passage time. Quantile-only models get paths by independent, comonotone, or history-based AR(1) Gaussian-copula completion (Baron et al., 2510.02224).
- **Headline numbers (paper table 6).**

| Model | fev skill | fps skill | GIFT CRPS | TIME CRPS |
|---|---|---|---|---|
| PathFM-300M | 0.4735 | 0.5458 | 0.4831 | 0.5525 |
| PathFM-126M | 0.4640 | 0.5386 | 0.4881 | 0.5534 |
| TimesFM-3 | 0.4900 | 0.5446 | — | 0.5363 |
| Chronos-2 | 0.4728 | 0.5274 | 0.4854 | 0.5563 |
| Toto-2.0-2.5B | 0.4442 | 0.4984 | 0.4759 | 0.5394 |
| TiRex-2 | 0.4550 | 0.4631 | 0.4781 | — |
| Sundial | 0.3342 | 0.4009 | 0.5590 | 0.6634 |

- **Reading.** PathFM's lead in path score over a quantile model with a copula on top (TimesFM-3) is 0.5458 against 0.5446, which the authors call not statistically significant. On fev-bench today PathFM-300M has SQL skill 47.35, rank 33 of 72.
- **Stated limitations.** No text conditioning. On chaotic systems the invariant distribution is not recovered.
- **Already challenged.** AskTwice (2612.23306, 14 December 2026) reports that a training-free adapter on TimesFM-3 beats PathFM-300M on fps-bench.

---

## 2. Model catalogue, 2025 and 2026

One line each on what is new. Ordered by organisation. Scores are in section 3.

### Amazon

- **Chronos-Bolt** (November 2024, no paper) [V]. Patch-based direct multi-step quantile forecaster; up to 250 times faster than Chronos. Now the leakage-imputation reference on fev-bench.
- **Chronos-2** (2510.15821, 17 October 2025; extended version 2610.41956, 30 October 2026, 25 authors) [V]. Encoder-only, 120M, group attention for in-context learning across series and covariates, context 8,192, 21 quantiles. The extended version adds science case studies (epidemiology, macroeconomics, carbon flux, hydrology, hierarchical forecasting), ablations and a calibration analysis.
- **Chronos-2-Synth** [L]. Chronos-2 trained on synthetic data only. GIFT-Eval CRPS 0.4958.
- **Chronos-3** (blog, 4 December 2026) [V]. Section 1.1.
- **PathFM** (2610.22358) [V]. Section 1.5.
- **RECAST** (2612.09949, 6 December 2026) [V]. An LLM directly revises a foundation-model forecast given text. State of the art on Context is Key, WhatIfTSF and MMTS without task training.
- **COSMIC** (2506.03128) and **ChronosX** (2503.12107, AISTATS 2025) [V]. Earlier covariate routes: in-context covariates through augmentation, and adapters.

### Google

- **TimesFM 2.0** (500M, context 2,048) and **TimesFM 2.5** (15 September 2025; 200M; context 16k; optional 30M quantile head up to horizon 1,000; covariates through XReg since 29 October 2025; Apache-2.0) [V].
- **TimesFM 3.0** (blog 31 August 2026, Ayush Jain and Rajat Sen; no new paper) [V].
  - 330M parameters. Decoder-only, patch 32, causal temporal attention alternating with full variate attention. Non-autoregressive decoding through contiguous patch masking.
  - Native multivariate, past-only and past-and-future covariates. Nine quantiles (0.1 to 0.9). Context truncated at 15,360 steps.
  - Pre-trained on more than a trillion time points, real and synthetic. GiftEvalPretrain datasets overlapping fev-bench are excluded.
  - **Weights are under the TimesFM Non-Commercial License v1.0.** Code is Apache-2.0. Commercial use only through BigQuery ML.
  - Claimed first on fev-bench, TIME and GIFT-Eval among pretrained models at release.
- **TimesFM-ICF** (2410.24087, ICML 2025) [V]. In-context fine-tuning with related series as examples.
- **STRIDE** (2605.08625; Google Cloud AI Research) [V]. Injects distilled LLM reasoning into the embedding space of a foundation model. GIFT-Eval 0.674 MASE, 0.454 CRPS on Chronos-2.
- **Synapse** (2511.05460) [V]. Arbitration among foundation models. STRIDE with Synapse is fifth on GIFT-Eval (CRPS 0.4233).
- **WhatIf-Bench** (2610.26582) [V]. Section 3.5.

### Salesforce

- **Moirai 2.0** (2511.11698, November 2025) [V]. Decoder-only, quantile loss, smaller and faster than Moirai 1. GIFT-Eval CRPS 0.5164; fev-bench 39.3 with 28% of tasks flagged as seen in training. No Moirai 3 was found.
- **MoiraiAgent** [V via 2610.17794]. An LLM with Moirai-2 or TimesFM-3 and code execution.
- **GIFT-Eval-CTX** (2610.17794) [V]. Section 3.5.
- **DARL** (2612.03928, 2 December 2026) [V]. Post-trains quantile models on downstream decision cost. Section 4.

### Datadog

- **Toto 1.0** (2505.14766, May 2025) [V]. Decoder-only, Student-t mixture head, samples paths; introduced the BOOM observability benchmark.
- **Toto 2.0** (2605.20119, 19 May 2026, "Time Series Forecasting Enters the Scaling Era") [V].
  - Five sizes: 4M, 22M, 313M, 1B, 2.5B. Apache-2.0. One training recipe scales from 4M to 2.5B.
  - Alternating time and variate attention. Output is now nine quantiles; sampling was dropped.
  - **No covariates and no fine-tuning yet** ("planned").
  - First on BOOM. On fev-bench the 2.5B model has skill 44.4 and falls to 38.5 on tasks with known-future covariates.

### NXAI

- **TiRex** (2505.23719, NeurIPS 2025) [V]. xLSTM, 35M, univariate, strong at long horizons.
- **TiRex-2** (2607.01204, 1 July 2026; **NeurIPS 2026 oral**) [V].
  - Recurrent xLSTM with an asymmetric group-attention variate mixer and a bidirectional time mixer. Multivariate, past and known-future covariates.
  - Constant cost per new patch in streaming.
  - 38.4M active parameters univariate, plus 44.1M for multivariate. Context 2,048 and nine quantiles (cached config). Apache-2.0.
  - Variants that exclude GIFT-Eval or fev-bench data from pre-training.
  - fev-bench skill 45.5; Chronos-2 stays ahead there with 2.2 times the active parameters.
- **"Time Series Foundation Models on the Edge"** (2611.30404) and **"The Unused Input"** (2611.14357) [V]. Streaming state reuse, and the recurrent initial state as a conditioning interface.

### Mistral AI, The Forecasting Company, H2O.ai, Prior Labs, EDF

- **Timestral** (2610.37585) [V]. Section 1.2.
- **t0** (2609.24559) [V]. Section 1.3.
- **TimeH2O** (2612.13597, 8 December 2026; H2O.ai) [V-abs]. A prior-data fitted network trained on real series plus synthetic series from a prior over temporal causal models. A decoder predicts contiguous withheld spans. A separately trained adapter handles known-future covariates. fev-bench skill 50.83 (first on the official board in October 2026); a synthetic-only variant reaches 49.79. GIFT-Eval 0.654 MASE, 0.441 CRPS.
- **TabPFN-TS** (2501.02945; retitled "From Tables to Time: Extending TabPFN-v2 to Time Series Forecasting", v5 November 2026) [V]. Tabular regression on calendar and running-index features.
- **TabPFN-3** (2605.13986, 13 May 2026; 41 authors) [V-abs]. Its specialised checkpoint **TabPFN-TS-3** "ranks 2nd on fev-bench" at release; today fev-bench skill 43.2 and by far the slowest entry (about 235 s per 100 series). fev-bench metadata marks it not commercially usable.
- **TS-ICL** and **TS-ICL v2** (2612.13610, 8 December 2026; EDF) [V-abs]. A 39M time-indexed in-context encoder-regressor trained on a synthetic prior with a causal covariate generator. Forecasting, imputation and classification from one model.
- **TempoPFN** (2510.25502; Freiburg) [V]. Linear RNN trained on synthetic data only.
- **GRAIN** (2612.05032, 3 December 2026; Monash) [V-abs]. A specialist prior-data fitted network for yearly series that beats generalist models on the yearly subset of GIFT-Eval. Frames a "price of generality".

### IBM

- **TTM r2 and r3** (2401.03955, NeurIPS 2024) [V] / [L]. Tiny mixers. TTM-R3 GIFT-Eval CRPS 0.52.
- **FlowState** (2508.05287; **ICML 2026**) [V]. State-space encoder with a functional-basis decoder; invariant to sampling rate; 9M parameters.
- **Granite-PatchTST-FM r1 and r2** (IBM and Rensselaer) [L]. GIFT-Eval CRPS 0.467.

### Tsinghua, ByteDance, Alibaba, Ant, Huawei and other groups in China

- **Sundial** (2502.00816, ICML 2025) [V]. Generative flow-matching head on continuous tokens; native samples. Now far behind (fev-bench 33.4).
- **Timer-XL** (2410.04803, ICLR 2025) and **Time-MoE** (2409.16040, ICLR 2025) [V]. Long-context decoder-only and mixture-of-experts models. Both far behind today.
- **Timer-S1** (2603.04791, March 2026) [V-abs]. 8.3B parameters in a mixture of experts (0.75B active per token), context 11.5K, serial-token prediction, a corpus of a trillion points. GIFT-Eval CRPS 0.4853 today.
- **Timer-M1** (2610.11734, 8 October 2026) [V-abs]. Multivariate model pre-trained on synthesised "primitives" with target, past-only and known-future roles. Claims first on fev-bench and TIME. Not on the fev-bench results list as of 15 December.
- **Aurora-X** (2609.31038) [V-abs]. Billion-scale model with a curriculum from channel-independent to cross-variable training, covariates, and variable-resolution tokens that allow longer histories under a fixed token budget.
- **YingLong** (2506.11029; Alibaba) [V]. Delayed chain-of-thought output scaling.
- **Lingjiang 2.0** (Alibaba Cloud; closed API) [L]. GIFT-Eval CRPS 0.4565; fev-bench 47.0.
- **Falcon-2.0 and ORBIT** (2608.13262), **Falcon-X** (2605.27286) (Ant International) [V-abs]. A training regime that controls dataset exposure, context and horizon; and latent prototype attention for heterogeneous variates.
- **Xihe** (Ant) [L]. GIFT-Eval CRPS 0.488.
- **QiYao-M** (2609.34842) and **QiYao-I** (2610.06936) (ECNU and Huawei) [V-abs]. A multimodal model with a retrieval enhancer for exogenous modalities, and a model for irregular multivariate series.
- **Tabby** (2609.13956; Huawei Noah's Ark) [V-abs]. A fully open pre-training recipe; 145M encoder, context 8,192.
- **Tafsut** (2611.38847; Huawei) [V-abs]. A synthetic-only univariate backbone with a separate covariate adapter on a quantile interface. Claims first among fully synthetic models on GIFT-Eval and fev-bench.
- **Kairos** (2509.25826; **NeurIPS 2026**) [V]. Adaptive patching.
- **Zeus** (2607.01918; **ICML 2026**) [V-abs]. Tuning-free across five tasks.
- **HART** (2610.12883) [V-abs]. Attention alternated with RWKV to stop long-horizon decay in recurrent non-autoregressive decoding.

### Other organisations

- **Reverso** (2602.17634; MIT) [V-abs]. Hybrid long convolution and linear-RNN models more than 100 times smaller than transformers at similar accuracy. Listed for ICML 2026 according to a search result for the conference site [S].
- **ci-proto** (2611.16934, 12 November 2026; Continuous Intelligence) [V-abs]. Built on Mamba-3 linear recurrences; inference cost linear in length; covariates; five variants. fev-bench skill 51.5.
- **EXAONE-Forecast** (LG AI Research; press release 7 August 2026) [S] / [L]. Related technical reports: EXAONE Demand 1.0 (2609.30880) and EXAONE Finance 1.0 (2609.04239) [V-abs]. Its agent entry leads GIFT-Eval.
- **Morpheus-2.0** (2610.24321; JP Morgan) [V-abs]. Encoder-only dual-axis attention on one variable-time grid; forecast length sampled in training; a multiscale variant.
- **iAmTime** (2603.22586; Walmart) [V]. Instruction-conditioned in-context tasks.
- **CITRAS-FM** (2606.10798; Hitachi) [V-abs]. 7M parameters with covariates and real-time CPU inference.
- **Simons** (Abel AI Lab), **ChakraTS** (YHat Labs; closed API), **PDM** (Flashmind; closed API), **TSFM-1** (Predict.ai by CelMind), **Zitra**, **D-wabi** (RabbitHawk) [L]. High on the boards; no paper was verified.
- **Kumo-Forecast** (NVIDIA; announced 21 October 2026) [S]. A frozen MOMENT-1-large encoder with a trained head and optional retrieval. Separate from Kumo Tabular.
- **Saturn** (2612.23735, 15 December 2026) [V-abs]. Synthetic-only latent-prediction model for physical systems. Finds that large forecasters do not learn better physical state representations with scale.
- **EventFM** (2612.08454, 5 December 2026; Amazon authors) [V-abs]. Zero-shot marked temporal point processes: which event happens next and when.
- **VOLT** (2612.10678, 7 December 2026; Tsinghua) [V-abs]. A covariate-informed model for power systems. Claims 32.6% lower RMSE on load than the second-best foundation model.
- **Fit2Mix** (2612.04974) and **Fracast-0** (2609.32209) [V-abs]. Zero-shot forecasting with 2.4K and 85K shared parameters.

### Systems that wrap models

- **TimeRSI** (2610.19725; Georgia Tech and SamayLabs) [V-abs]. A coding agent revises the input and output pipeline around a frozen model using errors on historical windows, and a selector picks pipelines at deployment. fev-bench skill 51.8. Flagged as not zero-shot.
- **TS-Evolve, RegLab-AH, LLG, Taichu agents, PSK** [L]. High on GIFT-Eval. Most publish no replication code.
- **TimeCopilot, TSOrchestra, TimeRouter (2606.11625), TW3Cast (2609.28506), QUAL (2610.41100)** [V-abs or L]. Routers and ensembles.

---

## 3. Benchmark standings

### 3.1 fev-bench (2509.26468; NeurIPS 2026 Evaluations and Datasets track) [V, recomputed]

100 tasks. Recomputed from the results in github.com/autogluon/fev at the commit of 15 December 2026. 72 entries. Baseline is seasonal naive. Win rate is over all 72 entries.

| Rank | Entry | Organisation | Kind | SQL skill | Win rate | MASE skill |
|---|---|---|---|---|---|---|
| 1 | Chronos-3 (Large) | Amazon | open weights | 53.50 | 92.0 | 43.03 |
| 2 | Chronos-3 (Base) | Amazon | open weights | 53.13 | 89.9 | 42.64 |
| 3 | Chronos-3 (Small) | Amazon | open weights | 52.56 | 86.9 | 41.94 |
| 4 | TimeRSI-1.5 | Georgia Tech, SamayLabs | agentic, not zero-shot | 51.82 | 81.3 | 41.44 |
| 5 | D-wabi | RabbitHawk | system, not zero-shot | 51.59 | 82.7 | 39.91 |
| 6 | ci-proto | Continuous Intelligence | open weights | 51.51 | 76.6 | 40.80 |
| 7 | ChakraTS | YHat Labs | closed API | 51.45 | 84.2 | 40.68 |
| 8 | TSFM-1-224M | Predict.ai (CelMind) | pretrained | 51.37 | 76.9 | 40.88 |
| 9 | TimeRSI 1.0 | Georgia Tech, SamayLabs | agentic | 51.24 | 72.2 | 40.58 |
| 10 | Chronos-3 (Mini) | Amazon | open weights | 51.17 | 79.1 | 40.27 |
| 12 | TimeH2O-v1 | H2O.ai | pretrained | 50.83 | 77.2 | 39.95 |
| 14 | Zitra-Titan-3.5 | Zitra | system | 50.54 | 76.9 | 39.54 |
| 15 | Timestral-209M | Mistral AI | open weights | 50.39 | 73.7 | 39.49 |
| 16 | PDM-Nano | Flashmind | closed API | 50.33 | 72.2 | 39.21 |
| 19 | Chronos-3 (Tiny), 25M | Amazon | open weights | 49.95 | 70.0 | 38.84 |
| 22 | t0-gamma | The Forecasting Company | open weights | 49.42 | 68.2 | 37.99 |
| 25 | TimesFM-3 | Google | open, non-commercial | 48.99 | 62.3 | 37.82 |
| 33 | PathFM-300M | Caltech, AWS | open, non-commercial | 47.35 | 48.9 | 36.00 |
| 34 | Chronos-2 | Amazon | open weights | 47.28 | 51.7 | 35.50 |
| 40 | TiRex-2 | NXAI | open weights | 45.50 | 47.2 | 33.74 |
| 44 | Toto-2.0-2.5B | Datadog | open weights | 44.42 | 51.3 | 32.54 |
| 46 | TabPFN-TS-3 | Prior Labs | open, non-commercial | 43.15 | 36.9 | 30.56 |
| 50 | TimesFM-2.5 | Google | open weights | 42.20 | 38.0 | 30.20 |
| 56 | Moirai-2.0 | Salesforce | open, non-commercial | 39.31 | 28.3 | 27.22 |
| 57 | Chronos-Bolt | Amazon | open weights | 38.89 | 27.7 | 26.52 |
| 58 | Sundial-Base | Tsinghua | open weights | 33.42 | 18.4 | 24.75 |
| 59 | TFT (trained per task) | — | task-specific | 32.18 | 21.5 | 20.48 |
| 62 | CatBoost | — | task-specific | 23.00 | 12.9 | 23.69 |
| 63 | AutoARIMA | — | statistical | 21.30 | 15.8 | 11.63 |
| 65 | Statistical ensemble | — | statistical | 20.66 | 18.9 | 16.44 |
| 69 | Seasonal naive | — | statistical | 0.00 | 7.1 | 0.00 |

**How saturated is fev-bench?**

- The leader beats seasonal naive on all 100 tasks. Its relative error has median 0.53 (range 0.04 to 0.89).
- The leader beats the best trained-per-task deep model (TFT, 32.2) by 21 skill points and the best statistical entry by 32.
- Leader against the next family: pairwise skill of Chronos-3 Large over TimeRSI-1.5 is 3.5% (bootstrap 95% interval 1.7 to 5.2), over ci-proto 4.1% (2.0 to 6.0), over Timestral-209M about 6%.
- Ranks 4 to 10 cannot be told apart. Every pairwise interval computed among them includes zero (for example TimeRSI-1.5 over ChakraTS 0.8%, interval −0.7 to 2.8). From rank 11 down the gap to rank 4 becomes detectable, at 1.5 to 2.6%.
- Model selection has almost no headroom. An oracle that picks the best of all 72 entries per task reaches 55.3 against the leader's 53.5.
- The leader is best outright on 29 of 100 tasks and loses to Chronos-2 on 6.
- The gain from Chronos-2 to Chronos-3 Large is 6.2 skill points, a 12% lower geometric-mean error.

**Where the differences are (recomputed by task subset).**

| Subset | Chronos-3 Large | TimeRSI-1.5 | Timestral-209M | t0-gamma | TimesFM-3 | Chronos-2 | Toto-2.0-2.5B | TimesFM-2.5 |
|---|---|---|---|---|---|---|---|---|
| All (100) | 53.5 | 51.8 | 50.4 | 49.4 | 49.0 | 47.3 | 44.4 | 42.2 |
| Known-future covariates (30) | 57.8 | 55.0 | 53.1 | 50.7 | 50.9 | 48.8 | 38.5 | 37.4 |
| Past-only covariates (12) | 49.2 | 46.7 | 44.4 | 45.5 | 43.9 | 42.4 | 39.5 | 37.4 |
| No covariates (58) | 52.0 | 51.2 | 50.1 | 49.5 | 49.0 | 47.5 | 48.2 | 45.5 |
| Multivariate target (35) | 60.2 | 58.7 | 58.3 | 56.9 | 56.7 | 55.0 | 56.2 | 52.8 |
| Univariate, no covariates (32) | 41.5 | 41.1 | 38.8 | 40.0 | 38.5 | 37.0 | 35.6 | 34.9 |

- The spread between models comes mostly from tasks with known-future covariates: 19 points between Chronos-3 Large and Toto 2.0 there, against 4 on tasks without covariates.
- On plain univariate tasks the top nine entries sit within 3 points (38.5 to 41.5). This part of the benchmark is saturated.

### 3.2 GIFT-Eval (2410.10393) [V, recomputed]

97 configurations. Recomputed from the Space repository at the commit of 11 December 2026. 196 entries: 51 agentic, 64 zero-shot, 53 pretrained, 14 deep learning, 7 fine-tuned, 7 statistical.

**Top ten overall, by CRPS relative to seasonal naive.**

| Rank | Entry | Organisation | Type | CRPS rel. | MASE rel. | Code |
|---|---|---|---|---|---|---|
| 1 | EXAONE-Forecast-Agent | LG AI Research | agentic | 0.4185 | 0.6099 | no |
| 2 | TS-Evolve-v2 | Longshine BG-AI | agentic | 0.4186 | 0.6189 | no |
| 3 | RegLab-AH-3 | RegLab | agentic | 0.4222 | 0.6195 | no |
| 4 | TurkForecast Chronos-2 LoRA v1 | TurkForecast | fine-tuned | 0.4230 | 0.6582 | yes |
| 5 | STRIDE with Synapse | Google Cloud AI Research | agentic | 0.4233 | 0.6254 | no |
| 6 | LLG | BST | agentic | 0.4252 | 0.6275 | no |
| 7 | Taichu agent v2 | zidongtaichu | agentic | 0.4278 | 0.6288 | no |
| 8 | TS-Evolve-v1 | zyx research | agentic | 0.4279 | 0.6299 | no |
| 9 | **Chronos-3 (Large)** | Amazon | pretrained | 0.4299 | 0.6372 | yes |
| 10 | PSK-Base | Dartmouth | agentic | 0.4311 | 0.6341 | no |

**Best single models (no agent, no test leakage flagged).**

| Entry | CRPS rel. | MASE rel. |
|---|---|---|
| Chronos-3 (Large) | 0.4299 | 0.6372 |
| PDM-Nano (closed API) | 0.4333 | 0.6370 |
| Chronos-3 (Base) | 0.4354 | 0.6445 |
| ChakraTS (closed API) | 0.4358 | 0.6396 |
| TimeH2O-v1 | 0.4405 | 0.6536 |
| Zitra-Titan-3.5 | 0.4427 | 0.6530 |
| Timestral-209M | 0.4460 | 0.6575 |
| t0-gamma | 0.4520 | 0.6608 |
| TimesFM-3 | 0.4557 | 0.6668 |
| Lingjiang 2.0 (closed API) | 0.4565 | 0.6664 |
| EXAONE-Forecast | 0.4600 | 0.6733 |
| TiRex-2 (pretrained variant) | 0.4669 | 0.6777 |
| Toto-2.0-2.5B | 0.4759 | 0.6956 |
| Timer-S1 | 0.4853 | 0.6934 |
| Chronos-2 | 0.4854 | 0.6978 |
| TiRex | 0.4885 | 0.7158 |
| TimesFM-2.5 | 0.4903 | 0.7050 |
| Moirai 2 | 0.5164 | 0.7281 |
| TabPFN-TS | 0.5441 | 0.7709 |
| Sundial base | 0.5590 | 0.7502 |

**How saturated is GIFT-Eval?**

- Agentic systems lead: 10 of the top 12 entries. Their margin is small. The best agent beats the best single model by 2.7% in CRPS (0.4185 against 0.4299) and 4.3% in MASE.
- The best single model beats seasonal naive by 57% in CRPS and 36% in MASE.
- Chronos-2 (0.4854) is now rank 107 of 196. Chronos-3 Large is 11% better in CRPS.
- The ten best single-model families span 0.430 to 0.457, a 6% range.
- An oracle that picks the best of the ten best single-model entries per configuration reaches 0.399, 7% better than the leader. The agents capture less than half of that.
- Chronos-3 Large is worse than Chronos-2 on 11 of 97 configurations and worse than seasonal naive on 3.
- By horizon, Chronos-3 Large against seasonal naive: short 0.454, medium 0.386, long 0.416. By frequency the weakest relative results are at 15-minute (0.583), monthly (0.716), quarterly and annual.
- Independent measurement (Vernier, 2611.31619): GIFT-Eval resolves 6.8 rank places while displayed neighbours are 0.91 apart, so the top ten hold fewer than two resolvable steps.

### 3.3 TIME (2602.12147; ICML 2026) [V, recomputed]

50 fresh datasets, 98 tasks, built for strict zero-shot evaluation (Qiao et al.). Recomputed from the window-level metric files in the results dataset `Real-TSF/TIME-Output`, last modified 16 December 2026. 56 entries. The recomputation reproduces the published numbers to four decimals (Timestral-209M 0.5223 / 0.6262, t0-gamma 0.5340 / 0.6370, TimesFM-3 0.5363 / 0.6398, Chronos-2 0.5563 / 0.6620).

| Rank | Entry | Organisation | Kind | CRPS rel. | MASE rel. |
|---|---|---|---|---|---|
| 1 | TimeRSI-1.5 | Georgia Tech, USC, Samay AI | agentic, not zero-shot | 0.5130 | 0.6145 |
| 2 | Chronos-3 (Large) | Amazon | zero-shot | 0.5172 | 0.6160 |
| 3 | Chronos-3 (Base) | Amazon | zero-shot | 0.5192 | 0.6189 |
| 4 | Chronos-3 (Small) | Amazon | zero-shot | 0.5221 | 0.6230 |
| 5 | Timestral-209M | Mistral AI | zero-shot | 0.5223 | 0.6262 |
| 6 | ChakraTS | YHat Labs | closed API | 0.5223 | 0.6235 |
| 7 | PDM-Nano | Flashmind | closed API | 0.5250 | 0.6249 |
| 8 | Timestral-123M | Mistral AI | zero-shot | 0.5253 | 0.6277 |
| 9 | TimeRSI 1.0 | Georgia Tech, USC, Samay AI | agentic | 0.5277 | 0.6300 |
| 10 | Zitra-Titan-3.5 | Zitra | ensemble | 0.5293 | 0.6314 |
| 13 | ci-proto | Continuous Intelligence | zero-shot | 0.5315 | 0.6337 |
| 14 | t0-gamma | The Forecasting Company | zero-shot | 0.5340 | 0.6370 |
| 19 | QiYao-M | ECNU, Huawei | zero-shot | 0.5362 | 0.6383 |
| 20 | TimesFM-3 | Google | zero-shot | 0.5363 | 0.6398 |
| 23 | Toto-2.0-2.5B | Datadog | zero-shot | 0.5394 | 0.6419 |
| 24 | Chronos-3 (Tiny) | Amazon | zero-shot | 0.5413 | 0.6436 |
| 32 | Chronos-2 | Amazon | zero-shot | 0.5563 | 0.6620 |
| 39 | TimesFM-2.5 | Google | zero-shot | 0.5674 | 0.6686 |
| 40 | TiRex | NXAI | zero-shot | 0.5731 | 0.6831 |
| 45 | Moirai 2.0 | Salesforce | zero-shot | 0.5885 | 0.7030 |
| 46 | Timer-S1 | Tsinghua, ByteDance | zero-shot | 0.5886 | 0.7021 |
| 48 | Chronos-Bolt | Amazon | zero-shot | 0.6200 | 0.7328 |
| 52 | Sundial base | Tsinghua | zero-shot | 0.6634 | 0.7576 |

No TiRex-2, PathFM, TimeH2O or Timer-M1 entry.

**How saturated is TIME?**

- TIME is the hardest of the three. The best single model beats seasonal naive by 48% in CRPS and 38% in MASE, against 57% and 36% on GIFT-Eval. Chronos-3's model card reports skill 48.5; the recomputation gives 48.3.
- The top of the board is not resolvable. Pairwise skill of Chronos-3 Large with bootstrap 95% intervals over the 98 tasks:
  - against TimeRSI-1.5: −0.8% (−2.8 to 0.6)
  - against Timestral-209M: 1.0% (−0.2 to 2.2)
  - against ChakraTS: 1.0% (0.1 to 1.9)
  - against ci-proto: 2.7% (1.6 to 3.8)
  - against t0-gamma: 3.2% (2.3 to 4.1)
  - against TimesFM-3: 3.6% (2.5 to 4.7)
  - against Chronos-2: 7.0% (5.4 to 8.7)
- The top 29 entries span 0.513 to 0.545, a 6% range.
- An oracle that picks the best entry per task reaches 0.497, 4% better than the best single model.
- Chronos-3 Large never loses to seasonal naive and loses to Chronos-2 on 8 of 98 tasks.
- Long and medium horizons are much harder than short ones. Chronos-3 Large: short 0.461, medium 0.588, long 0.577.

### 3.4 BOOM (Datadog; observability; 2,554 series) [V]

Leaderboard Space last updated 12 May 2026. MASE rel. / CRPS rel.:

- Toto-2.0-2.5B 0.581 / 0.349
- Toto-2.0-313M 0.585 / 0.351
- Toto 1.0 0.617 / 0.375
- TimesFM-2.5 0.632 / 0.382
- Chronos-2 0.641 / 0.392
- Moirai 2 0.672 / 0.427

No Chronos-3, Timestral, t0 or TimesFM-3 entries. Per Vernier it is the only board that resolves its own top ten.

### 3.5 Newer, live and special-purpose benchmarks

**Live and leak-free**

- **Impermanent** (2603.08707; TimeCopilot and collaborators) [V]. Live, prequential scoring on daily GitHub activity series of the top 400 repositories.
- **LiveHouse-TS** (2608.17299) [V-abs]. Living benchmark, 11 domains, 17 datasets. "Static rankings undergo a dramatic reshuffling under a live protocol."
- **EnergyBench** (2611.07784, 5 November 2026; Genov, Martinez Alonso, Bergmeir) [V-abs]. Live day-ahead benchmark for six European bidding zones: price, wind, solar and load on a 15-minute grid, forecast 30 minutes before gate closure with frozen weather inputs. 18 foundation models from 11 families. Results in section 4.
- **QuitoBench** (2603.26017; Ant) [V]. 1,290 test series of Alipay traffic balanced over eight regimes of trend, seasonality and forecastability.
- **TempusBench** (2604.11529) [V]. An evaluation framework.

**Context and text**

- **fev-text** (AutoGluon; in the fev repository) [V]. 895 items in 126 tasks across seven scenario families: operations, planned events, linked systems, cold start and analogues, history explanation, constraints, restraint. Counterfactual text variants. Recent items start on or after 1 April 2026.
- **GIFT-Eval-CTX** (2610.17794, 13 October 2026) [V]. 10,000 instances from 20 GIFT-Eval datasets with verified macro and micro "effects" derived from the realised future, on windows chosen to be hard for history-only models. MASE rel.:
  - History-only foundation models: TimesFM-3 0.780, Moirai-2 0.782, Chronos-2 0.795, Toto-2 0.798.
  - Frontier LLMs, history only: GPT-6.1 Sol 0.849, Claude Opus 5.5 0.872.
  - Frontier LLMs with effects: GPT-6.1 Sol 0.472, Claude Opus 5.5 0.483.
  - MoiraiAgent with GPT-6.1 Sol 0.472. Moirai-2 with three fixed rules 0.608.
  - The advantage of the agent over the bare LLM "diminishes quickly with newer frontier LLMs".
- **Context is Key** (2410.18959, ICML 2025) and **Dr-CiK** (2605.27904) [V].
- **WhatIf-Bench** (2610.26582; Google and ServiceNow authors) [V-abs]. 37,665 semi-synthetic tasks from mechanistic simulators of data centres, power grids, traffic and water networks. Replay futures: skill 48 to 85% for all models. Novel futures: −7 to 50%. LLMs reach the highest skill, ahead of the best foundation models.
- **CovNovBench** (2611.33732; Amazon authors) [V-abs]. 88,476 series; future covariate values outside the historical range. Six covariate-aware models. "No model is consistently reliable."

**Paths, usability and decisions**

- **fps-bench** (in 2610.22358) [V]. Section 1.5.
- **UseCast** (2612.07139, 4 December 2026; Piao, Chen, Matsubara, Sakurai) [V]. Laws, paths and events. Results in section 4. Code "will be released".
- **CaFE** (2610.26251) [V-abs]. Refreshable capability-focused resampling of GIFT-Eval by eight structural features.
- **SimpleTimeBench** (2610.02058) [V-abs]. Unit tests on trends, periodic signals and leading-indicator covariates.
- **BITS** (2609.33303) [V-abs]. Irregular time series, eleven datasets.

---

## 4. Documented weaknesses, with effect sizes

### 4.1 Joint distributions, sample paths and path-dependent quantities

- **The form of the output.** Perez-Diaz et al. (2510.19345) [V-abs]: two thirds of surveyed models emit only point or parametric forecasts. They prove marginals cannot determine path-dependent event probabilities.
- **Still true at the frontier.** Chronos-3, Timestral, t0, TimesFM-3, Toto 2.0, TiRex-2 and TimeH2O all emit per-step quantiles only. Toto dropped sampling in version 2.0. Only PathFM and older models (Sundial, Toto 1.0, Moirai 1) sample paths.
- **Native paths of older models are poor.** UseCast [V]: models that sample their own paths pass a realism check on 13 to 31% of tasks. Passing their marginals through a Schaake-type wrapper raises this to 39 to 52%.
- **Usability as delivered.** UseCast, 2026 windows observed after every model's release [V]: five quantile-only models have about half the WQL of seasonal naive but "succeed" (all laws kept, event call right, paths realistic, error not much worse than naive) on 15 to 21% of windows, against 21% for seasonal naive.
  - A broken documented law is the first failure in 54% of windows. Rounding, clipping and reconciling raises success to 33 to 41%.
  - After that fix, a wrong threshold-event call is the most common first failure.
  - WQL and deployment success pick different winners on a third of system pairs.
- **Adding dependence after the fact works.**
  - Baron et al. (2510.02224; NeurIPS 2025 workshop) [V-abs]: copula paths in one forward pass, orders of magnitude faster than autoregressive sampling.
  - Choi et al. (2609.25980) [V-abs]: historical temporal and channel relations "substantially improve" dependence diagnostics at fixed marginals.
  - CPSS (2612.00100) [V-abs]: 64 weighted nested trajectories on TimesFM-2.5; complete-trajectory error −6.8% and path-dependent-quantity error −16.8% on a 12-domain, 128-step benchmark.
  - AskTwice (2612.23306, 14 December 2026; Poludnyakov and Zaytsev) [V, full text read through the fetch tool]. The closest prior work to any query-based path method. Details:
    - Queries the frozen model on the series and on its first differences. From Var(Y_h − Y_{h−1}) it derives a correlation for each pair of neighbouring steps.
    - Non-neighbouring steps follow from a Markov Gaussian chain, which the paper calls "a modeling choice". A shared chi-square scale adds tail dependence. Marginals are kept exact.
    - Models used: Chronos-2, TimesFM-3, Timestral-209M, Chronos-Bolt, TiRex. **Chronos-3 and its aggregation head are not mentioned.**
    - Results on 20,714 windows observed after 30 October 2026: CRPS of the path maximum −30.4% (interval 23.1 to 37.2) against the historical AR(1) copula of Baron et al., −38.8% against the rank copula of Choi et al., −15.5% against its own sampler fed the historical correlation.
    - On fps-bench with TimesFM-3 it beats PathFM-300M by 0.017 path skill (0.004 to 0.032). With Chronos-2 it trails by 0.005.
    - Stated limits: **totals are not improved**. At 480 to 900 steps PathFM gives a better maximum. No gain with histories of 8,096 steps. Channels are sampled independently and the cross-channel variogram score is 7.2% worse than PathFM. A proposition shows levels plus adjacent differences do not determine the law of the horizon sum.
    - Appendix "Asking more than twice": further queries on x_t ± x_{t−k} could identify far dependence in principle, but **frozen models answer them incoherently**. The forecast variance of a horizon sum exceeds the largest variance any coupling of the step marginals allows in 51 of 92 windows for TimesFM-3 and 72 of 92 for Chronos-2. A lag-2 query changes path skill by −0.0006. The authors fall back on history for far dependence.
    - A second query taken from another series or channel lowers path skill by 0.010.
  - Chronos-3 [V]: native head for sum, max and min; up to 30% lower error than naive combination. No independent evaluation of the head exists yet.
- **Cross-series structure.** "Forecast Collapse" (2608.14106) [V-abs]: on hourly returns of 1,000 equities forecasts go nearly flat and rank stocks poorly; per-series objectives leave cross-series structure unidentified. A calibration-and-ranking objective nearly triples cross-sectional correlation.

### 4.2 Covariates and cross-variate in-context learning

- **Covariates matter more than the model.**
  - EnergyBench, 32 live days [V-abs]: covariates cut the error of each of 10 foundation models by 37 to 51% on matched comparisons (wind 64 to 73%, solar 48 to 61%). Model size from 3M to 331M parameters "had a much smaller effect". Zero-shot models with covariates match or beat LightGBM on the same covariates. Grid operators' own forecasts stay ahead on wind and solar by 16 to 22%, and on load by 4 to 6% (within the intervals).
  - fev-bench (recomputed, section 3.1): 19 points of spread on known-future-covariate tasks against 4 without.
  - t0 paper: +6.3 skill points from known-future covariates.
- **Encoding of covariates.** Kreusel et al. (2610.13676) [V-abs]: across seven calendar encodings, four models and nine datasets, the encoding changes MASE by up to 9.9% on ordinary days and up to 83% on holidays within one model. Benchmarks that fix the encoding "can distort model comparisons".
- **Models under-use cross-channel information.**
  - Zhu et al. (2612.10921) [V-abs]: cross-variate in-context skill varies by two orders of magnitude across five multivariate models. None is robust. Weak points are distribution shift and lags, and within-variate extrapolation pre-empts cross-variate learning. Continued pre-training of Chronos-2 on synthetic data improves nowcasting by 7 to 40% in relative MAE.
  - Choi et al. (2611.39397) [V-abs]: statistical baselines fitted to the same context recover relationships the models under-use. Conditioning on a model's own median covariate forecast raises quantile loss and lowers coverage.
  - Ghoroghchian et al. (2610.02058) [V-abs]: Chronos-2, Moirai and Toto fail unit tests with leading-indicator covariates. Fine-tuning fixes one pattern and breaks others.
  - Berthelier et al. (2605.12200) [V-abs]: TabPFN-TS captures simple target-covariate relations better than Chronos-2.
- **Association, not intervention.**
  - Bai (2610.31869) [V-abs]: Chronos-2, TiRex-2, TabPFN-TS and TimesFM-2.5 answer what-if queries with the confounded association (R² 0.90 to 1.00 against the closed-form confounding line, slopes 1.3 to 1.8). Where the effect is identifiable least squares recovers 100% of it, Chronos-2 75%, TiRex-2 34%. On physical systems models under-respond by 2 to 5 times. Minutes of post-training on 3,000 synthetic series cut the gap by up to 83%.
  - Won (2610.08118) [V-abs]: Chronos-2's predicted effect is 0.33 to 0.80 of the true effect on forced systems. TimesFM-2.5 and TabPFN-TS use covariates only as a same-time function.
  - Hong et al. (2611.15009) [V-abs]: forecast accuracy does not indicate the accuracy of the predicted price effect.
- **Covariate novelty.** WhatIf-Bench and CovNovBench (section 3.5): skill falls from 48–85% to −7–50% when the future covariate values were not seen in the history.
- **Uncertain covariates.** Kaljevic et al. (2610.07232) [V-abs]: Chronos-2 is best for load forecasting with accurate covariates and degrades as covariate forecasts get noisier; TimesNet is more robust under severe covariate uncertainty.

### 4.3 Rare events, holidays, special days and regimes

- Hertel et al. (2607.15705) [V-abs]: Chronos-2 is competitive zero-shot on two of three load datasets but "fails to capture special events" in the transmission-operator data. Long contexts, covariates and continuous retraining all matter.
- Holidays: up to 83% MASE difference from the calendar encoding alone (4.2). Chronos-3's own example cuts Easter Monday error by 53% with text.
- Regimes: Wang et al. (2606.18367; ICML 2026 workshop) [V-abs]. In traffic-speed transitions MAE is 11 mph against 3 overall, and coverage of 90% intervals falls to 55%. A historical conditional baseline has better transition coverage than any foundation model.
- Extremes: Huang et al. (2607.07951) [V-abs]. On 1,375 wildfire incidents a BiLSTM beats every foundation model at every exceedance threshold (F1 0.63 against at most 0.54 in the hazardous band). Zero-shot models barely beat persistence.
- Sparse events: Schoess and von Wangenheim (2609.39386) [V-abs]. Point forecasts of 12 models add at most 0.031 chance-corrected average precision over training-free references for ranking which periods will contain an event. Linear probes on frozen backbones help in 29 of 30 cases.
- Shift severity: Bishi et al. (2611.21562) [V-abs]. Standard severity measures do not predict degradation; degradation reaches 29% in the regime scored least severe.
- Theory: Dai et al. (2602.05287) [V-abs] argue history-only models cannot anticipate intervention-driven regime shifts.

### 4.4 Calibration and tails

- Adler et al. (2510.16060; ICLR 2026) [V-abs]: five models are generally better calibrated than baselines and not systematically over- or under-confident.
- Decker and Tresp (2611.03592; NeurIPS 2026 Evaluations and Datasets) [V-abs]: models show "distinct and systematic patterns of miscalibration that standard metrics often obscure". Post-hoc recalibration fixes pooled calibration but some conditional forms persist. (The detail that the conditioning gap is "essentially unchanged" comes from a search snippet [S].)
- Tails: nine-quantile heads (0.1 to 0.9) remain the norm at TimesFM-3, Toto 2.0 and TiRex-2. Chronos-3 is the first frontier model with native 0.001 and 0.999. t0 extrapolates exponential tails. Hou (SSRN) [S]: native deep-tail forecasts range from unusable by construction to partially calibrated.
- Michael et al. (2609.25788; ADBIS 2026) [V-abs]: patch transformers show calibration problems at long horizons; xLSTM models are more robust.

### 4.5 Context length and long history

- Vernier (2611.31619) [V-abs]: leaderboards do not record how much history a model gets. On 70 configurations shortening history raised error for three of four open models, two of them by 15%.
- Zhang et al. (2612.14237) [V-abs]: at a fixed latency budget, four times more history lowers TimesFM-3's error by 17%.
- Dai et al. (2610.05269) [V-abs]: over 18,768 cells, capacity gains grow with history and context gains saturate.
- Yehya et al. (2611.02750) [V-abs]: for encoder-only models gains from context diminish beyond 2,048.
- Guan et al. (2610.29504) [V-abs]: for orchestration "a few recent windows capture all gains".
- Ahuja et al. (2605.08217) [V-abs]: an inverse scaling claim on ETTh1 with PatchTST (a 3,000-step window is over 68% worse). Narrow evidence.
- No published ablation exists for the two 32,768-step models. Chronos-3 has no paper; the Timestral report has no context ablation.

### 4.6 Leakage, contamination and what leaderboards can show

- Meyer et al. (2510.13654) [V-abs]: two leak types, reused datasets and temporal overlap between correlated train and test series.
- TSFMAudit (2605.26161) [V-abs]: contaminated datasets adapt unusually efficiently in a fine-tuning probe; six models, 187 datasets.
- Yang et al. (2611.35071) [V-abs]: on rain gauges verified value by value to be in Chronos's corpus, the membership-associated gap is below 5.2 to 5.8% of token cross-entropy. Planted copies become detectable after 8 to 80 exposures.
- Moghadasi and Ghaderi (2609.10357) [V-abs]: a later test window removes memorisation but not domain familiarity. The largest pretrained advantage is 28% lower MASE on weekly Wikipedia pageviews, which is the bulk of TimesFM's corpus.
- Chen et al. (2609.20554) [V-abs]: training on post-origin financial data generally reduces accuracy; exposure alone does not show inflation.
- Guan et al. (2610.29504; NeurIPS 2026 workshop) [V-abs]: under frozen candidates the best orchestrators cut MASE by less than 6% against the best single model. One redundant member can remove the gain.
- Islam and Mohammed (2609.27867) [V-abs]: the unit of analysis, error pooling and scoring rule each reverse the headline. Rank correlation between point and interval scoring on intermittent demand is 0.02.

### 4.7 Efficiency and cost

- Kohyarnejadfard and Reavie (2612.08361) [V-abs]: on licensed weekly retail series Chronos-2, TimesFM-2.5, AutoARIMA and N-HiTS are statistically tied at four weeks, at costs from 2.3 to 3,404 compute-seconds per 1,000 series. Chronos-2 is the cheapest of 17 models.
- Small now matches large: Chronos-3 tiny (25M) beats Chronos-2 (120M); Timestral-28M beats Chronos-2; Reverso; ci-proto; TiRex-2.
- Streaming: TiRex-2 (constant cost per patch); rolling KV caches give 5.2 to 6.6 times lower latency on TimesFM-3.
- Jerome and Simon (2607.04919) [V-abs]: LoRA fine-tuning "rarely helps and degrades short series by up to 52%". Foundation models win at every training fraction on 16 of 30 datasets.

### 4.8 Decisions

- Kodaira (2612.06888) [V-abs]: for coincident-peak battery planning Chronos-2 has lower forecast error than XGBoost. Net value is 1.8% higher under daily scheduling and 28% lower under model-specific day-selection thresholds.
- DARL (2612.03928) [V-abs]: post-training on decision cost lowers it by 25.8% on average against 7.0% for predictive fine-tuning, in six settings.

### 4.9 Less-studied weaknesses

- **Hierarchies and coherence.** Almost nothing on arXiv. Metadata searches for a time-series foundation model with "hierarchical forecasting" return zero records, and with "hierarchical reconciliation" one unrelated record. The extended Chronos-2 paper has a hierarchical case study.
- **Epistemic uncertainty.** Two records: ProbFM (2601.10591, evidential regression) and Modular Bayesian Foundation Models (2610.39043).
- **Irregular sampling.** BITS: no strategy dominates. QiYao-I is a dedicated model. Sampling-rate invariance is quantified in 2611.14425 and built into FlowState.
- **Cold start.** fev-text family S4; RAID (2606.16925, metadata-driven); physics-informed synthetic histories for photovoltaics (2606.07457); Chronos-3's fourfold upsampling for histories up to 1,024 steps.
- **Very long horizons.** Still autoregressive rollout past 1,024 steps (Chronos-3, Timestral, t0). Dynamic decoding schedules (2610.34409), HART. On a saturating process three models forecast a decline at steps 25 to 48 (2610.00589).
- **Basic patterns.** Ebrahim et al. (2610.00589) [V-abs]: TimesFM-3 is never more than 1.31 times worse than the best method per synthetic scenario, but automatic ARIMA is 21 to 24% better on seasonal ARIMA data with four or more cycles, and there is no advantage on intermittent demand.
- **Training objective.** Stepka et al. (2610.07324) [V-abs]: inverting the scaler before the loss makes each series' scale an importance weight; computing the loss on scaled targets lowers MASE in pre-training across four architectures.

---

## 5. Critiques and position papers, 2025 and 2026

- **"Position: Current Benchmarking Hinders Real Progress in Deep Learning for Time Series Forecasting"** (Moretti, Marisca, Alippi, Cini; ICML 2026; 2512.22702) [V]. Benchmarks do not identify which design choices cause differences.
- **"Position: Time-Series Foundation Models Require Explicit Domain-Level Benchmarks"** (Syed, Ahamed, Wasi; ICML 2026, PMLR 306) [S for content]. Pooled scores hide weak domains; seven models, 72 datasets, six domains.
- **"Position: Universal Time Series Foundation Models Rest on a Category Error"** (Dai, Cai, Xu, Xu; 2602.05287; venue not stated) [V-abs]. Time series are a container, not a modality. Proposes an "autoregressive blindness bound" and benchmarks of drift adaptation speed.
- **"Seeking SOTA: Time-Series Forecasting Must Adopt Taxonomy-Specific Evaluation to Dispel Illusory Gains"** (Saqur, Bergmeir, Horvath, Schmidt, et al.; 2603.15506) [V for metadata].
- **"There are no Champions in Supervised Long-Term Time Series Forecasting"** (Brigato et al.; 2502.14045; TMLR) [V].
- **"How Foundational are Foundation Models for Time Series Forecasting?"** (Karaouli et al.; 2510.00742; NeurIPS 2025 workshop) [V]. Zero-shot ability is tied to pre-training domains.
- **"Rethinking Evaluation in the Era of Time Series Foundation Models"** (2510.13654) [V-abs].
- **"Foundation Model Forecasts: Form and Function"** (2510.19345) [V-abs].
- **"What a Forecasting Leaderboard Can Establish"** (2611.31619; NeurIPS 2026 workshop oral) [V-abs].
- **"Rethinking Agentic Model Orchestration"** (2610.29504) [V-abs].
- **"Are Time Series Foundation Models Ready for Real-World Deployment?"** (2612.07139) [V].
- **"Foundations without Fundamentals"** (2610.02058) [V-abs].
- **"The Price of Generality"** (2612.05032) [V-abs].
- **"A Survey of Post-Training in Time Series Foundation Models"** (2607.20002; TMLR) [V-abs]. Open problems named: controlled adaptation, reliable context construction, uncertainty-aware model composition, calibrated output processing, deployment-aware specialisation.

**What they say is missing, in sum.**

1. Evaluation that isolates causes: architecture against data against inference heuristics.
2. Resolution and uncertainty statements on leaderboards.
3. Domain-level and regime-level scores.
4. Evaluation of the form of the forecast (paths, events, laws) and of decisions.
5. Context: covariates, text, interventions.
6. Adaptation speed under drift.

---

## 6. What June to December 2026 is converging on

1. **One architecture family.** Patch transformer (or a recurrent equivalent) with alternating time attention and variate or group attention; direct multi-patch quantile decoding up to 1,024 steps; arcsinh scaling; past and known-future covariates in context. Chronos-3, Timestral, t0, TimesFM-3, Toto 2.0, TiRex-2, Morpheus-2.0, Aurora-X and ci-proto all fit.
2. **Long context.** 32,768 steps (Chronos-3, Timestral), about 15k (TimesFM-3), 11.5k (Timer-S1).
3. **Both scaling up and scaling down.** Toto 2.0 2.5B, Chronos-3 1.5B, Timer-S1 8.3B. At the same time 25M models beat last year's 120M models.
4. **Synthetic-first training.** Timestral pre-trains on synthetic data only; Tafsut, TimeH2O (synthetic-only 49.8 on fev-bench), TabPFN-TS-3, TS-ICL v2, GRAIN, Saturn, EventFM. Work on synthetic corpus composition (2606.09912: an equal mixture of generators beats picking one), SPECTOR (2612.08457) and synthetic data distillation (2609.09586).
5. **Text and context.** Chronos-3 text steering, fev-text, GIFT-Eval-CTX, WhatIf-Bench, RECAST, CoCo (2611.05515), TimeOmni-o1, QiYao-M, RuleCast. The consistent finding is that frontier LLMs now carry the context part: with context they beat foundation models, and the foundation model serves as the numeric anchor.
6. **Agents and orchestration on leaderboards.** With a growing counter-literature (FairAMO, Vernier).
7. **Post-hoc wrappers on frozen models.** Retrieval and analogues (ECHO −9.3% MSE, Align-RAG −2.5 to −13.7%, ROAR, GRAM, RACE), residual correction (MORA −7.2% long and −28.1% short term MSE), instance fine-tuning (SWIFT −6.4% MASE), test-time view selection (BGAA −0.5 to −5.9% MASE), quantile alignment across a pool (QUAL −7.4% MASE, −9.8% CRPS per member), context editing (GITCO −1.95% MASE), online error learning (2606.14222, NeurIPS 2026).
8. **From marginals to paths, events and decisions.** Baron, Choi, PathFM, CPSS, AskTwice, the Chronos-3 aggregation head, UseCast, DARL, EventFM. Five of these appeared between 15 October and 14 December 2026.
9. **Live and leak-free evaluation.** TIME, Impermanent, LiveHouse-TS, EnergyBench; preregistered comparisons.
10. **Causal audits of covariate use.** 2610.31869, 2610.08118, 2611.15009, CovNovBench, WhatIf-Bench.
11. **Interpretability.** Sparse autoencoders on Chronos (2603.10071, 2612.19921), latent guidance (2609.38058), forecast editing with expert feedback (2607.19659).

---

## 7. Gaps: what has not been done

Ordered by how confident the survey is that the gap is real.

1. **Coherent zero-shot forecasts across series (hierarchies).** No foundation-model paper treats probabilistic coherence between a parent series and its children. No leaderboard scores it. Chronos-3's aggregation head works over time only.
2. **Using a trained aggregate head to identify far dependence.** Chronos-3 can be asked for the distribution of the sum, max or min over any subset of forecast steps, with many subsets in one pass. No paper was found that uses these answers to construct or constrain joint paths, or that tests whether they are consistent with the per-step quantiles. Chronos-3 is two weeks old.
   - The nearest work is AskTwice. It gets neighbouring-step dependence from a second query on differences, and it reports that further queries on transformed inputs are incoherent and that totals are not improved (section 4.1).
   - What is open is therefore narrower than "ask more questions": whether a head trained for aggregates answers coherently where transformed-input queries do not, and whether it supplies the far dependence that AskTwice lacks.
3. **Epistemic uncertainty for time-series models.** EpICL does it for tables. For time series there are two minor preprints. No frontier model says how much of its uncertainty more history or more related series would remove.
4. **Public evidence on what 32k contexts are for.** Neither Amazon nor Mistral published a context ablation. Whether long context pays through annual recurrence, rare-event recall or level estimation is not established.
5. **Composition of the batch under cross-learning.** Chronos-2 and Chronos-3 forecasts depend on which other series are in the batch (on by default in Chronos-3). The cross-variate in-context papers study covariates of one item, not which related series to place in the group. RACE (2610.00405) addresses neighbour-rich settings by residual correction instead.
6. **Coherence across temporal resolutions.** Multi-resolution appears inside models (Aurora-X, Morpheus-2.0 Multiscale, FlowState). Probabilistic reconciliation of one model's forecasts across resolutions was not found.
7. **Conditional calibration that survives recalibration.** Decker and Tresp describe the problem. No fix is established.
8. **Event calls.** UseCast's authors say wrong threshold-event calls are "where better models are needed". Sparse-event ranking is barely better than training-free references.
9. **Deep tails.** Only Chronos-3 emits 0.001 and 0.999 natively. No independent tail evaluation of it exists yet.
10. **Fine-tuning and adapters for the newest models.** Chronos-3 and Toto 2.0 offer none yet.

**Not gaps (crowded).** A new backbone that tops fev-bench or GIFT-Eval; orchestration and agents; retrieval and residual wrappers; text steering; leaderboard critique; copula paths from historical dependence; covariate-novelty benchmarks.

---

## 8. Ideas worth testing, with reasoning

These are scout-level suggestions from this sub-area only. Each needs a novelty check against the other scouts' areas, in particular the classical reconciliation and scenario-generation literature.

### Idea A — Query-consistent forecasting: make the model's answers to related questions agree, and use the disagreement

- **Observation.** A frontier model can now be asked many related questions about the same future: per-step quantiles; the sum, max and min over any step subset (Chronos-3); the differenced series (AskTwice); a coarser resolution; a parent series that is the sum of children. Each answer is a marginal of one unknown joint law. Nothing forces the answers to agree.
- **What the answers identify.**
  - The variance of a block sum minus the per-step variances gives the sum of the covariances in the block. Second differences over nested blocks give each pairwise covariance.
  - The distribution of the running maximum over growing prefixes is the first-passage-time distribution of a threshold.
  - The predictive variance of a parent series against its children gives their average cross-correlation, with no residual history.
- **Paper shape.** (i) A diagnostic: how often are a model's answers jointly infeasible, measured against Fréchet bounds. (ii) A training-free projection onto a coherent joint law, for example a maximum-entropy copula under the aggregate constraints. (iii) Evaluation on fps-bench, on standard hierarchical datasets, and on the meter data from meter to site to group.
- **Why it could be a step change.** Path-level effects in this literature are 15 to 30% (AskTwice, the Chronos-3 head), not the 1 to 5% of wrapper papers. It can be shown on a public benchmark that already exists. It addresses gaps 1, 2 and 6 at once. It targets exactly what AskTwice leaves open: totals, far dependence, long horizons and cross-channel dependence.
- **What AskTwice already took.** The second-query idea for neighbouring steps; the incoherence diagnostic against coupling bounds for sum queries on transformed inputs; the negative result that a lag-2 query and a cross-series second query do not help on Chronos-2. A paper here must start from those results, not rediscover them.
- **The decisive first experiment (about a day).** Ask Chronos-3's aggregation head for sums over nested windows and compare the implied variances with the coupling bounds from its own per-step quantiles. If the head is coherent where AskTwice found transformed-input queries incoherent, the idea is alive. If the head only reproduces the comonotone aggregate with a small correction, it is dead.
- **Other risks.** PathFM and CPSS are required baselines. Classical probabilistic reconciliation may already contain the parent-variance identity. The Chronos-3 authors may publish their own paper on the head before the deadline.

### Idea B — In-context dependence across series (a time-series EpICL)

- **Observation.** The only released in-context model of dependence across queries is tabular. Its copula coupling transfers to other models' marginals.
- **Paper shape.** A small in-context dependence head, trained on synthetic multi-series priors, that turns any quantile model's marginals into a joint law across series and steps, with an epistemic and aleatoric split.
- **Why.** Fills gaps 1 and 3 together. "Forecast Collapse" shows the cross-series failure is real. The synthetic-first recipe makes training feasible on one GPU.
- **Risk.** A new training pipeline in five weeks. Choi et al. show historical dependence is already a strong training-free baseline.

### Idea C — What long context buys, and how to spend it

- **Observation.** No public ablation of 32k contexts exists, leaderboards do not record context length, and the evidence on long history is mixed (section 4.5).
- **Paper shape.** An insight paper. Controlled context interventions on Chronos-3 and Timestral on public benchmarks, separating annual recurrence, recall of rare labelled events, and level estimation. Then a context-construction rule that spends a fixed token budget, compared with retrieval wrappers.
- **Why.** Addresses gap 4. Results are measurable in standard metrics. Effect sizes of 15 to 17% are documented for history length.
- **Risk.** It may read as an analysis paper unless the construction rule delivers a clear gain. PaCTS (2609.34786), GITCO and Aurora-X touch the area.

### Idea D — Donor selection for cross-learning

- **Observation.** With cross-learning on, the batch is part of the prompt. Which related series to include is a free design choice that no paper optimises.
- **Paper shape.** A selection rule with a guarantee on when donors help, evaluated on cold-start and rare-event settings built by truncating histories of public multi-series datasets.
- **Why.** Addresses gap 5 and the cold-start and holiday weaknesses.
- **Risk.** Cross-variate in-context learning is weak in current models (2612.10921), so gains may be bounded by the backbone.

### Benchmarks to anchor any of these

- fev-bench and GIFT-Eval for the standard metrics; expect them to resolve only large effects.
- fps-bench for paths.
- TIME for leak-free claims.
- UseCast if its code is released in time.
- EnergyBench as the public energy analogue.
- Report the Chronos-3 inference flags, the context length given, and the batch composition.

---

## 9. Where knowledge that stops in mid-2026 is likely wrong

- **Chronos-2 is no longer the reference.** It is rank 34 of 72 on fev-bench and rank 107 of 196 on GIFT-Eval. The reference is Chronos-3 Large (4 December 2026).
- **TimesFM is at 3.0**, multivariate with covariates, and its weights are non-commercial. TimesFM 2.5 remains Apache-2.0.
- **TiRex-2** is multivariate with covariates, Apache-2.0, and a NeurIPS 2026 oral.
- **New entrants:** Mistral (Timestral), The Forecasting Company (t0), H2O.ai (TimeH2O), LG (EXAONE-Forecast), Continuous Intelligence (ci-proto), NVIDIA (Kumo-Forecast).
- **The benchmark trio is fev-bench, GIFT-Eval and TIME.** fev-bench is a NeurIPS 2026 paper. TIME is an ICML 2026 paper.
- **Peak, total and path forecasting is no longer open ground.** Chronos-3 ships a head for it. PathFM, CPSS and AskTwice appeared within ten weeks.
- **Frontier LLMs are now competitive forecasters when context exists.** They beat foundation models on GIFT-Eval-CTX and WhatIf-Bench. History-only they trail by about 9% (0.849 against 0.780 MASE on GIFT-Eval-CTX).
- **Agents top GIFT-Eval**, but controlled comparison puts their gain below 6%.
- **Measured contamination effects are small** where audited (below 6%), while domain familiarity is large (28%).
- **Sampling heads are out of fashion.** Toto 2.0 dropped them. Quantile heads plus post-hoc dependence is the dominant pattern.
- **Venue status changed:** FlowState and Zeus (ICML 2026), Kairos (NeurIPS 2026), the calibration study by Adler et al. (ICLR 2026).

---

## Limits of this survey

- The web-search budget ran out after about 40 searches. Later checks used arXiv listing pages, the arXiv API, model cards and repositories directly.
- Not searched for lack of budget: OpenReview submissions for ICLR 2027; the NeurIPS 2026 main-track accepted list beyond papers that declare acceptance in their arXiv comments; any Chronos-3 or TimesFM-3 paper outside arXiv.
- The gap claims in section 7 rest on arXiv metadata searches (title, abstract, comments) and on the arXiv listing for "time series foundation model" from June to 16 December 2026 (about 320 of 552 records were read by title). Work that does not use those words would be missed.
- Full texts were read for PathFM, UseCast, GIFT-Eval-CTX, AskTwice and the Timestral report (through the summarising fetch tool). All other papers were read at abstract level.
- No experiment was run for these notes. The one-day check proposed under Idea A is untested.
- EXAONE-Forecast, Kumo-Forecast, Simons, ChakraTS, PDM, TSFM-1, Zitra and D-wabi were not verified beyond leaderboard metadata or press coverage.
