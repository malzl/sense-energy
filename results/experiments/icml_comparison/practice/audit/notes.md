# Notes on the audit of training origins and evaluation periods

All searches and readings: 22 December 2026 (UTC). One coder, an AI agent; no second coder. The coded rows are in `papers.csv` (sample A) and `tutorials.csv` (sample B).

## 1. How far the counts reach

- Sample A holds the first 30 eligible papers, in the relevance order of arXiv and DOAJ, for fixed search strings. Three of them come from the two strings that Amendment 1 added after titles and abstracts of the first strings had been seen. It is not a random sample. The counts describe these 30 papers, not the literature.
- The split into 12 foundation-model papers and 18 papers from six domains was set by quota, so shares over all 30 depend on it. The counts per stratum are in section 9.
- Sample A codes only what the paper text says. Code repositories of the papers were not opened. No training origin was inferred from the task.
- Sample B holds 16 counted tutorials. The Decathlon post is coded in the same way but kept apart (`in_counts` = separate), because the brief named it. Two further rows record that nothing could be coded (TiRex, AutoGluon as a vendor).
- In 6 of the 30 papers (code `grid`) the data are daily or weekly and the horizon is one step, so only one origin per target exists. The question of where training windows start applies to the other 24.

## 2. Order of events

| Time (UTC) | Step |
|---|---|
| 16:21:13 | Rule, codebook and search strings fixed (`rule_v1.txt`, `strings.json`) |
| 16:21:25 to 16:22:33 | The 20 strings of version 1 run |
| 16:23:23 | Amendment 1 fixed, after the titles and abstracts of `F_arxiv` and `F_doaj` had been seen and before any full text was opened |
| 16:23:24 | The two supplementary strings run |
| from 16:24 | Full texts fetched and read |

SHA-256 of the fixed files (also in `rule_v1.sha256`):

| File | SHA-256 |
|---|---|
| rule_v1.txt | `63e9b6d8b379b9a36a988e4d644a41d2a27b3211551d0f7169d66e88dcdb990d` |
| strings.json | `7a137858270cc11f29b07c41f9b6a438c7e8e8dcfd2bd40fc829062240847f3d` |
| amendment_1.txt | `fcd7db12a9c9ec44352766f23d0f1d14a087cad3216c1f5bfd3b4e6c68d007a6` |

`strings_v1.json` is the file before the amendment (`23054d246d83aeab227753a9d97022c237ff2da456405fd113f141ce55e52ded`, the hash recorded at 16:21:13). The amendment added `F2_arxiv` and `F2_doaj` and changed none of the 20 earlier strings.

## 3. Sampling rule and codebook, version 1 (verbatim)

```text
SAMPLING RULE AND CODEBOOK, VERSION 1
Fixed before any candidate title, abstract or text was read. The exact strings are in strings.json.

SAMPLE A: PAPERS, target 30
---------------------------
Sources
  arXiv     export.arxiv.org/api/query, sortBy=relevance, descending, submittedDate 2023-01-01 to 2026-12-22.
  Journals  DOAJ (doaj.org/api/search/articles), default relevance order, bibjson.year 2023 to 2026.
            DOAJ lists only open-access journals.

Strata and quotas (30 papers)
  F  Fine-tuning of a time series foundation model in one of the six domains: 12 papers
     (8 from arXiv, 4 from DOAJ).
  D  Six domains, 3 papers each = 18:
     D1 day-ahead electricity load, D2 day-ahead electricity price, D3 renewable generation,
     D4 hospital or emergency demand, D5 retail demand, D6 road traffic.
     In each domain: 1 from the general arXiv string, 1 from the arXiv string restricted to gradient-boosted
     trees, direct models or forecast origins, 1 from the DOAJ string.

Order of work
  Strings are processed in the order listed in strings.json. Within a string, results are screened from rank 1
  downwards in the order the service returns, first on title and abstract, then on full text. The first papers
  that meet all inclusion criteria fill the quota. Nothing is skipped without a logged reason.
  A paper found by two strings counts for the first one processed.
  At most 100 results are screened per string. If a quota is not filled:
     F_doaj is topped up from F_arxiv; a tree string from the general arXiv string of the same domain;
     a general arXiv string from the DOAJ string of the same domain; a DOAJ string from the general arXiv
     string of the same domain. If that also fails the cell stays empty and is reported.

Inclusion (all must hold)
  I1  First public version or publication date from 2023-01-01 to 2026-12-22.
  I2  The authors themselves train or fine-tune at least one forecasting model on data from one of the six domains
      and report its accuracy. The abstract or title names that domain as an application, not only as a benchmark set.
  I3  Day or week scale: the horizon is at least 12 hours ahead, or the target is a daily or weekly total.
      (This stands for "a fixed daily or weekly issue time". Whether an issue time is STATED is an outcome and is
      not used for inclusion.)
  I4  Full text in English is open and can be read by an automated client.
  I5  Stratum F only: a pretrained time series foundation model is fine-tuned (full, partial, LoRA, adapter or head)
      on the task data by the authors.

Exclusion codes for the log
  E1  survey, review, position paper, data set paper without a trained model, or zero-shot use only
  E2  duplicate, or another version of a paper already included
  E3  horizon under 12 hours only, or not day or week scale; or monthly or yearly horizon only
  E4  full text not open or not retrievable
  E5  domain outside the six, or the domain appears only as a benchmark set
  E6  no forecasting model is trained by the authors (forecast taken as given)
  E7  first author already has a paper in the sample (at most one paper per first author)
  E8  date outside the range

Reading
  For each included paper I read the data, method, training and experiment sections and search the whole text,
  appendices included, for: window, sliding, stride, rolling, sample, origin, issue, gate, midnight, noon, split,
  train, test, fold, shuffle, random, lead, horizon, update, intraday, recalibrat, retrain.
  Only the text is coded. Code repositories are not consulted for sample A, because the question is what the
  paper states.

CODEBOOK
--------
1  domain; model; model_class = tsfm_finetune / neural_scratch / gbt / statistical / mixed (main or proposed model);
   data resolution; horizon.

2  train_origin
   fixed       The text, equations included, defines training samples by day (or week) with ONE issue time: one
               window or one set of rows per day, a stride of one day, or inputs known at one daily gate.
   sliding     Training windows start at every step, with a step shorter than a day, or at random positions; or the
               text says "sliding window" without a step (then stride_given = no). For daily or weekly data: windows
               advance by one step and the horizon has several steps, so that each target is trained at several leads.
   not_stated  The text does not say how training windows or rows are placed in time.
   Subcode origin_reason for "fixed":
     gate      data are finer than daily and one issue time is used although others exist
     grid      data are daily or weekly and the horizon is one step, so that only one origin per target exists
   A training origin is never inferred. A day-ahead TASK alone does not make the training origin "fixed".

3  evaluation (main reported accuracy)
   later       every scored date lies after the training data of the model that made the forecast (chronological
               split, or rolling / expanding re-fit)
   cv          test dates are held out but are not all later than the training dates (k-fold, random or blocked days)
   overlap     scored target times also occur in the training data of the scored model: in-sample scores, or a random
               split of overlapping windows
   not_stated  dates or order of the split are not given. A share such as "80/20" without an order is not_stated.
   Extra flag in_sample_scores = yes if training-period scores are also reported next to held-out ones.

4  compares
   none        no comparison of lead times or issue times
   lead        accuracy for two or more horizons or lead times
   origin      two or more issue times for the same target, or an updated forecast against an earlier one
   both
   model_scheme (only if compares is not "none"): one_model / per_origin_or_lead / mixed / not_stated

5  Verbatim quotes of at most 40 words for items 2 and 3, with section or page and URL. If the code is not_stated
   the closest statement is quoted, or the field says that no statement was found.

SAMPLE B: FINE-TUNING TUTORIALS, target about 15
------------------------------------------------
  B-model   For each of the 12 named models (Chronos, Chronos-Bolt, Chronos-2, TimesFM, Moirai, TTM, Lag-Llama, MOMENT,
            TimeGPT, Time-MoE, TiRex, Toto): the first fine-tuning notebook, script or section reached from the official
            repository README; if none, from the repository's notebook or example folders in alphabetical order; if none,
            from the official model card; if none, from the vendor documentation. If a model has none, that is recorded
            and the row is left out of the denominators. One tutorial shared by two models is one row.
  B-vendor  For each of AutoGluon, AWS, Google, IBM, Salesforce, Datadog, Nixtla: the first web search result for
            "<vendor> fine-tune time series foundation model forecasting tutorial", restricted to the vendor's own
            domains, that shows fine-tuning and is not already in the sample. If none, recorded as none.
  B-named   The AWS post on Decathlon is included because the brief names it. It is marked so that it can be left out of
            the counts.
  Coding    Items 1 to 5 as above. Two further codes:
            origin_stated     what the tutorial text or its own code says about where training windows start
            library_default   if the tutorial leaves this to a library, what the library source does (file and line)
            eval_on_finetune_period = yes / no / no_evaluation / not_stated
```

## 4. Amendment 1 (verbatim)

```text
AMENDMENT 1 (made after the titles and abstracts of F_arxiv and F_doaj were seen, before any full text was opened)
Reason: F_arxiv returned 29 records with at most 7 candidates (quota 8) and F_doaj 8 records with at most 2 (quota 4).
        Version 1 gave no fallback for F_arxiv.
Change: two supplementary strings, F2_arxiv and F2_doaj (in strings.json), with a wider model vocabulary and the domain
        word required in the TITLE. Top-up order for stratum F:
          F_arxiv short -> F2_arxiv in relevance order; F_doaj short -> F2_doaj in relevance order;
          if F2_doaj is also exhausted -> F2_arxiv.
Clarification of the domains: "electricity load" includes system, zonal, building, household and EV charging load;
        "electricity price" excludes commodity, stock and crypto prices; "retail demand" includes product sales.
        "Renewable generation" means solar or wind power output (not wind speed or irradiance only).
```

## 5. Additions and corrections made while coding

- Exclusion label `I5 not met`: a stratum F candidate whose authors do not fine-tune a pretrained time series foundation model (3 cases).
- Sample B, evaluation value `none`: the tutorial scores nothing. The rule had no value for this.
- Sample B, extra columns `library_class` (random, stride 1, stride option, unknown) and `checkpoint_choice` (which data decide the saved checkpoint). The rule's `origin_stated` is held by `train_origin` and `origin_quote`.
- Row 9 (Marchesi) was first coded with high confidence. The sentence with the 24-hour shift stands in the paragraph on zero-shot inference; the fine-tuning paragraph only says that the window shifts daily. Confidence was lowered to medium and both parts are quoted.
- Row 21 (Mauladdawilah): an earlier note said that hyperparameters were tuned on the test set. The paper contradicts itself on this point, and the note now gives both statements.
- Flag `in_sample_scores`: a second scan of all 30 texts found training-period curves in two papers, so the flag is not "no" throughout.

## 6. Search strings, sample A

arXiv: `export.arxiv.org/api/query`, `sortBy=relevance`, descending, 100 results at most, with `AND submittedDate:[202301010000 TO 202612222359]` added to each string. DOAJ: `doaj.org/api/search/articles`, default order; the service returned 50 records at most, and no DOAJ string was screened below rank 8. Strings were processed in the order of the table.

| String | Quota | Hits | Screened | Included |
|---|---|---|---|---|
| F_arxiv | 8 | 29 | 29 | 7 |
| F_doaj | 4 | 8 | 8 | 2 |
| F2_arxiv | top-up | 45 | 10 | 2 |
| F2_doaj | top-up | 7 | 7 | 1 |
| D1g_arxiv | 1 | 29 | 1 | 1 |
| D1t_arxiv | 1 | 5 | 2 | 1 |
| D1_doaj | 1 | 69 | 2 | 1 |
| D2g_arxiv | 1 | 63 | 1 | 1 |
| D2t_arxiv | 1 | 5 | 1 | 1 |
| D2_doaj | 1 | 66 | 1 | 1 |
| D3g_arxiv | 1 | 35 | 1 | 1 |
| D3t_arxiv | 1 | 4 | 3 | 1 |
| D3_doaj | 1 | 130 | 2 | 1 |
| D4g_arxiv | 1 | 13 | 1 | 1 |
| D4t_arxiv | 1 | 2 | 2 | 1 |
| D4_doaj | 1 | 25 | 3 | 1 |
| D5g_arxiv | 1 | 3 | 1 | 1 |
| D5t_arxiv | 1 | 5 | 1 | 1 |
| D5_doaj | 1 | 7 | 2 | 1 |
| D6g_arxiv | 1 | 17 | 1 | 1 |
| D6t_arxiv | 1 | 19 | 3 | 1 |
| D6_doaj | 1 | 42 | 8 | 1 |

Exact strings (`{TREE}` stands for the block given last):

```text
F_arxiv
  (abs:Chronos OR abs:TimesFM OR abs:Moirai OR abs:"Tiny Time Mixers" OR abs:"Lag-Llama" OR abs:MOMENT OR abs:TimeGPT OR abs:"Time-MoE" OR abs:TiRex OR abs:Toto OR abs:"time series foundation model" OR abs:"time series foundation models") AND (abs:"fine-tuning" OR abs:"fine-tuned" OR abs:"fine-tune" OR abs:finetuning OR abs:finetuned) AND (abs:forecasting OR abs:forecast) AND (abs:electricity OR abs:"load forecasting" OR abs:"energy demand" OR abs:price OR abs:solar OR abs:photovoltaic OR abs:"wind power" OR abs:hospital OR abs:"emergency department" OR abs:retail OR abs:sales OR abs:traffic)

F_doaj
  (bibjson.abstract:"time series foundation model" OR bibjson.abstract:"time series foundation models" OR bibjson.abstract:Chronos OR bibjson.abstract:TimesFM OR bibjson.abstract:Moirai OR bibjson.abstract:TimeGPT OR bibjson.abstract:"Lag-Llama" OR bibjson.abstract:"Tiny Time Mixers" OR bibjson.abstract:TiRex OR bibjson.abstract:"Time-MoE") AND (bibjson.abstract:"fine-tuning" OR bibjson.abstract:"fine-tuned" OR bibjson.abstract:"fine-tune" OR bibjson.abstract:finetuning) AND (bibjson.abstract:electricity OR bibjson.abstract:load OR bibjson.abstract:price OR bibjson.abstract:solar OR bibjson.abstract:photovoltaic OR bibjson.abstract:wind OR bibjson.abstract:hospital OR bibjson.abstract:emergency OR bibjson.abstract:retail OR bibjson.abstract:sales OR bibjson.abstract:traffic) AND bibjson.year:[2023 TO 2026]

F2_arxiv
  (abs:"foundation model" OR abs:"foundation models" OR abs:"pre-trained time series" OR abs:"pretrained time series" OR abs:"large time series model" OR abs:Chronos OR abs:TimesFM OR abs:Moirai OR abs:TimeGPT OR abs:"Lag-Llama" OR abs:"Tiny Time Mixers" OR abs:TiRex OR abs:"Time-MoE") AND (abs:"fine-tuning" OR abs:"fine-tuned" OR abs:"fine-tune" OR abs:finetuning OR abs:finetuned OR abs:LoRA OR abs:adapter OR abs:adapters OR abs:"few-shot") AND (ti:forecasting OR ti:forecast OR ti:forecasts OR ti:prediction) AND (ti:load OR ti:electricity OR ti:energy OR ti:power OR ti:solar OR ti:photovoltaic OR ti:PV OR ti:wind OR ti:renewable OR ti:hospital OR ti:emergency OR ti:patient OR ti:retail OR ti:sales OR ti:demand OR ti:traffic)

F2_doaj
  (bibjson.abstract:"foundation model" OR bibjson.abstract:"foundation models" OR bibjson.abstract:"pre-trained time series" OR bibjson.abstract:"pretrained time series" OR bibjson.abstract:"large time series model" OR bibjson.abstract:Chronos OR bibjson.abstract:TimesFM OR bibjson.abstract:Moirai OR bibjson.abstract:TimeGPT OR bibjson.abstract:"Lag-Llama" OR bibjson.abstract:"Tiny Time Mixers" OR bibjson.abstract:TiRex OR bibjson.abstract:"Time-MoE") AND (bibjson.abstract:"fine-tuning" OR bibjson.abstract:"fine-tuned" OR bibjson.abstract:"fine-tune" OR bibjson.abstract:finetuning OR bibjson.abstract:LoRA OR bibjson.abstract:adapter OR bibjson.abstract:"few-shot") AND (bibjson.title:forecasting OR bibjson.title:forecast OR bibjson.title:prediction) AND (bibjson.title:load OR bibjson.title:electricity OR bibjson.title:energy OR bibjson.title:power OR bibjson.title:solar OR bibjson.title:photovoltaic OR bibjson.title:PV OR bibjson.title:wind OR bibjson.title:renewable OR bibjson.title:hospital OR bibjson.title:emergency OR bibjson.title:patient OR bibjson.title:retail OR bibjson.title:sales OR bibjson.title:demand OR bibjson.title:traffic) AND bibjson.year:[2023 TO 2026]

D1g_arxiv
  (ti:"load forecasting" OR ti:"electricity demand" OR ti:"electricity load") AND (abs:"day-ahead" OR abs:"next-day")

D1t_arxiv
  (ti:"load forecasting" OR ti:"electricity demand" OR ti:"electricity load") AND (abs:"day-ahead" OR abs:"next-day") AND {TREE}

D1_doaj
  (bibjson.title:"load forecasting" OR bibjson.title:"electricity demand" OR bibjson.title:"electricity load") AND (bibjson.abstract:"day-ahead" OR bibjson.abstract:"next-day") AND bibjson.year:[2023 TO 2026]

D2g_arxiv
  (ti:"price forecasting" OR ti:"electricity price" OR ti:"electricity prices") AND abs:electricity AND abs:"day-ahead"

D2t_arxiv
  (ti:"price forecasting" OR ti:"electricity price" OR ti:"electricity prices") AND abs:electricity AND abs:"day-ahead" AND {TREE}

D2_doaj
  (bibjson.title:"price forecasting" OR bibjson.title:"electricity price" OR bibjson.title:"electricity prices") AND bibjson.abstract:electricity AND bibjson.abstract:"day-ahead" AND bibjson.year:[2023 TO 2026]

D3g_arxiv
  (ti:solar OR ti:photovoltaic OR ti:PV OR ti:"wind power" OR ti:renewable) AND (ti:forecasting OR ti:forecast OR ti:forecasts) AND (abs:"day-ahead" OR abs:"next-day")

D3t_arxiv
  (ti:solar OR ti:photovoltaic OR ti:PV OR ti:"wind power" OR ti:renewable) AND (ti:forecasting OR ti:forecast OR ti:forecasts) AND (abs:"day-ahead" OR abs:"next-day") AND {TREE}

D3_doaj
  (bibjson.title:solar OR bibjson.title:photovoltaic OR bibjson.title:PV OR bibjson.title:"wind power" OR bibjson.title:renewable) AND (bibjson.title:forecasting OR bibjson.title:forecast OR bibjson.title:forecasts) AND (bibjson.abstract:"day-ahead" OR bibjson.abstract:"next-day") AND bibjson.year:[2023 TO 2026]

D4g_arxiv
  (abs:hospital OR abs:"emergency department" OR abs:ambulance OR abs:"emergency medical") AND (ti:forecasting OR ti:forecast OR ti:predicting OR ti:prediction) AND (abs:demand OR abs:arrivals OR abs:visits OR abs:occupancy OR abs:admissions) AND (abs:daily OR abs:"day-ahead" OR abs:weekly OR abs:"days ahead")

D4t_arxiv
  (abs:hospital OR abs:"emergency department" OR abs:ambulance OR abs:"emergency medical") AND (ti:forecasting OR ti:forecast OR ti:predicting OR ti:prediction) AND (abs:demand OR abs:arrivals OR abs:visits OR abs:occupancy OR abs:admissions) AND (abs:daily OR abs:"day-ahead" OR abs:weekly OR abs:"days ahead") AND {TREE}

D4_doaj
  (bibjson.abstract:hospital OR bibjson.abstract:"emergency department" OR bibjson.abstract:ambulance OR bibjson.abstract:"emergency medical") AND (bibjson.title:forecasting OR bibjson.title:forecast OR bibjson.title:predicting OR bibjson.title:prediction) AND (bibjson.title:demand OR bibjson.title:arrivals OR bibjson.title:visits OR bibjson.title:occupancy OR bibjson.title:admissions) AND (bibjson.abstract:daily OR bibjson.abstract:"day-ahead" OR bibjson.abstract:weekly OR bibjson.abstract:"days ahead") AND bibjson.year:[2023 TO 2026]

D5g_arxiv
  (abs:retail OR abs:"e-commerce" OR abs:supermarket) AND (ti:"demand forecasting" OR ti:"sales forecasting" OR ti:"demand forecast" OR ti:"sales prediction" OR ti:"retail forecasting") AND (abs:daily OR abs:weekly OR abs:"day-ahead")

D5t_arxiv
  (abs:retail OR abs:"e-commerce" OR abs:supermarket) AND (ti:"demand forecasting" OR ti:"sales forecasting" OR ti:"demand forecast" OR ti:"sales prediction" OR ti:"retail forecasting") AND {TREE}

D5_doaj
  (bibjson.abstract:retail OR bibjson.abstract:"e-commerce" OR bibjson.abstract:supermarket) AND (bibjson.title:"demand forecasting" OR bibjson.title:"sales forecasting" OR bibjson.title:"demand forecast" OR bibjson.title:"sales prediction") AND (bibjson.abstract:daily OR bibjson.abstract:weekly OR bibjson.abstract:"day-ahead") AND bibjson.year:[2023 TO 2026]

D6g_arxiv
  ti:traffic AND (ti:forecasting OR ti:prediction OR ti:forecast) AND (abs:"day-ahead" OR abs:"next-day" OR abs:"one day ahead" OR abs:"24-hour" OR abs:"daily traffic" OR abs:"long-term traffic") ANDNOT (abs:"network traffic" OR abs:"internet traffic" OR abs:"cellular traffic" OR abs:"air traffic")

D6t_arxiv
  ti:traffic AND (ti:forecasting OR ti:prediction OR ti:forecast) AND {TREE} ANDNOT (abs:"network traffic" OR abs:"internet traffic" OR abs:"cellular traffic" OR abs:"air traffic")

D6_doaj
  bibjson.title:traffic AND (bibjson.title:forecasting OR bibjson.title:prediction OR bibjson.title:forecast) AND (bibjson.abstract:"day-ahead" OR bibjson.abstract:"next-day" OR bibjson.abstract:"one day ahead" OR bibjson.abstract:"24-hour" OR bibjson.abstract:"daily traffic" OR bibjson.abstract:"long-term traffic") AND bibjson.year:[2023 TO 2026]

{TREE}
  (abs:"gradient boosting" OR abs:"gradient boosted" OR abs:LightGBM OR abs:XGBoost OR abs:CatBoost OR abs:"direct multi-step" OR abs:"direct strategy" OR abs:"forecast origin" OR abs:"forecasting origin" OR abs:"intraday updates" OR abs:"separate models")
```

## 7. Screening log, sample A

| Decision | Results | Meaning |
|---|---|---|
| included | 30 | in the sample |
| E1 | 3 | review, or zero-shot use only |
| E2 | 8 | already found by an earlier string |
| E3 | 10 | horizon under 12 hours, or monthly |
| E4 | 5 | full text not retrievable, or not in English |
| E5 | 30 | outside the six domains, or a benchmark set only |
| E6 | 1 | no model trained by the authors |
| I5 not met | 3 | no fine-tuning of a time series foundation model |
| total | 90 |  |

E7 (same first author) never decided a case alone. The five E4 papers are named in the log; for four the publisher refused automated access (HTTP 403) and no other open copy could be read, and one is in Russian. No attempt was made to get around a refusal.

| String | Rank | Key | Title | Decision |
|---|---|---|---|---|
| F_arxiv | 1 | 2604.22077v1 | Empirical Assessment of Time-Series Foundation Models For Power System Forecasting Applications | included |
| F_arxiv | 2 | 2610.28200v2 | Parameter-Efficient Adaptation of Time Series Foundation Models for Electrical Load Forecasting | included |
| F_arxiv | 3 | 2412.09880v1 | Financial Fine-tuning a Large Time Series Model | E5 |
| F_arxiv | 4 | 2409.11302v1 | Beyond LoRA: Exploring Efficient Fine-Tuning Techniques for Time Series Foundational Models | E5 |
| F_arxiv | 5 | 2602.24238v2 | Time Series Foundation Models as Strong Baselines in Transportation Forecasting: A Large-Scale Benchmark Analy | E1 |
| F_arxiv | 6 | 2609.06656v1 | Assessing Covariate-Informed Grid Load Forecasting with a Time-Series Foundation Model | included |
| F_arxiv | 7 | 2610.07232v1 | Benchmarking Time Series Foundation Models for Load Forecasting Under Covariate Uncertainty | included |
| F_arxiv | 8 | 2404.04885v2 | TimeGPT in Load Forecasting: A Large Time Series Model Perspective | included |
| F_arxiv | 9 | 2603.23993v1 | GARP-EFM: Improving Foundation Models with Revealed Preference Structure | E5 |
| F_arxiv | 10 | 2605.18068v2 | Teger: Spatiotemporal Covariance for Probabilistic Traffic Forecasting | E3 |
| F_arxiv | 11 | 2604.14739v2 | Assessing the Performance-Efficiency Trade-off of Foundation Models in Probabilistic Electricity Price Forecas | included |
| F_arxiv | 12 | 2411.11350v2 | Zero and Few Shot Load Forecasting with Large Language Models | E1 (also E7) |
| F_arxiv | 13 | 2609.05235v1 | PRICE: A Systematic Study of LLM Adaptation Choices for Bitcoin Price Forecasting | E5 |
| F_arxiv | 14 | 2601.11821v1 | Shapelets-Enriched Selective Forecasting using Time Series Foundation Models | E5 |
| F_arxiv | 15 | 2608.01290v1 | FedChronos: Federated Fine-Tuning of Time-Series Foundation Models for Privacy-Preserving Commodity Price Fore | E5 |
| F_arxiv | 16 | 2509.06311v1 | WindFM: An Open-Source Foundation Model for Zero-Shot Wind Power Forecasting | I5 not met |
| F_arxiv | 17 | 2611.05515v1 | TSFM Meets LLM: Context as Covariates | E5 |
| F_arxiv | 18 | 2412.05681v1 | Leveraging Time-Series Foundation Model for Subsurface Well Logs Prediction and Anomaly Detection | E5 |
| F_arxiv | 19 | 2506.00765v2 | HouseTS: A Large-Scale, Multimodal Spatiotemporal U.S. Housing Dataset and Benchmark | E5 |
| F_arxiv | 20 | 2603.16497v3 | msData: A Millisecond-Resolution Network Dataset for Advancing Time Series Foundation Models | E5 |
| F_arxiv | 21 | 2609.37715v1 | Volatility-Clustering Adaptation for Financial Time Series | E5 |
| F_arxiv | 22 | 2609.15035v1 | Horizon-specific Expert Fusion for Photovoltaic Power Forecasting | E3 (4 h at most) |
| F_arxiv | 23 | 2606.24950v1 | MacroLens: A Multi-Task Benchmark for Contextual Financial Reasoning under Macroeconomic Scenarios | E5 |
| F_arxiv | 24 | 2510.01521v2 | CarbonX: An Open-Source Tool for Computational Decarbonization Using Time Series Foundation Models | E5 |
| F_arxiv | 25 | 2603.23987v2 | Can we generate portable representations for clinical time series data using LLMs? | E5 |
| F_arxiv | 26 | 2508.20437v1 | On Identifying Why and When Foundation Models Perform Well on Time-Series Forecasting Using Automated Explanat | E5 |
| F_arxiv | 27 | 2608.19521v1 | Time Series Forecasting based on Solana Digital Asset Dataset | E5 |
| F_arxiv | 28 | 2512.15762v1 | Cross-Sample Augmented Test-Time Adaptation for Personalized Intraoperative Hypotension Prediction | E5 |
| F_arxiv | 29 | 2507.06502v1 | MoFE-Time: Mixture of Frequency Domain Experts for Time-Series Forecasting Models | included |
| F_doaj | 1 | 10.1109/ACCESS.2026.3734498 | PRESAGE: Uncertainty-Aware Predictive Elastic Scheduling for Cloud Analytics and GenAI Inference | E5 |
| F_doaj | 2 | 10.3390/forecast7030048 | TimeGPT’s Potential in Cryptocurrency Forecasting: Efficiency, Accuracy, and Economic Value | E5 |
| F_doaj | 3 | 10.1109/ACCESS.2026.3729843 | XEAD-AgriSec: An Explainable Edge Anomaly Detection Framework for Cybersecurity in AI-Powered Agricultural IoT | E5 |
| F_doaj | 4 | 10.1057/s41599-026-07795-8 | Forecasting job vacancies in Hong Kong using AI time-series foundation models | E5 |
| F_doaj | 5 | 10.1016/j.ijepes.2026.112010 | A two-stage low-carbon operation framework for prosumer-aggregated integrated energy system with dynamic carbo | E3 (monthly load) |
| F_doaj | 6 | 10.3390/en18236269 | Assessing Time Series Foundation Models for Probabilistic Electricity Price Forecasting: Toward a Unified Benc | included |
| F_doaj | 7 | 10.1109/ACCESS.2025.3541302 | Bitcoin Ordinals: Bitcoin Price and Transaction Fee Rate Predictions | E5 |
| F_doaj | 8 | 10.1109/ACCESS.2026.3697488 | Parameter-Efficient Fine-Tuning of Time-Series Foundation Models for Electric Vehicle Charging Load Forecastin | included |
| F2_arxiv | 1 | 2610.28200v2 | Parameter-Efficient Adaptation of Time Series Foundation Models for Electrical Load Forecasting | E2 |
| F2_arxiv | 2 | 2604.22077v1 | Empirical Assessment of Time-Series Foundation Models For Power System Forecasting Applications | E2 |
| F2_arxiv | 3 | 2506.00630v1 | Probabilistic Forecasting for Building Energy Systems using Time-Series Foundation Models | E3 (next 6 h) |
| F2_arxiv | 4 | 2404.04885v2 | TimeGPT in Load Forecasting: A Large Time Series Model Perspective | E2 |
| F2_arxiv | 5 | 2611.11656v1 | Means vs. Foundation Models for Emergency Call Forecasting | included |
| F2_arxiv | 6 | 2612.34027v1 | Tracked Site Adaptation of a Time-Series Foundation Model for Short-Term Forecasting of AI Data Center Trainin | E3 |
| F2_arxiv | 7 | 2509.06311v1 | WindFM: An Open-Source Foundation Model for Zero-Shot Wind Power Forecasting | I5 not met |
| F2_arxiv | 8 | 2612.02886v1 | Leveraging a fine-tuned time-series foundation model for respiratory signal prediction with a limited number o | E5 |
| F2_arxiv | 9 | 2407.07311v4 | ViTime: Foundation Model for Time Series Forecasting Powered by Vision Intelligence | E5 |
| F2_arxiv | 10 | 2412.17285v1 | Enabling Time-series Foundation Model for Building Energy Forecasting via Contrastive Curriculum Learning | included |
| F2_doaj | 1 | 10.1016/j.rineng.2026.113241 | Cluster-aware mixture of experts for forecasting EV thermal management energy consumption | E5 |
| F2_doaj | 2 | 10.3390/en19215210 | TimesFM-Based Photovoltaic Power Forecasting with Few-Shot Residual Adaptation Under Data Scarcity | included |
| F2_doaj | 3 | 10.1038/s44401-026-00119-7 | Uncertainty-calibrated adaptation of clinical transformer foundation models enhances in-hospital mortality and | E5 |
| F2_doaj | 4 | 10.1016/j.egyai.2025.100651 | MVLFLM: A parameter-efficient large language model framework for cross-domain multi-voltage load forecasting i | I5 not met (language model, not a time series model) |
| F2_doaj | 5 | 10.3390/en18236269 | Assessing Time Series Foundation Models for Probabilistic Electricity Price Forecasting: Toward a Unified Benc | E2 |
| F2_doaj | 6 | 10.1109/ACCESS.2026.3697488 | Parameter-Efficient Fine-Tuning of Time-Series Foundation Models for Electric Vehicle Charging Load Forecastin | E2 |
| F2_doaj | 7 | 10.3390/app15073450 | DimAug-TimesFM: Dimension Augmentation for Long-Term Cloud Demand Forecasting in Few-Shot Scenarios | E5 |
| D1g_arxiv | 1 | 2606.17692v1 | Delta-Based Target Reformulation for Short-Term Electricity Load Forecasting Using LSTM and Transformer Models | included |
| D1t_arxiv | 1 | 2606.17692v1 | Delta-Based Target Reformulation for Short-Term Electricity Load Forecasting Using LSTM and Transformer Models | E2 |
| D1t_arxiv | 2 | 2611.14535v1 | Forecasting Daily Household Electricity Demand in a Hot-Arid City: A Comparative Benchmark of Local, Global, D | included |
| D1_doaj | 1 | 10.1002/aisy.70473 | Interpretable Short‐Term Electric Load Forecasting | E4 (publisher and repository copy 403) |
| D1_doaj | 2 | 10.1016/j.heliyon.2023.e18821 | Seemingly unrelated time series model for forecasting the peak and short-term electricity demand: Evidence fro | included |
| D2g_arxiv | 1 | 2606.07014v1 | Networked Spatial Effects in European Electricity Price Forecasting | included |
| D2t_arxiv | 1 | 2508.11372v2 | Stealing Accuracy: Predicting Day-ahead Electricity Prices with Temporal Hierarchy Forecasting (THieF) | included |
| D2_doaj | 1 | 10.1109/ACCESS.2026.3727000 | Deep Learning for Cross-Border Electricity Price Forecasting: A Comparative Study | included |
| D3g_arxiv | 1 | 2301.05911v2 | Day-Ahead PV Power Forecasting Based on MSTL-TFT | included |
| D3t_arxiv | 1 | 2507.01579v2 | The Hybrid Renewable Energy Forecasting and Trading Competition 2024 | E6 |
| D3t_arxiv | 2 | 2301.05911v2 | Day-Ahead PV Power Forecasting Based on MSTL-TFT | E2 |
| D3t_arxiv | 3 | 2301.00819v1 | A Concurrent CNN-RNN Approach for Multi-Step Wind Power Forecasting | included |
| D3_doaj | 1 | 10.1016/j.rineng.2025.106265 | Multistep PV power forecasting using deep learning models and the reptile search algorithm | E4 (publisher 403, no other open copy) |
| D3_doaj | 2 | 10.3390/computers15080474 | Toward Trustworthy AI Software Evaluation: A Controlled Benchmark of Deep Learning Architectures for 24-h Phot | included |
| D4g_arxiv | 1 | 2601.15481v1 | Early predicting of hospital admission using machine learning algorithms: Priority queues approach | included |
| D4t_arxiv | 1 | 2601.15481v1 | Early predicting of hospital admission using machine learning algorithms: Priority queues approach | E2 |
| D4t_arxiv | 2 | 2411.11275v1 | Effective Predictive Modeling for Emergency Department Visits and Evaluating Exogenous Variables Impact: Using | included |
| D4_doaj | 1 | 10.1016/j.health.2023.100146 | Forecasting daily admissions to an emergency department considering single and multiple seasonal patterns | E4 (publisher 403, repository timed out twice) |
| D4_doaj | 2 | 10.3390/waste3030023 | Monitoring Hospital Visitors Could Enhance the Prediction of the Plastic Waste Collection Demand and Its Manag | E5 (plastic waste) |
| D4_doaj | 3 | 10.1016/j.epidem.2025.100877 | Machine learning-based short-term forecasting of COVID-19 hospital admissions using routine hospital patient d | included |
| D5g_arxiv | 1 | 2511.19267v1 | Leveraging Spatiotemporal Graph Neural Networks for Multi-Store Sales Forecasting | included |
| D5t_arxiv | 1 | 2410.13773v2 | Enhancing Retail Sales Forecasting with Optimized Machine Learning Models | included |
| D5_doaj | 1 | 10.1016/j.asej.2026.104427 | A hybrid ensemble framework for cost-optimized demand forecasting in fresh produce retail | E4 (publisher 403) |
| D5_doaj | 2 | 10.1109/ACCESS.2026.3675540 | Explainable Retail Demand Forecasting: A Hybrid LightGBM-SHAP Framework for Inventory Optimization | included |
| D6g_arxiv | 1 | 2307.14596v2 | HUTFormer: Hierarchical U-Net Transformer for Long-Term Traffic Forecasting | included |
| D6t_arxiv | 1 | 2406.18861v2 | Predicting the duration of traffic incidents for Sydney greater metropolitan area using machine learning metho | E5 (incident duration) |
| D6t_arxiv | 2 | 2510.23668v1 | Traffic flow forecasting, STL decomposition, Hybrid model, LSTM, ARIMA, XGBoost, Intelligent transportation sy | E3 (one hourly step) |
| D6t_arxiv | 3 | 2504.21358v1 | A comparative study of deep learning and ensemble learning to extend the horizon of traffic forecasting | included |
| D6_doaj | 1 | 10.3390/math13020185 | sAMDGCN: sLSTM-Attention-Based Multi-Head Dynamic Graph Convolutional Network for Traffic Flow Forecasting | E3 (12 five-minute steps) |
| D6_doaj | 2 | 10.12731/2227-930X-2025-15-2-347 | Traffic congestion forecasting using machine learning methods | E4 (full text in Russian) |
| D6_doaj | 3 | 10.3390/ijgi12040144 | Analysis and Forecast of Traffic Flow between Urban Functional Areas Based on Ride-Hailing Trajectories | E3 (10 to 60 min) |
| D6_doaj | 4 | 10.3390/app14104130 | ADDGCN: A Novel Approach with Down-Sampling Dynamic Graph Convolution and Multi-Head Attention for Traffic Flo | E3 (next hour) |
| D6_doaj | 5 | 10.12731/3033-5965-2025-15-4-382 | Research on the effectiveness of different neural network models in traffic flow prediction | E3 (no horizon of 12 h or more) |
| D6_doaj | 6 | 10.3390/s24072275 | Coupling Different Road Traffic Noise Models with a Multilinear Regressive Model: A Measurements-Independent T | E5 (noise) |
| D6_doaj | 7 | 10.3390/app15073866 | A Review of Traffic Flow Prediction Methods in Intelligent Transportation System Construction | E1 (review) |
| D6_doaj | 8 | 10.3390/smartcities8040126 | Long-Term Traffic Prediction Using Deep Learning Long Short-Term Memory | included |

## 8. How each page of sample B was reached

**Models.** For each of the 12 named models the first fine-tuning notebook, script or section linked from the official README was taken, then the notebook folders, then the model card, then the vendor documentation.

| Row | Covers | Page | Version read |
|---|---|---|---|
| 1 | Chronos; Chronos-Bolt (one shared row) | Forecasting with Chronos-2, https://github.com/autogluon/autogluon/blob/master/docs/tutorials/timeseries/forecasting-chronos.ipynb | 2026-06-05 (last commit); 4c13e864944a |
| 2 | Chronos-2 | Getting Started with Chronos-2, https://github.com/amazon-science/chronos-forecasting/blob/main/notebooks/chronos-2-quickstart.ipynb | 2026-07-02 (last commit); 7dc4435706a4 |
| 3 | TimesFM | Fine-Tuning TimesFM 2.5 with LoRA, https://github.com/google-research/timesfm/tree/master/timesfm-forecasting/examples/finetuning | 2026-04-09 (last commit); caddef1db8ea |
| 4 | Moirai | uni2ts README, section Fine-tuning, https://github.com/SalesforceAIResearch/uni2ts#fine-tuning | 2025-08-12 (last commit); 8062ef5a5660 |
| 5 | TTM | Getting started with TinyTimeMixer (TTM), https://github.com/ibm-granite/granite-tsfm/blob/main/notebooks/hfdemo/ttm_getting_started.ipynb | 2026-08-04 (last commit); d585aa292ff5 |
| 6 | Lag-Llama | Lag-Llama Fine Tuning (Colab Demo 2), https://colab.research.google.com/drive/1uvTmh-pe1zO5TeaaRVDdoEWJ5dFDI-pA | 2024-03-07 (announced in the README); branch update-gluonts |
| 7 | MOMENT | Using MOMENT for Forecasting, https://github.com/moment-timeseries-foundation-model/moment/blob/main/tutorials/forecasting.ipynb | 2024-10-03 (last commit); cd889e031247 |
| 8 | TimeGPT | Fine-tuning (docs/capabilities/forecast/07_finetuning), https://github.com/Nixtla/nixtla/blob/main/nbs/docs/capabilities/forecast/07_finetuning.ipynb | 2026-07-13 (last commit); 1553c734a512 |
| 9 | Time-MoE | Time-MoE README, section Fine-tuning Time-MoE, https://github.com/Time-MoE/Time-MoE#-fine-tuning-time-moe | 2025-06-17 (last commit); d3524fdaa5c0 |
| 10 | TiRex | (no tutorial), https://nx-ai.github.io/tirex/getting-started/faqs | 5c54c94f78ca |
| 11 | Toto | Toto Fine-tuning with Exogenous Covariates Tutorial, https://github.com/DataDog/toto/blob/main/toto/notebooks/finetuning_tutorial.ipynb | 2026-02-26 (last commit); fb375c8a9011 |

**Vendors.** One web search per vendor, restricted to the vendor's own domains. The first result that shows fine-tuning and is not yet in the sample was taken. The ten results per query are in `raw_search/B_vendor_results.json`.

| Vendor | Query | Allowed domains | Taken |
|---|---|---|---|
| AutoGluon | AutoGluon fine-tune time series foundation model forecasting tutorial | auto.gluon.ai, autogluon.github.io | none new |
| AWS | AWS fine-tune time series foundation model forecasting tutorial | aws.amazon.com, docs.aws.amazon.com | result 1 (row 13) |
| Google | Google fine-tune time series foundation model forecasting tutorial | cloud.google.com, docs.cloud.google.com, research.google, developers.google.com, developers.googleblog.com, ai.google.dev | result 1 (row 14) |
| IBM | IBM fine-tune time series foundation model forecasting tutorial | ibm.com, research.ibm.com, developer.ibm.com | result 1 (row 15) |
| Salesforce | Salesforce fine-tune time series foundation model forecasting tutorial | salesforce.com, engineering.salesforce.com, blog.salesforceairesearch.com, salesforceairesearch.com | result 1 (row 16) |
| Datadog | Datadog fine-tune time series foundation model forecasting tutorial | datadoghq.com, docs.datadoghq.com | result 1 (row 17) |
| Nixtla | Nixtla fine-tune time series foundation model forecasting tutorial | nixtla.io, docs.nixtla.io, nixtlaverse.nixtla.io | result 1 (row 18) |

Judgement calls:

- AutoGluon: result 1 is already in the sample (row 1). Result 5 is release 1.4 of the same page and was treated as a duplicate; it would get the same codes. Result 4 only lists parameters. Results 2, 3, 6, 8 and 9 show no fine-tuning. Result 7 returned 403 and result 10 was not opened; both are titled release 0.6.x, which predates Chronos.
- Google: the page is a research post, not a how-to. It is the first result that reports fine-tuning of a time series foundation model.
- Row 1 serves Chronos and Chronos-Bolt. `scripts/README.md` in the Chronos repository has a section on training that the rule's path does not reach; it was seen and not counted (its sampler is random, `scripts/training/train.py` L333-339).
- TiRex: README, notebooks, model card and 11 documentation pages have no fine-tuning tutorial. The FAQ says "Fine-tuning is offered as a commercial service".

**Decathlon.** The post was read in full. Four further searches looked for Decathlon's own article:

- `Decathlon Digital TSFM showdown forecasting benchmark Chronos-2 fine-tuned every 6 months rolling cutoffs weekly sales`
- `Decathlon Digital "TSFM showdown" time series foundation models benchmark demand forecasting fine-tuning every 6 months rolling cutoffs Chronos-2`
- `Decathlon time series foundation models benchmark retail fine-tuned Chronos-2 TimesFM Moirai 101 cutoffs WAPE fine-tuning cutoff training data   (medium.com only)`
- `"TSFM Showdown" Decathlon fine-tuning protocol: fine-tuned every six months on data before the cutoff, dates of fine-tuning, next cutoffs use that version, LoRA steps context length window sampling   (medium.com only)`

## 9. Counts

### Sample A, 30 papers

| Code | All 30 | Foundation-model fine-tuning (12) | Six domains (18) |
|---|---|---|---|
| Origin: not stated | 11 | 7 | 4 |
| Origin: sliding | 9 | 3 | 6 |
| Origin: fixed, one issue time although others exist (`gate`) | 4 | 2 | 2 |
| Origin: fixed, only one origin per target exists (`grid`) | 6 | 0 | 6 |
| Evaluation: later dates only | 24 | 10 | 14 |
| Evaluation: not stated | 5 | 2 | 3 |
| Evaluation: overlap | 1 | 0 | 1 |
| Evaluation: cross-validation | 0 | 0 | 0 |
| Compares: nothing | 15 | 4 | 11 |
| Compares: lead times or horizons | 15 | 8 | 7 |
| Compares: issue times for the same target | 0 | 0 | 0 |
| Training-period curves shown (`in_sample_scores`) | 2 | 0 | 2 |

- Of the 15 papers that compare lead times, 8 do not state the training origin, 6 use sliding windows and 1 is `grid`. 12 score later dates only and 3 do not give the order of the split. One model for all leads: 6; one per lead: 2; both kinds: 2; not stated: 5.
- The 4 `gate` papers ([2] Aliullah, [9] Gabriele Marchesi, [16] Sultan Mahmud Chomon, [17] Arkadiusz Lipiecki) compare no lead or issue times and score later dates only.
- Of the 9 papers with sliding windows, 5 give a stride, always one hour.
- Without the 6 `grid` papers: 11 of 24 do not state the origin, 9 are sliding and 4 fixed.
- Model class: tsfm_finetune 12, mixed 6, neural_scratch 6, gbt 4, statistical 2. Venue: 21 arXiv, 9 journals. Confidence: high 19, medium 7, low 4.

**Sensitivity.** Four codes have low confidence: [2] Aliullah (fixed/gate), [12] Rui Liang (sliding), [15] Frank Kofi Owusu (fixed/grid), [26] Priyam Ganguly (fixed/grid). If all four origins are read as not stated, the counts become 15 not stated, 8 sliding, 3 `gate`, 4 `grid`. If row 9 (Marchesi) is read as not stated too: 16 not stated and 2 `gate`. The two foundation-model papers coded `gate` (rows 2 and 9) are both among these uncertain cases.

### Sample B, 16 counted tutorials

| Code | 16 counted | with Decathlon (17) |
|---|---|---|
| Origin: not stated | 12 | 13 |
| Origin: sliding or random | 4 | 4 |
| Origin: fixed | 0 | 0 |
| Not stated, library draws random windows | 5 | 6 |
| Not stated, library uses stride 1 | 3 | 3 |
| Not stated, no code to check | 4 | 4 |
| Evaluation: later dates only | 9 | 9 |
| Evaluation: none | 4 | 4 |
| Evaluation: not stated | 3 | 4 |
| Reported scores on the fine-tuning period: yes | 0 | 0 |
| Reported scores on the fine-tuning period: no | 9 | 9 |
| Reported scores on the fine-tuning period: no evaluation | 4 | 4 |
| Reported scores on the fine-tuning period: not stated | 3 | 4 |
| Compares lead times | 1 | 2 |
| Compares issue times | 0 | 0 |

Which data decide the saved checkpoint (16 counted): final step 4, later validation period 4, not stated 3, training loss 2, hosted service 2, a window inside the training range 1 (TimesFM example).

By model: 10 of the 12 named models have a sampler that can be read, and all 10 cover many origins by default. Six draw random windows (Chronos, Chronos-Bolt, Chronos-2, TimesFM, Lag-Llama, Toto), three use stride 1 (Moirai, TTM, MOMENT), and Time-MoE has a stride option with a loss at every step of the window. TimeGPT is a hosted service and TiRex has no tutorial. A single daily origin therefore needs a deliberate setting, such as `distance` in the Moirai builder.

## 10. Cases near the problem, with the context for a fair reading

No item of either sample compares two issue times for the same target, on training dates or on later ones. The cases below touch a part of the problem.

- **TimesFM example (row 3 of sample B), checkpoint choice on training dates.** The random training windows and the validation windows come from the same list `all_series` (`finetune_lora.py` L176-179), and validation is "the last window of each series" (L116), which the random windows can include (L91-96). The reported MAE is not affected in the same way: it uses 13 later weeks from a separate file.
- **Owusu (row 15 of sample A), probably in-sample parameters.** The variances are posterior means given y_1:T, the data end on 2 August 2018, and the scored week is 28 July to 2 August 2018. The text does not say where the estimation sample ends, so the code is `not_stated`. One model, one lead, no comparison of origins.
- **Ganguly (row 26), rows split at random.** Algorithm 1 calls `train_test_split(X, y, 0.2, 1)`. The function shuffles by default, but the paper does not say so, hence low confidence. If the rows were shuffled, the scored rows are not training rows, but their dates are training dates.
- **Neupane (row 14), intervals.** The conformal step is "back-tested on the last eight 30-day windows of its own training data". Whether the model was refitted without those windows is not said. The reported accuracy is on later dates.
- **Tuning on the test set, a different problem.** Wohlfender (row 24) says so openly (p. 20), and Fass (row 8) scores its grid for two simple means on the test set. Mauladdawilah (row 21) is contradictory.
- **Toto benchmark code (row 17 of sample B), from reading the code, not run.** Training stops 10 % of the shortest series plus 64 steps before the end (`gluonts_dataset.py` L178-181). Scoring starts 10 % of each series before the end (`evaluation/fev/evaluate.py` L95). A series more than 640 steps longer than the shortest one would have its first test steps inside the fine-tuning range. `rohlik_sales_1D` has series of up to 1,402 steps (median 1,046), so this is possible there. The data set of the tutorial (11 series of equal length) is not affected.

## 11. The Decathlon post

How Decathlon runs demand forecasting at scale with Chronos-2, 2026-08-28, https://aws.amazon.com/blogs/machine-learning/how-decathlon-runs-demand-forecasting-at-scale-with-chronos-2/

- **Window sampling:** not stated. The sample code passes `"fine_tune": True` to AutoGluon and nothing on windows. On the main branch of 22 December 2026, AutoGluon hands the training data to Chronos-2 (`models/chronos/chronos2.py` L384-385), which slices a random subsequence (`src/chronos/chronos2/dataset.py` L146-148). The post does not name a library version, and its code is an illustration, not necessarily the production code.
- **Refit:** "Every 6 months, a fine-tuning job built on AutoGluon adapts Chronos-2 to the latest data"; "In the intervening weeks, this step is skipped." The earlier system was retrained weekly.
- **Benchmark:** "101 rolling cutoffs spanning nearly 2 years (week 48 of 2022 to week 44 of 2024)", about 25,000 products per cutoff, WAPE at 12 and 52 weeks, with RMSE, bias and winning rates as additions. The fine-tuned variants also used "a low-frequency fine-tuning schedule (once every 6 months)".
- **Not given:** which data each fine-tuning run used relative to the cutoffs it was scored on. The natural reading is later dates only; the code is `not_stated`. The period of the production table (for example SEA, 12 weeks, 39 % to 28 %) is not given either.
- **Comparison:** two horizons with one model. No comparison of issue times.
- **Second-hand:** Decathlon's own article on medium.com returned 403. A search-engine summary of it gives fine-tuning in weeks 202247, 202325, 202352 and 202426, each version used until the next. The first is one week before the first cutoff, which would mean later dates only. This was not checked at the source.

## 12. Library source lines, sample B

| Row | Where the window placement is decided | Reference |
|---|---|---|
| 1 | random: chronos-forecasting src/chronos/chronos2/dataset.py L146-148 ('slice a random subsequence from the full series') | reached from autogluon models/chronos/chronos2.py L384-385; Chronos and Chronos-Bolt: models/chronos/utils.py L111-114, ExpectedNumInstanceSampler (random) |
| 2 | random: chronos-forecasting src/chronos/chronos2/dataset.py L146-148 ('slice a random subsequence from the full series') | called by Chronos2Pipeline.fit |
| 3 | random | own code: finetune_lora.py L91-96 |
| 4 | stride 1 | own config; src/uni2ts/data/builder/simple.py L435 |
| 5 | stride 1: tsfm_public/toolkit/time_series_preprocessor.py L957 (stride: int = 1) | same default in toolkit/dataset.py L43 |
| 6 | random: lag_llama/gluon/estimator.py L206-210 (branch update-gluonts), ExpectedNumInstanceSampler | GluonTS transform/sampler.py L129-172 |
| 7 | stride 1: momentfm/data/informer_dataset.py L13 (data_stride_len: int = 1) | L82-84 |
| 8 | not visible (hosted service) |  |
| 9 | stride option | own code: time_moe/datasets/time_moe_window_dataset.py L46, L61-67 |
| 11 | random | own code: toto/data/datamodule/finetune_datamodule.py L215-226, ExpectedNumInstanceSampler |
| 13 | random: linked repository, src/model/chronostraining.py L360-366, ExpectedNumInstanceSampler | aws-samples/Time-series-forecasting-with-LLM-based-foundation-models-and-scalable-AIOps-on-AWS |
| 14 | no code linked |  |
| 15 | stride 1: tsfm_public/toolkit/time_series_preprocessor.py L957 (stride: int = 1) | the page pins granite-tsfm v0.2.9; the default was read on the main branch |
| 16 | internal pipeline, no code linked |  |
| 17 | random: linked repository, toto/data/datamodule/finetune_datamodule.py L215-226, ExpectedNumInstanceSampler |  |
| 18 | not visible (hosted service) |  |
| 19 | random: chronos-forecasting src/chronos/chronos2/dataset.py L146-148 ('slice a random subsequence from the full series') | reached from autogluon models/chronos/chronos2.py L384-385 with the settings in the post's code sample |

Repository states read on 22 December 2026: chronos-forecasting 21338bbc48a9, autogluon 077daa65e5da, timesfm ea457bd17a31, uni2ts cfd46d4510ed, granite-tsfm 4033eaee2c55, moment 38f7310ad594, nixtla 10477a34a58b, Time-MoE 915bfda4c78a, tirex 5c54c94f78ca, toto 1d3e1c97ccf6, lag-llama branch update-gluonts.

## 13. Not verified

- No second coder, so agreement was not measured. The origin and evaluation codes of all papers were read again in context once.
- Row 24 (Wohlfender) was read as the medRxiv preprint, row 18 (Elashhab) as the repository copy.
- Window sampling inside TimeGPT (hosted), Google's TimesFM-FT and Salesforce's internal pipeline is not visible.
- Decathlon's own article on medium.com could not be opened (403), so its fine-tuning dates are second-hand.
- The Toto overlap was read from the code and not reproduced.
- Library defaults were read on current branches. Older releases may differ; the IBM page pins granite-tsfm v0.2.9.
- Figures were read only through their captions, so a training-period score that appears only inside a figure could be missed.

## 14. Rebuild

Run inside this folder: `python3 -I scripts/build.py .` and `python3 -I scripts/build_tutorials.py .` check every quote against the saved text and write the tables; `scripts/screening.py .` checks the log against the raw results; `scripts/make_notes.py .` writes this file. Raw replies are in `raw_search/`, saved texts in `text/` and `tut_text/`.
