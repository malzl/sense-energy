# 09 — Machine learning for healthcare systems and hospital operations, 2023 to 2026: what transfers to multi-site hospital meter forecasting

Scope: machine learning applied to hospital and health-system operations, foundation models in health (records, clinical time series, wearables, tabular, epidemic forecasting), hospital energy and estates, health-adjacent papers at machine-learning venues that rest on restricted data, and the evaluation practices of the health field. Read for transferable lessons, not for clinical content. Written 17 December 2026.

## How to read these notes

Each entry carries a verification tag.

- **[P]** primary source opened today (full text on PubMed Central, the publisher or agency page, or the preprint full text).
- **[A]** abstract or bibliographic record opened today (PubMed, arXiv, Crossref or OpenAlex record). Details beyond the abstract are not checked.
- **[S]** known only from a search-result summary; treat numbers as unconfirmed.
- **[M]** from memory (knowledge to about June 2026), not re-opened today.
- **[I]** internal project document (path given).

Limits. Nature and Springer pages refused automated reading, so Nature-family papers were read on PubMed Central where a copy exists. The NHS England statistics pages returned empty bodies; the granularity of public activity data is therefore taken from the project's own source survey of 15 September 2026 [I]. OpenAlex began to refuse requests part-way through, so a planned venue-by-venue sweep of energy journals was replaced by a narrower title search through Crossref. No citation, number or DOI below is invented. Section 7 lists what was not verified.

---

## 0. Short answers

| Question | Answer in one paragraph |
|---|---|
| 1. What made operations papers land? | A modest model with a strong validation design. The papers in Nature, Nature Communications, npj Digital Medicine and JAMA journals are distinguished by temporal test sets, several sites, a prospective or randomised phase, and a comparison with what the organisation already does. Model novelty is rarely the reason for acceptance. Where a foundation model was compared prospectively with an econometric model on hospital operations data, the econometric model won (Poursoltan et al. 2025). |
| 2. Zero-shot against trained models in health forecasting | Zero-shot time-series foundation models reach the middle to upper tier of expert models and do not beat the multi-model ensemble (Fiandrino et al. 2026, prospective, 2025/26 season). They lose to a locally fitted model when informative covariates exist. Their advantage is largest with short local history. Models pretrained on domain simulations (Mantis, CAPE) are the most successful recent route and the closest analogue to a synthetic prior for load. |
| 3. Hospital energy | The literature is annual, cross-sectional or single-site. Several 2025–2026 papers analyse England's health estate from annual returns, energy certificates and published strategies. A national Korean dataset (1,323 institutions, annual) appeared on 10 December 2026. No study with sub-daily measured data across many hospitals was found, in engineering journals or in Nature-family and Lancet journals. |
| 4. Restricted data at machine-learning venues | Accepted papers use one of five devices: a public benchmark that carries the claim; release of weights or a benchmark derived from the private source; external validation in a second organisation without re-fitting; a synthetic copy; or the private data as a strictly held-out test bed. |
| 5. Evaluation practices that transfer | Leave-one-organisation-out validation with the spread across sites and a prediction interval for a new site; a frozen-model test on data that did not exist at model-selection time; calibration by site and by regime; decision-linked scoring; a preregistered primary analysis; a reporting checklist. |

### What appeared in 2026 (verified today; most of it later than the author's knowledge, which ends about June 2026)

| Date | Item | Why it matters here |
|---|---|---|
| May 2026 | Aygün et al., "An AI system to help scientists write expert-level empirical software", Nature 654:909–916, DOI 10.1038/s41586-026-10658-6 [P] | A language model with tree search writes forecasting code. Fourteen generated strategies beat the CDC ensemble for COVID-19 hospitalisations in a retrospective test (mean weighted interval score 26 against 29); the paper notes that it ignores differences in the data available on the forecast date. The CDC's FluSight 2025–26 report names a team entry that cites this system as the best individual model [P]. |
| May 2026 | Ryu et al., Nature Communications 17:6337 [A] | Prospective, quasi-experimental test of an admission-prediction tool: output shown and hidden in alternating two-week blocks for 11 months, 54,394 visits, registered trial. |
| Jul 2026 | Shaktah et al., BMC Med Inform Decis Mak 26:364 [A] | TabPFN against twelve established methods on twelve clinical tasks: better than the best established model in 16.7 % of tasks. |
| Aug 2026 | Liu et al., CAPE, KDD 2026 [A]; Kennedy et al., PLOS Comput Biol 22:e1014644 [A] | Epidemic forecaster pretrained on compartmental simulations; UKHSA's evaluation of its 2024–25 winter forecasts. |
| Oct 2026 | Dudley et al., Mantis, PNAS 123:e2602542123 [A]; Cece et al., Int J Med Inform 219:106579 [A]; Chronos-2 extended version, arXiv 2610.41956 [A] | A forecaster trained only on mechanistic simulations; an audit of seven methods on 15 years of public NHS activity data in which nothing beats the seasonal-naive rule after correction; an epidemiology case study by the Chronos authors. |
| Nov 2026 | Fiandrino et al., medRxiv 10.64898/2026.11.24.26368762 [P]; Mantis 2, arXiv 2611.16935 [A]; Kaushik et al., Energy and Buildings 375:118487 [A]; Berlin et al., JAMA Netw Open 9:e2645376 [A] | First prospective test of six time-series foundation models inside the CDC hubs; when simulation helps and when it stops helping; national benchmarking of the NHS estate; mortality from the Texas power outages. |
| Dec 2026 | Oh et al., Scientific Data, 10.1038/s41597-026-08908-3 [A]; National Audit Office report on digital patient records [S]; NeurIPS 2026 benchmarks GlucoFM-Bench and SpatialEpiBench [A] | Open annual energy data for 1,323 Korean medical institutions; audit finding that most reported benefits of the Federated Data Platform are modelled; two health forecasting benchmarks in which simple baselines are hard to beat. |

---

## 1. Hospital and health-system operations

### 1.1 Health-system-scale prediction engines

**Jiang et al. (2023), NYUTron.** "Health system-scale language models are all-purpose prediction engines." *Nature* 619:357–362. DOI 10.1038/s41586-023-06160-y. [P]
- Data: 387,144 patients, 7.25 million clinical notes, 4.1 billion words, January 2011 to May 2020, four hospitals of one health system. Readmission fine-tuning set: 413,845 patients, 506,740 notes.
- Contribution: a language model pretrained on the system's own notes and fine-tuned for five operational tasks (30-day readmission, in-hospital mortality, comorbidity index, length of stay, insurance denial). Area under the curve 78.7 to 94.9 %, 5.4 to 14.7 points above structured baselines.
- Validation: a random test set and a later temporal test set are both reported: 84.13 % against 80.2 %. The gap is the paper's own measure of what random splits hide. Cross-site test (Manhattan and Brooklyn): local fine-tuning beat fine-tuning at the other site. Comparison with six physicians on 20 cases. Prospective single-arm, non-interventional run from January to April 2022 on 29,286 discharges: area under the curve 78.70 %, recall 82.3 %, precision 20.6 %.
- Access: records not public; a limited de-identified subset on request; code on GitHub; no statement on weights in the text read.

**Jiang et al. (2025), Lang1.** "Generalist foundation models are not clinical enough for hospital operations." arXiv 2511.13703. [A]
- Data: 80 billion clinical tokens from the same health system plus 627 billion web tokens; a benchmark (ReMedE) built from 668,331 notes with the same five tasks.
- Finding: zero-shot, general and specialised models score 36.6 to 71.7 % area under the curve on four of five tasks. After fine-tuning, the 1-billion-parameter in-domain model beats fine-tuned general models up to 70 times larger. Transfer to another health system is reported. The authors' conclusion: operational prediction needs supervised fine-tuning, and in-domain pretraining makes that fine-tuning cheaper.

**Waxler et al. (2025), Curiosity models on Epic Cosmos.** "Generative medical event models improve with scale." arXiv 2508.12104. [A]
- Data: 118 million patients, 115 billion medical events, from 310 health systems. Decoder-only models up to 1 billion parameters; a scaling-law study.
- Claim: zero-shot simulation of patient timelines matched or beat task-specific supervised models on 78 tasks including operations. Vendor preprint; no independent replication found.

**Na, Villalobos Carballo, Pauphilet et al. (2023).** "Patient outcome predictions improve operations at a large hospital network." arXiv 2305.15629. [A]
- Seven hospitals of one US network; models for discharge in 24 and 48 hours, intensive-care transfer, mortality, discharge destination (area under the curve 75.7 to 92.5 %, calibrated). Used daily by over 200 staff. Reported effect: length of stay 0.67 days shorter after adoption (before-and-after comparison). Journal publication not confirmed today.

**Rajkomar et al. (2018).** "Scalable and accurate deep learning with electronic health records." *npj Digital Medicine* 1:18. DOI 10.1038/s41746-018-0029-1. [A] The starting point of the genre: two hospitals, whole raw record, length of stay and readmission among the targets.

### 1.2 Emergency departments: arrivals, crowding, boarding, admission

**King et al. (2022).** "Machine learning for real-time aggregated prediction of hospital admission for emergency patients." *npj Digital Medicine* 5:104. DOI 10.1038/s41746-022-00649-y. [P]
- Data: one London teaching hospital, 213,985 visits, May 2019 to July 2021.
- Contribution: patient-level classifiers (twelve gradient-boosted models by elapsed time) aggregated into a probability distribution of beds needed in the next 4 and 8 hours, with a Poisson term for patients yet to arrive. The output is a distribution of an aggregate, which is what bed managers use.
- Validation: temporal split; only data available in real time; calibration plots of the predicted against observed distribution at each stage; comparison with the hospital's own six-week rolling average (mean absolute error 4.0 against 6.5 admissions). During COVID the gain shrank (4.2 against 4.9). Deployed: e-mails to bed planners four times a day.
- Access: data under trust approval; code public. Single site, stated as a limit.

**Poursoltan et al. (2025).** "Prospective comparison of econometric, machine learning, and foundation models for forecasting emergency department boarding patients." *npj Health Systems* 2:49. DOI 10.1038/s44401-025-00054-z. [P]
- Data: two emergency departments of one US health system, daily, October 2022 to October 2024. Covariates: scheduled surgery volume, hospital census, weekday.
- Design: six approaches run prospectively each morning for four months (July to October 2024), one to four days ahead, models re-estimated daily.
- Result (root mean square error, larger site, one day ahead): moving-average baseline 14.85; vector autoregression 8.76; gradient boosting 10.18; vector autoregression plus boosting 8.55; TimesFM zero-shot 14.54; TimesFM with covariate regression 8.66. At four days ahead zero-shot TimesFM (16.88) was worse than the baseline. At the smaller site, where covariates matter less, zero-shot TimesFM beat the baseline at every lead and was close to the vector autoregression.
- Deployed: the vector autoregression, in the system's control room. Limits noted in the paper or evident: two sites, no significance tests, interval calibration judged by eye, the live forecast may have changed the outcome.
- Lesson: the covariates that are known in advance carried the skill; the foundation model without them was a moving average.

**Ryu et al. (2026).** "Artificial intelligence for predicting hospital admissions from the emergency department: a prospective, quasi-experimental study." *Nature Communications* 17:6337. DOI 10.1038/s41467-026-72960-1. [A] The model's output was shown to and hidden from clinicians in alternating two-week blocks for 11 months (54,394 visits). Median length of stay fell by 12 minutes; no change in discharges per day; model discrimination stable (0.80 to 0.82). Registered (NCT05683899). The accuracy is ordinary; the design is the contribution.

**Hu et al. (2025).** "Implementing a prediction driven framework for emergency department nurse staffing." *npj Health Systems* 2:16. DOI 10.1038/s44401-025-00019-2. [A] Two-stage volume forecast (base and surge) drives staffing; before-and-after evaluation; hourly staffing cost fell by 162 US dollars without loss of throughput. Forecast error is reported next to the cost of acting on it.

**Rostami-Tabar, Browell and Svetunkov (2023).** "Probabilistic forecasting of hourly emergency department arrivals." *Health Systems* 13:133–149. DOI 10.1080/20476965.2023.2200526. [A] Generalised additive and exponential-smoothing models, 48 hours ahead, scored by pinball loss against Prophet, TBATS and Poisson regression.

**Tuominen et al. (2024).** "Forecasting emergency department occupancy with advanced machine learning models and multivariable input." *International Journal of Forecasting* 40:1410–1420. DOI 10.1016/j.ijforecast.2023.12.002. [A] One Finnish hospital; gradient boosting and N-BEATS against statistical references (summary from search [S]).

**Vollmer et al. (2021).** "A unified machine learning approach to time series forecasting applied to demand at emergency departments." *BMC Emergency Medicine* 21. DOI 10.1186/s12873-020-00395-y. [A] Two London hospitals, eight years; "linear models often outperform machine learning methods".

**Petravić et al. (2025).** Updated systematic review of emergency-arrival forecasting with external variables. *BMC Emergency Medicine* 25:106. DOI 10.1186/s12873-025-01250-8. [A] Thirty studies; weather and calendar the usual covariates; "none of the studies followed reporting guidelines and model code was seldom published"; the authors call for external validation.

**Lino et al. (2026), HierSTT.** "Hierarchical spatio-temporal transformer for coherent emergency department forecasting." arXiv 2607.27106 (workshop at ECML PKDD 2026). [A] Introduces a national Portuguese dataset: 81 hospitals in 5 regional administrations, forecast jointly at hospital, region and nation. Whether the data are openly downloadable was not checked. A public panel with the same shape as ours (units inside organisations inside a nation).

### 1.3 Beds, occupancy and capacity, including COVID-19

**Meakin et al. (2022).** "Comparative assessment of methods for short-term forecasts of COVID-19 hospital admissions in England at the local level." *BMC Medicine* 20:86. DOI 10.1186/s12916-022-02271-x. [P]
- Data: daily admissions for 129 NHS trusts, August 2020 to April 2021, all public; cases by local authority mapped to trusts.
- Design: weekly real-time forecasts on 30 dates, 1 to 14 days ahead; three simple models, their unweighted mean, and a no-change baseline; weighted interval score relative to the baseline.
- Results: the mean ensemble beat the baseline in 84 % of trust-and-date combinations, for 128 of 129 trusts at 7 days, and was the only model to beat it on all 30 dates. Individual models ranked first more often but were less consistent. With the true future cases given, the convolution model's error at 14 days fell by 38 % and the ensemble's by about 15 %: the paper separates model error from covariate-forecast error.
- Reporting: every result by trust and by date, not only pooled. Code and data public.

**Meakin and Funk (2024).** "Quantifying the impact of hospital catchment area definitions on hospital admissions forecasts." *BMC Medicine* 22:163. DOI 10.1186/s12916-024-03369-0. [A] How the mapping from local covariates to trusts changes forecast skill.

**Overton et al. (2022), EpiBeds.** *PLOS Computational Biology* 18:e1010406. DOI 10.1371/journal.pcbi.1010406. [A] Compartmental model of hospital burden in England, fitted to several data streams.

**Klein et al. (2023).** "Forecasting hospital-level COVID-19 admissions using real-time mobility data." *Communications Medicine* 3. DOI 10.1038/s43856-023-00253-5. [A] Hospital-level admissions with mobility as a leading signal.

**Tobin et al. (2025).** "A modular approach to forecasting COVID-19 hospital bed occupancy." *Communications Medicine* 5:349. DOI 10.1038/s43856-025-01086-0. [A] Australia, eight jurisdictions, 21-day forecasts reported weekly to national committees. Occupancy model takes an independent case forecast as input. Finding: biased low just before peaks, high just after.

**Eyles et al. (2022).** "Can we accurately forecast non-elective bed occupancy and admissions in the NHS?" *BMJ Open* 12:e056523. DOI 10.1136/bmjopen-2021-056523. [A] One trust, seasonal ARIMA, six-week horizon.

**Palacios et al. (2026).** "Bed occupancy forecast for decision-making during periods of high hospital pressure." *International Journal of Medical Informatics* 220:106585. DOI 10.1016/j.ijmedinf.2026.106585. [A] Two hospitals around Bristol; the target is the probability that occupancy crosses a threshold within seven days, from an equal-weight ensemble; deployed with a dashboard. Weighting schemes made no difference.

**Bertsimas et al. (2022).** "Predicting inpatient flow at a major hospital using interpretable analytics." *Manufacturing and Service Operations Management* 24:2809–2824. DOI 10.1287/msom.2021.0971. [A]

### 1.4 Winter pressures: the UK Health Security Agency's operational forecasts

**Mellor et al. (2023).** "Forecasting influenza hospital admissions within English sub-regions using hierarchical generalised additive models." *Communications Medicine* 3:190. DOI 10.1038/s43856-023-00424-4. [A] Multi-level spatio-temporal splines; beats ARIMA and Prophet at every geographic scale for the 2022–23 wave; scored by interval score, coverage and bias by epidemic phase.

**Mellor et al. (2025).** "Forecasting COVID-19, influenza, and RSV hospitalizations over winter 2023–4 in England." *International Journal of Epidemiology* 54:dyaf066. DOI 10.1093/ije/dyaf066. [A] Real-time ensembles for admissions and bed occupancy two weeks ahead, national and regional, delivered to system managers. National mean absolute percentage errors 27.3 %, 30.9 % and 15.7 %; 90 % interval coverage 0.439, 0.807 and 0.779. The authors report the under-coverage and say more diverse models would have helped.

**Kennedy et al. (2026).** "Evaluation of short-term multi-target respiratory forecasts over winter 2024–25 in England using sub-ensemble contribution analyses." *PLOS Computational Biology* 22:e1014644. DOI 10.1371/journal.pcbi.1014644. [A] Scores each model by the expected change in ensemble score when it is added; shows a trade-off between count accuracy and trend-direction accuracy. Operational ensembles were not always better than retrospective sub-ensembles.

**Morbey et al. (2025).** "Using machine learning to forecast peak health care service demand in real-time during the 2022–23 winter season." *PLOS ONE* 20:e0292829. DOI 10.1371/journal.pone.0292829. [A] Syndromic indicators, peak timing and height up to 28 days ahead, intervals that widen with the level.

### 1.5 Ambulance demand

**Monks et al. (2023).** "Forecasting the daily demand for emergency medical ambulances in England and Wales: a benchmark model and external validation." *BMC Med Inform Decis Mak* 23:117. DOI 10.1186/s12911-023-02218-z. [A] A benchmark chosen from 15 standard methods on eight series in the South West, then validated on 13 series from London, Yorkshire and Wales. Scaled error 0.68 in development and 0.73 in external validation, with interval coverage reported for both. Implemented in the South West. A forecasting paper built around external validation of a simple model.

**Rostami-Tabar and Hyndman (2024).** "Hierarchical time series forecasting in emergency medical services." *Journal of Service Research* 28:278–295. DOI 10.1177/10946705241232169. [A] Daily incidents of one British ambulance service by nature, priority, health board and control area; reconciliation gives coherent point and probabilistic forecasts; an ensemble beats every member.

### 1.6 Theatres and staffing

**Strömblad et al. (2021).** *JAMA Surgery* 156:315–321. DOI 10.1001/jamasurg.2020.6361. [A] Randomised trial of machine-learning predictions of surgical duration, 683 patients, two campuses. Mean absolute error 49.5 against 59.3 minutes; patient wait fell by 33.1 minutes. Registered (NCT03471377). The reference design for showing operational effect.

**Zaribafzadeh et al. (2023).** *Annals of Surgery* 278:890–895. DOI 10.1097/SLA.0000000000005936. [A] Case-length model using only data available when the case is booked; asymmetric loss to balance over- and under-prediction; prospective comparison with schedulers over 33,815 cases.

### 1.7 NHS platforms, public data and governance

- **NHS England and Faculty, A&E admissions forecasting tool.** Forecasts up to three weeks ahead from history, season, weather and holidays, by age band. Sources differ on roll-out (50 organisations or all trusts). No peer-reviewed evaluation found. [S]
- **Federated Data Platform.** An independent evaluation by Imperial College Projects is commissioned. The National Audit Office report of December 2026 says the benefits are hard to isolate and that over 90 % of reported benefits rest on modelling; the Office for Statistics Regulation raised concerns about causal claims for two products. [S]
- **Cece, Köse and Elmas (2026).** "Forecasting NHS hospital demand under two structural breaks: a multiple-comparison-corrected audit of seven forecasting methods on 15 years of public data." *Int J Med Inform* 219:106579. DOI 10.1016/j.ijmedinf.2026.106579. [A] Monthly emergency activity (189 months) and 52 quarters of bed occupancy. With rolling-origin evaluation, Diebold–Mariano tests and Holm correction, no method beat the seasonal-naive rule; the apparent advantage of machine learning held only against a weaker three-year-mean baseline. Shows both what the public activity data allow (monthly, national) and how such a comparison should be tested.
- **Foresight at national scale.** A generative model trained on de-identified records of about 57 million people inside NHS England's secure environment was paused in June 2025 after general-practice bodies said they had not been told their data were used; a complaint to the regulator followed. Status after mid-2025 not checked. [S]
- **OpenSAFELY.** Williamson et al. (2020), *Nature* 584:430–436. DOI 10.1038/s41586-020-2521-4. [A] Analysis of 17 million records inside the data holder's environment with all code public [M for the design details]. The NHS precedent for "restricted data, open method".

### 1.8 Reading across

1. The unit of contribution is the evaluation design. Temporal test, external sites, prospective or randomised phase, comparison with current practice.
2. Aggregated probabilistic outputs for a decision (beds in the next eight hours, probability of crossing a capacity threshold) are valued above point accuracy.
3. Ensembles of simple models are the operational standard in England (UKHSA) and in the CDC hubs. Consistency across sites and dates is reported as a result in its own right.
4. Forecasts fail at turning points; the better papers show this by phase.
5. Covariates known in advance decide whether a general pretrained model is competitive.
6. Operational benefit is measured in very few papers; most report accuracy only. The ones that measure it use randomisation, alternating blocks or before-and-after designs.

---

## 2. Foundation models in health

### 2.1 Electronic health records and generative models of patient trajectories

**Shmatko et al. (2025), Delphi-2M.** "Learning the natural history of human disease with generative transformers." *Nature* 647:248–256. DOI 10.1038/s41586-025-09529-3. [P]
- Training: 402,799 UK Biobank participants (80 %); 100,639 for validation; longitudinal test on 471,057.
- External validation: Danish registries, 1.93 million people, "no retraining or adjustments". Mean area under the curve 0.67 in Denmark against 0.69 internally; per-disease correlation 0.76.
- Synthetic data: a model trained only on 400,000 sampled trajectories reached 0.74, three points below the original; sampled trajectories were no closer to training records than validation records were.
- Access: code public; checkpoint through UK Biobank's controlled access; Danish analysis inside the Danish secure environment.
- Biases stated by the authors: volunteer selection, no deaths before recruitment, artefacts from which data source recorded a diagnosis, poor modelling above age 80.

**Kraljevic et al. (2024), Foresight.** *Lancet Digital Health* 6:e281–e290. DOI 10.1016/S2589-7500(24)00025-6. [A] Generative transformer over coded concepts extracted from free text at two London trusts and MIMIC-III. Its national successor is the paused project in 1.7.

**Renc et al. (2024), ETHOS.** "Zero shot health trajectory prediction using transformer." *npj Digital Medicine* 7:256. DOI 10.1038/s41746-024-01235-0. [A] Tokenised patient timelines; predictions by simulation without task labels.

**Steinberg et al. (2024), MOTOR.** ICLR 2024, arXiv 2301.03150. [A] Time-to-event pretraining on up to 55 million patient records; 19 tasks on three databases; released a 143-million-parameter model for research use.

**Wornow et al. (2023), EHRSHOT.** NeurIPS 2023 Datasets and Benchmarks, arXiv 2307.02028. [A] Released de-identified longitudinal records of 6,739 patients, the weights of a 141-million-parameter model pretrained on 2.57 million patients, and 15 few-shot tasks, under a research data use agreement.

**Guo et al. (2024).** "A multi-center study on the adaptability of a shared foundation model for electronic health records." *npj Digital Medicine* 7:171. DOI 10.1038/s41746-024-01166-w. [A] The Stanford model taken to a Canadian children's hospital and to MIMIC-IV. Off the shelf it matched locally trained gradient boosting that used all data and was 13 % better with few labels; with continued pretraining on local data it needed under 1 % of the training examples to match.

**Gao et al. (2025).** "Count-based approaches remain strong." arXiv 2511.00782. [A] On EHRSHOT, count features with LightGBM or TabPFN split the wins with a language-model pipeline.

**Wornow et al. (2023).** "The shaky foundations of large language models and foundation models for electronic health records." *npj Digital Medicine* 6:135. DOI 10.1038/s41746-023-00879-8. [A] Review of 84 models: most trained on small or narrow data and evaluated on tasks that say little about usefulness to a health system.

**Savcisens et al. (2024), life2vec.** *Nature Computational Science* 4:43–56. DOI 10.1038/s43588-023-00573-5. [A] Sequences of life events from Danish registries; restricted data, general framing.

**Tonekaboni et al. (2025).** "An investigation of memorization risk in healthcare foundation models." NeurIPS 2025, arXiv 2510.12950. [A] Black-box tests for memorisation in models trained on structured records. Relevant to any plan to release weights trained on restricted data.

### 2.2 Clinical time series, wearables and glucose

- **MIRA** (Li et al., NeurIPS 2025, arXiv 2506.07584) [A]: medical time-series forecaster for irregular sampling, pretrained on 454 billion points of public data; errors 10 % lower out of distribution and 7 % in distribution than zero-shot and fine-tuned baselines.
- **Apple, wearable biosignals** (Abbaspourazad et al., ICLR 2024, arXiv 2312.05409) [A]: self-supervised models on about 141,000 participants of a consented study. **Apple, behavioural data** (Erturk et al., ICML 2025, arXiv 2507.00191) [A]: 2.5 billion hours from 162,000 people, 57 tasks. Both rest entirely on private data.
- **Google, Large Sensor Model** (Narayanswamy et al., ICLR 2025, arXiv 2410.13638) [A]: 40 million hours from 165,000 people; the paper is framed as scaling laws across compute, data and model size.
- **PaPaGei** (ICLR 2025, arXiv 2410.20542) [A, title and venue only]: open models for optical pulse signals.
- **GluFormer** (Lutsker et al., *Nature* 650:978–986, 2026, DOI 10.1038/s41586-025-09925-9) [A]: trained on 10 million glucose readings from 10,812 adults; transfers to 19 external cohorts in 5 countries with 8 devices.
- **GlucoFM-Bench** (Lu et al., NeurIPS 2026 Evaluations and Datasets, arXiv 2606.06881) [A]: eight model families on 15 public datasets, 1,117 people. The best zero-shot model (Chronos-2, TimesFM) is within 5 % of the best fully trained model; with abundant data a small LSTM is 4 to 21 % better; errors concentrate in the low and high glucose ranges.
- **Ji et al.** "Can we generate portable representations for clinical time series data using LLMs?" ICLR 2026, arXiv 2603.23987 [A]: three intensive-care cohorts; the claim is a smaller drop when a predictor moves to a new hospital.
- **Yet Another ICU Benchmark** (van de Water et al., ICLR 2024, arXiv 2306.05109) [A]: four public intensive-care datasets; "the choice of dataset, cohort definition, and preprocessing have a major impact on the prediction performance — often more so than model class".
- **Rockenschaub et al. (2024)**, *Critical Care Medicine* 52:1710–1721, DOI 10.1097/CCM.0000000000006359 [A]: 334,812 stays in four datasets. Discrimination dropped by up to 0.200 at a new hospital. Training on several hospitals reduced the drop; dedicated generalisation methods did not help. "Good performance at a new hospital still depended on the inclusion of compatible hospitals during training."
- **DeepEHR** (arXiv 2612.09222, December 2026) [A]: intensive-care model on eight harmonised public databases, 47 tasks.
- Seen by title and venue only: AnyPPG (KDD 2026), "A robust PPG foundation model using multimodal physiological supervision" (ICML 2026), SensorLM (NeurIPS 2025), an electrocardiogram language model (ICLR 2025), "Time-Conditioned Foreseeing: an EHR-specific foundation model for irregular dynamics and calendrical time" (ICML 2026), MoRGen and TwinWeaver (ICML 2026, listed in note 06), and the ICML 2026 position paper "Time-series foundation models require explicit domain-level benchmarks". The last title states a demand that a domain benchmark with a restricted test bed would meet; its text was not opened.

### 2.3 Tabular foundation models in clinical prediction

- **Hollmann et al. (2025)**, TabPFN, *Nature* 637:319–326, DOI 10.1038/s41586-024-08328-6 [A].
- **Shaktah et al. (2026)**, "Established machine learning matches tabular foundation models in clinical predictions", DOI 10.1186/s12911-026-03654-3 [A]: twelve tasks, cohorts of 788 to 139,528 patients; TabPFN beat the best established model in 16.7 % of tasks, most differences within ±0.02, median run time 5.5 times longer.
- **Wu et al. (2026)**, *iScience* 29:115654 [A]: ten models, eight hospital datasets; boosted trees and TabPFN form the top tier, other tabular deep models unstable.
- **Varghese et al. (2025)**, *npj Digital Medicine* 8:547 [A]: a multinational derivation and validation study that uses a tabular foundation model for opioid consumption after surgery.
- Reading: in clinical prediction TabPFN is a competitive default for small tables, not a step change. Papers that claimed more were answered within a year by benchmark papers with bootstrapped comparisons.

### 2.4 Epidemic forecasting and the forecast hubs

**Fiandrino et al. (2026).** "Are time series foundation models the new frontier for operational epidemic forecasting?" medRxiv, 25 November 2026, DOI 10.64898/2026.11.24.26368762. The author list includes forecasters known from the CDC hubs [M for affiliations]. [P]
- Design: six models (Chronos-2, Lag-Llama, Moirai-2, TabPFN-TS, TimeGPT, TimesFM) run zero-shot and prospectively through the 2025/26 season on weekly influenza and COVID-19 hospital admissions for the nation and 52 jurisdictions, compared with every model submitted to the two CDC hubs; 2024/25 re-run retrospectively. Input: the admissions series since 2020/21 only, no covariates.
- Influenza hub, 47 models: Chronos-2 ranked 13th and TimesFM 16th on relative log weighted interval score; the hub ensemble ranked 7th; TimeGPT 12th on absolute error and 39th on interval score; Lag-Llama last. COVID-19 hub: TabPFN-TS 6th, TimesFM 8th, Chronos-2 9th, ensemble 3rd (the page summary gave inconsistent totals for the number of models).
- By phase: results differ between increasing and decreasing phases and the pattern reversed between the two seasons.
- Conclusion: performance is "highly heterogeneous across diseases, locations, epidemic phases, and seasons"; the best models match the ensemble in some instances and "none does so consistently"; the ensemble "remains the most reliable strategy".
- Limits stated: zero-shot only, no covariates, some outputs needed repair (crossing quantiles, negative values).

**CDC FluSight evaluations.** 2025–26 report [P]: 39 models met the inclusion criteria; 33 beat the baseline; the ensemble ranked 7th and was one of 12 models that beat the baseline in every jurisdiction; the best individual model (Google_SAI-FluEns) is described there with a reference to the system of Aygün et al. **Mathis et al. (2024)**, *Nature Communications* 15:6289, DOI 10.1038/s41467-024-50601-9 [P]: in 2021–22 six of 23 models beat the baseline, in 2022–23 twelve of 18; the ensemble ranked 2nd and 5th; almost all models were overconfident (ensemble 95 % coverage 83 to 89 % and 78 to 86 %); performance fell in periods of rapid change; in 2022–23 relative scores by state ranged from 0.32 to 12.35 across models, against 0.63 to 1.00 for the ensemble. An evaluation-only forecasting paper in the journal the team's second paper is aimed at.

**Hub canon.** Cramer et al. (2022), *PNAS* 119:e2113561119 [A]: the ensemble was the most consistently accurate; two thirds of 27 models beat the naive baseline. Sherratt et al. (2023), *eLife* 12:e81916 [A]: European hub, ensemble better than 83 % of models for cases. Lopez et al. (2024), *PLOS Comput Biol* 20:e1011200 [A]: 9.7 million case forecasts; 95 % coverage fell below 50 % in growth phases; "even the most accurate case forecasts were unreliable in key phases". Bracher et al. (2021), *PLOS Comput Biol* 17:e1008618 [A]: the weighted interval score.

**Dudley et al. (2026), Mantis.** *PNAS* 123:e2602542123. [A] Trained entirely on mechanistic simulations, no real data. Compared with 78 models on 16 diseases; lower absolute error than every model of the COVID-19 hub in an early-pandemic backtest; top two elsewhere; generalised to transmission routes absent from training. **Mantis 2**, arXiv 2611.16935 [A]: the mix of simulated and observed training data was varied. Simulation-rich training "was particularly valuable with limited local history, and its relative advantage diminished as more observations became available"; it also reduced exceptionally large errors.

**Liu et al. (2026), CAPE.** KDD 2026, DOI 10.1145/3770855.3818928. [A] Pretraining on simulated compartmental dynamics with learned "compartment prototypes"; zero-shot on 17 diseases; code public.

**Other 2026 evidence.** Kalahasti et al., *Epidemics* 55:100916 [A]: five foundation models on influenza, RSV, chickenpox, dengue; better than standard implementations of established models on limited and irregular data. Jafari et al., arXiv 2606.19560 [A]: a mixture of pretrained forecasters is best; language-model-based forecasters underperform numerical ones. EpiCastBench, arXiv 2605.11598 [A]: 40 public datasets; pretrained models are favourable in aggregate; good distributional scores do not imply calibrated intervals. SpatialEpiBench, NeurIPS 2026, arXiv 2605.06530 [A]: 11 datasets with rolling evaluation; "most methods underperform a simple last-value baseline from 1 day to 1 month ahead". Chronos-2 extended version, arXiv 2610.41956 [A]: the authors report it "matches or surpasses specialized methods" in an infectious-disease case study.

**European hub.** Evaluations of the ECDC's RespiCast hub for 2023/24 and 2024/25 report that the ensemble beat the persistence baseline and most individual models in most countries and rounds, with scores that vary by country. The Chronos-2 extended paper compares zero-shot Chronos-2 with the hub ensemble and reports competitive short-term skill and better skill at longer leads for one indicator; a zero-shot Chronos-2 entry is listed among the hub's models. No independent evaluation of foundation models in the European hub was found. [S]

**At machine-learning venues.** "How (not) to hybridize neural and mechanistic models for epidemiological forecasting" (ICML 2026, arXiv 2602.06323) [A]; EpiDiff (ICML 2026) [venue list in note 06]; "Epidemiology-aware neural ODE" (ICML 2025) [A, title]; Du et al. (2025), *Nature Computational Science* 5:467–480 [A], language models for real-time forecasting with text; Arık et al. (2021), *npj Digital Medicine* 4:146 [A], prospective evaluation of a company's COVID-19 forecasts in the US and Japan.

### 2.5 What is established about zero-shot against trained models in health forecasting

1. **Aggregate surveillance series.** Zero-shot models sit in the upper-middle of expert fields and below the ensemble, with rank that changes by disease, place, phase and season [P, Fiandrino]. On benchmarks with rolling evaluation, simple references remain hard to beat [A, SpatialEpiBench; P, Mathis].
2. **Domain priors.** Pretraining on mechanistic simulations works and is published in PNAS and at KDD. The gain is largest with little local history and shrinks with more [A, Mantis 2].
3. **Hospital operations with covariates.** A local econometric model beat zero-shot TimesFM; adding the covariates to the foundation model closed most of the gap at one day ahead [P, Poursoltan]. Zero-shot language models fail on operational tasks and need supervised fine-tuning [A, Lang1].
4. **Dense physiological signals.** Zero-shot is within about 5 % of the best trained model; small trained networks win when data are abundant; errors concentrate in the extremes [A, GlucoFM-Bench].
5. **Records and tables.** The benefit of pretrained models is label efficiency and smaller loss under shift, not higher accuracy than boosted trees with full data [A, Guo; A, Gao; A, Shaktah]. The one claim of zero-shot parity at very large scale is a vendor preprint [A, Waxler].
6. **Coarse public activity data.** On monthly national NHS series nothing beats seasonal-naive after correction for multiple comparisons [A, Cece].

The same picture holds in the energy notes (file 04): zero-shot with covariates is the consensus baseline, trained models with fresh covariates win on feeders, special days are the weak point.

---

## 3. Hospital energy, estates and infrastructure

Forecasting studies on hospital load are covered in note 04, section 2.4 (seventeen prediction studies in a 2023 systematic review; single-site studies; no multi-hospital study). This section adds the estates, policy, activity and resilience literature and the 2026 items.

### 3.1 England's estate, from the annual estates returns

| Paper | Data | Finding | Tag |
|---|---|---|---|
| Kaushik, Elnaklah and Shashwat (2026). "National benchmarking of operational energy and carbon performance in England's NHS estate." *Energy and Buildings* 375:118487. DOI 10.1016/j.enbuild.2026.118487 | Six annual waves of the returns, 2018/19 to 2023/24; 9,107 site-years; 229 trusts; linked to hourly weather | Energy intensity flat (426.5 to 422.1 kWh/m² a year). Gas intensity at continuing sites up 6.0 %. Carbon intensity down 9.2 %, and grid decarbonisation alone accounts for more than that fall. Gas is 74.2 % of estate energy. On current trends 6 of 209 trusts reach the 2040 threshold. | [A] |
| Butt (2026). "Exploring energy use intensity correlations in England's NHS acute hospitals." *Buildings* 16:1782. DOI 10.3390/buildings16091782 | Returns 2018/19 to 2024/25; 1,104 acute sites | Share of clinical floor area has the strongest association with intensity (r = 0.52); building age is weak; backlog intensity r = 0.23. Stated as exploratory. Reports a mean intensity of 211 kWh/m², which does not match Kaushik's figure; the definitions were not reconciled today. | [A] |
| Amamou et al. (2025). "Net zero in healthcare buildings: lessons from assessing the strategies of 214 NHS trusts." *Building and Environment* 278:112966. DOI 10.1016/j.buildenv.2025.112966 | Published strategies of 214 trusts | Mean scores: credibility 54 %, ambition 41 %, feasibility 8 %. | [A] |
| Dong et al. (2025, 2026). *Building and Environment* 274:112794 and 304:114997 | Energy certificates for primary-care buildings in England and Wales, against measured annual consumption | A surrogate-plus-residual model predicts annual gas and electricity across the stock and scores refurbishment options. | [A] |
| Xi, Zhang and Veronesi (2026). *Technological Forecasting and Social Change* 225:124519 | 118 foundation trusts, 2016 to 2021, fixed effects | Managerial attention to digital transformation goes with higher energy intensity. | [A] |
| Tennison et al. (2021). *Lancet Planetary Health* 5:e84–e92. DOI 10.1016/S2542-5196(20)30271-0 | National accounts, 1990 to 2019 | 25 Mt CO₂e in 2019; 62 % supply chain, 24 % direct delivery of care; 26 % below 1990. | [A] |
| Morgenstern et al. (2016). "Benchmarking acute hospitals: composite electricity targets based on departmental consumption intensities?" *Energy and Buildings* 118:277–290 | On-site measurements by department | Theatres, laboratories, imaging and radiotherapy far exceed the benchmarks; wards and day clinics fit them. Proposes benchmarks composed by departmental mix. | [A] |

All of this work has annual resolution. None uses meter readings.

### 3.2 Other countries and open data

- **Oh et al. (2026).** "A nationwide dataset of energy consumption and operational characteristics for South Korean medical institutions." *Scientific Data*, 10 December 2026, DOI 10.1038/s41597-026-08908-3. [A] 1,323 inpatient institutions, 2018 to 2021, annual energy by source, building and operating characteristics, degree days. The first open national hospital energy panel found; annual only.
- **Cygańska and Kludacz-Alessandri (2021, 2024).** *Energies* 14:7585; *Sustainability* 16:9153. [A] All Polish hospitals, 2010 to 2019, annual reports (3,061 hospital reports). Energy rises with doctors, beds and operations; larger hospitals use less per unit of activity.
- **Chen-Xu et al. (2024).** Cochrane protocol, "Interventions for increasing energy efficiency in hospitals", DOI 10.1002/14651858.CD015693. [A] Protocol only; no results yet found.

### 3.3 Forecasting studies added to note 04

- Taha et al. (2023), *Future Internet* 15:134 [A]: one NHS hospital, nine algorithms, LSTM best. Zhao et al. (2024), *Energy and Buildings* 325:115006 [A, title]: decomposition hybrid, one general hospital. Boonsompan and Woradit (2026) [A, title]: transformer, hospital short-term load.
- An arXiv query for hospital electricity forecasting with foundation or zero-shot models returned nothing. [A]

### 3.4 Clinical activity and energy

- **Between hospitals, annual data:** energy scales with beds, staff and operations (Cygańska) and with clinical floor share (Butt); departments differ by large factors (Morgenstern).
- **Equipment:** Heye et al. (2023), *Radiology* 307:e230162 [A]: monitoring of devices that draw power while not in productive use, with a focus on radiology. Christiansen et al. (2015), *Energy and Buildings* 107:392–406 [A, title]: plug loads of hospital laboratories. MacNeill et al. (2017), *Lancet Planetary Health* 1:e381–e388 [A, title]: operating theatres in three health systems.
- **Within a hospital over time:** no published study was found that relates day-to-day activity to electricity across many sites.
- **The project's own result [I: results/reports/findings_map.md, finding 2.6]:** no measurable effect of patient activity on electricity. Doctors' strikes −0.4 % (−1.6 to +0.8) on 34 weekdays at 132 sites; visitor elasticity 0.00 at three sites; occupied beds by quarter, correlation −0.04 over 19 trusts.
- The contrast between the two (activity explains differences between hospitals; activity does not move a hospital's demand from day to day) is not stated in the literature found. Reviews of hospital energy prediction name occupancy as a main predictor (note 04).

### 3.5 Heat, climate and resilience

- **Brooks et al. (2023).** *BMJ Open* 13:e068298. [A] Fourteen interviews with NHS staff on the hot summer of 2019: disruption to services, facilities and equipment; discomfort; conflict between heat measures and infection control.
- **Fifield et al. (2018).** *Building and Environment* 141:28–44. [A] Two modular wards in Bradford, monitored: 289 kWh/m² a year, yet patient rooms overheated and temporary air conditioning was installed. A measured case that low energy use and overheating go together.
- **Guy's and St Thomas', July 2022.** Both data centres failed in the heat wave. The trust's review found no single cause, known sub-optimal cooling since 2018, a cost of 1.4 million pounds and a recovery slowed by 371 legacy systems. [S]
- **Alho et al. (2024).** *Lancet Planetary Health* 8:e318–e326. [A] Portugal, 12 million admissions, 278 counties, 2000 to 2018: admissions 18.9 % higher on heat-wave days (rate ratio 1.189, 1.179 to 1.198).
- **Berlin et al. (2026).** *JAMA Network Open* 9:e2645376. [A] Texas, February 2021: 2.94 excess deaths per 10,000 Medicare beneficiaries in the storm week; no excess in the counties with the fewest outages. Stone et al. (2023), *Environmental Science and Technology* [A, title]: blackouts during heat waves.
- **Hospital power supply:** Hirwa et al. (2023), *Applied Energy* [A, title], microgrid design for a South African hospital; Mustapha et al. (2025), *The Lancet* [A, title], 100 days without electricity at a Nigerian teaching hospital.
- **Top journals, 2022 to 2026.** A Crossref title search in Nature Energy, Nature Sustainability, Nature Climate Change, Joule, Nature Communications, Lancet Planetary Health, BMJ and Nature Medicine found carbon-footprint and policy papers (for example the measurement framework of the Lancet Commission on Sustainable Health Care, 2026, and "Analysing health system capacity and preparedness for climate change", Nature Climate Change, 2024) and no paper that uses measured sub-daily energy data from hospitals. Title search only, not exhaustive. [A]

### 3.6 Gaps

1. No multi-site study of hospital electricity at sub-daily resolution.
2. No test of activity against demand within sites.
3. No measured cooling response of hospitals to heat across an estate; the overheating literature is ward-level monitoring and interviews.
4. No evaluation of pretrained forecasters on hospital load.
5. Resilience is studied from the health-outcome side or by single-site design; the load side (minimum load, peak against capacity, coincidence with system stress) is not described.

Gaps 1 to 3 and 5 belong to the descriptive paper. Gap 4 alone does not carry a machine-learning paper (note 04 reaches the same conclusion).

---

## 4. Restricted health-system data at machine-learning venues and in Nature-family journals

Note 06, section 6, covers how reviewers treat private data in general. The table adds the health precedents.

| Paper and venue | Restricted data | Public counterpart | How generality was framed | Reproducibility and governance |
|---|---|---|---|---|
| NYUTron, Nature 2023 [P] | Notes of one health system | MIMIC-III and i2b2 for external checks | One model, five operational tasks; "all-purpose engine" | Code public; limited subset on request; prospective run in production |
| Delphi-2M, Nature 2025 [P] | UK Biobank | Danish registries (restricted, another country) | One model for more than 1,000 diseases; parameters unchanged abroad | Code public; checkpoint under controlled access; synthetic trajectories with a closeness test; biases listed |
| EHRSHOT, NeurIPS 2023; MOTOR, ICLR 2024; Guo et al., npj Digital Medicine 2024 [A] | Stanford records | A released de-identified subset, released weights, MIMIC-IV | Label efficiency and portability to other hospitals | Data use agreement; the released weights were re-tested at another hospital |
| Apple, ICLR 2024 and ICML 2025; Google, ICLR 2025 [A] | Company study data, 141,000 to 165,000 people | None in the abstracts | Scale, breadth of tasks (57), scaling laws | Release not stated in the abstracts |
| GluFormer, Nature 2026 [A] | Training cohort of 10,812 adults | 19 external cohorts, 5 countries, 8 devices | Transfer across populations and devices | — |
| Seizure-detection benchmark, ICML 2026 (arXiv 2505.18191) [A] | 4,360 hours from 65 subjects, never released | None; the 28 algorithms were collected through a competition | The private data are the untouched test bed for 28 algorithms; reported gap between self-reported and held-out performance | Continuous open benchmarking platform: models come to the data |
| Heuton et al., ICML 2025 (arXiv 2503.05622) [A] | Opioid overdose data (access not stated in the abstract) | A second application (wildlife monitoring) | A decision-aware objective shown on two unrelated problems | — |
| Zhao et al., KDD 2025 (arXiv 2310.06077) [A] | None | COVID-19 and traffic | A general problem (forecasts that change the outcome) with health as one of two domains | — |
| ACES, ICLR 2025 (arXiv 2406.19653) [A] | Any private record set | — | Task and cohort definitions as shareable configuration | Reproduction "at a conceptual level across datasets" when data cannot move |
| Mantis, PNAS 2026; CAPE, KDD 2026 [A] | None: trained on simulations | Public surveillance series | No real data in training, so the leakage question does not arise | Models released (Mantis 2, CAPE) |
| King et al., npj Digital Medicine 2022; Poursoltan et al., npj Health Systems 2025 [P] | One trust; two departments | None | A design pattern; a comparison of paradigms | Code public or on request; deployment described |

Patterns specific to health:

1. **A second organisation, unchanged.** The strongest single device. Parameters frozen, applied in another system, drop reported honestly (0.69 to 0.67 for Delphi-2M).
2. **Label-efficiency curves.** How many local examples a new site needs to match a locally trained model.
3. **Models to the data.** A private test bed operated as a service, or all code run inside the secure environment (OpenSAFELY).
4. **Tasks as code.** The task definition is published so that others can run it on their own restricted data.
5. **A synthetic copy with a privacy test.** Delphi-2M trains a second model on generated data only and reports the loss.
6. **Scale as the argument.** Works for companies with 100,000 participants. It is not available with about 100 sites.
7. **Governance is part of the result.** The national Foresight model was stopped by a consent question, not a scientific one. Released weights can memorise (Tonekaboni et al.).

Public health panels with the same organisational shape as ours (possible public companions, each with different dynamics from load):

- Daily COVID-19 admissions for 129 NHS trusts, August 2020 onward, public, used by Meakin et al. [P]. Same kind of unit as our organisations.
- The CDC hubs: weekly admissions for 52 jurisdictions with all submitted forecasts archived [P].
- Portuguese emergency departments: 81 hospitals in 5 regions [A]; openness not checked.
- Urgent and emergency care daily situation reports: daily, trust level, winter months only [I].
- US facility-level weekly hospital capacity data from the federal health department, several thousand hospitals [M, not checked].

---

## 5. Evaluation practices the health field demands

| Practice | Source | What it asks | Transfer to multi-site load forecasting |
|---|---|---|---|
| Reporting guideline for prediction models | TRIPOD+AI, Collins et al., *BMJ* 2024;385:e078378 [P] | 27 items. Data sources and dates; number and location of centres; justification of sample size; missing data; how data were partitioned; heterogeneity across clusters "such as hospitals" (items 12d, 23b); performance with intervals including key subgroups (23a); model updating for particular settings (12f); protocol, registration, data and code sharing (18c to 18f). The guideline says "evaluation", not "validation". | Direct. A one-page checklist appendix answers most reproducibility questions before a reviewer asks. |
| Clustered data | TRIPOD-Cluster, Debray et al., *BMJ* 2023;380:e071018 [A]; Riley et al., *BMJ* 2016;353:i3140 [A]; Steyerberg and Harrell, *J Clin Epidemiol* 2016;69:245–247 [A]; Takada et al., *J Clin Epidemiol* 2021;137:83–91 [A] | Internal–external cross-validation: leave one cluster out in turn, then summarise performance across clusters, with its heterogeneity. | Direct, and rarely done in forecasting. Leave one organisation out; report the spread across sites and a prediction interval for the skill at a new site; regress site skill on site characteristics. |
| "No such thing as a validated model" | Van Calster et al., *BMC Medicine* 2023;21:70 [A]; Sperrin et al., *Diagn Progn Res* 2022;6 [A]; Youssef et al., *Nature Medicine* 2023;29:2686–2687 [A] | Performance varies by place and time; evaluate for the intended setting and repeat locally. | Direct. Replace one pooled number by performance over sites and over time. |
| External validation of deployed products | Wong et al., *JAMA Intern Med* 2021;181:1065 [A]; Lyons et al., *JAMA Intern Med* 2023;183:611 [P] | A widely used sepsis model had an area under the curve of 0.63 at an outside hospital and missed 67 % of cases. Across nine hospitals of one network discrimination ranged up to 0.73 with 0.55 at the largest, and fell with sepsis incidence (r = −0.80), comorbidity (−0.78) and cancer prevalence (−0.86). | The second paper is the template for explaining site heterogeneity by site characteristics. |
| Calibration | Van Calster et al., *BMC Medicine* 2019;17:230 [A] | Calibration is reported separately from discrimination, by plot, and by subgroup. | Direct. Coverage and probability-integral-transform histograms by site and by regime (cold spell, heat wave, holiday, plant switching), not pooled. |
| Net benefit | Vickers and Elkin, *Med Decis Making* 2006;26:565–574 [A]; Vickers et al., *Diagn Progn Res* 2019;3:18 [A]; Gerding et al., *J R Stat Soc A* 188:1299–1325 (online December 2024) [A] | Value of a model across the range of decision thresholds, against "treat all" and "treat none". The allocation score ranks forecasts by the unmet need left after allocating a limited resource across regions; its ranking differs "substantially" from the interval score. | Direct. Net benefit of a peak alert across cost–loss ratios against "always alert" and "never alert"; an allocation score for a limited budget spread across sites. |
| Prospective and silent evaluation | Kwong et al., *Front Digit Health* 2022;4:929508 [A]; Ötleş et al., MLHC 2021, arXiv 2107.13964 [A]; DECIDE-AI, Vasey et al., *Nature Medicine* 2022;28:924–933 [A] | Run the model live without acting on it. Ötleş et al. separate the retrospective-to-prospective gap into change in the world and change in the data pipeline ("infrastructure shift"). | Direct where a live feed exists. Without one, the equivalent is data that did not exist when the model was fixed, read once. |
| Trials of operational effect | Strömblad et al. 2021 [A]; Ryu et al. 2026 [A]; Adams et al., *Nature Medicine* 2022;28:1455–1460 [A] | Randomisation or alternating blocks, registered. | For the second paper or later, with an estates partner. |
| Preregistration | Hofman et al., arXiv 2311.18807 [A]; TRIPOD+AI item 18d | Fix the primary metric, comparison and test data before looking. | Direct. Note 04 records a preregistered test on national demand in 2026. |
| Risk of bias and leakage | PROBAST+AI, Moons et al., *BMJ* 2025;388:e082505 [A]; Kapoor and Narayanan, *Patterns* 2023;4:100804 [A]; REFORMS, Kapoor et al., *Science Advances* 2024;10:eadk3452 [A] | Structured questions on participants, predictors, outcome, analysis; a taxonomy of leakage. | Direct; REFORMS is written for machine-learning-based science in general. |
| Sample size for evaluation | Riley et al., *BMJ* 2024;384:e074821 [A] | Justify the size of the evaluation set. | State the number of independent organisations, sites and non-overlapping windows; bootstrap by site or organisation, not by window. |
| Fairness across groups | TRIPOD+AI items 3c, 14; FUTURE-AI, Lekadir et al., *BMJ* 2025;388:e081554 [A] | Report performance for groups that may be served worse. | By analogy: small community and mental-health sites against large acute sites; sites with and without on-site generation. |
| Federated and multi-site training | Dayan et al., *Nature Medicine* 2021;27:1735–1743 [A]; Yang, Soltan and Clifton, *npj Digital Medicine* 2022;5:69 [A]; Soltan et al., *Lancet Digital Health* 2024;6:e93–e104 [A] | Twenty institutes trained jointly without moving data: 16 % better on average and 38 % better generalisation than local models. At four NHS trusts, a ready-made model used as is, with a re-set threshold, or fine-tuned locally: fine-tuning was best. | The three-way comparison (as is, recalibrated, adapted) is a ready experimental design for a new organisation. |

Less natural to transfer: patient and public involvement (the analogue is estates and energy managers, which matters only for an application-driven framing); human-factors reporting; trial guidelines.

Which of these would strengthen a machine-learning paper most, in order:

1. A test on data that did not exist when the model was frozen, with the protocol written down first. This is the one element the project lacks entirely.
2. Leave-one-organisation-out evaluation presented as the health field presents it: one row per organisation, between-organisation spread, a prediction interval for a new organisation, and a regression of site skill on site characteristics. The held-out-trust study exists [I]; the presentation is what is missing.
3. Calibration by site and by regime.
4. One decision-linked score beside the proper scores.
5. Paired tests clustered by site with correction for multiple comparisons, against a seasonal-naive reference at the right lag.
6. A reporting checklist in the appendix.

---

## 6. Judgement

### (a) Reading list

1. **Fiandrino et al. (2026)**, medRxiv 10.64898/2026.11.24.26368762. The only prospective test of zero-shot time-series foundation models inside an operational forecasting system, against some 40 expert models and their ensemble, with results by phase. It defines what a reviewer will now accept as evidence on zero-shot against trained.
2. **Dudley et al. (2026), Mantis**, PNAS, with **Mantis 2**, arXiv 2611.16935. A forecaster trained only on domain simulations, and the follow-up that measures when simulation helps. The nearest published analogue to a synthetic prior for load.
3. **Meakin et al. (2022)**, BMC Medicine. Forecasts for 129 NHS trusts with simple models; every result by trust and by date; the value of a perfect covariate measured. The template for reporting a multi-organisation forecast.
4. **Poursoltan et al. (2025)**, npj Health Systems. Prospective comparison in which a vector autoregression beats TimesFM on hospital operations data, and the reason is visible in the table.
5. **Jiang et al. (2023), NYUTron**, Nature, with **Lang1** (arXiv 2511.13703). How a paper on one health system's private data reached Nature: temporal test beside random test, cross-site test, domain baselines, prospective run.
6. **Shmatko et al. (2025), Delphi-2M**, Nature. External validation in another country without re-fitting, a synthetic copy, controlled-access weights, and a frank list of biases.
7. **Guo et al. (2024)**, npj Digital Medicine, with **EHRSHOT** (arXiv 2307.02028). A shared pretrained model tested at other hospitals against local boosted trees, reported as label-efficiency curves.
8. **Van Calster et al. (2023)**, "There is no such thing as a validated prediction model", with **TRIPOD-Cluster** (Debray et al. 2023) and **Lyons et al. (2023)**. The argument and the method for reporting heterogeneity across sites, and a nine-hospital example where site characteristics explain it.
9. **Gerding et al. (2024)**, allocation scoring rules, J R Stat Soc A. Forecasts scored by the allocation decision they lead to; the ranking changes.
10. **Mathis et al. (2024)**, Nature Communications, and **Kaushik et al. (2026)**, Energy and Buildings. For the second paper: an evaluation-only forecasting paper in the target journal, and the current state of knowledge on the NHS estate that half-hourly data would supersede.

Worth a skim: Cece et al. (2026) for a corrected comparison on public NHS data; Ryu et al. (2026) for the alternating-block design; Rockenschaub et al. (2024) on training hospitals and transfer; Shaktah et al. (2026) on tabular foundation models; the seizure-detection benchmark (ICML 2026) for a private test bed presented as a contribution.

### (b) Lessons: they did X; the equivalent here would be Y

What the project already has [I]. The panel holds 134 sites in 24 trusts from 7 December 2022 to 8 May 2026 (findings map, 1.1). The main forecasting panel has 77 sites in 18 trusts with a test period from 1 June 2025 to 8 May 2026 (HANDOFF.md). A held-out-trust study exists (results/reports/trust_transfer.md): 121 sites at 23 held-out trusts, frozen pretrained forecasters against pooled LightGBM with 2, 6 and 12 weeks of local history, results by site type, intervals calibrated on the other trusts, a battery decision score, intervals from resampling trusts, and a control that puts the penalty for withholding a trust's old data from pooled training at 0.14 points (0.08 to 0.20). That report names a prospective check as the open step. The project is therefore already closer to health-field practice than most forecasting papers. The third column says what each lesson would add.

| They did X, which made the paper land | The equivalent with multi-site hospital meter data, Y | Status here, and what is missing |
|---|---|---|
| NYUTron reported a random test (84.1 %) beside a later temporal test (80.2 %), then ran prospectively on 29,286 discharges. | A score on readings that did not exist when the method was frozen, beside the usual retrospective score. | Missing, and named as the open step in the project's own report. The extract ends on 8 May 2026. Ask the data holder now for later readings, or for a newly participating trust; write the protocol and commit the frozen configuration before opening them. The test period in use has been read by many experiments, which the health field counts as a source of optimism. Likely too late for 22 January; realistic for the rebuttal or the second paper. |
| Delphi-2M and Guo et al. applied a model unchanged in a second organisation and reported the drop. | Hold out whole trusts. | Done (23 trusts). Missing: the presentation the health field expects, namely one row per trust (forest plot), the between-trust standard deviation, and a prediction interval for the error at a new trust, which is wider than the interval of the mean. The four wholly additional trusts (14.37 % against 12.92 %, interval 11.33 to 23.49 %) show why. |
| Guo et al. and EHRSHOT reported how many local labels a new hospital needs. | Skill against weeks of local history at a new trust. | Done (2, 6, 12 weeks; six weeks suffice). Missing: the crossing point with a locally trained model per site, as a distribution. |
| Yang, Soltan and Clifton compared a ready-made model as is, with a re-set threshold, and fine-tuned, at four NHS trusts. | Frozen model, frozen model with locally recalibrated intervals, locally adapted model. | Partly done (frozen models; intervals calibrated on other trusts). The adapted arm would complete the design. |
| Lyons et al. explained the spread across nine hospitals by three site characteristics. | Site skill regressed on site characteristics. | Subgroups done (on-site generation 16.88 % against 11.44 %; acute 15.56 % against community 8.96 %). A joint model with intervals would turn this into a statement about what governs predictability. With 23 trusts it supports two or three covariates, not more. |
| Mantis trained on simulations only; Mantis 2 showed that the gain concentrates at short history and in the largest errors. | If a synthetic prior is the method: gain against length of local history, and change in the worst errors, not only the mean. | Depends on the method chosen. The Mantis 2 result predicts where to look: sites with under six weeks of history and regime changes. |
| Meakin et al. gave the model the true future covariate and reported the gain (38 % for one model, about 15 % for the ensemble). | Issued weather forecast against measured weather; plant state known against unknown. | Not checked whether done. Cheap, and it separates covariate error from model error. |
| Fiandrino et al., Lopez et al. and Mathis et al. scored by epidemic phase and by jurisdiction. | Score by regime: cold spell, heat wave, public holiday, plant switching, ordinary days. | The trust-transfer report gives marginal half-hour coverage and says coverage by trust and for daily maxima "requires separate evaluation". That is the gap. |
| Poursoltan et al. and King et al. compared with what the organisation already used. | Name the operational reference. | Done in spirit (historical weekday ceiling for the battery decision). |
| Gerding et al. scored forecasts by the allocation they imply; Heuton et al. (ICML 2025) trained and scored for choosing the best K sites. | A cross-site decision score: of the K sites a forecast selects for tomorrow's peak action, what fraction of the best achievable reduction is reached. | The battery capture score is per site. A top-K score across the estate uses the multi-site structure, has an accepted formulation at ICML, and has not been applied to energy as far as this survey found. State that the value is modelled, not measured. |
| Kennedy et al. measured what each model adds to an ensemble, by target and phase; the hubs show the ensemble is the most reliable entry. | Contribution of each pretrained forecaster and each simple local model to a combined forecast, by regime. | A combination script exists in the working tree; whether a contribution analysis exists was not checked. |
| The seizure-detection benchmark turned a private recording set into a standing test bed. | A fixed protocol with public code under which any model can be scored on the panel, per site. | Not present. Converts restricted data from a weakness into a contribution. Needs the data holder's agreement. |
| Delphi-2M trained a second model on generated data and tested closeness to real records. | A generated panel with the schema and behaviour of the real one, with a nearest-neighbour test, so that every script runs for a reviewer. | Not present. Needs a governance decision. |
| Strömblad et al. and Ryu et al. measured operational effect by randomisation or alternating blocks, registered. | With an estates partner: forecasts shown and hidden in alternating fortnights. | For the second paper or later. |
| Cece et al. and Shaktah et al. published corrected comparisons in which complex models did not win. | Paired tests clustered by trust, corrected for multiple comparisons, against the seasonal-naive reference at the weekly lag. | Paired trust-bootstrap intervals exist. A stated primary comparison and a correction across the many secondary ones would close the point. |

Two observations on contribution type, from what the health forecasting field placed where in 2025 and 2026:

- At ICML and NeurIPS the accepted health forecasting papers were benchmarks with sober findings (GlucoFM-Bench, SpatialEpiBench), analyses of why a natural idea fails ("How (not) to hybridize"), and methods stated as a general problem with health as one of two domains (top-K site selection; forecasts that change the outcome). Domain foundation models went to PNAS, KDD and Nature.
- The papers that changed practice (hub evaluations, UKHSA, Meakin et al.) contain no new model.

### (c) Questions that exist only because the sites are hospitals

**Are the public activity data fine enough?** No, for anything at site or half-hourly level. The project's survey [I: doc/external_activity_data.md] finds: emergency attendances monthly by provider, for 18 of 24 trusts; bed occupancy quarterly by trust; ambulance indicators monthly by service; daily bed occupancy at trust level in the winter months only; the estates returns annual by site. "No public patient data exists at site or half-hourly resolution." The project has also already tested the activity link and found nothing for electricity (finding 2.6, quoted in 3.4). Activity as a forecasting covariate is therefore closed with public data. What remains:

1. **Decoupling of demand from throughput.** The literature finds that energy scales with beds, staff and operations between hospitals. The project finds no response within hospitals. Stating and testing this contrast with interval estimates is new, is hospital-specific, and explains why calendar, weather and plant state carry the forecast. It belongs in the descriptive paper. Finer tests would need theatre lists and imaging schedules from trusts, which are not public.
2. **Hierarchical shift between organisations.** Is a new site in a known trust easier to forecast than a site in a new trust? Health machine learning has the method (internal–external cross-validation) and the finding that transfer depends on "compatible hospitals" in training (Rockenschaub et al.). No public load panel has organisations above sites, so only this data can answer it. The project's control already points to the answer: withholding a trust's past data from pooled training cost 0.14 points (0.08 to 0.20) [I: results/reports/trust_transfer.md]. Sites differ a great deal; the organisation adds little. That is a result worth one paragraph and a figure (leave-one-site-out against leave-one-trust-out, for a pretrained forecaster with donor context as well as for the pooled tree model). It is a null finding, so it will not carry a paper.
3. **Resilience.** Hospitals are critical loads with standby plant. Half-hourly data give the minimum load, the frequency and size of peaks against a capacity threshold, and the coincidence of site peaks with system stress. The machine-learning form is the forecast of a rare exceedance with asymmetric cost. Caveats: the meters record grid import only [I, finding 1.3], and outages are rare in Great Britain, so the health consequences cannot be studied here.
4. **Heat and health.** Heat raises admissions (Alho et al.) and strains hospital buildings and equipment (Brooks et al.; Fifield et al.; the 2022 data-centre failure). Meter data give each site's cooling response: slope, lag, saturation, or none. A site with no response on hot days has no cooling to switch on. The returns report climate incidents per site per year (used by Butt 2026; field names from memory), which could serve as a check. Caveat: clinical outcomes by site and day are not public, so the link to health is indirect and annual at best.
5. **Equity between organisations.** Do trusts with larger maintenance backlogs or smaller sites have less predictable or more weather-sensitive demand, and does pooling across organisations help them most? Federated studies report the largest gains from pooling at the weakest sites [M]. Shirali, Abebe and Hardt (ICML 2024, arXiv 2406.13882) [A] show that prediction improves allocation over unit-level aggregates only when inequality between units is low and budgets are high; the test here is whether half-hourly detail changes which sites a decarbonisation budget would select, compared with the annual returns.
6. **Electrification of heat.** Gas is three quarters of estate energy (Kaushik et al.). Heat pumps move that demand onto the electricity meter as a step change that is announced in advance. Forecasting through an announced structural change is a general problem with a concrete hospital instance.

Of these, 3 in its machine-learning form (rare exceedance over a capacity threshold, scored across sites) and 6 (an announced structural change) are the two with a general problem statement behind them. 1 and 4 fit the descriptive paper. 2 is a supporting result. 5 could serve either and needs care not to over-read differences between 24 organisations. None of the six rests on public activity data.

### (d) Pitfalls that sank similar work

1. **Random splits and no external test.** Of 62 imaging models for COVID-19 reviewed, none was of potential clinical use (Roberts et al., *Nature Machine Intelligence* 2021;3:199–217) [A]. A living review of COVID-19 prediction models rated every model in its first version at high or unclear risk of bias, and grew to 731 models and validations (Wynants et al., *BMJ* 2020;369:m1328) [A]. NYUTron's own gap between random and temporal testing was four points.
2. **The site as a shortcut.** A pneumonia model learned the hospital rather than the disease (Zech et al., *PLOS Medicine* 2018;15:e1002683) [A, title; M content]. A proprietary sepsis model fell to 0.63 outside its developer's data (Wong et al.) and ranged widely across nine hospitals (Lyons et al.). A pooled score over sites can hide a model that has learned site identity.
3. **The simple reference was too weak.** With a seasonal-naive rule at the right lag and corrected tests, the advantage of machine learning on NHS activity data disappeared (Cece et al.). In FluSight 2021–22, six of 23 models beat the baseline (Mathis et al.). Most spatial epidemic models lose to the last value (SpatialEpiBench). Linear models often beat machine learning for emergency demand (Vollmer et al.). Logistic regression matches machine learning for clinical prediction (Christodoulou et al., *J Clin Epidemiol* 2019;110:12–22) [A].
4. **A pretrained model as the method, then a benchmark paper a year later.** TabPFN in clinical prediction (Shaktah et al.), sequence models on records (Gao et al.), TimesFM in operations (Poursoltan et al.). The follow-up asks whether a tuned standard method does as well, and usually it does.
5. **Failure where it matters.** Coverage of 95 % intervals fell below 50 % in growth phases (Lopez et al.); occupancy forecasts were biased low before peaks (Tobin et al.); ensembles under-predict steep rises (Mathis et al.). Mean scores hide this.
6. **Overconfident intervals.** Almost all FluSight models; 90 % coverage of 0.44 for one UKHSA target (Mellor et al. 2025).
7. **Information not available at forecast time.** The Nature paper on generated forecasting code states that it ignores differences in the data available on the forecast date. Ötleş et al. show that part of the retrospective-to-prospective gap comes from the data pipeline. For load: measured weather in place of issued forecasts, and meter readings that arrive late.
8. **Forecasts that change the outcome.** Raised by Poursoltan et al. for their live model and formalised by Zhao et al. (KDD 2025). It matters once a forecast drives plant schedules.
9. **Modelled benefit presented as measured.** The National Audit Office found most claimed benefits of the Federated Data Platform to be modelled [S]. Savings from simulated battery dispatch are modelled benefits and should be named so.
10. **Governance.** The national Foresight model was paused over consent for the training data [S]. Decide before submission what may be released (code, scores per site, synthetic data, weights) and get it in writing from the data holder. Site identity can leak through location, weather and load shape.
11. **A famous correlate that drifted.** Google Flu Trends (Lazer et al., *Science* 2014;343:1203–1205) [A, title; M content]: a proxy signal that worked until behaviour changed.
12. **A "hospital" paper with nothing hospital-specific in it.** If the method never uses what makes the sites hospitals, the honest framing is a general method with a restricted multi-organisation test bed. Reviewers of application papers ask what the application changed in the method or the evaluation (note 06, section 6.3, point 6).
13. **No reporting standard, no code.** The review of emergency-arrival forecasting found that none of 30 studies followed a reporting guideline (Petravić et al.). Reproducibility in health machine learning lags other fields (McDermott et al., *Science Translational Medicine* 2021;13:eabb1655) [A].

---

## 7. Not verified, and limits

- **Not opened in full text:** Lang1, the Curiosity models, Mantis and Mantis 2 (PubMed Central refused; abstracts only), CAPE, GluFormer, Ryu et al., Hu et al., all UKHSA papers, all estates papers (abstracts only). Numbers quoted from these are from abstracts.
- **Search summaries only [S]:** the Faculty forecasting tool; the Federated Data Platform evaluation and the National Audit Office figures; the Foresight pause and its status after mid-2025; the Guy's and St Thomas' review; Tuominen et al.'s method details; the European hub evaluations and the Chronos-2 comparison with the European ensemble.
- **From memory [M]:** the content of Zech et al., Lazer et al., MacNeill et al. and OpenSAFELY's design; the field names for climate incidents in the estates returns; the US facility-level capacity dataset; the claim that pooled training helps the weakest sites most.
- **Publication status not confirmed:** Na et al. (2023, arXiv only today); the Chen-Xu Cochrane review (protocol only); whether the Portuguese hospital dataset is openly downloadable.
- **Inconsistent source detail:** the number of models in the COVID-19 hub comparison of Fiandrino et al.; the energy-intensity figures of Kaushik et al. and Butt.
- **Not searched:** the 2026 proceedings of the Machine Learning for Healthcare and CHIL conferences; KDD applied-track papers beyond a title query; non-English literature on hospital energy; grey literature of NHS England on estates beyond the items above. The energy-journal sweep was by title through Crossref after OpenAlex stopped answering.
- **Public activity data:** the NHS England statistics pages could not be read today; granularity is taken from the project's survey of 15 September 2026 [I] and should be re-checked before it is cited in a paper.
- **Internal figures [I]** (panel size, test period, the activity result, the held-out-trust study) are quoted from project documents as found today and were not recomputed. The trust-transfer report was skimmed, not audited; the "status here" column in 6(b) may miss work that exists elsewhere in the repository.

## 8. Sources opened today (selection)

- PubMed Central: PMC10338337 (NYUTron), PMC12589094 (Delphi-2M), PMC8858706 (Meakin et al.), PMC9321296 (King et al.), PMC13354169 (Poursoltan et al.), PMC10071393 (Lyons et al.), PMC11019967 (TRIPOD+AI), PMC11282251 (Mathis et al.), PMC13293872 (Aygün et al.).
- CDC: https://www.cdc.gov/flu-forecasting/evaluation/2025-2026-report.html
- medRxiv: https://www.medrxiv.org/content/10.64898/2026.11.24.26368762v1.full
- arXiv records: 2511.13703, 2508.12104, 2305.15629, 2307.02028, 2301.03150, 2306.05109, 2410.13638, 2507.00191, 2312.05409, 2506.07584, 2606.06881, 2603.23987, 2612.09222, 2511.00782, 2510.12950, 2606.19560, 2605.11598, 2605.06530, 2602.06323, 2610.41956, 2508.12260, 2611.16935, 2509.06503, 2503.05622, 2310.06077, 2406.13882, 2406.19653, 2505.18191, 2311.18807, 2107.13964, 2607.27106, 2007.06566.
- PubMed, Crossref and OpenAlex records for every DOI given in the text.
- Internal: /home/malzn/sense-energy/doc/external_activity_data.md; /home/malzn/sense-energy/results/reports/findings_map.md; /home/malzn/sense-energy/results/reports/trust_transfer.md; /home/malzn/sense-energy/HANDOFF.md; sibling notes 04 and 06 in this folder.
