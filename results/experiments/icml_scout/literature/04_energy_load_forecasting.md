# 04 — Machine learning for electricity load forecasting, classic to December 2026

Scope: load forecasting with emphasis on building and site level, net load with on-site generation, foundation models applied to load, forecast value, and public data that could stand in for a private panel of hospital sites. Written 17 December 2026.

## How to read these notes

Each entry carries a verification tag.

- **[P]** primary source opened today (paper HTML or PDF, dataset page, raw data, or an official conference list).
- **[A]** only the abstract or listing page was opened today; details beyond the abstract are not checked.
- **[S]** known only from a search-result summary; treat numbers as unconfirmed.
- **[M]** from memory (knowledge to about June 2026), not re-opened today. Bibliographic details are believed right but must be checked before citing.

Limits of this survey. The web-search budget was shared with other agents and ran out several times, so some planned searches did not run (see section 11). Direct fetches of known sources were used instead. No citation, number or DOI below is invented; where a number could not be opened it is tagged [S] or [M] or left out.

---

## 0. What changed between June and December 2026 (read this first)

| Date | Item | Why it matters |
|---|---|---|
| Feb/Sep 2026 | **FeederBW** data set, 200 low-voltage feeders, 1-minute, 2 years, net load with solar, metadata, CC BY 4.0 (Scientific Data 13:1283) [P] | First open, recent, clean site-scale net-load panel with metadata and forecast weather. Post-dates the training data of every model released before April 2026. |
| Apr–Jul 2026 | **FETS benchmark** (Energy and AI 2026, 100867): 54 energy series, Chronos-2 and TiRex-2 with covariates beat tuned XGBoost [P] | "Zero-shot model with covariates beats tuned trees on energy data" is now a published consensus, not a finding. It names commercial-building and prosumer loads as missing from public data. |
| Jul 2026 | KIT benchmark across grid levels (arXiv 2607.15705) [P] | A trained Transformer with covariates and monthly re-training beats zero-shot Chronos-2 on feeders and on a control area; Chronos-2 fails on special days. |
| Jul 2026 | Probabilistic low-voltage peak forecasting with foundation models (arXiv 2607.01966) [P] | Peak forecasting with Chronos-2, TabPFN-TS on 200 net-load feeders, with an application metric. Occupies the "peak evaluation" niche. |
| Aug 2026 | **Lu et al.**, Nature Communications 17:10041, heat and cold waves (ESDF) [P] | No foundation-model baseline in the paper. |
| Aug/Oct 2026 | **Spoek et al.** (arXiv 2608.20024), district heat, TabPFN-TS and Chronos-2 [P] | Source of the "12 weeks of context" result, the forecast-versus-measured temperature test, the residual corrector and the upper-tail calibration finding. |
| Oct 2026 | Covariate uncertainty benchmark (arXiv 2610.07232) [P]; calendar-feature encoding (arXiv 2610.13676) [P]; causal audit of covariate-aware models (arXiv 2610.31869) [A] | Three independent papers show the covariate channel of foundation models is fragile: noise, encoding, and association-not-intervention. |
| Oct 2026 | Parameter-efficient adaptation for load (arXiv 2610.28200) [P]; retrieval-augmented correction for buildings, WeL-RAC (arXiv 2610.31959) [A] | Fine-tuning gains at building level are about 1 %; retrieval of similar past cases is already proposed for buildings. |
| Nov 2026 | Preregistered test on GB national demand (GitHub release) [P] | Zero-shot models beat a weekly-lag regression by 7–9 %; the system operator's weather-driven forecast has less than half their error. |
| Dec 2026 | **VOLT** power-system foundation model (arXiv 2612.10678) [P]; decision-centric evaluation of Chronos-2 for coincident-peak battery planning (arXiv 2612.06888) [A]; UseCast benchmark of laws, paths and events (arXiv 2612.07139) [A] | A domain model claims 32.6 % lower load error than Chronos-2 (regional series only). Better accuracy gave 28 % lower net value under one operating rule. |
| Dec 2026 | NeurIPS 2026: fev-bench (Evaluations and Datasets), TiRex-2 (oral), ORCA black-box online adaptation, change-point detection with foundation forecasters, calibration evaluation, regime-aware panel forecasting (negative result), SLiDE, TS-ICL [P for acceptance, A for content] | See section 8. |
| 2026 | New model generation named in these papers: TiRex-2, TimesFM-3, TabPFN-TS-3, Toto-2.0, t0, Falcon-X, Baguan-TS [P for names] | Baselines for any 2027 submission. Details belong to the foundation-model notes of the other sub-areas. |

---

## 1. Classic and state-of-practice load forecasting

### 1.1 Exponential smoothing with multiple seasonality

**Taylor (2003).** "Short-term electricity demand forecasting using double seasonal exponential smoothing." *J. Operational Research Society* 54(8):799–805. DOI 10.1057/palgrave.jors.2601589 (from memory). [M]
Holt-Winters extended to a within-day and a within-week cycle, with a first-order autoregressive adjustment of the residual. Tested on half-hourly demand for England and Wales; beat standard Holt-Winters and a double seasonal ARIMA. Limitation: univariate, no weather, special days smoothed out beforehand.

**Taylor (2010).** "Triple seasonal methods for short-term electricity demand forecasting." *European J. Operational Research* 204(1):139–152. DOI 10.1016/j.ejor.2009.10.003 (from memory). [M]
Adds the within-year cycle to Holt-Winters-Taylor, to intraday-cycle smoothing and to ARMA. Six years of British and French half-hourly load; triple seasonal versions beat double seasonal ones and a univariate neural network up to a day ahead. No numbers re-checked today.

**Taylor and McSharry (2007).** "Short-term load forecasting methods: an evaluation based on European data." *IEEE Trans. Power Systems* 22(4):2213–2219. [M]
Ten European countries, intraday data; double seasonal exponential smoothing was the best univariate method to a day ahead. Standard reference for "a simple smoothing method is hard to beat at very short horizons".

### 1.2 Hong's vanilla benchmark and the GEFCom competitions

**Hong (2010).** "Short term electric load forecasting." PhD dissertation, North Carolina State University. [M]
"Tao's vanilla benchmark": multiple linear regression with trend, month, weekday-by-hour, and a third-order polynomial of temperature interacted with month and hour. Used as the official benchmark of GEFCom2012. Follow-up: Wang, Liu and Hong (2016), "Electric load forecasting with recency effect: a big data approach", *Int. J. Forecasting* 32(3):585–597 — lagged and moving-average temperatures improve the benchmark by roughly a fifth [M, number not re-checked].

**Hong, Pinson and Fan (2014).** "Global Energy Forecasting Competition 2012." *Int. J. Forecasting* 30(2):357–363. DOI 10.1016/j.ijforecast.2013.07.001 (from memory). [M]
Hierarchical load track: 20 zones of a US utility, hourly, with 11 weather stations and no station-to-zone map. Winning entries: semi-parametric additive models (Nedellec, Cugliari, Goude), gradient boosting (Ben Taieb and Hyndman; Lloyd), refined regression (Charlton and Singleton). Lessons: data cleaning, weather-station selection, holiday treatment and model combination mattered more than model class; the hierarchy was used little.

**Hong, Pinson, Fan, Zareipour, Troccoli and Hyndman (2016).** "Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond." *Int. J. Forecasting* 32(3):896–913. DOI 10.1016/j.ijforecast.2016.02.001 (from memory). [M]
Quantile forecasts (99 quantiles) scored by pinball loss; rolling weekly rounds. Load track won by quantile additive models with temperature scenarios (Gaillard, Goude, Nedellec 2016, *IJF* 32(3):1038–1050). Lesson: with a month-ahead horizon and no weather forecasts supplied, temperature scenario generation dominated.

**Hong, Xie and Black (2019).** "Global energy forecasting competition 2017: hierarchical probabilistic load forecasting." *Int. J. Forecasting* 35(4):1389–1399. DOI 10.1016/j.ijforecast.2019.02.006 (from memory). [M]
Qualifying match on ISO New England zones (real-time, ex ante); final match on 161 delivery-point meters. Top entries: quantile regression, gradient boosting, quantile forests, simulation of temperature scenarios. Limitation for our purpose: zone-level data; the delivery-point data are not a standard open benchmark.

**Hong and Fan (2016).** "Probabilistic electric load forecasting: a tutorial review." *Int. J. Forecasting* 32(3):914–938. [M] **Hong, Pinson, Wang, Weron, Yang and Zareipour (2020).** "Energy forecasting: a review and outlook." *IEEE Open Access J. Power and Energy* 7:376–388. DOI 10.1109/OAJPE.2020.3029979 (from memory). [M]
The 2020 outlook names behind-the-meter solar, electric vehicles, demand response and data at fine spatial grain as the forces that change load forecasting. Not re-opened today.

### 1.3 Generalised additive models

**Pierrot and Goude (2011).** "Short-term electricity load forecasting with generalized additive models." *Proc. ISAP Power 2011.* [P, cited in Obst et al.] The operational model family at EDF: one model per half-hour, smooth effects of temperature, lags, calendar.

**Fan and Hyndman (2012).** "Short-term load forecasting based on a semi-parametric additive model." *IEEE Trans. Power Systems* 27(1):134–141. [M] Used operationally for the Australian market operator.

**Goude, Nedellec and Kong (2014).** "Local short and middle term electricity load forecasting with semi-parametric additive models." *IEEE Trans. Smart Grid* 5(1):440–446. DOI 10.1109/TSG.2013.2278425. [P for the reference, M for content] Additive models fitted automatically to more than two thousand French distribution substations; the closest classical precedent for "one automatic model across many heterogeneous sites".

Also: Wood, Goude and Shaw (2015), "Generalized additive models for large data sets", *JRSS C* 64(1):139–155; Fasiolo, Wood, Zaffran, Nedellec and Goude (2021), "Fast calibrated additive quantile regression", *JASA* 116:1402–1412. [P for the references]

Typical accuracy at national scale: about 1 % to 1.5 % MAPE a day ahead in normal times (the French GAM had 1.39 % before the 2020 lockdown, see below) [P].

### 1.4 Adaptive and online methods; results during COVID

**Obst, de Vilmarest and Goude (2021).** "Adaptive methods for short-term electricity load forecasting during COVID-19 lockdown in France." *IEEE Trans. Power Systems* 36(5):4754–4763 (journal details from memory); arXiv 2009.06527. [P, numbers read from Table I of the arXiv PDF]
Kalman-filter adaptation of the GAM effects, fine-tuning on recent data, transfer from Italy's earlier lockdown, and online aggregation of experts.

| Method | 1 Sep 2019 – 15 Mar 2020 | 16 Mar – 15 Apr 2020 | 16 Apr – 7 Jun 2020 |
|---|---|---|---|
| GAM | 1.39 %, 1085 MW | 4.83 %, 2961 MW | 3.12 %, 1753 MW |
| GAM + ARIMA | 1.34 %, 1050 MW | 4.28 %, 2654 MW | 2.65 %, 1464 MW |
| Kalman dynamic | 1.26 %, 979 MW | 3.66 %, 2351 MW | 1.89 %, 1002 MW |
| Kalman dynamic with break | – | 2.73 %, 1902 MW | 1.62 %, 854 MW |
| Aggregation (with the "Saturday" expert) | 1.28 %, 1005 MW | 2.54 %, 1636 MW | 1.49 %, 766 MW |

(MAPE, RMSE.) Reading: under an abrupt regime change the static model's error tripled; adaptation plus aggregation recovered about half of the loss within the first month and nearly all of it afterwards. The gain in normal times is small (1.39 % to 1.26 %).

**de Vilmarest and Goude (2022).** "State-space models for online post-covid electricity load forecasting competition." *IEEE Open Access J. Power and Energy* 9:192–201 (from memory); arXiv 2110.00334. [A] Winning entry of the IEEE DataPort competition on day-ahead demand in an unstable period (Farrokhabadi et al. 2022, same journal, 9:185–191 [M]): standard models adapted by state-space methods, with online variance tracking, then aggregated.

**de Vilmarest, Browell, Fasiolo, Goude and Wintenberger (2024).** "Adaptive probabilistic forecasting of electricity (net-)load." *IEEE Trans. Power Systems* 39(2) (from memory); arXiv 2301.10090. [A] Kalman filter for the mean, online gradient descent on quantile regressions of the residuals, aggregation over learning rates. Data: regional net load in Great Britain and seven US cities. The abstract reports "substantial" gains, no numbers.

**Abélès, de Vilmarest and Wintenberger (2024).** "Adaptive time series forecasting with Markovian variance switching." arXiv 2402.14684. [A] State-space model whose variances switch between regimes; the regime is estimated online with expert aggregation instead of variational Bayes. Applied to electricity load. The nearest statistical precedent for "the series changes regime and the forecaster must notice".

**Gaillard and Goude; Devaine, Gaillard, Goude and Stoltz (2013).** "Forecasting electricity consumption by aggregating specialized experts." *Machine Learning* 90(2):231–260. [M] Online convex aggregation with regret bounds; the `opera` package. **Zaffran, Féron, Goude, Josse and Dieuleveut (2022).** "Adaptive conformal predictions for time series." ICML 2022; arXiv 2202.07282. [A] Same toolbox applied to interval calibration; motivated by French electricity prices.

Also from this group [M, not re-opened]: Doumèche, Allioux, Goude and Rubrichi (2023), mobile-network mobility indices improved French load forecasts during the 2022 sobriety period (arXiv 2309.16238); Antoniadis, Gaucher and Goude (2024), hierarchical transfer learning; Brégère and Huard (2022), online hierarchical forecasting, *IJF* 38:339–351.

### 1.5 Special and anomalous days

**Arora and Taylor (2018).** "Rule-based autoregressive moving average models for forecasting load on special days: a case study for France." *European J. Operational Research* 266(1):259–268. DOI 10.1016/j.ejor.2017.08.056. [A]
Nine years of half-hourly French load, lead times half an hour to a day. A rule assigns each special day to a past reference day type; a triple seasonal SARMA with these rules gave the most accurate point and density forecasts against rule-based Holt-Winters-Taylor smoothing and neural networks. The rule needed "significant adaptation" from the British case (Arora and Taylor 2013, *IEEE Trans. Power Systems* 28(3):3235–3242 [M]). Limitation: rules are country-specific and hand-written.

**Ziel (2018).** "Modeling public holidays in load forecasting: a German case study." *J. Modern Power Systems and Clean Energy* 6(2):191–207. [M] Holidays, bridging days and regional holidays coded as fractional effects.

2026 counterpart for foundation models: Kreusel et al., section 4.3.

### 1.6 Similar-day and analog methods

Classical practice at utilities; e.g. Chen et al. (2010), "Short-term load forecasting: similar day-based wavelet neural networks", *IEEE Trans. Power Systems* 25(1):322–330 [M]; Dudek (2015), pattern-similarity methods [M]. In smart-meter work, k-nearest-neighbour profiles are a standard strong baseline; in Moosbrugger et al. (2025, arXiv 2501.05000) [A] a KNN forecaster gave 8.01 % cost reduction in a shared-battery optimisation for a 50-household community against 8.06 % for the best deep model, and persistence beat deep models below six months of training data.

2026 counterpart: **Zhou et al. (2026)**, "A model-agnostic correction framework for short-term building load forecasting" (WeL-RAC), arXiv 2610.31959, work in progress [A]. Retrieves past cases similar in recent load and in forecast weather, and corrects the base forecast with their observed outcomes. Eight backbones, 31 building cases from three data sets, horizons 1 to 18 hours; improves the base model in 90 of 96 comparisons. No effect sizes in the abstract.

### 1.7 LEAR

**Lago, Marcjasz, De Schutter and Weron (2021).** "Forecasting day-ahead electricity prices: a review of state-of-the-art algorithms, best practices and an open-access benchmark." *Applied Energy* 293:116983; arXiv 2008.08004. [M]
LEAR is a lasso-estimated autoregression with one model per hour, recalibrated daily, averaged over calibration windows. It is a **price** benchmark (the `epftoolbox`). Its five markets are the EPF tasks in fev-bench [P]. For load the canonical lasso reference is Ziel and Liu (2016), "Lasso estimation for GEFCom2014 probabilistic electric load forecasting", *IJF* 32(3):1029–1037 [M]. A reviewer from the load community will expect a GAM (with Kalman adaptation) and the vanilla benchmark in addition to LEAR.

### 1.8 Probabilistic and hierarchical load forecasting

**Ben Taieb, Taylor and Hyndman (2021).** "Hierarchical probabilistic forecasting of electricity demand with smart meter data." *JASA* 116(533):27–43. [P, from the paper text]
1,578 UK residential smart meters (Energy Demand Research Project; top level the East Midlands), half-hourly, 22,464 observations each, in a five-level geographic hierarchy (1,578 / 40 / 11 / 3 / 1 = 1,633 series). Mean forecasts reconciled with MinT; coherent distributions built bottom-up by sampling with empirical copulas. Limitation: residential, one country, hierarchy is constructed, about 15 months.

**Sevlian and Rajagopal (2018).** "A scaling law for short term load forecasting on varying levels of aggregation." *Int. J. Electrical Power and Energy Systems* 98:350–361 (from memory); arXiv 1404.0058. [A] Relative error falls with the number of aggregated customers as a power law and then saturates at an irreducible level. Holds across methods and horizons.

2026 additions [S]: MinT reconciliation on 114 apartments mapped to IEEE feeders removed incoherence (4.26 % of aggregate load) with a small gain in point accuracy (Springer, *Energy Informatics* 2026); "Regularized reconciliation of hierarchical forecasts with application to building electricity demand" (*Energy and Buildings* 2026); "Online forecast reconciliation using linear models" (arXiv 2606.23326, district heat). No paper was found that combines a foundation model with coherent probabilistic forecasts on an energy hierarchy (one search).

### 1.9 Weather-ensemble-driven load forecasts

**Taylor and Buizza (2002, 2003).** "Neural network load forecasting with weather ensemble predictions", *IEEE Trans. Power Systems* 17(3):626–632; "Using weather ensemble predictions in electricity demand forecasting", *Int. J. Forecasting* 19(1):57–70. [M] Pass each of the 51 ensemble members through the load model; the mean of the resulting load scenarios beats the forecast driven by the single control run for lead times of 1 to 10 days, and the spread carries interval information.

**Ludwig, Arora and Taylor (2023).** "Probabilistic load forecasting using post-processed weather ensemble predictions." *J. Operational Research Society* 74(3):1008–1020. [M] **Browell and Fasiolo (2021).** "Probabilistic forecasting of regional net-load with conditional extremes and gridded NWP." *IEEE Trans. Smart Grid* 12(6):5011–5019. [M]

Haben et al. (2021) list post-processed weather ensembles for probabilistic forecasts at low-voltage level as an open avenue [P]. One search (Dec 2026) found no paper that feeds AI ensemble weather forecasts (GenCast, AIFS ensemble) into probabilistic load models; an adjacent 2026 paper on outage crews notes that AI weather models smooth fields and weaken extremes with lead time (arXiv 2610.20918) [S].

### 1.10 Peak forecasting

**McSharry, Bouwman and Bloemhof (2005).** "Probabilistic forecasts of the magnitude and timing of peak electricity demand." *IEEE Trans. Power Systems* 20(2):1166–1172. [M] **Hyndman and Fan (2010).** "Density forecasting for long-term peak electricity demand." *IEEE Trans. Power Systems* 25(2):1142–1153. [M]

**Gilbert, Browell and Stephen (2023).** "Probabilistic load forecasting for the low voltage network: forecast fusion and daily peaks." *Sustainable Energy, Grids and Networks* 34:100998 (from memory); arXiv 2206.11745. [A]
Separate models for the size and the time of the daily peak, then a fusion step that merges them with a conventional probabilistic forecast. Smart-meter data with a constructed hierarchy of feeders, secondary and primary substations. CRPS improves by more than 10 % at smart-meter and feeder level during peak hours. Limitation: the gain is confined to peak hours and to the lowest levels.

**Amara-Ouali, Fasiolo, Goude and Yan (2023).** "Daily peak electrical load forecasting with a multi-resolution approach." *Int. J. Forecasting* 39(3):1272–1286 (from memory); arXiv 2112.04492. [A] Combine half-hourly and daily information for peak size and time; "competitive" with single-resolution models on UK data. No headline number.

**BigDEAL Challenge 2022** (peak size, time and shape at low aggregation). 121 contestants in 78 teams, October to December 2022 [S]. Reports: Rubattu, Maroni and Corani, arXiv 2305.05575 (feature selection, probabilistic LightGBM, temporal hierarchies) [A]; a KIT entry with a conditional invertible network ranked second overall and first on timing [S]; Gilbert et al., *IET Smart Grid* 2023: ensembles more accurate, extreme weather hurt accuracy [S].

**Kaas et al. (2026)**, section 4.2: the foundation-model version of this problem.

### 1.11 Triad and coincident-peak prediction

**Marmaras, Javed, Cipcigan and Rana (2017).** "Predicting the energy demand of buildings during triad peaks in GB." *Energy and Buildings* 141:262–273. [S] A stochastic model gives the probability that a half-hour is a triad, a neural network forecasts building demand in that half-hour, and an alert goes to the building manager. Trained on triads from 1990, validated on 2014/15; reported accuracy 97.6 % for the buildings studied. Triads are known only after the winter ends.

**Liu and Brown (2019).** "Effect of forecast accuracy on day ahead prediction of coincident peak days." [S] Classifier for the five coincident-peak days, a rare-class problem. **Dowling and Zhang (2019).** "Mitigation of coincident peak charges via approximate dynamic programming." arXiv 1908.00685. [S] **Carmona, Yang and Zeng (2024).** "Coincident peak prediction for capacity and transmission charge reduction." arXiv 2407.04081. [A] Scenario generation and Monte Carlo estimators of peak days and hours, back-tested with adaptive thresholds for battery curtailment. A related source notes that current algorithms make consumers curtail ten or more times and may still miss some of the five peaks [S].

**Saxena, Aponte, and McConky (2019).** "A hybrid machine learning model for forecasting a billing period's peak electric load days." *Int. J. Forecasting* 35(4):1288–1303. [M] Site-level demand-charge motivation at a university campus.

**Kodaira (2026)**, section 5: Chronos-2 against XGBoost for monthly coincident peaks in Japan.

---

## 2. Building- and site-level forecasting

### 2.1 BuildingsBench and what followed

**Emami, Sahu and Graf (2023).** "BuildingsBench: a large-scale dataset of 900K buildings and benchmark for short-term load forecasting." NeurIPS 2023 Datasets and Benchmarks; arXiv 2307.00142; code https://github.com/NatLabRockies/BuildingsBench (BSD-3). [P]
Buildings-900K: simulated hourly load of about 900 thousand US buildings (from the national laboratory's stock models). Evaluation on more than 1,900 real buildings from seven open sets (BDG-2, UCI Electricity, Low Carbon London, SMART, IDEAL, Sceaux, Borealis). Day-ahead, hourly. Leaderboard from the repository:

| Zero-shot model | Commercial NRMSE | Residential NRMSE |
|---|---|---|
| Transformer-L (Gaussian), trained on synthetic data | 13.31 % | 79.34 % |
| Persistence ensemble | 16.68 % | 77.88 % |
| Previous-day persistence | 16.96 % | 98.41 % |

After fine-tuning on six months: Transformer 12.96 % commercial against LightGBM 16.02 %. Reading: on commercial buildings a pretrained model beats persistence by a fifth; on single homes nothing beats a persistence ensemble. Limitations: hourly only, temperature is the only covariate, no newer foundation models on the leaderboard, no second version found. The repository is still alive under a renamed organisation; no successor benchmark was found (one search).

Consequence for contamination: Buildings-900K and the real evaluation sets are in the LOTSA corpus and the GIFT-Eval pretraining set, and a 100,000-series subset of Buildings-900K is in the Chronos-2 training corpus (section 6.3) [P].

**Prabowo et al. (2024).** "BTS: Building Timeseries Dataset: empowering large-scale building analytics." NeurIPS 2024 Datasets and Benchmarks. [P for acceptance, M for content] Three Australian buildings, more than ten thousand sensor series with Brick metadata. A sensor-level set, not a many-sites set.

**Wang et al. (2023, ProEnFo / EnFoAV).** arXiv 2307.07191; https://github.com/Leo-VK/ProEnFo. [P] 21 energy sets: GEF12 (20 series), GEF14, GEF17 (8), Covid19, PDB, Spanish, Panama, three BDG-2 sites (Hog 24, Bull 41, Cockatoo 1), renewable sets, two price series. Not confirmed as a NeurIPS paper (the repository cites the arXiv version only). No data licence stated.

**EnFoBench** (Balint, KU Leuven). https://github.com/attila-balint-kul/energy-forecast-benchmark-toolkit; data `EDS-lab/electricity-demand` on Hugging Face (BSD-3, gated). [P] Harmonised open smart-meter sets with building class (residential or commercial), location and about 30 hourly reanalysis weather variables per location. Source sets and counts not listed on the pages opened.

Building-specific foundation models: **Building-MoE** (*Building Simulation*, 2026; sparse mixture-of-experts model for building load) [S, page not opened]; "A load forecasting method for multiple buildings based on time-series foundation model" (*Building Simulation*, 2026) [S, title only]; a small-commercial-building study in which a hybrid model beat zero-shot TimesFM (R² 0.66) and an early Chronos (R² 0.55) [S]. **Park et al. (2025)**, arXiv 2506.00630, fine-tuned foundation models on one net-zero commercial building; zero-shot "generally suboptimal", low-rank adaptation as good as full fine-tuning [A]. **Bose et al. (2024)**, NeurIPS 2024 workshop, arXiv 2411.14421, synthetic commercial buildings; heterogeneity of the data matters more than parameter count [A].

### 2.2 Building Data Genome 2 and the ASHRAE competition

**Miller et al. (2020).** "The Building Data Genome Project 2, energy meter data from the ASHRAE Great Energy Predictor III competition." *Scientific Data* 7:368. https://github.com/buds-lab/building-data-genome-project-2. [P, counts computed today from the repository's `metadata.csv`]

- 1,636 non-residential buildings, 3,053 meters, 19 sites, **hourly**, calendar years 2016 and 2017.
- Meters: electricity 1,578 buildings; chilled water 555; steam 370; hot water 185; gas 177; water 146; irrigation 37; **solar 5**.
- Primary use: Education 617, Office 307, Entertainment/public assembly 204, Lodging/residential 168, Public services 166, Other 29, **Healthcare 29**, Parking 24, blank 21, Warehouse/storage 15, Manufacturing/industrial 13, Retail 12, Services 11, Technology/science 7, Food 6, Utility 4, Religious worship 3.
- The 29 healthcare buildings: sub-use Hospital 10, Patient care 6, Support 4, General medical and surgical hospital 2, Senior care 2, Specialty hospital 2, Health services 1, Outpatient clinic 1, Crematorium 1. Sites: Eagle 10, Rat 7, Mouse 5, Hog 4, Fox 1, Lamb 1, Cockatoo 1. Meters: electricity 27, chilled water 13, steam 9, hot water 5, gas 1, solar 0.
- Metadata fields: floor area, year built, floors, occupants, heating type, energy ratings, coordinates, time zone; site weather files.

Assessment: the closest structural analogue of a meter–building–site hierarchy with building metadata, but hourly, two years, almost no on-site generation, and healthcare is under 2 % of buildings.

**Miller et al. (2020).** "The ASHRAE Great Energy Predictor III competition: overview and results." *Science and Technology for the Built Environment* 26(10):1427–1447. [M] Kaggle, late 2019; a subset of 2,380 meters from 1,449 buildings [S]. Task is one year of training and two years of prediction of hourly use given weather (a counterfactual-baseline task, not short-term forecasting). Winners were ensembles of gradient-boosted trees with heavy data cleaning.

### 2.3 Smart-meter and site data sets

See section 6 for access details. Short notes on content:

- **Low Carbon London** [P]: 5,567 London households, half-hourly, November 2011 to February 2014, about 167 million rows, CC BY 4.0. About 1,100 households on a dynamic time-of-use tariff in 2013.
- **Irish CER trial** [M; the archive page returned HTTP 403 today]: half-hourly, July 2009 to December 2010, over 5,000 homes and small businesses with surveys; request form, no redistribution. By Haben et al.'s count it is the single most reused open set (42 % of the open-data papers they reviewed) [P].
- **UCI ElectricityLoadDiagrams20112014** [P]: 370 Portuguese clients, 15-minute, kW, CC BY 4.0, no client metadata; clients created after 2011 are zero before; daylight-saving artefacts in March and October.
- **Pecan Street Dataport** [M]: US homes with circuit-level and solar data; free academic access is limited to small subsets.
- **IDEAL** [P]: 255 UK homes, electricity and gas, room sensors, surveys; own end-user licence; about 30 GB.
- **Ausgrid solar home data** [M; the page moved, 404 today]: 300 homes, half-hourly, July 2010 to June 2013, with separate general consumption, controlled load and gross generation, so net load can be built.
- **End-use load profiles for the US building stock** [P for access, M for building types]: calibrated simulations, 15-minute, residential and commercial, CC BY 4.0, public cloud bucket; believed to include hospital and outpatient types. Synthetic.
- **FeederBW** [P]: section 6.1.
- **EWELD** [P]: 386 industrial and commercial users in southern China, 15-minute, 2016 to 2022, with extreme-weather labels; includes one hospital (user U381).
- **GoiEner** [P]: 25,559 Spanish supply points, hourly, 2014 to 2022, with tariff, self-consumption type, contracted power and economic-activity code.
- **UNICON** [P]: La Trobe University, five campuses, 2018 to 2021, 15-minute electricity, with annotated efficiency measures and the COVID shutdown.

### 2.4 Hospital and healthcare load: data and studies

Data. No open panel of measured hospital electricity at sub-daily resolution was found. What exists: BDG-2's 29 healthcare buildings (hourly, two years) [P]; one hospital in EWELD [P]; a one-year hourly series for a Phoenix hospital from an open portal, re-hosted on GitHub [S]; New South Wales public-hospital hourly data that requires a formal request [S]; a Kaggle "AI-enabled hospital energy load" table of 4,000 rows of unclear provenance, probably synthetic [S]; simulated hospital and outpatient profiles in the US stock model [M].

Studies.
- **FatehiJananloo, Stopps and McArthur (2023).** "Exploring artificial intelligence methods for energy prediction in healthcare facilities: an in-depth extended systematic review." arXiv 2311.15807. [A] Of 1,884 records only 17 address hospital energy prediction. Occupancy and weather are the main predictors; gaps in "time dynamics, operational status and preprocessing".
- **Cao, Li and Li (2020).** "Electrical load prediction of healthcare buildings through single and ensemble learning." *Energy Reports* 6:2751–2767. [S] One general hospital in Shanghai; boosted trees and random forest best.
- **Taha et al. (2023).** *Future Internet* 15:134. [S] One UK hospital trust; nine algorithms; data restricted.
- **Bagnasco et al. (2015).** "Electrical consumption forecasting in hospital facilities: an application case." *Energy and Buildings* 103:261–270. [M] One clinic in Turin, neural network, day ahead.
- **Rahimi and Patel (2025).** arXiv 2507.06077. [A] One case; LSTM against ARIMA and Prophet.
- A German hospital with combined heat and power, multi-energy scheduling study (*Energy*, 2024) [S]: the unit runs at full output or follows the electrical load when that is lower; the electricity forecast matters little when load exceeds the unit's capacity; heat load is the main driver.

No multi-hospital forecasting study was found (two searches). The private panel is new as data; that is an argument for the descriptive paper, not by itself for a machine-learning paper.

### 2.5 Predictability at site scale against regional load

| Evidence | Numbers | Tag |
|---|---|---|
| National, France, GAM day ahead | 1.3–1.4 % MAPE | [P] |
| Control area, Germany, Chronos-2 with weather and holiday | 2.44 % MAPE; trained Transformer on 8.75 years 2.34 %; the paper's naive baseline 5.24 % | [P] |
| Best model against day-type persistence, by level (KIT benchmark) | control area 59.6 % better; feeders 42.3 %; single clients 23.3 % | [P] |
| Pretrained MOIRAI-Large, normalised MAE by level | building 0.0752; city 0.0622; region 0.0463; country 0.0383 | [P] |
| Fine-tuning gain by level, same paper | building 0.8 %; city 10.1 %; region 13.8 %; country 12.0 % | [P] |
| Low-voltage feeders (about 36 homes), Chronos-2, 15-minute, four days | median R² 0.57, MAE 3.84 kW | [P] |
| Commercial buildings against homes (BuildingsBench) | 13.3 % against 79.3 % NRMSE | [P] |
| FETS: accuracy against spectral entropy of the series | r = 0.69 to 0.80 | [P] |

Reading: the skill a model can add over a naive reference shrinks steadily toward the single site, and so does the return on fine-tuning. Haben et al. state that no method is state of the art at low-voltage level [P].

---

## 3. Net load and behind-the-meter generation

### 3.1 Net-load forecasting

- **Kaur, Nonnenmacher and Coimbra (2016).** "Net load forecasting for high renewable energy penetration grids." *Energy* 114:1073–1084. [M] Additive (load minus solar forecast) against integrated (direct) net-load models on a microgrid.
- **van der Meer et al. (2018).** Gaussian-process probabilistic forecasts of consumption, solar and net demand for single buildings, *Applied Energy* 213:195–207; seasons, aggregation and penetration, *Solar Energy* 171:397–413. [M]
- **Wang et al. (2018).** "Data-driven probabilistic net load forecasting with high penetration of behind-the-meter PV." *IEEE Trans. Power Systems* 33(3):3255–3264. [M] Decompose into solar, gross load and residual, model dependence with copulas.
- **Sun et al. (2020).** "Using Bayesian deep learning to capture uncertainty for residential net load forecasting." *IEEE Trans. Power Systems* 35(1):188–201. [M]
- **Stratman et al. (2023).** "Net load forecasting with disaggregated behind-the-meter PV generation." *IEEE Trans. Industry Applications*. [S] Disaggregate, forecast each part, recombine, with an error compensator; compared with direct forecasting on Pecan Street data.
- **de Vilmarest et al. (2024)**, section 1.4: adaptive probabilistic net load for GB regions. [A]
- **Browell and Fasiolo (2021)**, section 1.9. [M]
- **Kaas et al. (2026)**, section 4.2: zero-shot models on feeders whose net load goes to about −50 kW. Without weather covariates the score for *producer* peaks collapses (F1 0.78 to 0.57) while consumer peaks barely move (0.75 to 0.72) [P]. The generation part of net load is where covariates carry the information.
- A zero-shot study of weekly community *residual* load with TiRex (energy communities, 2026 preprint): foundation models beat persistence on all metrics except bias [S, page not opened].

### 3.2 Disaggregation of behind-the-meter generation

Kara et al. (2018), "Disaggregating solar generation from feeder-level measurements", *Sustainable Energy, Grids and Networks* 13:112–121 [M]; Tabone, Kiliccote and Kara (2018), real-time disaggregation behind individual meters [M]; a 2024 preprint proposes to score net-load forecasts as a function of solar penetration (arXiv 2403.05009) [S]. All concern solar, whose output is a smooth function of observable weather. On-site thermal generators that switch on and off by schedule, price or fault are not covered.

### 3.3 Regime switching, mixtures, abrupt operational switching, industrial loads

- **Berk, Hoffmann and Müller (2018).** "Probabilistic forecasting of industrial electricity load with regime switching behavior." *Int. J. Forecasting* 34(2):147–162. DOI 10.1016/j.ijforecast.2017.09.006. [S] An inhomogeneous Markov-switching model for companies whose load jumps at random times between a production and a standby regime, plus a simple test of whether a profile switches at all. Won the third IIF–Tao Hong award. The single closest precedent for generator-driven level shifts. Limitation: private data, per-site parametric model.
- **Abélès et al. (2024)**, section 1.4: Markov-switching variances estimated online. [A]
- **Moore, Zhu and Chu (2026).** "Online change-point detection using foundation probabilistic forecasting models." NeurIPS 2026. [A] Each observation is mapped through the model's predictive quantiles to an approximately Gaussian monitoring statistic, fed to CUSUM or MOSUM, with a buffer between context and target and bootstrap thresholds. Simulations only; no formal guarantee stated.
- **Zaytsev, Kuskova and Coppedge (2026).** "Stability-constrained regime-aware forecasting for heterogeneous panel time series." NeurIPS 2026. [A] A warning: on two real panels the regime-aware architecture did not beat a pooled linear model or a random walk; the contribution is a stability certificate for gated mixtures. Regime structure does not pay by default.
- **Zhou et al. (2026)**, WeL-RAC, section 1.6: motivated by "operating regimes rare in training data". [A]
- **Schoess and von Wangenheim (2026).** "When, not how much: evaluating time-series foundation models on sparse events." arXiv 2609.39386. [A] Twelve foundation models on five sparse series: their point forecasts add at most 0.031 in chance-corrected average precision over training-free references for *when* events occur; linear probes on the frozen backbones beat the model's own forecast in 29 of 30 cases; averaging quantiles beats the median. The representation knows more about event timing than the forecast head uses.
- Recent industrial-load work [S, one search, pages not opened]: a 2026 paper clusters demand into regimes with self-organising maps and trains one network per regime (grid level, *AIMS Energy* 14(2)); a 2026 paper notes deep models struggle when industrial load patterns switch often and proposes meta-learning (*Frontiers in Energy Research*); reviews name the production schedule as the main driver; a 2025 utility challenge report found binned regressions beating Transformers and blamed regime shifts for part of the error.
- Combined heat and power: the literature forecasts heat load and schedules the unit (section 2.4). No paper was found that forecasts a site's net electricity import across generator starts and stops (two searches).

### 3.4 Summary of the state of knowledge

Net load with solar is well studied, and in 2026 foundation models with weather covariates handle it at feeder level. Net load with a dispatchable on-site generator is close to untouched: one statistical paper for industrial production regimes (2018), none for foundation models, and the FETS authors list commercial-building and prosumer loads as absent from public benchmarks [P].

---

## 4. Foundation models and deep learning applied to load

### 4.1 The two studies named in the team's notes

**Spoek, Ben Hicham, Derzsi, Althaus, Mitsos and Müller (2026).** "Systematic evaluation of TabPFN-TS and Chronos-2 for zero-shot heat load forecasting in district heating networks." arXiv 2608.20024 (v2, 6 October 2026), RWTH Aachen. [P]
- Data: a Munich network of 11 mixed-use buildings, 15-minute, January 2020 to January 2025 (proprietary); Flensburg city network, hourly, 2024 (public).
- **Context length** (24-hour forecasts; tested 1 day, 1 week, 4 weeks, 12 weeks, 1 year): at hourly resolution both models are best with **12 weeks**; at 15 minutes TabPFN-TS is best with 12 weeks and Chronos-2 with 4 weeks; one year does not help. Adding six weeks from a year earlier is worse than 12 recent weeks (12.69 % against 11.42 % CVRMSE).
- Full year 2024, hourly, day ahead: Chronos-2 12.48 % CVRMSE (95 % interval 10.88 to 14.37), TabPFN-TS 13.07 %, best trained model (TFT) 14.61 %, direct LightGBM 15.87 %, naive 23.66 %. On Flensburg: 9.82 % and 10.37 %, with TFT and DeepAR inside the critical difference.
- **Forecast against measured temperature** (208 starts, June to December 2024): supplying measured and forecast temperature as separate past covariates and forecast temperature as the future covariate, error rises from 11.41 % to 12.56 % for Chronos-2 (+10.1 %) and from 11.89 % to 12.77 % for TabPFN-TS (+7.4 %). Richer weather sets add little (Chronos-2 10.60 % to 10.32 %).
- **Residual corrector**: a second zero-shot model forecasts the next two hours of the base forecast's residual at 15 minutes; 7.3 % to 7.5 % lower 12-hour energy error than a single high-frequency forecaster, differences in short-term CVRMSE not significant.
- **Drift**: trained baselines re-trained on a drift signal improve by 4.4 %, 9.9 %, 13.9 %, 18.4 % in 2021 to 2024; without re-training their gap to the zero-shot models widens every year (about 5 to 8 points), with re-training it stays at about 3.3 to 4.5 points.
- **Calibration**: Chronos-2's upper tail under-covers in both networks; relative interval width is smallest in winter and largest in summer.
- Limitations: one small proprietary network; main benchmark uses perfect weather.

**Lu, Qin, Zhou, Bai, Wen, Kang and Wang (2026).** "Electricity load forecasting under extreme heat and cold waves." *Nature Communications* 17:10041. DOI 10.1038/s41467-026-77014-0. Received 22 December 2025, accepted 7 August 2026, published 21 August 2026. Code https://github.com/hkuedl/Heat-Cold_Wave_Load_Forecasting (MIT), Zenodo 10.5281/zenodo.21060741. [P]
- **ESDF, Extreme Synthesis-Disentanglement Forecasting**, three stages. (1) A diffusion model guided by an extreme-weather classifier generates joint temperature–load samples for heat and cold waves. (2) Three encoders (shared, real-specific, synthetic-specific) trained with a distribution-alignment loss, an orthogonality penalty, reconstruction and the forecast loss, so that artefacts of the synthetic data are separated out. (3) The forecaster uses the shared and real-specific parts only. Backbones: MLP, LSTM, CNN.
- Data: 80 regional sets of about 800 to 1,200 load–temperature samples: Europe 18 (2015–2018), PJM 19 (2021–2023), Texas 6, Guangdong 20, Hunan 14, India 2. Hourly load and temperature. Processed data are public for Europe and PJM only. Extreme samples are 6.4 % of the data, labelled by excess heat and cold factors.
- Results: average accuracy (1 − nMAE) 97.11 % on extreme periods; nMAE lower than the strongest baseline per region by 9.8 % to 33.5 %, nRMSE by 7.5 % to 34.5 %; augmentation alone gives about 8.4 %, with disentanglement about 21.3 %. Economic estimates: about 25.18 million euro per day of avoided exposure in Europe against an LSTM (an upper bound based on the value of lost load), about 96,800 dollars per day in PJM balancing.
- Baselines: MLP, LSTM, CNN, N-BEATS, ImpactNet, Informer, Autoformer. **No foundation model.** The forecast horizon is not stated in the parts of the article that could be read.
- Limitations stated: region-specific training, no transfer to regions without history, gains narrow under severe sparsity, structural change not modelled.
- Regional series, not sites.

### 4.2 Zero-shot evaluations on load and smart meters, 2024 to 2026

**Obermeier, Pruckner, Haselbeck and Zeiselmair (2026). FETS benchmark.** *Energy and AI* 2026, 100867; DOI 10.1016/j.egyai.2026.100867; arXiv 2604.22328 (v2 July 2026); data 10.5281/zenodo.19418721; code github.com/OberMarco/Energy_Benchmark_TSFM_pub. [P]
- 54 (data set, target) pairs in nine categories (load, market, grid, residential load, mobility, heat, balancing services, non-dispatchable generation, general), mostly European, mostly 15-minute, mostly 2022 onward. Named sets include German power, industrial profiles (VEA), California, Netze BW feeders, Berlin households, vehicle charging, a wind farm, heat-pump data.
- Weather covariates are archived **forecasts**: the latest ECMWF run available at least nine hours before the forecast origin.
- Overall median NRMSE: Chronos-2 with covariates 0.472, TiRex-2 with covariates 0.474, XGBoost 0.611, random forest 0.696, with the trees tuned and trained on the full target history. Fine-tuned Chronos-2 0.599, worse than zero-shot: fine-tuning improved only 16 of 54 series and collapsed interval coverage on easy aggregated loads (0.94 to 0.27 on German load).
- Context: error falls up to about 2,000 steps (three weeks at 15 minutes), then levels off.
- On the least-contaminated subset: TiRex-2 0.36, Chronos-2 0.38, TabPFN-TS 0.39, XGBoost 0.46, random forest 0.53.
- Accuracy correlates with a forecastability index from spectral entropy (r 0.69 to 0.80).
- Stated gaps: **commercial-building and prosumer loads are missing**; tail risk and asymmetric costs not studied; multivariate mode excluded; fine-tuning only preliminary.

**Hertel, Pütz, Kolar, Schäfer, Mikut and Hagenmeyer (2026).** "A benchmark for electrical load forecasting across grid levels: time-series Transformers outperform established methods." arXiv 2607.15705; github.com/KIT-IAI/load-forecasting-benchmark. [P]
- Three levels: one control area (2015–2025), 200 feeders (FeederBW), 287 clients (cleaned UCI set). Hourly, 96-hour horizon issued every hour, monthly re-training, 100 hyperparameter trials per model, Diebold–Mariano tests per series.
- Ten methods: linear, LightGBM, MLP, CNN, LSTM, N-HITS, TFT, a standard encoder–decoder Transformer, the authors' YAformer, zero-shot Chronos-2.
- The standard Transformer is best on control area and feeders (8.3 % and 6.6 % below the best non-Transformer). On feeders Chronos-2 is second: the Transformer wins on 46 % of series, Chronos-2 on 20 %. Chronos-2 is best on the 287 clients but its training data overlap this set. Chronos-2 wins at short lead times (first 6 hours on feeders), the Transformer at long ones.
- **Special days**: on the control area Chronos-2 does not return to normal after the winter holidays, raises load on Good Friday, misses the Ascension long weekend and over-predicts before Christmas; long-weekend and school-holiday features help but it still trails.
- Ablations (no numbers): long context, covariates and continuous re-training all matter; one week of context barely beats the baseline; full context adds little over one month.
- Limitations: point forecasts only; load assumed available in real time; weather is reanalysis or very short-term forecast.

**Kaas, Treutlein, Gerber, Neumann, Phatthanakhuha, Resch, Mikut and Hagenmeyer (2026).** "Probabilistic low-voltage peak load forecasting with time series foundation models evaluated on application-oriented metrics." arXiv 2607.01966. [P]
- 200 feeders, 15-minute, four-day horizon (384 steps), two weeks of context, weather, time and metadata covariates.

| Model | MAE kW | Pinball | Winkler | Coverage (target 0.90) |
|---|---|---|---|---|
| Chronos-2 | 3.839 | 0.5545 | 22.18 | 0.8975 |
| TabPFN-TS | 4.137 | 0.5767 | 23.07 | 0.9269 |
| Chronos-Bolt (+ covariate regressor) | 4.110 | 0.8746 | 34.98 | 0.6211 |
| XGBoost with four days of context | 4.184 | 0.6219 | 24.88 | 0.809 |

- Peaks: Chronos-2 MAE rises to 7.30 kW in consumer peaks and 8.79 kW in producer peaks; **all models cover less during peaks**.
- Application metric: one-hour rolling mean above 40 % of the feeder's maximum, scored as precision, recall and F1, separately for consumption and feed-in. Chronos-2 F1 0.75 (consumer) and 0.78 (producer).
- Without weather: Chronos-2 MAE 3.84 to 4.81 kW; still competitive with baselines that have covariates.
- Limitations: weather is not an ex-ante forecast; the metric ignores peak size.

**Kaljevic, Arzola and Zhang (2026).** "Benchmarking time series foundation models for load forecasting under covariate uncertainty." arXiv 2610.07232; accepted for the 2027 IEEE PES Grid Edge conference. [P]
- Three hourly system-level sets (ISO New England 2015–2019, an anonymous utility 1987–1991, California 2021–2025). Chronos-2 (zero-shot and fine-tuned) against TimesFM 2.5, Moirai 2.0, TiRex (univariate) and four trained models.
- True future covariates cut Chronos-2's zero-shot MAE by 46.4 %, 20.1 %, 9.0 %. With Gaussian noise of one residual standard deviation on the covariates the error rises by 13 % to 43 %; with five standard deviations it is **worse than using no covariates** on all three sets, and TimesNet is more robust.
- Fine-tuning gains 4 % to 6 % without covariates and 13 % to 14 % with perfect covariates.
- Limitations: noise is synthetic and independent, no real weather forecasts, single runs.

**Aliullah, Oelhaf, Fouché, Deuschel, Bergler, Maier and Bayer (2026).** "Parameter-efficient adaptation of time series foundation models for electrical load forecasting." arXiv 2610.28200. [P] Country, region, city and building series (36 BDG-2 buildings); 2,048-hour context, 96-hour horizon. Numbers in section 2.5. Rank-16 low-rank adaptation gets most of the full fine-tuning gain with 1 % of parameters; at building level both gain about 0.8 %. Authors: building forecasts need "more informative operational covariates" more than adapter capacity; their metrics do not measure peak timing, bias or calibration.

**Simeone (2026).** "Time series foundation models for energy load forecasting on consumer hardware." arXiv 2602.10848. [P] One Texas system series, univariate. Day-ahead MASE at 2,048 hours of context: Moirai-2 0.307, Chronos-Bolt 0.315, Chronos-2 0.334; all still improving with context. Coverage of the 90 % interval at 512 hours: Chronos-2 95.1 %, Chronos-Bolt 86.1 %, Moirai-2 71.0 %. During the February 2021 winter storm errors more than double (MASE about 0.86 to 0.93). Single author, single series.

**Za'ter and Hodge (2026).** "Empirical assessment of time-series foundation models for power system forecasting applications." arXiv 2604.22077. [P, the paper has internal inconsistencies] Texas zones, older model generation. Zero-shot day-ahead nMAE 7.8 % to 12.3 %, judged too high for operations; after fine-tuning 2.8 % to 3.0 % against 3.1 % to 3.8 % for trained models; weather covariates help load by 0.1 to 0.2 points; joint training across targets helps load consistently (Moirai-L 2.95 to 2.73); TimesFM and Chronos-Bolt transfer best to unseen zones.

**Hertel et al. (2026).** "Explainable load forecasting with covariate-informed time series foundation models." arXiv 2604.28149. [P] Control area, day ahead, weather from reanalysis plus a holiday flag. MAE and MAPE: Chronos-2 156.2 MW, 2.44 %; TabPFN-TS 163.2 MW, 2.55 %; Transformer trained on 8.75 years 150.2 MW, 2.34 %; on one year 213.4 MW, 3.32 %. Covariates cut MAE by 27.0 % and 31.5 %. Chronos-2 is near its best with about **16 weeks** of context. Shapley attributions: past load about 89 %, covariates about 11 %, holiday the largest covariate. Both models struggle near public holidays.

**Meyer, Zapata, Kaltenpoth and Müller (2025).** "Benchmarking time series foundation models for short-term household electricity load forecasting." *IEEE Access* 13:218141–218153; arXiv 2410.09487. [A] Chronos, TimesFM, Time-MoE comparable to Transformers trained from scratch and better as context grows.

**Lin, Yun, Xia, Palensky and Vergara (2024).** arXiv 2412.12834. [A] Five zero-shot models beat Gaussian-process and support-vector baselines on UK, German and Dutch load at 15 to 60 minutes.

**Mulayim et al. (2025).** "Can time-series foundation models perform building energy management tasks?" arXiv 2506.11250. [P] The sceptical reference, on the 2024 model generation: on unseen homes the models are only marginally better than automatic ARIMA; covariates did not help and ridge regression with covariates beat them on thermal behaviour; rankings change with the metric (RMSE rewards smoothing, peak recall does not).

**Neupane (2026).** ESHED-38, arXiv 2611.14535. [A] 38 households in Erbil, daily data, five years: zero-shot Chronos-2 is significantly the best one day ahead; best models are 20 % to 25 % better than seasonal naive; recorded weather helped no model.

**Moran (2026).** Preregistered test on GB national demand, 1 January 2024 to 31 October 2026, day ahead: github.com/AndyMoran/gb-foundation-model-tests, release `demand-results`, 4 November 2026. [P, release notes only] Chronos-2 about 7 % and a model listed as "Timestral-209M" about 9 % better than a weekly-lag regression, both below the preregistered 10 % target; TimesFM 2.5 no better; **the system operator's weather-driven forecast had less than half the error of every model**. Not peer reviewed.

**ChandraMohan (2026).** "How seasonal reference choice changes the apparent gains of Chronos models in electricity load forecasting." arXiv 2611.29653. [A] 60 cases from eight public hourly series: Chronos-Bolt's median week-ahead gain falls from 17.3 % against weekly persistence to 11.9 % against a reference chosen on validation data; clear wins fall from 21 to 14 of 30.

### 4.3 Covariates, calendar, causality, calibration, extremes (2026)

**Kreusel, Beichter, Nikoltchovska, Schäfer, Mikut, Zahn and Hagenmeyer (2026).** "On the encoding of calendar features in covariate-informed time series foundation models." arXiv 2610.13676. [P]
Four models (Chronos-2, TabPFN-TS-3, TiRex-2, TimesFM-3), nine hourly series (traffic, transit, one control area, three feeders, water), seven encodings, 8,192-hour context, day-ahead.

| Model | All days, without → best covariates | Holidays | Non-holidays |
|---|---|---|---|
| Chronos-2 | 0.690 → 0.644 (−6.8 %) | 2.230 → 1.229 (−45 %) | −2.1 % |
| TabPFN-TS-3 | 0.844 → 0.697 (−17.5 %) | 2.820 → 1.163 (−59 %) | −12.2 % |
| TiRex-2 | 0.784 → 0.752 (−4.1 %) | 2.156 → 1.232 (−43 %) | −0.5 % |
| TimesFM-3 | 0.654 → 0.626 (−4.3 %) | 2.118 → 0.997 (−53 %) | −0.1 % |

(MASE.) The best-to-worst encoding gap within one model is 4.8 % to 9.9 % on ordinary days and 44 % to 83 % on holidays; several model–encoding pairs are worse than no covariates. The best encodings are target encodings (mean load by hour and weekday, holiday treated as Sunday). Even with the best encoding, holiday error stays at about twice the ordinary-day level. Reading: calendar flags move the all-days score by 4 % to 7 % for the leading models, which matches "a holiday flag helps modestly".

**Bai (2026).** "Forecasting associations, not interventions: a preregistered causal audit of covariate-aware time series foundation models." arXiv 2610.31869. [A] Chronos-2, TiRex-2, TabPFN-TS, TimesFM-2.5 answer what-if covariate paths with the confounded observational slope (R² 0.90 to 1.00 against the confounding reference) and under-respond by a factor of 2 to 5 on two physical systems with randomised actuators. Where the effect is identifiable least squares recovers 100 %, Chronos-2 75 %, TiRex-2 34 %. Interventional post-training with low-rank adapters cuts the gap by 52 % to 61 % at 1 % to 3 % accuracy cost. Single author; relevant to any on/off flag supplied as a covariate.

**Calibration.** Adler et al., "Beyond accuracy: are time series foundation models well-calibrated?", ICLR 2026 [A]: five models, better calibrated than baselines, not systematically over- or under-confident. Decker and Tresp, "Evaluating uncertainty calibration in probabilistic time series foundation models", NeurIPS 2026 [A]: systematic miscalibration appears once calibration is checked by horizon and conditionally; post-hoc recalibration fixes some forms only. Energy-specific evidence: upper tail under-covered on heat load (Spoek) [P]; coverage lower in peaks on feeders (Kaas) [P]; fine-tuning can destroy coverage (FETS) [P].

**Extremes.** Lu et al. (regional, no foundation-model baseline) [P]; Simeone (one storm, one series) [P]; EWELD offers labelled extreme events for industrial and commercial users [P]. No dedicated zero-shot study of site-level load in heat waves or cold spells was found (one search).

**Piao, Chen, Matsubara and Sakurai (2026).** UseCast, arXiv 2612.07139. [A] 55 tasks with evaluation windows in 2026 plus fev-bench: quantile-only models have half the quantile loss of seasonal naive yet "succeed" on only 15 % to 21 % of windows when documented rules, path realism and threshold events (for example "will demand exceed its recent peak") are required; a wrong threshold call is the commonest failure after rule fixes; accuracy and deployment success rank model pairs differently on about a third of pairs.

### 4.4 Energy-specific foundation models

- **Tu et al. (2024). PowerPM.** NeurIPS 2024; arXiv 2408.04057. [P for acceptance, S for content] Temporal encoder with exogenous variables and a hierarchical encoder across user, district and city; masked modelling plus contrastive learning; about 250 M parameters; pretrained on about 987 GB of private hierarchical consumption data (from a Chinese provincial grid company, from memory); 44 downstream tasks. Weights and data were not public as far as I know [M].
- **Ge, Zhou and Guo (2026). VOLT.** arXiv 2612.10678, Tsinghua. [P] About 97 M parameters; mixture-of-experts encoder, a covariate mixer and a cross-attention covariate decoder; pretrained on 432 load, solar and wind series (81.6 M steps at 15 minutes) from public operators, competitions and Chinese provinces; day-ahead with weather-forecast covariates. Zero-shot RMSE against Chronos-2 on five held-out US balancing areas: load 0.0207 against 0.0307 (−32.6 %); solar −13.4 %; wind −7.5 %. Point forecasts only; 15 regional test series; no site-level test; release of weights not stated.
- Earlier domain models (PowerGPT and others) are [M] and not re-checked.
- Review: Ferdaus et al. (2025), "Foundation models for clean energy forecasting", arXiv 2507.23147 [A].

### 4.5 General models that these energy papers use as references

fev-bench (Shchur et al., NeurIPS 2026 Evaluations and Datasets; arXiv 2509.26468) [P]: 100 tasks, 46 with covariates; its abstract says that existing foundation models often lose accuracy by ignoring covariates. Chronos-2 (arXiv 2510.15821) [P]: context up to 8,192 steps; all multivariate and covariate training data synthetic. TiRex-2 (arXiv 2607.01204, NeurIPS 2026 oral) [A]: recurrent, past and future covariates, constant cost per new patch. t0 (arXiv 2609.24559) [A]: known-future covariates add 6.3 points of skill over 30 tasks. Details belong to the other sub-area notes.

---

## 5. Forecast value in energy operations

**Bergmeir et al. (2025).** "Comparison and evaluation of methods for a predict+optimize problem in renewable energy." *IEEE Access*, DOI 10.1109/ACCESS.2025.3555393; arXiv 2212.10723. [P]
IEEE-CIS challenge 2021: six campus buildings and six solar arrays at 15 minutes; forecast a month, then schedule batteries and lectures to minimise wholesale cost plus a quadratic peak charge. "Increased predictive accuracy does not directly and not always translate into improved optimization performance": the most accurate team (MASE 0.646) did not have the lowest cost; the winner (MASE 0.744) optimised over six forecast scenarios and gained at least 2 % over deterministic optimisation. Building-load accuracy correlated with cost far more than solar accuracy; overall MASE only weakly. Data public on IEEE DataPort.

**Kodaira (2026).** "Beyond forecast accuracy: decision-centric evaluation of Chronos-2-derived probabilities for day-ahead coincident-peak battery planning." arXiv 2612.06888. [A] Tokyo-area retailer, six test months. Chronos-2 was more accurate than XGBoost for both peak probability and peak hour. With daily scheduling its net value was about 1.8 % higher; with threshold-based selection of operating days it was about **28 % lower**. Single author, estimated values.

**Logan, Qi and Xu (2026).** "Nonparametric kernel regression for coordinated energy storage peak shaving with stacked services." arXiv 2602.16586, IEEE PES GM 2026. [A, numbers S] New York commercial building, 0.6 MW battery: a policy learned directly from history captures 38.1 % to 58.5 % of the perfect-foresight saving; a day-ahead forecast-then-optimise controller only 33.0 % to 39.8 %. Two thirds of the attainable value is lost with either.

**Soman et al. (2020).** "Peak forecasting for battery-based energy optimizations in campus microgrids." e-Energy 2020; arXiv 2005.13517. [A] 156 buildings, two years; a model for the k highest hours of the day beats adapted load forecasters by 11 % to 32 %; a 4 MWh battery saves 496,320 dollars a year. More accurate top-2 prediction can reduce savings because discharge per hour falls [S].

**Putz, Gumhalter and Auer (2023).** "The true value of a forecast: assessing the impact of accuracy on local energy communities." *Sustainable Energy, Grids and Networks* 33:100983. [S] More accurate forecasts did not necessarily give more value. **Coignard et al. (2021)**: a less accurate forecast does not necessarily reduce self-sufficiency [S]. **Moosbrugger et al. (2025)**, section 1.6 [A]. **Abolghasemi and Bean**, arXiv 2211.13586: correlation 0.81 between error and cost under systematic over-forecasting [S].

**Haben et al. (2021)** [P]: "very few examples of the impact and role the forecast's accuracy has on the outputs of the application"; no detailed study of probabilistic against point forecasts in applications.

Classics [M]: Hobbs et al. (1999), value of load forecasts for unit commitment, *IEEE Trans. Power Systems* 14(4):1342–1348; Hanna et al. (2014), demand-charge dispatch with solar and load forecasts, *Solar Energy* 103:269–287; Kumar et al. (2018), stochastic model predictive control of a campus battery with demand charges, *IEEE Trans. Power Systems* 33(4); Risbeck and Rawlings (2020), economic model predictive control with peak demand charges, *IEEE Trans. Automatic Control* 65(7); Henni et al. (2022), industrial peak shaving with probabilistic forecasts and risk attitude, *Applied Energy* 327:120088; Donti, Amos and Kolter (2017), task-based end-to-end learning, NeurIPS 2017 (load forecasting with generator scheduling and battery tasks).

Hospitals and flexibility [S]: a Californian medical centre reports up to 45 % of the summer bill from demand charges and a 140 kW reduction, 20 % to 25 % of peak, with a 1 MWh battery; a Boston hospital's 572 kW battery is expected to save over 130,000 dollars a year; a Canadian utility runs a demand-response programme for public hospitals. No systematic study of hospital flexibility potential or of forecast value at hospitals was found.

---

## 6. Public datasets and access

### 6.1 Candidates for an open counterpart of "many heterogeneous sites with hierarchy, metadata, weather and regime shifts"

| Data set | Level and size | Resolution, period | Metadata | Weather | Hierarchy | Net load or regime shifts | Access and licence | Tag |
|---|---|---|---|---|---|---|---|---|
| **FeederBW** (Treutlein et al., *Sci. Data* 13:1283, 2026; arXiv 2602.03521) | 200 low-voltage feeders, Baden-Württemberg | 1 minute; April 2023 – March 2025; 209 M rows; 99.36 % complete | Homes and businesses per feeder; installed capacity of solar, combined heat and power, batteries, heat pumps, chargers, **with dated changes** | Hourly, by postcode, **1–3 hour forecasts** from a regional model | Feeder → substation (v1.1) | Yes: net active power, feed-in to about −50 kW; installations change over time | Zenodo 10.5281/zenodo.19550073, v1.1 of 13 April 2026, 8.5 GB, **CC BY 4.0**; code github.com/KIT-IAI/FeederBW | [P] |
| **BDG-2** (Miller et al. 2020) | 1,636 non-residential buildings, 19 sites, 1,578 with electricity | Hourly; 2016–2017 | Use type, area, year, floors, ratings | Per site | Meter → building → site | Almost none (5 solar meters); documented anomalies | GitHub buds-lab/building-data-genome-project-2 (large files via LFS); licence to confirm | [P] |
| **EWELD** (Liu et al., *Sci. Data* 10:615, 2023; DOI 10.1038/s41597-023-02503-6) | 386 industrial and commercial users, three cities, southern China | 15 minutes; June 2016 – August 2022 | Industry class (17 sections, 45 divisions) | Temperature, humidity, rain; 20 labelled extreme-event types, 5,741 records; typhoons | None | Shutdowns, closures, extreme events | Figshare 10.6084/m9.figshare.21893808.v3; data licence not confirmed (page refused); only 63 users above 90 % complete | [P] |
| **GoiEner** (Quesada et al.; Zenodo 10.5281/zenodo.7362094) | 25,559 Spanish supply points, homes and businesses | Hourly; November 2014 – June 2022 | Tariff, **self-consumption type**, contracted power, activity code, province | None | Province, municipality | COVID period; self-generation flag | Zenodo, 3.9 GB compressed; CC BY 4.0 stated (page also says CC BY-SA) | [P] |
| **UNICON** (Moraliyage et al., HSI 2022, DOI 10.1109/HSI55341.2022.9869498) | One university, five campuses | 15 minutes; 2018–2021 | Annotated efficiency measures and events | Nearest station | Campus → building → meter (per the paper; not confirmed today) | COVID shutdown; interventions | Kaggle `cdaclab/unicon`; licence not stated on GitHub | [P] |
| **UK feeder-level smart-meter aggregates** (several network operators, from 2024) | One operator's set (NGED, packaged by Energy Systems Catapult, v1.0.0, first released 4 February 2026): about 3,000 secondary substations [P]. A combined multi-operator version is described as about 100,000 feeders and 2 million meters [S] | Half-hourly; published in monthly batches about a month behind real time | Meter count per feeder; small-area geography | None | Feeder → secondary substation → licence area | Domestic only, aggregated over at least five meters | NGED set: **CC BY 4.0**, open tier, listed as draft on a Smart Data Research UK data service [P]; other operators' portals not opened (one requires login) | [P]/[S] |
| **IEEE-CIS predict+optimize** (Monash) | 6 buildings, 6 solar arrays | 15 minutes; up to 5 years for two buildings | Little | Reanalysis and station | None | Solar; cost function with peak charge | IEEE DataPort, public | [P] |
| **GEFCom2017** | 8 zones plus totals, New England | Hourly | None | Temperature | Yes, zonal | None | Public; in fev-bench and LOTSA | [M] |
| **Schneider "Power Laws"** (DrivenData 2018) | Several hundred building sites (count from memory) | Mixed | Area, base temperature, holidays | Yes | None | Varied site types | Competition terms forbid redistribution | [P for terms] |
| **Low Carbon London** | 5,567 homes | 30 minutes; 2011–2014 | Tariff group | None | Constructed | None | CC BY 4.0 | [P] |
| **Irish CER** | Over 5,000 homes and small businesses | 30 minutes; 2009–2010 | Surveys | None | None | None | Request form; no redistribution | [M] |
| **US stock end-use profiles** | Simulated, very large | 15 minutes | Full building models | Actual and typical years | Region → type | Synthetic | CC BY 4.0, public bucket | [P] |

Not usable as open benchmarks [M]: the UK Smart Energy Research Lab panel (secure access only); Pecan Street beyond small free subsets.

### 6.2 What is in fev-bench and GIFT-Eval

**fev-bench energy tasks** (26 of 100) [P, appendix table of arXiv 2509.26468v2]: ETT (four frequencies); Solar (weekly, daily); ENTSO-e load at 15 and 30 minutes and hourly (6 series, 3 known covariates); EPF-BE, DE, FR, NP, PJM (hourly, 2 known covariates each); ERCOT (daily, hourly, weekly, monthly; 8 series); GFC12 (11 series), GFC14 (1), GFC17 (8), hourly, horizon 168, one known covariate; Solar with Weather (15 minutes and hourly); KDD Cup 2022 wind (three frequencies). **No building, smart-meter or site-level task.** The one known covariate in the GFC tasks is temperature; the GEFCom source data hold observed temperature, so this is perfect foresight (my inference from the source data, not a statement in the benchmark paper). Reported shares of tasks flagged as seen in training: Chronos-2 0 %, TabPFN-TS 0 %, Chronos-Bolt 0 %, TiRex 1 %, Sundial 1 %, Toto-1.0 8 %, TimesFM-2.5 10 %, Moirai-2.0 28 %.

**GIFT-Eval test split, energy** [P, Table 13 of arXiv 2410.10393]: Electricity (the UCI 370-client set at four frequencies), Solar, ETT1, ETT2.

**GIFT-Eval pretraining set (built on LOTSA), energy** [P, Table 14]: Buildings900K (1,792,328 series); BDG-2 Panther (105), Fox (135), Rat (280), Bear (91), Hog (24), Bull (41), Cockatoo (1); Low Carbon London (713); SMART (5); IDEAL (219); Sceaux; Borealis (15); London Smart Meters (5,520); GEF12 (20), GEF14, GEF17 (8); Covid19 Energy; PDB; Spanish; ELF; Elecdemand; Australian Electricity Demand; Wind Farms; KDD Cup 2022; Residential Load Power (271) and Residential PV Power (233).

**Chronos-2 real training data, energy** [P, Table 6 of arXiv 2510.15821]: Electricity (370), Solar, Wind Farms, London Smart Meters (5,560), Buildings 900K (100,000 series). Not listed: BDG-2, GEF sets, ERCOT.

**TimesFM-2.5**: reported to pretrain on the GIFT-Eval pretraining collection plus web data [S]. **TabPFN-TS**: synthetic data only [S]. Newer models (TimesFM-3, TiRex-2, TabPFN-TS-3, Toto-2.0, t0): corpora not checked here.

### 6.3 Contamination by data set

| Data set | fev-bench task | GIFT-Eval test | In LOTSA / GIFT-Eval pretraining (Moirai family, TimesFM-2.5) | In Chronos-2 corpus |
|---|---|---|---|---|
| FeederBW | no | no | no (released 2026) | no |
| EWELD, GoiEner, UNICON, Irish CER, IEEE-CIS Monash | no | no | not listed | not listed |
| BDG-2 | no | no | **yes** (7 sites) | not listed |
| Low Carbon London | no | no | **yes** | **yes** |
| UCI Electricity | no | **yes** | test set (excluded from pretraining) | **yes** (non-test part) |
| Buildings-900K (US stock simulations) | no | no | **yes** | **yes** (subset) |
| IDEAL, SMART, Sceaux, Borealis | no | no | **yes** | not listed |
| GEFCom 2012, 2014, 2017 | **yes** | no | **yes** | not listed |
| ENTSO-e load, ERCOT, EPF | **yes** | no | partly (a Spanish series) | not listed |

"Not listed" means absent from the disclosed tables, which is weaker than proof of absence.

---

## 7. Open problems named by the field

Statements by energy-forecasting authors, with source.

1. **Public data do not cover commercial buildings and prosumers.** FETS 2026 lists both as missing categories and under-represented asset types as its first limitation [P]. Haben et al. 2021: fewer than 24 % of 221 low-voltage papers used any open data, and 56 % of those used one of four sets [P].
2. **No method is state of the art at low-voltage and site level**; comparisons are narrow (Haben et al.) [P]. In 2026 the disagreement persists in a new form: zero-shot models lead in FETS, Kaas and Spoek; a trained Transformer with re-training leads in Hertel; at national level an operator's weather-driven forecast is twice as good as zero-shot models (Moran) [P].
3. **Special days and their neighbours.** Chronos-2 fails on long weekends and school holidays (Hertel) [P]; holiday error remains twice the ordinary level even with the best encoding (Kreusel) [P]; rules are country-specific (Arora and Taylor) [A].
4. **Covariates that are themselves forecasts.** Benchmarks assume observed weather (Hertel, Kaas, Hertel-explainable, Aliullah all state this as a limitation) [P]; real forecasts cost 7 % to 10 % (Spoek) [P]; synthetic noise can make covariates harmful (Kaljevic) [P]. Weather ensembles for probabilistic site forecasts remain an open avenue (Haben) [P].
5. **Peaks and tails.** Coverage falls in peaks (Kaas) [P]; upper tail under-covered (Spoek) [P]; tail risk and asymmetric cost not studied (FETS) [P]; under-forecasting in extremes is the costly direction (Lu) [P]; metrics in use do not measure peak timing, bias or calibration (Aliullah) [P]; the double-penalty problem of pointwise errors (Haben) [P].
6. **Accuracy is not value.** Haben 2021, Putz 2023, Bergmeir 2025, Kodaira 2026 [P/A/S]. Forecasting and control should be evaluated jointly under the operating rule (Kodaira) [A].
7. **Adaptation without damage.** Fine-tuning helps little at building level (Aliullah) and can destroy calibration (FETS) [P]; trained models need re-training under drift and then stay 3 to 4.5 points behind (Spoek) [P]; continuous re-training matters (Hertel) [P].
8. **Operational realism.** Load is assumed available in real time (Hertel) [P]; metadata are incomplete or wrong (FeederBW paper) [P].
9. **Operating status and regimes at sites.** The hospital review names "time dynamics, operational status" as gaps [A]; building papers ask for "operational covariates" (Aliullah) [P]; rare operating regimes motivate WeL-RAC [A]; production and standby regimes (Berk et al.) [S].
10. **Explainability for operators** (Haben; Hertel-explainable; FETS) [P].
11. **Domain-level benchmarks.** ICML 2026 position paper: aggregate leaderboards hide domain performance; energy is named as a domain shaped by physical laws and strong seasonal structure (seven models, 72 data sets, six domains) [A].

---

## 8. ML venues: what was accepted, and what made it general

Checked today against the official accepted-paper lists (orals and posters) of ICML 2022–2026, NeurIPS 2023–2026 and ICLR 2024–2026, by title keywords (load forecast, electricity, electric load, smart meter, energy forecast, net load, peak load, energy demand, energy or power consumption, and others) [P]. KDD proceedings were not checked; one web search for KDD 2025 or 2026 load-forecasting papers returned none [S].

Papers with load or building energy in the title: **three in five years, none at ICML.**
- BuildingsBench, NeurIPS 2023 Datasets and Benchmarks: scale (900 thousand simulated buildings), a zero-shot and transfer protocol, an open leaderboard.
- BTS: Building Timeseries Dataset, NeurIPS 2024 Datasets and Benchmarks: open data with a standard metadata schema.
- PowerPM, NeurIPS 2024 main track: a foundation model with a hierarchy encoder, 44 downstream tasks; private data at very large scale.
(Also SolarCube, NeurIPS 2024 Datasets and Benchmarks, for solar.)

Energy-themed papers accepted in 2026 are on other problems: power-system optimisation and dispatch (ADA, GridDiffuser, ProOPF), grid and data-centre control benchmarks (MARL2Grid-TR, DC2Grid), building emulation and control (NeuralBES, Smart Buildings Control Suite).

Papers by energy-forecasting groups that were accepted with general titles:
- **SLiDE** (Pütz, Glavas, Schäfer, Oreshkin, Coates), NeurIPS 2026 [A]: a shared linear latent recurrence for history encoding and for rollout under future exogenous inputs. Evidence on electricity prices and retail demand plus a synthetic transfer test: about 20 % lower MSE on price samples with out-of-range inputs, about 30 % lower MAE under an unseen exogenous process. General claim: robustness when exogenous inputs shift.
- **TS-ICL** (Le Naour, Nabil, Petralia; EDF), NeurIPS 2026 [A]: a time-indexed in-context model that unifies forecasting and imputation, covariates through a synthetic causal prior, strong with partially observed context.
- **Adaptive conformal predictions for time series** (Zaffran et al.), ICML 2022 [A]: theory on the learning rate of adaptive conformal inference plus a parameter-free aggregation; electricity prices are the case study.
- **Baguan-TS**, ICML 2026 [A]: in-context forecasting with covariates; "real-world energy datasets" as the applied test.
- **TiRex-2**, NeurIPS 2026 oral [A]; **fev-bench**, NeurIPS 2026 [P].

Related accepted work on problems this project meets [A unless noted]: ORCA, black-box online residual adaptation of foundation models (NeurIPS 2026; 5 models, 8 sets); change-point detection with foundation forecasters (NeurIPS 2026); calibration evaluation (NeurIPS 2026; ICLR 2026); regime-aware panel forecasting with a negative empirical result (NeurIPS 2026); covariate adapters UniCA and CoRA and test-time adaptation COSA (ICLR 2026; titles only [P]); DAG and KITE on exogenous variables (ICML 2026; titles only [P]); "Position: time-series foundation models require explicit domain-level benchmarks" (ICML 2026).

What made the accepted ones general: (1) the title and the claim are about a forecasting property (covariate shift, calibration, adaptation, in-context learning), not about load; (2) evidence on at least two unrelated domains plus a controlled synthetic test; (3) energy data are the proving ground or one benchmark domain; (4) dataset papers go to the datasets track and need open data.

---

## 9. Gaps

1. **Dispatchable on-site generation behind the meter.** Net load with solar is well covered; a site whose import jumps when a generator starts or stops is covered by one 2018 statistical paper on industrial regimes and nothing on foundation models. FETS states the category is missing from public data.
2. **Realistic future covariates.** Almost every benchmark gives observed weather. Only Spoek (one site), FETS (archived forecasts, no ablation published in the text) and Kaljevic (synthetic noise) touch the problem. No method paper uses the structure of weather-forecast error (lead time, ensemble spread) inside a zero-shot model.
3. **Binary event covariates.** Holidays are the only event studied (Kreusel). Whether a covariate-aware model responds correctly to an on/off flag, and how to make it, is open; the causal audit suggests under-response.
4. **Hierarchy with foundation models.** No energy paper found that uses meter–site–organisation structure in context or produces coherent probabilistic forecasts with a zero-shot model. Joint training across targets helped load in one study.
5. **Clean site-level evaluation.** fev-bench has no site-level energy task; LOTSA has absorbed most public building data; FeederBW is the only large clean set, and one group (KIT) has so far published nearly all results on it.
6. **Extremes at site level.** Regional only (Lu); one storm on one series (Simeone). EWELD has labels but no foundation-model study was found.
7. **Value under realistic operating rules.** Four papers show accuracy and value diverge; none proposes a general remedy that keeps a zero-shot model and changes only what is asked of it.
8. **Multi-hospital evidence.** None found.

---

## 10. Ideas worth testing

Ordered by how well the literature supports both generality and a large effect. Each has a cheap test that can kill it.

**A. Forecasting through operational switches: regime-pure context for zero-shot models.**
Reasoning. The largest remaining error is at generator sites, and gap 1 is real. A zero-shot model conditions on whatever is in its context; a context that mixes generator-on and generator-off days gives a blurred prior for tomorrow. Shapley results show the last day carries almost as much weight as the long context (Hertel-explainable), so after a switch the model is plausibly anchored on the wrong regime for a day or more (an inference to test, not a published result). Tools now exist as accepted building blocks: change-point statistics from the model's own quantiles (Moore et al.), probes that read event timing from frozen backbones (Schoess and von Wangenheim), retrieval of similar past cases (WeL-RAC). The general statement would be: for series with latent discrete operating states, select or re-weight context by state and forecast a mixture over tomorrow's state.
Public tests: FeederBW feeders with combined heat and power or large solar; wind turbines with curtailment flags (in fev-bench, so contaminated but standard); EWELD shutdowns; GoiEner self-consumption sites; synthetic switching imposed on clean fev-bench series.
Kill test: give the model an oracle state label (as covariate, and as context filter). If the error at switching sites falls by less than about 15 %, stop. Warning from the literature: regime-aware structure bought nothing on two real panels (Zaytsev et al.), and ORCA already covers black-box residual adaptation.

**B. Covariates that are forecasts: propagate covariate uncertainty through a zero-shot model.**
Reasoning. Gap 2 is acknowledged as a limitation in at least five 2026 papers, the damage is measured (7 % to 10 % with real forecasts; harmful at high noise), and the classical remedy (Taylor and Buizza: push each ensemble member through the model) has not been carried to foundation models. It is general: any known-future covariate that is itself predicted (weather, prices, promotions, schedules). fev-bench's covariate tasks use realised values, so a "noisy known covariates" protocol is a contribution reviewers can check. The issued temperature forecast in the private panel is the real-world case.
Public tests: fev-bench covariate tasks with archived forecasts substituted (GFC, ENTSO-e, Solar with Weather); FeederBW, whose weather is already forecast data; FETS pipeline.
Kill test: on two public sets, compare (i) point forecast as covariate, (ii) ensemble members pushed through and pooled, (iii) forecast plus past forecast-versus-actual pairs in context (Spoek's device). If (ii) and (iii) recover less than a third of the gap to perfect covariates, stop. Risk: on the private data the temperature effect is modest, so the applied section would be weaker than the benchmark section.

**C. Event covariates done right (holidays, switches, interventions).**
Reasoning. Kreusel shows a 44 % to 83 % spread on holidays from encoding alone and a remaining factor of two after the best encoding; Bai shows under-response to intervened covariates and that a small adapter repairs half of it. A method that estimates each event's effect in context (from the same series' past events and from sibling series in the panel) and applies it as a structured correction would treat holidays and known generator outages in one frame. Effect sizes on event days are large, which earlier attempts lacked.
Kill test: on Kreusel's public series, does an in-context event-effect estimator beat the best target encoding on holidays by more than 10 %? Risk: gains are confined to a few percent of days, so the all-days headline stays small; Kreusel's group is likely to continue this line.

**D. Hierarchy as context.**
Reasoning. Gap 4. Chronos-2-type group attention lets related series share information at inference; a panel with meter–site–organisation structure and metadata is the natural test. Evidence that it could pay: joint training helped load (Za'ter and Hodge). Evidence against: reconciliation gains are usually small in point accuracy. Worth a two-day probe only: forecast each meter with its siblings and parent in context against alone, on BDG-2 (clean for Chronos-2 and TabPFN-TS) and FeederBW (feeder and substation).

**E. A clean site-level energy benchmark as supporting contribution, not as the paper.**
FeederBW, BDG-2 (for models whose corpus excludes it), GoiEner, EWELD and UNICON together cover hierarchy, metadata, forecast weather, net load, extreme events and structural breaks, and none is in fev-bench. The ICML 2026 position paper and FETS give the motivation. As a main-track contribution this is weak (benchmarks go to the datasets track, and the private data cannot be released); as the "general first" half of a method paper it is exactly what is missing.

**F. Path functionals (daily peak, time of peak, threshold crossing) from marginal quantiles.**
Reasoning. UseCast and Kaas show threshold and peak events are where quantile-only models fail in use, and Kodaira shows value can invert. But the peak niche now has an evaluation paper with foundation models (Kaas), and earlier attempts in this direction gave small gains. Only worth pursuing if tied to idea A (the peak at generator sites is a switching event) rather than as a stand-alone peak method.

Baselines a 2027 reviewer will expect in any of these: Chronos-2, TiRex-2, TabPFN-TS-3 and TimesFM-3 zero-shot with covariates; a fine-tuned variant; a global Transformer with covariates and monthly re-training (Hertel); tuned LightGBM or XGBoost on the full history (FETS); a GAM with Kalman adaptation and expert aggregation (Obst); ORCA-style residual adaptation; and a seasonal reference chosen on validation data rather than weekly persistence alone (ChandraMohan).

---

## 11. Not verified, and searches that did not run

- Not opened: the energy-communities zero-shot paper (bot protection); Building-MoE (publisher login); the Figshare page of EWELD (licence); the Irish archive page (403); the Ausgrid page (404); the UK feeder portal (login).
- The shared search budget ran out repeatedly, so most topics had one search pass only: a 2026 perspective or research agenda from the energy-forecasting community (one pass, none found; section 7 is therefore assembled from the limitation sections of individual papers); KDD 2025 and 2026 (one pass, none found; proceedings not opened); heat waves and cold spells with foundation models; new commercial and industrial data sets; hierarchy with foundation models; AI weather ensembles for load; triad prediction. A negative result from one pass is weak evidence of absence.
- Corpora of TimesFM-3, TiRex-2, TabPFN-TS-3, Toto-2.0 and t0 were not checked against the shortlist in section 6.
- All [M] entries need a bibliographic check before they are cited.
- The official conference lists were filtered by title only; a load-motivated paper with a general title is found only if its authors were recognised.
