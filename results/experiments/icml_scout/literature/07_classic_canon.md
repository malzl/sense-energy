# 07 — The classic forecasting canon, read for pretrained forecasters

Survey date: 17 December 2026. Scope: which proven classical forecasting principles are not yet exploited by, or wrapped around, zero-shot time-series foundation models, and what happened when somebody tried.

## How to read these notes

Every number carries a verification mark.

- **[V]** the primary source was opened during this survey (paper, arXiv page, model card, or the authors' own blog). Unless the source is in the full-text list below, only its abstract page was read.
- **[S]** taken from a search-result summary or a secondary citation; the primary source was not opened.
- **[M]** from memory of the literature; not re-checked. Treat as a pointer, not as a citable number.

Read in full or in the relevant tables: Choudhry et al. (test-time augmentation), Guan et al. (orchestration), Kreusel et al. (calendar encodings), Lee et al. (ELF), Dai et al. (ORCA), Wang, Goude and Yao (forgetting factors), Lipiecki et al. (temporal hierarchies for prices), the extended Chronos-2 paper, the survey of post-training methods, TimeCopilot, the Chronos-3 blog and model card, the TimesFM-3 blog, Hyndman's blog post, the textbook chapter, and the three load papers of the Goude group. Five classical sources were read directly from extracted text: FFORMA, temporal hierarchies (working paper), bagged exponential smoothing, the M5 paper and Bergmeir (2024).

Limits of this survey.
- All web pages other than those five were read through an automated fetch-and-summarise tool, not by eye. Numbers quoted from tables are as that tool reported them; check each against the PDF before it goes into a paper.
- The shared web-search budget ran out about two thirds of the way through. A handful of classical references (marked [M]) could not be re-checked; section 13 lists them.
- Negative findings ("nobody has applied X to pretrained forecasters") rest on two to six differently worded searches each, plus the July to November 2026 survey of post-training methods. They are indications, not proof of absence. This literature grows weekly: re-run the checks in section 13 before claiming novelty.

Benchmarks referred to throughout: GIFT-Eval (97 configurations; scores are error relative to the seasonal naive forecast, lower is better), fev-bench (100 tasks; skill score in per cent, higher is better), BOOM (observability series), TIME (50 new datasets, 98 tasks, ICML 2026).

---

## 0. One-table summary

| # | Classical principle | Typical classical gain | Tried on pretrained forecasters? | Realised gain there | Headroom |
|---|---|---|---|---|---|
| 1 | Forecast combination | 10 to 14 % over selection or equal weights with learned weights (M4); combination wins every M competition | Yes, heavily (2025 to 2026) | At most 5.6 % lower error than the best single model on GIFT-Eval; equal weights are worse than the best single model | Small, crowded |
| 2 | Temporal aggregation and cross-temporal reconciliation | 2 to 4 % at the finest level, 20 to 33 % at the coarsest (M3); 17 % on weekly hospital demand | Only once, with a tabular model on electricity prices | 0.6 to 1.7 % hourly, 3.8 to 8.5 % daily | Moderate to large, almost unoccupied |
| 3a | Bagging and test-time augmentation | 4.5 % (bagged exponential smoothing, M3 monthly) | Yes (November 2026) | 0.5 to 1.0 % on GIFT-Eval, 1.3 to 5.0 % on fev-bench; unfiltered averaging hurts by 5 % | Small unless per-window selection is solved |
| 3b | Decomposition, Theta, trend handling | Theta won M3; decomposition underlies most multi-seasonal methods | Only as "views" inside one study | Loess decomposition, detrending and coarse resampling tested and dropped; a simple seasonal-decomposition view kept, worth 0.8 % for Chronos-2 | Small on public benchmarks; open for seasonality longer than the context |
| 3c | Local versus global, fine-tuning | Global models match or beat local ones on groups of series | Yes | Mixed: from "rarely helps, up to 52 % worse on short series" to large gains in one domain | Moderate, model dependent |
| 4 | Structural change, level shifts | Averaging across estimation windows beats a single window for all but the smallest breaks | No dedicated wrapper found; failures documented | Regime-switch failures; naive history truncation costs up to 15 % | Large for series with abrupt shifts |
| 5 | Advance information, special days | More than 80 % on holidays, about 10 % elsewhere (German load) | Yes (2026): calendar encodings, text steering | Holiday error roughly halved, but still 1.7 to 2.0 times the normal-day error | Large on affected days, small on averages |
| 6 | Density combination and evaluation classics | Theory: linear pool too wide, quantile averaging sharper | Partly | No dedicated study of pooling theory on pretrained models; leaderboards cannot resolve small gains | Small for accuracy, large for credibility |
| 7 | Online learning and adaptation | 20 % over the best expert (French load); 26 to 57 % in the COVID break | Yes (ICML 2025, NeurIPS 2026) | 4 to 8 % lower squared error on quiet data; abrupt shifts and probabilistic scores explicitly left open | Large under breaks, modest otherwise |
| 8 | Direct versus iterated; forecast stability | Iterated usually wins with long lags; direct is more robust | Decoding: yes. Stability: barely | Learned decoding schedule recovers 6 to 8 % of the oracle gain | Small (decoding), unknown (stability) |

---

## 1. Forecast combination

**Canonical references.** Bates and Granger (1969, Operational Research Quarterly) [M]; Clemen (1989, International Journal of Forecasting) [M]; Timmermann (2006, Handbook of Economic Forecasting) [M]; Stock and Watson (2004), who named the forecast combination puzzle [M]; Smith and Wallis (2009) and Claeskens, Magnus, Vasnev and Wang (2016), who explain the puzzle by the estimation error of the weights [M]; Wang, Hyndman, Li and Kang (2023), "Forecast combinations: an over 50-year review" [V, abstract]. Competitions: M3 (Makridakis and Hibon 2000), M4 (Makridakis, Spiliotis and Assimakopoulos 2018, 2020), M5 (same authors, 2022), M6 (Makridakis et al. 2023 preprint). Meta-learning: FFORMA (Montero-Manso, Athanasopoulos, Hyndman and Talagala 2020). Simple robust rules: Jose and Winkler (2008) on trimmed and winsorised means [M]; Petropoulos and Svetunkov (2020), the median of four statistical models.

**Size of the classical gain.**
- M4: 12 of the 17 most accurate methods were combinations; the hybrid winner was close to 10 % better in symmetric percentage error than the simple combination benchmark; none of the six pure machine-learning entries beat that benchmark [S, abstract of the 2018 paper]. Winner 0.821 and FFORMA 0.838 on the overall weighted average [V, quoted in Bergmeir 2024].
- FFORMA: selecting one model instead of averaging costs 10 %; equal weights over the same pool cost 14 %; removing any single pool member costs at most 1 %; about 40 % of series receive near-equal weights [V, paper text].
- The median of four statistical models (Petropoulos and Svetunkov 2020) was "similarly accurate" to the two M4 winners [V, as stated in the M5 paper].
- M5: the winner was an equal-weight combination of six gradient-boosting models and beat the best statistical benchmark by 22.4 %; the top five by more than 20 %, the top fifty by more than 14 %; only 415 teams (7.5 %) beat that benchmark. "What has remained constant in all five M competitions is the finding that combining improves forecasting accuracy." Two of the top five used multipliers that aligned item-level forecasts with trends seen at higher aggregation levels [V, paper text].
- M6: the "wisdom of crowds" added value; consistently beating the market benchmark proved very hard [V, abstract].
- COVID-19 Forecast Hub (Ray et al. 2023): an untrained, equally weighted median is the robust choice when the relative skill of members is unstable; trained weights help only when some members are reliably better [S].
- Why it works: error diversification, insurance against choosing the wrong model, and, for bagging, mostly model-selection uncertainty (Petropoulos, Hyndman and Bergmeir 2018 [S]).

**Tried on pretrained forecasters? Yes, and this is now the most crowded corner of the field.**
- TimeCopilot (Garza and Rosillo, August to November 2025): median of Chronos-2, TimesFM and TiRex, with isotonic regression to keep quantiles ordered; best GIFT-Eval result at the time for about 24 US dollars of compute. Scores only in a figure [V].
- TSOrchestra (Cao et al., December 2025): a fine-tuned language model sets the weights; state of the art on GIFT-Eval at release [V, abstract]. A search summary quoted "25.5 % lower error than the best individual model"; this conflicts with the controlled comparison below and is **unverified**.
- TimeRouter (Ning et al., June 2026): learned routing head with an ensemble fallback, no language model; GIFT-Eval score 0.6765 [V].
- TW3Cast (Thierry and Rochet, September 2026): a frozen routing table over lightly fine-tuned Chronos-2, TiRex and Toto; mean rank 19.4 against 33.8 for the best single base model; third of 130 leaderboard entries on 14 September 2026, the two above it agent systems [V].
- **Controlled comparison** (Guan, Zhan, Pan and Jin, October 2026, NeurIPS 2026 workshop; five candidates: Chronos-2, TiRex-2, FlowState, Moirai, Toto-2 313M) [V]:

  | System | GIFT-Eval error (lower is better) |
  |---|---|
  | Equal weights | 0.710 |
  | Best single model (TiRex-2, chosen with test labels) | 0.697 |
  | Median of three (TimeCopilot) | 0.690 |
  | TimeRouter | 0.665 |
  | Follow the recent leader (lowest error on recent backtests) | 0.662 (0.661 with three windows) |
  | Best deployable (constrained least-squares weights) | 0.658 (5.6 % better than the best single model) |
  | Oracle that picks the best model per window | 0.580 (16.8 % better) |

  Further findings: all top ten GIFT-Eval entries are orchestration systems; gains depend on complementarity, not on the number of members; a redundant member can cancel the gain; the follow-the-leader rule is best with three backtest windows and the weighted rule with ten, and both degrade with more history; the strongest methods are simple selection and weighting rules.
- Feature-based routing in the FFORMA tradition: the Complexity Router (Soni et al., May 2026) reaches 1.179 against 1.206 on M4 daily while calling the pretrained model for only 31.6 % of series [V]. But two studies find that series features do **not** predict the winner: Tan Jerome and Simon (July 2026, 30 datasets) [V] and the test-time-augmentation study below, where feature-based routers did not beat selection by recent backtest [V].
- Statistical ensemble (automatic exponential smoothing, ARIMA, Theta) on fev-bench: skill 20.2 % against 47.3 % for Chronos-2 [S].

**Judgement.** The puzzle is inverted for pretrained models: equal weights lose to the best member. A plausible reading, not tested in the source: the pool is small, its members were trained on overlapping data and so err together, and they differ in quality, which are the conditions under which classical theory says equal weights are not optimal. Learned weights then recover about 6 %. The remaining 11 percentage points up to the per-window oracle are the interesting part, and nobody has captured them. Combination as a headline contribution is not advisable; it must appear as a baseline. Two things are not yet done: pools that mix model classes (a pretrained sequence model, a tabular in-context model with covariates and a local statistical model), and combination rules built for a best member that changes over time (see section 7).

---

## 2. Temporal aggregation and multi-resolution forecasting

**Canonical references.** Multiple aggregation prediction algorithm (Kourentzes, Petropoulos and Trapero 2014); temporal hierarchies (Athanasopoulos, Hyndman, Kourentzes and Petropoulos 2017, European Journal of Operational Research); trace-minimising reconciliation (Wickramasuriya, Athanasopoulos and Hyndman 2019) [M]; cross-temporal reconciliation (Kourentzes and Athanasopoulos 2019; Di Fonzo and Girolimetto 2023) [M]; temporal hierarchies with autocorrelation for load (Nystrup, Lindström, Pinson and Madsen 2020) [M, numbers not re-checked]; review by Athanasopoulos, Hyndman, Kourentzes and Panagiotelis (2024) [M]; probabilistic temporal hierarchies with a neural network (Rangapuram et al. 2023) [S].

**Size of the classical gain** [V, working-paper tables of Athanasopoulos et al.].
- M3 monthly series, change in relative absolute error against independent base forecasts: at the monthly level 2.2 to 3.9 % better (exponential smoothing base) and 0.9 to 3.4 % (ARIMA base); at the annual level 19.6 to 33.4 % better; averaged over levels 5.9 to 11.5 % (weighted least-squares reconciliation; plain bottom-up gives 2.3 to 6.5 %). Quarterly series: at most 1.1 % at the quarterly level, and one estimator is 5.5 % worse there; 21 to 28 % at the annual level.
- Weekly emergency-department demand in the United Kingdom: scaled error 17.2 % lower one week ahead, 5.0 % lower over 1 to 52 weeks, 42.9 % lower for the annual total.
- Their simulations: no gain when the base models are correctly specified with known parameters; gains appear under parameter and model uncertainty, and are largest where the base model is worst. When the fine-level model is misspecified and cannot capture the drift, bottom-up makes the annual forecast 69 to 150 % worse, while reconciliation carries the good annual forecast down to the lower levels. This is the scenario that matters for pretrained models, which shrink trends (section 3).
- Electricity prices (Lipiecki, Bilińska, Kourentzes and Weron, International Journal of Forecasting, forthcoming 2026): reconciling hourly prices with 2- to 24-hour blocks improves hourly accuracy by up to 5.5 % and the daily baseload by up to 13.4 % [V].
- Counter-result: Neubauer and Filzmoser (2024) show that for temporally aggregated ARMA processes optimal reconciliation with the true covariance reduces to bottom-up [V, abstract]. In plain terms, a good enough model at the finest resolution leaves nothing for the coarser levels to add.

**Tried on pretrained forecasters? Almost not.**
- The only study found is the electricity-price paper above, which uses Mitra, a tabular pretrained model, zero-shot, and states "we are the first to use pretrained foundation models ... for temporal hierarchies". Gains for that model: 1.2 % hourly and 8.1 to 8.5 % at the 24-hour level in Germany; 0.6 to 1.7 % hourly and 3.8 % daily in Spain [V]. No sequence model (Chronos, TimesFM, TiRex) appears.
- Test-time augmentation study (Choudhry et al., November 2026): "coarse resampling (temporal downsampling)" was evaluated as a single alternative view of the context and **not deployed** [V]. This is a replacement of the context, not a reconciliation across levels, so it does not settle the question, but it warns that the naive version does not help on GIFT-Eval.
- Cross-sectional hierarchies: the extended Chronos-2 paper (October 2026) shows that feeding the whole hierarchy jointly cuts the incoherence between direct and summed forecasts from 3.8 to 2.0 % (quarterly tourism) and from 15.2 to 4.4 % (monthly tourism); bottom-up is then applied; trace-minimising reconciliation is not compared [V].
- **Chronos-3 (4 December 2026)** adds an aggregation head that forecasts the sum, maximum or minimum over the horizon directly, with uncertainty. The authors state that summing per-step forecasts "can give the wrong answer for totals" and report up to 30 % lower error on the fev-bench aggregation tasks [V, blog and model card]. The vendor has therefore confirmed the weakness that temporal hierarchies address, and fixed it with a second output, not with reconciliation. Nobody has reported feeding that aggregate forecast back into the per-step forecasts.
- Multi-scale inputs inside a model: Reverso (February 2026) feeds a downsampled copy of the context alongside the original and reports better long-horizon error [S].
- The survey of post-training methods (Xie et al., Transactions on Machine Learning Research, July to November 2026) covers ensembling, retrieval, online adaptation and conformal calibration, and does **not** cover hierarchical or temporal reconciliation [V].
- UseCast (Piao et al., 4 December 2026): on 55 tasks with evaluation windows in 2026, five pretrained models halve the quantile loss of the seasonal naive forecast yet "succeed" on only 15 to 21 % of windows (seasonal naive: 21 %); a broken documented rule is the first failure in 54 % of windows, and a fix that only rounds, clips and reconciles raises success to 33 to 41 % [V, abstract].

**Judgement.** This is the least occupied principle with a credible effect. Three reasons it could matter more for pretrained models than the 2 to 4 % classical figure at the finest level suggests. (a) Context limits: one year of half-hourly data is 17,520 steps; Chronos-2 accepts 8,192 [S], a released TiRex-2 checkpoint truncates to 2,048 [S], Chronos-3 accepts 32,768 [V]. Coarser levels see more calendar time through the same window, so they carry annual information that the finest level cannot see. (b) The base forecasts at every level cost nothing extra to train. (c) Pretrained models shrink trends and overstate persistence (sections 3 and 4), which is the misspecification case in which the classical simulations show the largest gains. The honest risk is the bottom-up result: if the finest-level forecast is already good, expect low single digits there and the real gain at daily and weekly totals and peaks.

---

## 3. Bagging, Theta, decomposition, local and global models

**Canonical references.** Bagged exponential smoothing (Bergmeir, Hyndman and Benítez 2016); sources of the bagging gain (Petropoulos, Hyndman and Bergmeir 2018); Theta (Assimakopoulos and Nikolopoulos 2000; Hyndman and Billah 2003, who showed it equals simple exponential smoothing with drift) [M]; seasonal-trend decomposition by loess (Cleveland et al. 1990) [M], its multi-seasonal extension (Bandara, Hyndman and Bergmeir 2021) [M], TBATS (De Livera, Hyndman and Snyder 2011) [M], Prophet (Taylor and Letham 2018) [M]; locality and globality (Montero-Manso and Hyndman 2021).

**Size of the classical gain.**
- Bagged exponential smoothing on M3 monthly: symmetric percentage error 13.64 against 14.29 for plain exponential smoothing (4.5 % better) and 13.89 for Theta; scaled error 0.846 against 0.889. No consistent gain on yearly and quarterly data [V, paper tables].
- The gain comes predominantly from model uncertainty (a different model form is selected on each bootstrap), not from data or parameter uncertainty [S, abstract].
- Theta won M3: 13.89 monthly, 8.96 quarterly [V].
- Global models: for groups of similar series global methods beat local ones, and a global model can in principle reproduce any set of local forecasts [S, abstract].

**Tried on pretrained forecasters?**
- **Test-time augmentation with a backtest gate** (Choudhry et al., "A Verifier from the Past", 18 November 2026; frozen Chronos-2, TiRex-2, PatchTST-FM-R1, Toto-2 313M) [V]:
  - Gated average of the three best views: error 0.45 to 0.97 % lower on GIFT-Eval, 1.3 to 5.0 % on fev-bench, 1.7 to 5.9 % on BOOM. All twelve model-benchmark pairs improve. Cost 2.4 to 9.5 forward-pass equivalents.
  - Averaging the whole pool without a gate makes Chronos-2 4.97 % **worse**; random selection 4.82 % worse (10.73 % on the probabilistic score); averaging jittered copies changes nothing (+0.03 %).
  - Headroom: best single view per configuration 1.4 to 4.1 %; best view per window, chosen in hindsight, 17 to 19 %. The backtest picks the truly best view in 19 % of configurations but about 11 % of windows (rank correlation 0.63 per configuration, 0.25 per window).
  - Which views: first differencing (Chronos-2, 0.85 %), seasonal decomposition (0.81 %), shorter lookback (Toto-2, 1.39 %; PatchTST-FM-R1, 0.65 %). Preferences barely transfer across models. For Chronos-2, decomposition helps most on strongly seasonal series (4.3 %) and differencing on weakly seasonal ones (6.4 %); both figures are retrospective.
  - **Evaluated and not deployed:** detrending, seasonal-trend decomposition by loess, coarse resampling, motif retrieval, regime or changepoint crops, anomaly cleaning, ARIMA-residual views, log differences, smoothing, despiking, power transforms.
  - Against regularised convex combinations of views the advantage is not statistically significant.
- Bootstrap bagging on older models (Modi and Pan, August 2025; Lag-Llama and others on Belgian load): qualitative claims only, one dataset [V, abstract].
- Trend handling (Cherif, July 2026; 1,728 rolling forecasts, 36 series): zero-shot Chronos beats Theta and exponential smoothing on average (scaled error 1.187, 1.337, 1.656) but under-extrapolates known trends: it tracks 80 % of a linear slope, 49 % of a damped one and 36 % of an exponential one, where exponential smoothing tracks 98 to 134 %. Chronos wins on 78 % of weakly trended series and 44 % of strongly trended ones; its 80 % intervals cover 77 % [V, abstract]. No Theta-style drift wrapper has been tested. One interpretability preprint reports that TimesFM-3 removes a least-squares trend internally when a gate fires [S, not opened].
- Controlled simulation (Ebrahim et al., September 2026; 7,200 series, nine processes): TimesFM-3 is never worse than 1.31 times the best method, while every classical method is at least 2.2 times worse somewhere; automatic ARIMA is 21 to 24 % better on seasonal ARIMA data with four or more cycles; on 1,000 M4 monthly series TimesFM-3 sits level with the entries ranked fifth to seventh [V, abstract].
- Fine-tuning (the local end of local versus global): low-rank fine-tuning "rarely helps" and can cost up to 52 % on short series (older models, 30 datasets) [V]; a review reports consistent gains (Laglil et al., July 2026) [V, abstract]; hydrology with Chronos-2 goes from 0.68 to about 0.90 efficiency after fine-tuning [V]; Chronos-3 does not support fine-tuning yet [V].
- Fine-tuning on the single series being forecast (SWIFT, Chen et al., 13 November 2026): the model is tuned on windows mined from the series' own history for each prediction; scaled error 6.41 % lower and quantile loss 4.83 % lower, averaged over four backbones and six long-history datasets; compute cost not stated in the abstract [V, abstract]. This is the purest "local model on top of a global one" result so far and sets the bar for any per-series wrapper.

**Judgement.** Bagging has little to offer: its classical gain came from model-selection uncertainty, and a single pretrained model has no selection step; jitter averaging confirms this. Decomposition as a wrapper has been tried: the loess version and detrending were dropped, and a simple seasonal decomposition survives only behind a gate, for under 1 % on average. Two openings remain: a drift correction for strongly trended series (small for demand series with weak trend), and seasonality longer than the context window, which is better attacked through section 2.

---

## 4. Structural change and level shifts

**Canonical references.** Intervention analysis (Box and Tiao 1975) [M]; joint outlier and level-shift detection (Chen and Liu 1993) [M]; regime switching (Hamilton 1989) [M]; choice of estimation window under breaks (Pesaran and Timmermann 2007) and averaging across windows (Pesaran and Pick 2011); intercept corrections and robust devices (Clements and Hendry 1998, 1999; Castle, Clements and Hendry 2015) [M]; robust Holt-Winters (Gelper, Fried and Croux 2010) [M]; adaptive forecasting under ongoing change (Giraitis, Kapetanios and Price 2013) [M]; intermittent demand (Croston 1972; Syntetos and Boylan 2005; Teunter, Syntetos and Babai 2011) [M].

**Size of the classical gain.** Averaging forecasts over estimation windows gives lower bias and error than a single window "for all but the smallest breaks", without having to estimate break dates [S, abstract]. In electricity load during the first COVID lockdown, adaptive versions of the same model roughly halved the error (section 7) [V].

**Tried on pretrained forecasters? Failures are documented; no dedicated remedy was found.**
- Interventions on synthetic generators (Jander, van Heeswijk and Mes, August 2026): Chronos-2 and TimesFM-2.5 both overestimate persistence and fail suddenly on the regime-switch pattern [V, abstract].
- Regime shifts in traffic data (Bishi et al., November 2026): degradation reaches 29 % in the regime that standard severity measures rate as mildest; severity scores do not predict harm [V, abstract].
- Mean shifts, variance changes and trends are linearly readable from model embeddings, with model-specific blind spots as shifts get small (Choi, Shook and Dubrawski, April 2026) [V, abstract]. A detector could therefore be built on the model's own representation.
- Naive truncation hurts on average: shortening the history raised error for three of four open models, for two of them by 15 % (Sikder and Pillutla, November 2026) [V]. Shorter lookback was nonetheless among the best gated views for Toto-2 and PatchTST-FM-R1, and "regime or changepoint crops" were tested and not deployed in the same study [V]. Window choice therefore matters, but only conditionally, which is the Pesaran and Timmermann setting.
- The NeurIPS 2026 paper on black-box online adaptation lists "settings with abrupt structural shifts and probabilistic metrics" as future work [V].
- Hyndman (August 2026) names robustness to structural breaks among the production properties that benchmarks do not report [V].
- Chronos-3 is trained on synthetic series with injected spikes, level shifts and trends paired with text, so an announced shift can be described in words (simulated cloud migration: error down 92 %; simulated store opening: 79 %) [V, blog]. This covers announced shifts, not unannounced ones.
- Intermittent demand: TimesFM-3 shows no advantage over simple benchmarks built from the history [V]; six of ten comparisons with the Syntetos-Boylan variant of Croston favour a pretrained model when re-planning is free, and rankings depend on the stability definition (Wang et al., NeurIPS 2026) [S].

**Judgement.** Large headroom for series with abrupt level shifts, and a clean classical theory to lean on (optimal window weights under a break of unknown date and size). Two cautions. Public benchmarks contain few labelled breaks, so a benchmark-wide average will barely move; the case needs a break-focused evaluation plus proof of no harm elsewhere. And the oracle numbers (17 to 19 % per window) show that the hard part is the gate, not the pool of alternatives.

---

## 5. Judgemental adjustment, advance information, special days

**Canonical references.** Judgemental adjustment in supply chains (Fildes, Goodwin, Lawrence and Nikolopoulos 2009); review of judgemental forecasting (Lawrence, Goodwin, O'Connor and Önkal 2006) [M]; promotions (Trapero, Pedregal, Fildes and Kourentzes 2013) [M]; rule-based forecasting of anomalous load (Arora and Taylor 2013, 2018); public holidays in load forecasting (Ziel 2018); triple seasonal methods (Taylor 2010) [M]; tutorial review of probabilistic load forecasting (Hong and Fan 2016) [M].

**Size of the classical gain.**
- More than 60,000 forecasts in four companies: adjustments improved accuracy in three; large and downward adjustments helped, small ones often harmed, upward ones were biased by optimism [S, abstract].
- German load, 64 ways of treating holidays: proper holiday modelling improves accuracy on holidays by more than 80 % and on other days by about 10 % [S, mirrored full text].
- French half-hourly load, nine years: a rule-based seasonal ARMA that maps each special day to a reference profile was the most accurate method up to a day ahead [S, abstract].
- M5: adding promotions and special events as regressors improved exponential smoothing by 6 % and ARIMA by 13 % [V].

**Tried on pretrained forecasters? Yes, during 2026, and the vendors are moving in.**
- Calendar encodings (Kreusel et al., 9 October 2026; Chronos-2, TabPFN-TS-3, TiRex-2, TimesFM-3; nine hourly datasets, four of them energy; context 8,192) [V]:

  | Model | Holidays, no covariates | Holidays, best encoding | Other days, best encoding |
  |---|---|---|---|
  | Chronos-2 | 2.23 | 1.23 | 0.62 |
  | TabPFN-TS-3 | 2.82 | 1.16 | 0.68 |
  | TiRex-2 | 2.16 | 1.23 | 0.73 |
  | TimesFM-3 | 2.12 | 1.00 | 0.60 |

  (scaled error, lower is better; each cell uses the encoding that is best for that model and day type, which for TiRex-2 and TimesFM-3 is a different encoding on holidays and on other days). The encoding alone moves the holiday error by up to 83 % within one model and the normal-day error by up to 9.9 %. The best holiday encodings are target-based: the mean of the target by hour and weekday computed from the context, with holidays mapped to Sunday. This is the classical similar-day profile, handed to the model as a covariate. Covariates carry 20 to 34 % of the attribution on holidays and at most 14 % elsewhere. **Even with the best encoding, holiday error stays 1.7 to 2.0 times the normal-day error** (ratios computed here from the paper's table: 1.98, 1.71, 1.68, 1.66).
- Day-ahead load for a transmission operator (Hertel et al., April 2026): zero-shot Chronos-2 and TabPFN-TS are competitive with a transformer trained on several years of that operator's data [V, abstract]; covariates improve absolute error by 27.0 % and 31.5 % [S].
- Load under covariate uncertainty (Kaljevic, Arzola and Zhang, October 2026): Chronos-2 leads when future covariates are accurate and degrades as covariate forecasts get noisy [V, abstract].
- Chronos-3 (4 December 2026): text is translated by a language model into a restricted vocabulary plus binary markers on the affected steps. Austrian load on Easter Monday, given a note and the two previous Easter Mondays: error down 53 %; average error down about 30 % on the new fev-text benchmark [V, blog].
- t0 (September 2026): known-future covariates add 6.3 skill points on the 30 fev-bench tasks that have them [V]. TimesFM-3 (August 2026) accepts known-future covariates [V].
- Expert-guided editing of a frozen model's forecast in trend-seasonal space (Le et al., July 2026) [V, abstract]. Context is Key (Williams et al., ICML 2025) for text-conditioned tasks [M].
- Analog methods reappear as retrieval augmentation: TS-RAG, TimeRAF, ROAR (May 2026) and FreshCast (October 2026). FreshCast lowers squared error by 14.0 % at a 96-step input and 5.7 % at 720 steps, and "post-training observations are a primary source of the gain" [V]. With contexts of 8,000 to 32,000 steps the model already sees those observations, so within-series retrieval has little left to give.

**Judgement.** The residual holiday gap is a clean, measurable target, and the rule-based reference-day logic, bridge days and the days around holidays have not been ported. Against this: holidays are a few per cent of days, so benchmark averages move little, and Amazon and Google now both ship channels for known future events. A contribution here has to be about the mechanism (why a model given a perfect flag still misses the profile), not about adding a flag.

---

## 6. Density forecasting and the evaluation classics

**Canonical references.** Strictly proper scoring rules (Gneiting and Raftery 2007) [M]; calibration and sharpness (Gneiting, Balabdaoui and Raftery 2007) [M]; linear pools and calibration (Hora 2004; Ranjan and Gneiting 2010; Gneiting and Ranjan 2013); quantile against probability averaging (Lichtendahl, Grushka-Cockayne and Winkler 2013); equal predictive accuracy (Diebold and Mariano 1995; Harvey, Leybourne and Newbold 1997) [M]; conditional predictive ability (Giacomini and White 2006) [M]; encompassing (Harvey, Leybourne and Newbold 1998) [M]; data snooping and model confidence sets (White 2000; Hansen 2005; Hansen, Lunde and Nason 2011) [M]; multiple comparisons with the best for M3 (Koning et al. 2005) [M].

**A correction to the brief.** The linear pool of calibrated forecasts is **over**dispersed (too wide), not underdispersed [S, Gneiting and Ranjan]. The beta-transformed pool repairs this. Quantile averaging is always sharper than probability averaging with the same mean [S, Lichtendahl et al.], so when members are themselves too narrow it stays too narrow.

**Tried on pretrained forecasters?**
- Calibration: five pretrained models are better calibrated than the baselines and not systematically over- or under-confident (Adler et al., ICLR 2026) [V, abstract]; autoregressive models become overconfident at long horizons [S]. Pooled metrics hide consistent horizon-wise and conditional miscalibration, and standard recalibration repairs only some of it (Decker and Tresp, November 2026) [V, abstract]. Recurrent models stay calibrated across horizons, patch transformers lose calibration at long ones (Michael et al., 2026) [V, abstract]. Chronos-2 has the best calibration on 23 of 24 metric-interval pairs in its own extended paper [V].
- Pooling: the test-time-augmentation study deploys a mixture of distribution functions and keeps the quantile-averaged version as a variant; TimeCopilot takes medians and repairs crossing; nobody was found applying the beta-transformed pool or score-optimal online weighting of quantiles (Berrisch and Ziel 2023 [M]) to pretrained pools.
- **Leaderboard resolution** (Sikder and Pillutla, 23 November 2026): GIFT-Eval can resolve 6.8 rank places while displayed neighbours differ by 0.91; its top ten span fewer than two resolvable steps; fev-bench, Chronos Benchmark II and TIME have resolutions 3.6 to 19 times their neighbour gaps; only BOOM resolves its top ten; rank-against-pool rules reversed 43 top-ten pairs without any model changing [V, abstract].
- Leakage: only 6 % of the 401 datasets used by 22 published models never appeared in any training corpus (Meyer et al. 2025, as cited by Hyndman) [V, via Hyndman].

**Judgement.** Little accuracy to win, much credibility. A sub-1 % gain on GIFT-Eval is inside the noise of the board. Paired per-task tests, confidence sets over the compared systems and a stated resolution are still unusual in this literature and are cheap to add.

---

## 7. Online learning and adaptivity

**Canonical references.** Prediction with expert advice (Cesa-Bianchi and Lugosi 2006) [M]; aggregation of specialised experts for load (Devaine, Gaillard, Goude and Stoltz 2013); polynomially weighted averages (Gaillard, Stoltz and van Erven 2014) [M]; the winning entry of the 2014 load and price competition (Gaillard, Goude and Nedellec 2016) [M]; adaptive models through the COVID lockdown (Obst, de Vilmarest and Goude 2021); state-space adaptation (de Vilmarest and Goude 2022); exponential smoothing as a state-space model (Hyndman, Koehler, Snyder and Grose 2002; Hyndman, Koehler, Ord and Snyder 2008) [M].

**Size of the classical gain** [V unless marked].
- French half-hourly load: best single expert 0.782 GW, uniform average 0.724, best fixed convex combination in hindsight 0.683, fixed-share aggregation 0.598 (tuned in hindsight) and 0.623 (tuned online), that is 20 % better than the best expert and better than any fixed weighting. Slovakia: 30.4 MW down to 27.8 MW.
- French load in the first lockdown (16 March to 15 April 2020): static additive model 4.83 % absolute percentage error (1.39 % before the lockdown); Kalman-adapted 2.73 %; with expert aggregation 2.54 %. Over both lockdown periods the percentage error falls by 43 to 54 % and the root-mean-square error by 36 to 57 %, depending on period and method.
- Post-COVID competition (evaluation January to February 2021, absolute error in MW): linear model 22.8 to 11.2 after Kalman adaptation (51 %), additive model 22.7 to 12.4 (45 %), neural network 16.7 to 12.3 (26 %), **autoregressive model 14.6 to 14.3 (2 %)**; aggregating 28 adapted models gives 10.9.
- Hedging across forgetting factors (Wang, Goude and Yao, May 2026): sixteen exponentially weighted least-squares adapters with memories of about 20 to 5,000 steps, aggregated without tuning, cut overall error by 34.7 % and lockdown error by 55.7 % against aggregation of the raw models, and beat a tabular in-context model that was given a COVID policy covariate (656 against 723 MW). Regret bounds against the best time-varying affine combination. No time-series foundation model in the experiments.

**Tried on pretrained forecasters? Yes, twice at top venues, on quiet data.**
- ELF (Lee, Toner, Singh, Joosen and Asenov, ICML 2025): a linear forecaster in the Fourier domain refit every 200 steps plus fast and slow exponential weighting against the frozen model; Chronos tiny, TTM, TimesFM, Moirai small, VisionTS on the usual long-horizon datasets. Improves every experiment; more than 10 % on average for VisionTS; per-cell gains from about 2 to 52 %; 2,506 times faster than continual fine-tuning and 5.89 % better on the ETT datasets [V].
- ORCA (Dai et al., NeurIPS 2026): a residual adapter that sees the input and the frozen model's forecast, trained from a replay buffer with recency weighting. Squared error down 5.4 % (Chronos-2), 7.7 % (Moirai 2.0), 8.4 % (TiRex), 6.1 % (TimesFM-2.5), 3.8 % (Sundial); 6.3 % on average; improves about 90 % of cases. Same eight classical datasets, squared error only. Stated limitation: abrupt structural shifts and probabilistic metrics are future work [V].
- Related: TAFAS, the delta-adapter, FreshCast, and per-series fine-tuning at prediction time (SWIFT, section 3: 6.41 % lower scaled error). TiRex-2 (NeurIPS 2026 oral) makes streaming an architectural property with constant cost per new patch [V, abstract].
- Open problems named by the post-training survey: when to adapt, which samples to trust, safe rollback, instability under anomalies [V].

**Judgement.** The classical halving of error does not transfer as such. The autoregressive model in the competition table gained 2 % from adaptation because its lags already track the level; a pretrained model that conditions on recent context is closer to that case than to a static regression. The 4 to 8 % of ORCA on quiet data fits this reading. What remains open, and where the classical evidence is strongest, is the combination of (a) abrupt shifts, (b) covariate-informed models, whose learned response to weather or calendar can go stale exactly like a static regression, (c) probabilistic output with online recalibration, and (d) aggregation rules for a best expert that changes (fixed-share, specialised experts that are only active on certain day types), with regret guarantees.

---

## 8. Direct versus iterated, forecast stability, rolling-origin practice

**Canonical references.** Marcellino, Stock and Watson (2006); Chevillon (2007) [M]; Ben Taieb, Bontempi, Atiya and Sorjamaa (2012) [M]; forecast stability (Van Belle, Crevits and Verbeke 2023 [M]; Godahewa et al. 2025); out-of-sample evaluation (Tashman 2000) [M].

**Size of the classical effect.** On 171 monthly macroeconomic series, iterated forecasts typically beat direct ones, more so with long lags and long horizons; direct forecasts are more robust to misspecification [S, abstract]. The M5 winner averaged recursive and non-recursive models because the recursive ones were more accurate but less stable [V]. Linear interpolation between successive forecasts stabilises any base model at no or little cost in accuracy [V, abstract of Godahewa et al.].

**Tried on pretrained forecasters?**
- Decoding is largely settled inside the models: Chronos-3 and TimesFM-3 forecast the horizon in one pass [V]. A learned per-input choice of rollout schedule for frozen Chronos-2 improves point error on fev-bench significantly, mostly at long horizons, but recovers only 6 to 8 % of what the same search achieves with hindsight (Kim, Lee and Song, October 2026) [V, abstract].
- Stability: one NeurIPS 2026 paper on intermittent demand (rankings depend on the definition of a material revision) [S]; a finance study finding large revisions for TimesFM at medium and long horizons [S]; no stabilising wrapper for pretrained models was found.

**Judgement.** Nothing to gain from decoding. Stability is unoccupied and cheap to test, and matters for operations, but it is a narrow contribution on its own.

---

## 9. What the forecasting establishment says the machine-learning side overlooks

- Petropoulos et al. (2022), "Forecasting: theory and practice": the encyclopaedic reference for every principle above [M].
- Makridakis, Spiliotis and Assimakopoulos (2018, PLOS ONE): machine-learning methods lost to simple statistical ones on M3 monthly data once evaluated properly [M].
- Hewamalage, Ackermann and Bergmeir (2023): pitfalls in forecast evaluation [cited in Bergmeir 2024, V].
- Bergmeir (2024, Foresight): papers claim first place on M4 while reporting scores (0.851, 0.859) that would rank about seventh or worse against the 2018 entrants (0.821, 0.838); authors "remove the ensemble" from strong baselines "for fair comparisons"; a published result on M3 quarterly (11.17) is worse than the naive benchmark of 2000 (9.95); leakage will become the central evaluation problem; covariates are the open issue; he suggests stacking a pretrained model's output into a specialised model that also sees the covariates [V].
- Hyndman (25 August 2026), "Evaluating time series foundation model claims": baselines are routinely under-tuned or stripped of their ensembles; public leaderboards are increasingly unreliable; averages hide the series a user cares about; benchmarks omit latency, cost, robustness to structural breaks, exogenous variables, missing data and failure detection; simple combinations of exponential smoothing, ARIMA and Theta remain the cheap reference [V].
- Hyndman, Athanasopoulos, Garza, Challu, Mergenthaler and Olivares (2026), chapter 15 of the Python edition of "Forecasting: principles and practice": covers nine older models, no comparison with statistical methods, nothing on combination or reconciliation [V].
- At ICML 2026: a position paper arguing that benchmarking hides which design choice drives a result, and that locality against globality can matter more than the sequence layer (Moretti, Marisca, Alippi and Cini) [V, abstract]; and the TIME benchmark with 50 new datasets (Qiao et al.) [V, abstract]. Also a preprint arguing that one architecture for all domains has plateaued (Ma et al., February 2026) [V, abstract].
- Januschowski et al. (2020), criteria for classifying forecasting methods; Gneiting (2011), evaluate a point forecast with the loss its target functional is consistent with [M].

Common thread: the canon's complaints are about evaluation (baselines, leakage, resolution) and about covariates and breaks. They are not about missing architectures.

---

## 10. Ranked list: classical principles with the largest untapped upside for pretrained forecasters

Ranking criteria: size of the classical effect in the relevant regime; documented weakness of current models; how unoccupied the idea is in December 2026; fit to high-frequency demand with multiple seasonalities, holidays, weather, hierarchy and abrupt level shifts; availability of theory.

1. **Adaptation to abrupt change with a changing best expert (sections 4 and 7 together).** Classical evidence: 20 % over the best expert from fixed-share aggregation; 26 to 57 % from state-space adaptation through the COVID break; window averaging beats single windows under breaks. Model weakness: sudden failure on regime switches, overstated persistence, stale covariate responses. Occupancy: online adaptation itself is taken (ICML 2025, NeurIPS 2026, 4 to 8 % on quiet data), but abrupt shifts, probabilistic scores, covariate-informed models and regret guarantees are all open, the first two by the NeurIPS authors' own admission. Caveats: the autoregressive analogue gained only 2 %, so the gain must be shown where the model's context does not already absorb the shift; and the May 2026 forgetting-factor method of Wang, Goude and Yao already has the regret theory and wraps any predictor pool, so it needs only a pretrained model among its experts to reach this ground.
2. **Cross-temporal reconciliation of zero-shot forecasts made at several resolutions (section 2).** Classical evidence: 2 to 4 % at the finest level, 17 % on weekly hospital demand one week ahead, 20 to 43 % at coarse levels. Model weakness: per-step forecasts sum badly (up to 30 % by the vendor's own number); context windows shorter than a year at half-hourly resolution; broken coherence rules are the first failure in 54 % of deployment windows. Occupancy: one paper, with a tabular model, on prices. Caveat: bottom-up is optimal when the fine-level model is right; the naive single-view version was dropped in the test-time-augmentation study.
3. **Special days as a first-class problem (section 5).** Classical evidence: more than 80 % on holidays. Model weakness: 1.7 to 2.0 times the normal-day error even with the best covariate encoding. Occupancy: rising fast (calendar-encoding study, Chronos-3 text, TimesFM-3 covariates). Caveat: small effect on averages; vendors are close.
4. **Conditional selection: closing the gap to the per-window oracle (sections 1, 3 and 8).** Three independent studies find the same pattern: hindsight selection per window is worth 17 to 19 % (views) and 16.8 % (models), while deployable rules realise 0.5 to 6 %; for decoding schedules a learned selector recovers 6 to 8 % of the hindsight gain. The classical tools for a time-varying best choice (fixed-share and specialised-expert aggregation, conditional predictive-ability tests, encompassing) have not been applied. Caveat: several teams are already working on gates; the rank correlation of 0.25 per window says the signal is weak.
5. **Probabilistic pooling and recalibration theory (section 6).** Beta-transformed pools and score-optimal quantile weighting are untested on pretrained pools; horizon-wise miscalibration is documented. Modest gains on probabilistic scores.
6. **Forecast stability across origins (section 8).** Unoccupied, cheap, operationally relevant; narrow.
7. **Drift correction for strongly trended series (section 3).** Documented trend shrinkage; irrelevant for weakly trended demand.

---

## 11. Sounds attractive, shown not to help (or to help very little)

| Idea | Evidence |
|---|---|
| Equal-weight averaging of the leading pretrained models | 0.710 against 0.697 for the best single model on GIFT-Eval; a redundant member can erase the gain [V] |
| Elaborate agent or language-model orchestration | Gains capped below 6 % and bounded by the candidate pool; simple selection and weighting rules are the strongest [V] |
| More backtest history for choosing weights | Saturates at three to ten recent windows, then degrades [V] |
| Averaging many augmented views without a gate | 4.97 % worse; random view choice 4.82 % worse [V] |
| Noise or jitter bagging of the context | +0.03 %, no effect; classical bagging gains came from model-selection uncertainty that a single pretrained model does not have [V, S] |
| Loess seasonal-trend decomposition, detrending, power transforms, smoothing, anomaly cleaning, changepoint crops, coarse resampling as a pre-processing wrapper | All evaluated and not deployed in the November 2026 study; a simple seasonal-decomposition view was kept and is worth 0.8 % for Chronos-2 behind a gate [V] |
| Feature-based prediction of which model or view wins (the FFORMA recipe) | Did not beat selection by recent backtest; features failed to predict the break-even class on 30 datasets [V]. Cost-aware routing between a pretrained model and a cheap specialist does work on M4 daily [V] |
| Truncating the context to recent data by default | Raised error for three of four models, two by 15 % [V] |
| Distribution-shift severity scores as a trigger | Do not predict degradation; worst damage (29 %) in the mildest-rated regime [V] |
| Within-series retrieval of similar past segments for long-context models | Gain falls from 14.0 % to 5.7 % as the input grows from 96 to 720 steps and comes mainly from fresh observations [V] |
| Low-rank fine-tuning on short series | Rarely helps, up to 52 % worse (older models) [V]; other studies disagree for longer series |
| Learned per-input decoding schedules | Recover 6 to 8 % of the hindsight gain [V] |
| Temporal reconciliation as a route to better finest-level accuracy alone | 0.6 to 1.7 % hourly for the one pretrained model tested; bottom-up is optimal under correct specification [V] |
| Trained ensemble weights when relative skill is unstable | Equally weighted median is the robust choice (COVID-19 hub) [S] |
| Pretrained models for intermittent series | No advantage over Croston-type methods in simulation; mixed in the decision-aware study [V, S] |

---

## 12. Where knowledge that stops in mid-2026 is out of date

Models.
- **Chronos-3** (Amazon, 4 December 2026, blog and open weights, no paper yet): five sizes from 25 million to 1.5 billion parameters; context up to 32,768 steps; text steering through a frozen text encoder and a language-model translator; an **aggregation head for sum, maximum and minimum over the horizon**; fev-bench skill 53.1, GIFT-Eval 56.4, TIME 48.4 for the base size; first on all three boards for the large size; fine-tuning "coming soon"; training data end 15 January 2025; new benchmark fev-text [V].
- **TimesFM-3** (Google, 31 August 2026): 330 million parameters, multivariate, past and known-future covariates, whole horizon in one pass [V].
- **TiRex-2** (NeurIPS 2026 oral): multivariate, future covariates, streaming at constant cost per patch [V]. **Toto 2.0** (May 2026): 4 million to 2.5 billion parameters, accuracy rises with size [V]. **TabPFN-3 and TabPFN-TS-3** (May 2026) [S]. **PatchTST-FM-R1** [S]. **t0** (September 2026; fev-bench 46.7, GIFT-Eval 0.6865) [V]. **TimeH2O** (8 December 2026; fev-bench 50.83, GIFT-Eval 0.654, the best single zero-shot model there by its own account, as of October) [V]. **TS-ICL v2** (8 December 2026; 39 million parameters; forecasting and imputation as one time-indexed task) [V, abstract] and Mistral's Timestral [S, not opened]. Extended Chronos-2 paper with scientific case studies (30 October 2026) [V].
- Consequence: single models released in the last quarter of 2026 appear to match the mid-2026 orchestration systems on GIFT-Eval (0.654 claimed by TimeH2O against 0.658 for the best orchestrator in the controlled comparison; that the two figures are on the same scale was not checked). A wrapper tuned to Chronos-2 can be overtaken by the next base model within weeks.

Results.
- Orchestration is saturated (section 1). Test-time augmentation exists and is small (section 3). Black-box online adaptation is at NeurIPS 2026 (section 7). Calendar encoding and holiday behaviour of four current models are measured (section 5). Calibration has two dedicated studies (section 6).
- Leaderboards cannot separate their own top ten (section 6); a deployment-oriented benchmark finds 15 to 21 % usable windows (section 2); the TIME benchmark (ICML 2026) offers 50 new datasets.
- Temporal hierarchies with a pretrained model appeared once, for prices, in the International Journal of Forecasting (section 2).
- Peak load with pretrained models already has a dedicated study: Kaas et al. (2 July 2026, arXiv 2607.01966) forecast net load for 200 low-voltage feeders with Chronos-Bolt, Chronos-2 and TabPFN-TS against six baselines, find Chronos-2 best, and propose a metric that ties peak prediction to the cost-against-failure-risk trade-off in grid planning [V, abstract]. Only the abstract was read. Together with the Chronos-3 head for horizon maxima, it is prior work that any paper on peak forecasting with pretrained models now has to position against.
- Hyndman's public position (August 2026) and the Python textbook chapter (section 9).

---

## 13. Checks to repeat before claiming novelty

Search again, with fresh budget, for: temporal or cross-temporal reconciliation with Chronos, TimesFM or TiRex; use of the Chronos-3 aggregation head for reconciliation; fixed-share or specialised-expert aggregation over pretrained models; break-aware or changepoint-gated context selection; holiday reference-day rules around pretrained models; beta-transformed pools for pretrained ensembles; and the Hua et al. and Pandey et al. 2026 inference-time methods cited by Choudhry et al., which were not located. Only the abstracts were read for SWIFT (arXiv 2611.17915), TS-ICL v2 (arXiv 2612.13610), Reverso (arXiv 2602.17634; its multi-scale input is known here only from a search summary) and most 2026 papers marked "[V, abstract]". Still unverified from the classical side: the numbers of Nystrup et al. (2020), the M6 shares, the M4 rank of the simple median combination, and the adjustment-size percentages of Fildes et al. (2009).

---

## 14. Sources opened or cited

Pretrained forecasters and 2025 to 2026 studies (arXiv identifiers):
- Chronos-3 blog: https://www.amazon.science/blog/introducing-chronos-3-steering-forecasts-with-natural-language ; model card: https://huggingface.co/amazon/chronos-3-base
- TimesFM-3 blog: https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/
- Chronos-2 extended: 2610.41956 (technical report 2510.15821); TiRex-2: 2607.01204; Toto 2.0: 2605.20119; t0: 2609.24559; TimeH2O: 2612.13597; TabPFN-3: 2605.13986
- Combination and routing: TimeCopilot 2509.00616; TSOrchestra 2512.16022; TimeRouter 2606.11625; TW3Cast 2609.28506; Rethinking agentic model orchestration 2610.29504; Complexity Router 2605.24381; break-even analysis 2607.04919; bagging and stacking on older models 2508.16641; dual-strategy ensembling 2507.22053
- Test-time augmentation: A Verifier from the Past 2611.25171
- Temporal hierarchies: electricity prices with temporal hierarchies 2508.11372; Rediscovering Bottom-Up 2407.02367; UseCast 2612.07139
- Structural change: causal analysis 2608.24303; Severe but Harmless 2611.21562; non-stationarity in embeddings 2604.16428; trend strength 2607.19383; Foundation or Formula 2610.00589
- Special days and covariates: calendar encodings 2610.13676; explainable load forecasting 2604.28149; load under covariate uncertainty 2610.07232; expert-guided editing 2607.19659; ROAR 2605.24911; FreshCast 2610.07834
- Calibration and evaluation: Beyond Accuracy 2510.16060; uncertainty calibration 2611.03592; accuracy and reliability 2609.25788; leaderboard resolution 2611.31619; leakage 2510.13654; TIME 2602.12147; conformal screening of ensembles 2610.13249
- Online adaptation: ELF 2502.12920; ORCA 2606.14222; hedging memory horizons 2605.06541; survey of post-training 2607.20002; fine-tuning review 2607.23146
- Decoding and stability: dynamic multi-step decoding 2610.34409; look-ahead bias 2609.20554; On forecast stability 2310.17332
- Positions: 2512.22702; 2602.01736; Hyndman blog https://robjhyndman.com/hyndsight/foundation_models.html ; Bergmeir (2024) https://cbergmeir.com/papers/Bergmeir2024LLMs.pdf ; textbook chapter https://otexts.com/fpppy/15-foundation-models.html

Classical sources read in full or in part during this survey:
- FFORMA: https://robjhyndman.com/papers/fforma.pdf
- Forecasting with temporal hierarchies (working paper): https://mpra.ub.uni-muenchen.de/66362/1/MPRA_paper_66362.pdf
- Bagged exponential smoothing: https://robjhyndman.com/papers/BaggedETSForIJF_rev1.pdf
- M5 accuracy competition (preprint): https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf
- Aggregating specialised experts: arXiv 1207.1965; adaptive methods in the lockdown: arXiv 2009.06527; state-space models after COVID: arXiv 2110.00334
- Forecast combinations review: arXiv 2205.04216; M6: arXiv 2310.13357
