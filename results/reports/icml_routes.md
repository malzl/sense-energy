# Which forecasting questions are still worth an ICML paper?

**Internal research decision · 25 December 2026**
[Proof and algorithm](icml_update_certificate.md) · [Code and replay instructions](../../code/scripts/icml_routes/README.md) · [Local aggregate logs](../experiments/icml_routes/)

**Current recommendation** · [Prioritise the audit and test the value of forecast weather](icml_decision.md). The ranking below covers the initial three proposals.

**Of these three, I would fund the proof and the small public experiment in route 1 first.** Route 2 has the largest measured effects, but a very simple alternative explains much of them. Route 3 is the strongest opportunity to reuse the hospital archives. I would keep the [current audit paper](../papers/icml_forecast_audit/STATUS.md) separate. None of these screens justifies replacing it today.

| Priority | Question | New contribution to aim for | Evidence against pursuing it |
|---|---|---|---|
| 1 · Theory and method | Can we guarantee a better sequence of forecasts before observing the outcomes? | A sharp test of when a few hypothetical model calls suffice, with a correction that works across overlapping issues | Most gains on the stronger of the two checkpoints are small. A simple mixture sometimes wins. |
| 2 · Empirical and methodological | Which measurements should arrive early to help the locations that must wait? | Predict when reconstructing the present is enough for choosing sensors, and when forecasting requires a different choice | Static reconstruction already matches or beats the forecasting rule in much of the screen. |
| 3 · Higher risk | When should a cached forecast be recomputed under a shared inference budget? | A joint policy for repeated use of a forecast across many future decisions, with measurable cost and a strong cheap alternative | A weekly change heuristic takes much of the available benefit. Only an own-site, two-issue replay has been tested. |

These are questions I could not find **tested in these forms** in the project. Each has close predecessors. The review covered the research records, scripts, drafts, attached outputs and untracked follow-ups. The public literature checks were targeted, and can miss related work. All new runs are exploratory CPU replays using existing records. No new prospective data or previously unexamined trust is claimed. [Prior exposure and cohort history](../../TEST_LOCK.md) matter even when the new analysis splits dates chronologically.

## 1. How many calls does it take to improve a forecast before the truth arrives?

Imagine a forecaster puts 10% on an event later in the week. It gives a 60% chance to one particular reading tomorrow. If that reading arrives, it will raise the event probability to 30%. That possibility alone accounts for 18% today. One hypothetical query has exposed an inconsistency, regardless of what the model would say on any other branch.

**The paper opportunity is a constructive guarantee under limited access to the model.** Query a few plausible next observations. For any later target, if the queried branches account for more probability in a category than the current forecast assigns, a uniform reduction in the combined ranked probability score is possible. Otherwise the unknown branches admit a coherent completion, which rules out a strictly positive guarantee against every completion. The [derivation](icml_update_certificate.md) gives the correction, an oracle minimum query count and a worst case requiring every branch. A small linear solve uses all branches when affordable. Carrying each correction into the next issue lets the gains add up through a rolling schedule.

This concerns the **sum** of losses for the next reading, current forecasts of later readings and their subsequent updates. Every date and lead in the stipulated schedule must be scored. A particular forecast can deteriorate. The claim assumes a deterministic update rule, a finite alphabet and the same information at the hypothetical and actual reissue. We have no such guarantee for a continuous input represented by one example per bin, live weather revisions that were never queried, or a changing subset of scored dates.

**How much does the formula leave on the table?** On [300 synthetic two-issue systems](../experiments/icml_routes/optimum.txt) with two, three or five categories, the summed full-query guarantees reached 97.8–99.6% of the corresponding summed numerical optima, depending on alphabet size. With one query they reached 78.3–86.4% of the optimum given the same branch. The [solver](../../code/scripts/icml_routes/optimum.py) checked upper and lower bounds to within 0.00000003 score units. These are averages on deliberately unrelated random reports, with no worst-case approximation ratio implied.

**New pilot.** Two frozen checkpoints, three public panels, two grids. Each series has 128 past observations, 14 consecutive issues and eight leads. The inputs and targets are transformed together. Counts are capped at 8 or 16. Seattle speed is rounded to a grid from 0 to 80. The table shows percent reduction in summed ranked probability score at cap 16. The floor is an absolute guarantee expressed here as a percentage of the realised raw score. The mixture averages today's later forecasts with the model's expected next forecasts, using all the same hypothetical queries. It leaves the next-reading distribution unchanged.

| Public panel | Model | Full-query floor | Full correction | Four queries | Simple mixture |
|---|---|---:|---:|---:|---:|
| M5, 64 series | Bolt Tiny | 0.367% | 0.498% | 0.307% | 0.411% |
| Admissions, 8 series | Bolt Tiny | 0.324% | 0.454% | 0.189% | 0.222% |
| Seattle, 64 series | Bolt Tiny | 0.751% | 1.018% | 0.336% | 0.976% |
| M5 | Chronos-3 Tiny | 0.067% | 0.067% | 0.013% | 0.074% |
| Admissions | Chronos-3 Tiny | 0.046% | 0.046% | <0.001% | 0.044% |
| Seattle | Chronos-3 Tiny | 0.331% | 0.339% | 0.099% | 0.514% |

The full correction reduced total loss in all 12 model, panel and grid combinations. That is a check on the implementation, not 12 independent discoveries. It beat the mixture in eight. At cap 16, Chronos-3 Tiny's first-lead error rose on all three panels. The coarse cap put nearly 30% of admissions outcomes in the highest category, falling to 2.4% at cap 16. These are transformed tasks, not native benchmark results. The partial-query experiment masks a full replay and cannot establish actual runtime savings. [Bolt 8](../experiments/icml_routes/bolt.txt) · [Bolt 16](../experiments/icml_routes/bolt16.txt) · [Chronos-3 8](../experiments/icml_routes/c3.txt) · [Chronos-3 16](../experiments/icml_routes/c3_16.txt)

**Prior work puts a high bar on novelty.** [Conditional score dominance](https://www.cmu.edu/dietrich/philosophy/docs/seidenfeld/Proper%20Scoring%20Rules.pdf), [forecast arbitrage](https://arxiv.org/abs/2412.18544), [consistency of sequential predictions](https://arxiv.org/abs/2611.20325), [martingale calibration tests](https://arxiv.org/abs/2606.31621) and [repair of the resampling law](https://arxiv.org/abs/2612.26212) all precede this proposal. Our [earlier static projection idea](../../DIRECTIONS.md) used different summaries from one issue. The open problem here is how much improvement is **achievable with a fixed number of black-box queries** when forecasts will overlap in deployment.

**Next experiment and decision.** Use a genuinely bounded count task and extend the numerical optimum to multiple later targets. Compare the oracle witness size, top-probability queries, random sampling and a learned query order on later dates. Test one, two, four and all calls. Give simple averaging, recalibration and a stronger single model the same wall time. Use disjoint evaluation blocks, another architecture and the original probabilities when available. Measure worst-lead damage. Seek a tight bound on the loss from restricted queries or an algorithm that materially closes the gap to full access. If the result reduces to a restatement of conditional dominance plus sub-percent changes on rounded outputs, stop.

## 2. Who should report early when other sensors are delayed?

Every series is observed eventually. At the deadline the last two completed readings are missing across the network. A fixed number of sources can accelerate delivery. We predict the next interval for a prespecified group that **cannot** send fresh readings. This removes the simplest reason a selector can look good, namely the benefit of a sensor's new reading in predicting itself.

**New pilot.** Use a common ridge decoder given the available inputs. Change which packet blocks it receives. Greedy selection measures the incremental reduction in penalised training loss conditional on old readings and the packets already selected. Compare a network-wide objective, a recipient-only objective and the same recipient-only objective aimed at reconstructing the most recent missing reading. In every case fit the actual forecast of the next interval with the chosen inputs. The last column changes the selection by time of day and recent network movement and keeps useful readings from the previous request.

| Panel and feeds expedited per issue | Random | Whole network | Delayed targets | Reconstruct latest | Adaptive |
|---|---:|---:|---:|---:|---:|
| Seattle traffic, 32 of 323 | 9.51% | 15.49% | 21.82% | 20.86% | 23.24% |
| Madrid traffic, 3 of 30 | 18.48% | 23.36% | 24.20% | 24.06% | 24.81% |
| ENTSO-E, 1 of 6 | 4.12% | 11.28% | 11.64% | 13.29% | 12.56% |
| GFC12, 1 of 8 | 17.51% | 4.80% | 34.59% | 35.71% | 35.69% |

Entries are relative reductions in mean squared error against the same stale-only forecast, with each series scaled by its earlier standard deviation. Seattle uses 15-minute averages and the others hourly readings. For each of five traffic groups or each single power series, solve a **separate** acquisition problem, then score each delayed series once over later dates. The table gives no single schedule that helps all groups simultaneously. All sites have historical training labels. GFC12 uses the [eight-zone subset](../../code/scripts/icml_comparison/practice/library_example.py) that removes two rescaled copies and one near-copy. No measured latency or intervention costs are available.

* On Seattle, choosing for delayed targets reduced error **7.49%** [7.14, 7.88] relative to choosing for the network. A second grouping gave 6.96%. Madrid gave 1.09% [0.39, 1.79] and 0.63% [−0.04, 1.40]. In Madrid only 12 of 30 sensors improved in the first grouping. The large GFC12 contrast rests on eight series.
* Against reconstruction the direct rule gained 1.22% on Seattle in the first grouping and lost 0.25% in the second. It lost 1.90% on ENTSO-E and 1.75% on GFC12. This is the comparator I would put in the abstract of any eventual paper.
* Switching on stale network movement adds at most 0.36% over a clock-only policy across these runs. Retaining last period's packet helped an alternating schedule, but that schedule still lost to a fixed target-specific set on three panels. A flexible policy needs stronger evidence.

[First analysis with one fixed group](../experiments/icml_routes/sensors.txt) · [Second group](../experiments/icml_routes/sensors41.txt) · [All groups and stronger controls](../experiments/icml_routes/recipients.txt) · [Regrouping](../experiments/icml_routes/recipients41.txt). Intervals are pointwise weekly block resamples conditional on the fitted rules. Groupings reuse the same dates. For the small power networks the second run reorders the same leave-one-out groups.

**Paper hypothesis.** The value of early reports has two parts. They estimate the recipient's missing present, and they may give advance warning of changes elsewhere that reach the recipient later. After conditioning on stale history, write the future target as a linear map of its missing present plus an innovation. If the innovation is uncorrelated with every candidate packet and the map is a scaled isometry on predictable directions, then linear reconstruction and forecast selection rank every set identically. Otherwise a sensor that leads a change can be more useful than one that best reconstructs current levels. The research question is whether measurements on earlier dates predict the size and direction of this difference under new delays. The sufficient condition alone is elementary.

[STCV](https://arxiv.org/abs/2510.24027) already learns which variables to observe. [Prediction-oriented sensor placement](https://www.cs.cmu.edu/~guestrin/Publications/JMLR08SensorPlace/jmlr08-sensor-place.pdf), [greedy regression](https://jmlr.org/papers/v19/16-534.html) and [scheduling correlated sources](https://arxiv.org/abs/2509.01926) cover important pieces. Our own [delayed hospital study](../papers/clinical_forecasting/proximity/delay/README.md) recovered only 2.96% of a different day-ahead CRPS gap from a broad peer average. It should serve as a difficult negative control.

**Next experiment and decision.** Cross one, two and six delayed bins with one, four and twelve prediction steps. Freeze recipient groups and leave out entire delay and horizon combinations during method selection. On synthetic propagation networks vary travel time while holding same-time correlation close. On public networks compare conditional reconstruction, direct selection, a lagged graph model, a filtered state-space model, clock-only scheduling and a masked neural forecaster. Separate choosing the packets from improving the decoder. Require replicated gains over the strongest recipient-specific alternatives or an accurate advance test of when they are equivalent. Stop if the effect is confined to the network-wide comparator, one grouping or duplicate series.

## 3. Which forecasts deserve a rerun?

Here the readings are available to everyone. What costs money or time is refreshing a model. An expensive call updates many leads that can be used again at several subsequent decisions. The method would learn the value of that whole period of reuse. The [existing cadence study](../experiments/clinical_review/profiles/cadence/baseline.md) compared fixed schedules, the [waiting study](../experiments/icml_comparison/followup/waiting/README.md) chose one commitment time and the [intraday study](../experiments/icml_discovery/update/README.md) compared reissues with cheap corrections. None of those tests allocated a per-issue cap across a panel with reusable outputs. [Complexity Router](https://arxiv.org/abs/2605.24381), [block skipping](https://arxiv.org/abs/2610.13208) and [timely inference](https://arxiv.org/abs/2404.16281) are relevant controls.

**New secondary screen.** All eligible SENSE sites have a 16:30 forecast. Choose about half for the 22:30 issue based only on what was available at 16:30. Predict the same 48 readings of the next day. Fit a ridge rule on 12,215 complete site-days through 30 September 2025, leave a day out, then evaluate 14,977 complete site-days across 215 dates through 8 May 2026. Allocation uses all eligible sites before filtering for later completeness. The late share was 50.5% of eligible cases. The following comparisons use the [archived expanding LightGBM model](../../code/scripts/hospital_rolling/models.py). The score is mean absolute error of the median, in points of the site's estimation mean, averaged over complete site-days.

| Refresh rule | Scaled MAE | Fraction of the improvement from refreshing everyone |
|---|---:|---:|
| Early only | 14.5968 | 0% |
| Random quota, exact expectation | 14.3563 | 50.5% |
| Historical benefit by site | 14.2817 | 66.2% |
| Absolute departure from last week's profile | 14.2697 | 68.7% |
| Ridge on site, recent readings, changes and weekend | 14.2375 | 75.5% |
| Everyone late | 14.1209 | 100% |

Ridge improved on site ranking by 0.0442 points [0.0150, 0.0788], about 0.31% of its error. Across nine methods, eight mean differences favoured ridge. Three pointwise intervals excluded zero in its favour and one favoured the site rule. The comparison was added after examining the deadline screen. [Full local results](../experiments/icml_routes/deadlines.txt). These are **simulated slots**. The forecast archive gives no measured cost savings, and this calculation covers a single possible rerun per day.

**Next experiment and decision.** Use the [four issues per day and 336 leads](../experiments/clinical_review/profiles/rolling/README.md). Hold decision times and target timestamps fixed. Allocate 10%, 25% or 50% of calls across sites, update only from observed error histories and retain prior forecasts until expiry. Compare to staggered schedules, oldest-first, largest innovation, static site ranking, a cheap residual update, a small model on every site and a myopic learned rule. Report the cost and score of each operating point including batching, serial latency and fallbacks. Replay on a public load and traffic panel with the same code. Pursue a separate paper only if valuing reuse changes the quality versus cost frontier beyond the best myopic rule on both public panels. Otherwise keep this as an operational analysis.

## Ideas I would park

**Adaptive deadlines as a ranking stress test.** A model pair can agree on the winner at each fixed deadline and reverse if the deadline varies by site-day. We tried to produce such a reversal with a common policy for both models, holding the daily quota fixed. Of 36 pairs, 34 had the same winner at both times in both periods. Site-only, weekly-change and pair-specific ridge policies reversed **zero of 34**. Hindsight reversed six. The pairs share models and dates. The earlier [forecast-origin audit](../papers/icml_forecast_audit/STATUS.md) has much stronger evidence for its own question. [Script](../../code/scripts/icml_routes/deadlines.py)

**One missing reading, many overlapping peaks.** The [clinical supplement](../papers/clinical_forecasting/robustness/bounds/README.md) bounded individual readings. Here every overlapping window must use the same completion for each missing value. For a finite empirical forecast, the CRPS gap is piecewise linear in the maximum. Condition on the location and value of the largest missing reading. Every affected interval covering it is settled, and the remaining intervals split left and right. A dynamic program over sorted missing positions and score knots yields exact extrema. Compared with minimising or maximising separately per window, this narrowed bounds by 0.92–5.20% across eight panel and mask combinations. It certified just one additional series in one setting and changed no panel-level conclusion. These results use 55 windows per day, 2,848 ERCOT and 3,904 Seattle series-days, with verification labels masked and histories unchanged. [Code and exhaustive checks](../../code/scripts/icml_routes/missing_peaks.py) · [Results](../experiments/icml_routes/missing_peaks.txt). Revisit only with evidence that the extra precision changes a real selection decision.

## What the archive already covers

The most useful negative evidence often sits outside the tracked manuscript. I used the following boundaries when screening ideas.

| Research line | Reason to exclude a straightforward extension |
|---|---|
| [Training exposure](../../STATUS.md), [December 25 revision](../papers/icml_forecast_audit/STATUS.md), [domain tests](../papers/icml_forecast_domains/README.md), [step duration](../papers/icml_time_scale/assessment.md) | The newer revision includes 500 further search tasks. Training origins, default validation, model memory, cross-domain transfer and step-size sensitivity already have dedicated work. |
| [Clinical programme](../../HANDOFF.md), [data and drivers](findings_map.md), [weather scenarios](../experiments/clinical_review/profiles/scenarios/PROTOCOL.md), [mobility](../experiments/updated_mobility/traffic_demand_handover.md), [covariate value](../experiments/covariate_value/README.md) | The group already tested many information sets, release lags, simulated interventions, model reliance and comparisons after separate refits. Another input needs a new learning question. |
| [Trust transfer](trust_transfer.md), [holiday examples](../../code/scripts/icml_scout/PROFILE_RESULTS.md), [spatial borrowing](../papers/clinical_forecasting/proximity/README.md), [recalibration](../experiments/clinical_review/profiles/rolling/recalibration/README.md) | Similar donors often add little over simple examples or full local history. Calibration gains vary sharply by forecaster. |
| [Path queries](../papers/icml_query_reconciliation/paper.md), [finite resolution](../papers/icml_forecast_resolution/README.md), [peak spans](../papers/icml_peak_spans/README.md), [capacity and ramps](../papers/icml_peak_revision/README.md), [weekly trials](../experiments/icml_discovery/README.md) | Several elegant constraints already work mathematically. Simpler reweighting, direct scalar predictions or fitted mixtures often erase the apparent advantage. |
| [Prior shortlist](../../DIRECTIONS.md), [past decisions](../../DECISION.md), [broader literature review](../papers/icml_literature_review/README.md), [scouting](../experiments/icml_scout/README.md) | The programme has already considered feedback borrowing, storage, joint limits, weather by target, new foundation models, transfer and operational benchmarks. |

## Order of work

1. **Start with the finite-query theorem.** Establish how the guarantee scales beyond the one-target numerical check and measure how expensive it is to find a useful witness. This can fail quickly on synthetic systems, before further large-model runs.
2. **In parallel, test the reconstruction explanation.** Hold out combinations of lag and horizon on public networks. The outcome of interest is whether we can predict the need for a forecast-specific selection rule in advance. A high score against random selection alone buys little.
3. **Keep the hospital replay as a separate fallback.** The scarce resource there is model calls. Combining it with the sensor experiment without measuring both costs would obscure the scientific question.

The new runs are for choosing research directions. Any confirmatory study should freeze its primary comparisons, eligibility and stopping criteria before opening additional evaluation records. Site-level SENSE material remains private under the [project governance notes](../../doc/data_governance.md).
