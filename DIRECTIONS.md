# Forecasting daily electricity demand under limited feedback

Internal research notes, 18 December 2026. Each claim below is a hypothesis. The comparison remains open. These notes distinguish evidence from the current development runs, earlier exploratory work and proposals still to test. No result here establishes performance in the reserved periods.

## What the comparison can establish

Use the [retrospective schedule](TEST_LOCK.md). Development ends on 30 May 2025 for SENSE and excludes four entire trusts. For each public source it ends two calendar days before its reserved period. At issue time use completed days through target day minus two, including for errors from other sites. Development folds for transfer must withhold whole trusts from fitting shared rules, while allowing the same local meter history for each forecaster. The final four trusts measure transfer with local history. Earlier studies already used these dates and organisations.

One case is a day at one site. Forecast the maximum, the largest absolute consecutive change **within** the day, and the total. For comparing 24 and 48 readings, divide the total by the number of readings and label it the mean. A one-step change spans different time intervals across panels. Report each panel separately and keep ERCOT even if its direction differs. Use an issue-time scale and threshold. A historical percentile is a proxy for a capacity limit unless a documented limit exists.

Compare on common cases with the same information, chronological tuning budget and path budget. Record fallback use. Score the distribution actually issued, including unequal probabilities. Use exact empirical CRPS for scalar targets, Brier scores for events, and pinball loss and threshold-weighted CRPS over **all** days for upper tails. For path forecasts also measure individual-time and increment CRPS, energy and variogram scores, and the distribution of an omitted path functional. Scoring a [transformation](https://ascmo.copernicus.org/articles/11/23/2025/index.html) can identify its distribution while leaving the joint law ambiguous. Inspect coverage, width, exceedance reliability and randomised ranks by prespecified forecast conditions.

Report equal-site comparisons and paired intervals with weights shared by trust and calendar block, replacing trusts with series for public panels. Show separate trust and time sensitivity, wins and losses by aggregate count, and uncertainty about site heterogeneity. Four transfer trusts and the small public panels limit precision. Pilot intervals condition on the comparisons tried. Make the public inputs, transformations, scoring and synthetic checks independently reproducible. Keep SENSE records, paths and identifiers private. Feasibility below is relative to the [January deadlines](VENUE.md) and assumes access to the relevant inputs.

### Development evidence available so far

| Comparison | SENSE | ENTSO-E | ERCOT |
|---|---:|---:|---:|
| Direct ramp forecast vs ramp derived from residual paths | 8.57% [2.60, 14.06] | 10.17% [3.01, 20.04] | −6.07% [−11.54, −0.79] |
| Rescale each path by its directly forecast peak above the mean, scored on ramp, vs residual paths | 9.36% [5.14, 13.98] | 4.08% [−1.45, 8.83] | −18.38% [−29.89, −8.93] |
| Project each paired direct draw onto feasible triples vs uncorrected direct draws, average of mean, peak and ramp scores | 0.088% [0.049, 0.144] | 0.0046% [0.0007, 0.0116] | −0.0015% [−0.0041, −0.0001] |

Entries are percentage reductions in CRPS with paired 95% intervals. The [first two rows](results/experiments/icml_2027/headroom.csv) use [ridge forecasts and up to 56 completed error days](code/scripts/icml_2027/headroom.py). The [third row](results/experiments/icml_2027/feasibility.csv) uses [Euclidean projection of paired values](code/scripts/icml_2027/feasibility.py). The respective panels contain 18,276, 2,190 and 2,912 cases across 55, 6 and 8 series. The direct method wins on 36 of 55, 6 of 6 and 0 of 8 series for ramp CRPS. Each interval concerns its displayed comparison. A difference between two rows needs a separate paired interval. These are initial controls, with stronger forecasters and direct comparisons still needed.

## Candidate briefs

The literature check covered publisher records, recent preprints including December postings, and the [earlier local review](results/papers/icml_literature_review/README.md). Links identify specific predecessors. A targeted search cannot prove priority or exclude papers that have yet to be indexed.

The following ratings concern the research design. "High" for public reproduction means the main comparison can run on a public panel with the specified inputs. No row has yet established a replicated advantage against its strongest alternatives.

| Candidate | Novelty potential | Scope beyond hospitals | Theory in the tested setting | Feasibility | Public reproduction |
|---|---|---|---|---|---|
| A. Overlap | Low | Broad | Needs verified exposure | Low | Low without model manifests |
| B. Joint limits | Medium | Broad | Conditional on delay and feedback assumptions | High for empirical tests | High |
| C. Weather | Medium | Weather-sensitive demand | Exact revision identity for ideal forecasts | Medium | Depends on issued archives |
| D. Storage | Low for one policy | Flexible demand | Depends on simulated controller | Medium | High for simulations |
| E. Resolution | Medium | Broad | Binding on real cases uncertain | Medium | High |
| F. Joint paths | Medium | Nonnegative paths for the stated bound | Exact feasibility, untested score certificate | Medium | High with common base models |
| G. Borrowing errors | Medium | Panels of related series | Exact mixture identity, transfer unproven | High | High for error sharing, limited for trust transfer |
| H. Error representation | Medium | Broad | Exact difference, direction of benefit unknown | High | High |

### A. Pretraining overlap and reported zero-shot skill

**Claim to test.** Verified pretraining overlap changes the advantage of frozen forecasters over strong local forecasting methods after matching task difficulty.

**Prior work and possible contribution.** [TIME](https://arxiv.org/abs/2602.12147) and [UseCast](https://arxiv.org/abs/2612.07139) already use fresh or post-release targets. [Yang et al.](https://arxiv.org/abs/2611.35071) check membership against released training values and compare gauges from the same network and years. A useful extension would isolate the effect on path functionals using controlled training exposure. The [SENSE catalogue](https://www.sdruk.ukri.org/find-data/featured-datasets-and-tools/energy-use-in-nhs-hospitals/) confirms secure access. This reduces one route to exposure. There is no verified negative membership result for a particular model here.

**Baselines and test.** Compare frozen checkpoints with public training manifests, a matched model trained with and without a public subset, local and pooled boosted quantiles, seasonal residual replay and a path model. Match issue dates, history, frequency, aggregation and forecast difficulty. Audit related and duplicate series within permitted environments. Use SENSE as an external evaluation, never as the sole evidence of a leakage effect. Do not send private samples to external services.

**Feasibility and rejection risk.** Low. The reserved public dates predate many checkpoints, and controlled retraining and corpus access are substantial dependencies. A public versus restricted score gap also reflects aggregation, difficulty and distribution shift. Without a verified contrast the causal claim fails.

### B. Joint reliability of peak, ramp and exceedance forecasts

**Claim to test.** Calibrating the maximum of standardised peak and ramp errors delivers tighter simultaneous upper limits at matched joint coverage across days.

**Prior work and possible contribution.** [Gilbert et al.](https://arxiv.org/abs/2206.11745) combine peak and conventional load forecasts. [Kock et al.](https://arxiv.org/abs/2409.10855) recalibrate multivariate probability integral transforms locally. [Liu et al.](https://proceedings.mlr.press/v306/liu26y.html) give finite-time online coverage bounds and [El Halabi and Brandt](https://arxiv.org/abs/2609.07251) analyse delayed feedback. The open question concerns useful width under joint risk, sparse local history and delayed feedback, with heterogeneous sites.

**Baselines and test.** Compare direct distributional regression, path-derived risks, local rolling residual quantiles, adaptive conformal intervals, separate Bonferroni limits and a simple joint maximum score. Compare standardisations at common miscoverage, reporting both simultaneous and individual coverage, widths, misses and their severity. For a fixed limit, the exceedance probability must agree with the peak CDF. Score the union and intersection of events separately.

**Feasibility and rejection risk.** High for empirical comparisons, lower for a new guarantee. Specify whether the event is joint within one site-day or across an entire panel. A time-average bound on observed cases says little about a particular future site-day. Exchangeability of flattened site-days is implausible. Split-conformal guarantees need a justified exchangeable unit, and an online bound must cover the actual delay and handling of missing observations.

### C. Which forecast targets benefit from weather and calendar information?

**Claim to test.** At matched issue times, adding issued temperature to calendar and meter history improves distributions of daily totals more than distributions of individual changes.

**Prior work and possible contribution.** [Cheong et al.](https://arxiv.org/abs/2602.05390) assess exogenous features across demand forecasters. [de Vilmarest et al.](https://arxiv.org/abs/2609.17000) combine weather forecasts in probabilistic load models. [Vasulkar et al.](https://arxiv.org/abs/2610.12638) use retrospective weather in a building study. Distinguish the relative value for each target with the same issued inputs, including a direct increment forecaster.

**Baselines and test.** Cross history, calendar, past-only climatology and archived temperature available at issue with a matched foundation model and a tuned additive or boosted model. Hold past weather fixed when isolating future information. Compare residual paths and rank coupling, including a constant shift and a smoothed revision. A path shifted by a common amount leaves every increment unchanged before clipping. For nested information sets and their true conditional CDFs, expected CRPS reduction equals the expected integrated squared CDF revision by conditional expectation. For fitted CDFs compare that revision with realised score improvement to measure the discrepancy. Bootstrap the difference in relative gains directly.

**Evidence, feasibility and rejection risk.** On 18,222 development cases the [issued temperature versus calendar comparison](results/experiments/icml_2027/weather_pilot.csv) with matched rank construction gives 9.00% [5.94, 12.42] for total CRPS, 1.30% [0.97, 1.69] for signed increments and 3.93% [1.47, 6.70] for maximum ramp. This estimates the value of the input bundle. The [earlier climatology](results/papers/icml_literature_review/pfn_general/calibration/README.md) can draw on later years. Feasibility is high on SENSE but depends on comparable issued weather and location metadata for public replication. A model-specific ablation or an unmatched information set would weaken the claim.

### D. Forecasts for simulated peak management

**Claim to test.** A probabilistic forecast trained for several storage constraints reduces simulated peak-management cost on unseen storage durations at a common resource budget.

**Prior work and possible contribution.** [Saleptsis et al.](https://arxiv.org/abs/2610.14782) train for battery scheduling and [Kodaira](https://arxiv.org/abs/2612.06888) evaluates day-ahead peak planning with forecast probabilities. [Sousa and Henriques](https://arxiv.org/abs/2612.22554) show why the quantile consumed by the decision rule matters. Transfer across operating constraints could add evidence beyond one selected cost ratio.

**Baselines and test.** Include a direct cost-optimal quantile model, rolling threshold policy, scenario optimisation from calibrated paths, a decision-trained model and an oracle for context. Predefine import cap, power, energy, efficiency, initial and terminal charge, observation timing, recourse and penalty. Replay the same nonanticipating controller. Compare matched average limits, breaches, excess and cost alongside proper forecast scores. Hold out entire configurations. Count one day once when resampling across configurations.

**Feasibility and rejection risk.** Moderate for replay, low for a claim about actual savings. The [previous storage comparison](results/papers/icml_literature_review/review.md) found little evidence for incremental benefit over reordering. A single asymmetric scalar loss can collapse to ordinary quantile estimation. Tariffs, equipment and realised hospital savings would require independent evidence.

### E. Ensemble size and time resolution

**Claim to test.** At operational path counts, allowing values to move within probability bins reduces largest-change error beyond the best fixed-quantile rearrangement and smoothing.

**Prior work and possible contribution.** [Ensemble copula coupling](https://arxiv.org/abs/1302.7149), [dual coupling](https://arxiv.org/abs/1511.05877), [Choi et al.](https://arxiv.org/abs/2609.25980) and [Lakatos](https://arxiv.org/abs/2610.24591) already study dependence under revised or fixed marginals. The [current draft](results/papers/icml_forecast_resolution/README.md) provides quantitative examples of a finite-grid obstruction. The missing step is to show a consequential obstruction in this application.

**Baselines and test.** Run nested path counts including small ensembles on identical days. Compare ordinary and dual coupling, score-trained permutations, optimised pair exchanges, capped tails, tuned smoothing and unmodified paths. Separate fixed-marginal and flexible-marginal comparisons. Bound the unavoidable forecast loss against the best feasible assignment, report how often the bound binds, and test whether the improvement is concentrated there. Distinguish changing sampling interval from changing horizon length.

**Feasibility and rejection risk.** Moderate. The [old comparisons](results/papers/icml_forecast_resolution/main.tex) show small or adverse differences against optimised permutations. The [earlier tail controls](results/papers/icml_literature_review/pfn_general/README.md) explain much of the gain against rank matching. A worst-case obstruction alone cannot explain a real-data improvement.

### F. Can three daily forecasts improve one ensemble of paths?

**Claim to test.** Correcting a path ensemble with direct distributions of mean, peak and maximum ramp improves forecasts of unqueried changes and duration at comparable accuracy for individual readings.

**Prior work and possible contribution.** [Deshpande and Sarawagi](https://ijcai.org/proceedings/2022/404) already reconcile aggregate queries and test unseen aggregates. [Zambon et al.](https://arxiv.org/abs/2210.02286) use importance sampling in hierarchies. [Biswas et al.](https://arxiv.org/abs/2604.26668) handle nonlinear constraints by projection and approximate conditioning. [Chung et al.](https://proceedings.mlr.press/v235/chung24a.html) recalibrate multivariate samples. [PathFM](https://arxiv.org/abs/2610.22358) generates paths, [CPSS](https://arxiv.org/abs/2612.00100) learns weighted scenarios, and [Ask Twice](https://arxiv.org/abs/2612.23306) uses a second forecast of differences. The potential contribution is an explicit account of what three nonlinear summaries can achieve with limited path support and a measured benefit beyond direct scalar learning. Weighted paths, aggregate coherence and better scores on quantities supplied as inputs each have precedents.

**Baselines.** Compare three independently learned CDFs, direct forecasts of every evaluation target, scalar recalibration at equal capacity, unmodified paths, residual bootstrap, rank and dual coupling, a tuned dependence model, and simple shifts and rescalings using the same direct answers. Include nonlinear projection and conditioning where applicable. Compare regularised reweighting, moving values with fixed weights, and doing both. A model claiming an advantage over modern trajectory generators should include matched PathFM and the complete Ask Twice sampler with its dependence calibration. The [local review](results/papers/icml_literature_review/review.md) documents a prior incomplete comparison.

**Test.** Freeze and cache the three direct forecasts before correcting paths. Score the direct answers alone. Then change only the correction. Report the cost of requiring one common path distribution, including weight concentration, effective sample size, observations outside support and changes in marginal accuracy. For pure reweighting the feasible vector of CDF values is the convex hull of the vectors of threshold indicators of supplied paths. It cannot reach a missing tail. Moving path values can change support and can also create false jumps. A simple mean shift and positive rescaling about the mean preserve time ordering and often transfer a peak adjustment to changes. Check whether a learned transport improves on those controls.

Withhold the entire family of two-step changes or duration near peak from direct queries, input features derived from auxiliary forecasts, training losses and tuning if claiming transfer to an unseen target. For a weaker test omit it from the training loss only and label this precisely. A model trained end to end using realised targets learns a predictive distribution. Demonstrating recalibration additionally requires reliability diagnostics on future observations. A score gain on a supplied target may come entirely from its direct model. For example, reversing a path preserves all three summaries but can change the time of its peak. Even exact summary distributions leave timing unidentified.

**A finite-horizon check.** For a nonnegative path of length \(H\ge 2\), let \(p\) denote peak, \(r\) largest absolute change and \(s\) sum. A triple is attainable exactly when

\[
0\le r\le p,\qquad
\max_{1\le k\le H}\{kp-k(k-1)r/2\}
=\sum_{j=0}^{H-1}(p-jr)_+\ \le s\le Hp-r.
\]

In order of distance from a peak, the reading of zero-based rank \(j\) is at most \(j\) steps away, giving the lower bound. One of the two readings in a maximal change is at most \(p-r\), giving the upper bound. Interpolate between \(((p-jr)_+)_{j=0}^{H-1}\) and \((p,p-r,p,\ldots,p)\). Both paths retain the first drop of size \(r\) and interpolation cannot increase any absolute difference beyond \(r\). This proves sufficiency, including \(r=0\). Use \(s=H\) times the mean for the pilot. Verify nonnegativity in each panel before applying this characterization.

The [development check](results/experiments/icml_2027/feasibility.csv) finds impossible triples among 4.60% of paired draws on SENSE, 0.57% on ENTSO-E and 0.70% on ERCOT. A failed pairing leaves open the existence of another coupling with the same marginals. The small effects in the table concern repair of individual draws.

**A possible score certificate, untested.** For a vector \(q\) of direct CDFs and coherent forecast \(m\), let \(D^2=\|q-m\|^2\) in the weighted integrated squared norm used by the sum of the three CRPS values. Write \(e_z\) for the vector of point-mass CDFs at a feasible triple \(z\). Expanding the squares gives the exact worst-case score improvement

\[
\inf_{z\ {\rm feasible}}\{S(q,z)-S(m,z)\}
=D^2-2\sup_{z\ {\rm feasible}}\langle q-m,e_z-m\rangle .
\]

For finite discrete forecasts the inner product is piecewise linear in \(z\) with knots at the forecast atoms. Maximisation on each cell uses the linear inequalities above. A positive bound guarantees an improvement in the **weighted sum** for any valid outcome. Projection in CDF space over the entire attainable set would make the supremum zero at an attained optimum by the projection inequality. Projection onto a supplied ensemble alone lacks that implication for missing outcomes. This application uses the classical [coherence and dominance argument](https://www.princeton.edu/~kulkarni/Papers/Journals/j071_2009_PreSeirLieOshKulPoo_TransIT.pdf). It gives no guarantee for energy score, timing or individual targets.

**Development check on learned corrections.** A separate [pilot with 28 donors](code/scripts/icml_2027/transport.py) uses six direct summaries as features. It trains the joint method on readings plus mean, peak and ramp. The [ramp score reductions](results/experiments/icml_2027/transport.csv) below concern a later development slice with 7,006, 870 and 1,160 cases respectively.

| Joint training compared with | SENSE | ENTSO-E | ERCOT |
|---|---:|---:|---:|
| Same architecture trained only on individual readings | 4.13% [1.52, 7.25] | 2.53% [−0.51, 5.28] | 6.38% [2.77, 10.60] |
| Learned correction of the six scalar forecasts | 0.94% [−1.42, 2.96] | 0.64% [−11.23, 6.88] | −3.42% [−11.82, 3.29] |

These intervals support investigating the training loss. They leave superiority to scalar learning unresolved on every panel. The scalar competitor optimises all six targets with different relative weights. Match those weights before attributing a gain to a joint representation.

**Feasibility and rejection risk.** High for a small CPU pilot, moderate for exact optimisation and matched neural competitors. A constraint that almost never binds or a gain reproduced by direct scalar regressions would undercut the proposed contribution. The existing atom repair results alone give little practical benefit.

### G. How much local forecast feedback is worth borrowing?

**Claim to test.** With limited local feedback, adapting the weight on other sites’ standardised forecast errors improves upper-tail forecasts of peaks and ramps over both fully pooled and locally replayed errors.

**Prior work and possible contribution.** [Lerch and Baran](https://arxiv.org/abs/1509.03521) borrow from similar stations, [Capezza et al.](https://arxiv.org/abs/2005.10092) share stacking information across electricity customers, and [Pesaran et al.](https://arxiv.org/abs/2404.11198) study panel heterogeneity versus estimation uncertainty. [Liu et al.](https://proceedings.mlr.press/v235/liu24ag.html) transfer quantile information under source bias. [Tu and Giesecke](https://arxiv.org/abs/2605.17705) study panel prediction with peers observed before the target, an advantage unavailable here for same-day outcomes. [Aviv et al.](https://arxiv.org/abs/2612.15806) combine residual scaling and rolling calibration. A distinctive test would measure the incremental value of lagged peer errors after **full feasible local replay**, conditional on forecast uncertainty and with the base meter history unchanged.

**Baselines.** Include raw forecasts, tuned rolling local and expanding replay, a globally pooled distribution, fixed shrinkage, nearest-neighbour pooling, a simple two-spread-group correction, pooled and local quantile boosting, direct scalar models, [conditional recalibration](https://proceedings.mlr.press/v306/jung26d.html) and adaptive [CRPS learning](https://arxiv.org/abs/2102.00968). Historical simulations should reproduce the same forecast issue time as deployment. In-sample residuals from a model fitted to later data are a different comparator.

**Test.** In development, leave one trust or public series out of shared fitting. Vary only the allowed number of completed local errors, for example 0, 7, 28, 84 and all available, holding base histories, origins and forecast features fixed. Include a rule that regenerates forecasts from the entire permitted archive. Compare errors from other trusts with those of sibling sites when available. Predefine the scale, the spread strata, the historical tail threshold and a fallback for no completed errors. Report CRPS, upper quantile and exceedance scores, the fraction of cases above all ensemble members, and negative transfer by aggregate group count. Quantify the number of distinct event days. Several sites can share a shock.

**A strong two-forecast control.** For local and pooled CDFs \(L,P\), put \(d^2=\int(L-P)^2\). For each observation the CRPS of \(wL+(1-w)P\) equals \(wS_L+(1-w)S_P-w(1-w)d^2\). Thus the empirical optimum over previous cases is

\[
\hat w=\operatorname{clip}_{[0,1]}
\left(\frac{\sum (S_P-S_L+d^2)}{2\sum d^2}\right).
\]

Use a prespecified fallback if the denominator vanishes. This identity is exact without independence. It concerns a mixture of probabilities, distinct from averaging paired draws. It yields no guarantee that the same weight is optimal after drift. Compare with a count-only weight and measure whether conditional borrowing predicts gains using information available before each date.

**Feasibility and rejection risk.** High for replay, moderate for estimating rare-tail effects. The [prior weekly study](results/papers/icml_literature_review/README.md) motivates conditional checks, and [Somers](https://arxiv.org/abs/2611.09815) already shows regime-specific failures of pooled calibration. A benefit that disappears when old forecasts can be regenerated is a claim about feedback cost. Few independent tail events, site heterogeneity and unstable selection of peers can each erase a gain.

### H. When should forecast errors be transferred as paths or as scalar summaries?

**Claim to test.** Changes in the predicted within-day profile help identify when replaying past errors of a nonlinear summary gives a better forecast than applying the summary to replayed path errors.

**Prior work and possible contribution.** [Amara-Ouali et al.](https://www.sciencedirect.com/science/article/pii/S0169207022000929) use multiple resolutions for daily peaks. [Zaborowski et al.](https://arxiv.org/abs/2608.10620) compare error archives for postprocessing. [Yao et al.](https://arxiv.org/abs/2611.08929) use historical errors to reconstruct ramps in load scenarios. A matched comparison can separate the choice of error representation from training a stronger centre forecast.

**Baselines and test.** Let \(m_i,m_t\) be the historical and current forecast paths and \(u_i=y_i-m_i\) the completed historical error. With the same donors compare \(f(m_t+u_i)\) and \(f(m_t)+f(m_i+u_i)-f(m_i)\). Their difference vanishes for affine \(f\) before clipping. For a peak or largest change, the winning time or sign can switch. Compute the distribution of paired differences at issue time. Test whether it predicts **which** score improves over subsequent days after accounting for level and spread. Include predicted-shape neighbours, scaled residuals, direct regression on \(f(y)\), direct quantile boosting and a tuned CDF mixture. Compare to the direct-centre and path-centre controls separately. Report clipping frequency and include mean as a negative control.

**Feasibility and rejection risk.** High. The [first pilot](code/scripts/icml_2027/headroom.py) calls direct-centre replay `direct` and the summary of the path centre plus its past scalar errors `bias`. Their difference includes centre estimation. The reversal on ERCOT makes a uniform recommendation untenable. A large paired discrepancy establishes disagreement alone. A contribution needs a stable advance prediction of the direction of gain or a transferable correction beyond a simple mixture.
