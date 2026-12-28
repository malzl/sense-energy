# Can four archived members tell us which 50-member forecast will win?

**ICML research decision · 25 December 2026**
[Derivations and counterexample](icml_ensemble_identification.md) · [Replay instructions](../../code/scripts/icml_routes/README.md) · [Earlier portfolio](icml_routes.md)

**Update** · The [current decision](icml_decision.md) gives priority to the audit and a forecast weather comparison. The ranking below records the earlier weather screen.

We have a genuine discrepancy between the number of paths available historically and the number available at deployment. We can study it twice, with archived weather ensembles and with sampled time-series forecasts. The most useful result would be a procedure that chooses a probabilistic forecaster, or declines to choose, when the available members cannot reliably tell them apart. I would keep the [current ICML draft](../papers/icml_forecast_audit/STATUS.md) on its own track.

| Priority | Research question | Decision from the new tests |
|---|---|---|
| 1 | Which full-ensemble score differences and rankings survive a small archive? | Pursue. We have an exact separation, errors in real selections, and a difficult variance problem. |
| 2 | Can we design proper losses that permit nonlinear calibration from very small ensembles? | Develop the theory alongside 1. Treat it as a separate paper only if it yields a practical learning result. |
| 3 | Can we forecast the value of the next probabilistic report before it arrives? | Keep as a second experiment. Spread predicts revisions, but the learned policy faces a strong simple competitor. |

The local search found [earlier calibration of IFS temperature forecasts](../papers/icml_temperature_update/README.md), [fixed-ensemble trajectory work](../papers/icml_forecast_resolution/README.md), [duration from partial queries](../../code/scripts/icml_scout/CHRONOS3_SCREEN.md) and [weather postprocessing for load](../experiments/clinical_review/profiles/rolling/recalibration/README.md). These studies vary calibration dates, dependence, subsets of forecast times, or weather inputs to a demand model. I found no project test of how many archived members suffice to decide a nonlinear **deployment-size** score comparison. The load work already improved hourly weather CRPS from 0.727 to 0.610 °C with EMOS while peak demand CRPS moved from 22.89 to 23.01 kW. Weather verification itself is the more direct target here.

## 1. Selecting a probabilistic forecaster from a small archive

**One example.** Start with the empirical CDF of the full ensemble. Two fixed nonlinear maps sharpen or widen it. Their individual squared losses are degree six in the fraction of ensemble members below a threshold. Subtract the losses first and two orders cancel. **Four** uniformly sampled members suffice for an unbiased estimate of the full score difference, while estimating either score separately requires **six** in general. With three, two populations can give identical archives yet opposite winners. These numbers apply to this pair. The [note](icml_ensemble_identification.md) gives the general test, actual coefficients and construction.

### What changes in real comparisons?

I evaluated the 50 perturbed members of each ECMWF run against station temperatures, then simulated keeping four uniformly selected members. The control is excluded. The gap is CRPS of the sharper prediction minus CRPS of the wider prediction. Positive values favour the wider one. The expected four-member column averages analytically over every possible random subset.

| Same cases, CRPS gap in °C | Full 50 | Expected direct score gap at four | One corrected four-member draw | SD of corrected gap over 20 draws |
|---|---:|---:|---:|---:|
| Later IFS | 0.03350 | 0.01648 | 0.03317 | 0.00147 |
| AIFS | 0.03709 | 0.01834 | 0.03592 | 0.00404 |

[Full results by lead and hour](../experiments/icml_routes/weather_contrast.txt). Here the direct calculation halves the contrast but retains its sign. The corrected estimate is unbiased over the retention design. It does not exactly recover the missing 46 values.

**Where the choice changes.** I then added Gaussian smoothing to each member with widths 0, 0.5, 1, 1.5 and 2 °C. For this extension the loss is the **sum of Brier scores at 46 integer thresholds** from −10 through 35 °C. At 1 °C width, on AIFS, the full forecast favoured sharpening at 12 UTC at all three leads and widening at 00 UTC. In expectation the direct four-member comparison picked widening everywhere. These were the only three reversals among the 30 AIFS comparisons, and there were none among 30 later IFS comparisons. The full AIFS gap pooled over hours stayed positive. [All settings](../experiments/icml_routes/weather_smoothing.txt)

I selected the 1 °C AIFS setting after that screen and drew 200 new masks. For each draw each lead and hour picks one method. A wrong choice costs the absolute full-ensemble gap, and a correct one costs zero. [Conditional replay](../experiments/icml_routes/weather_repeat.txt)

| Four-member estimate | Wrong choices per six | Mean cost per choice in summed Brier units |
|---|---:|---:|
| Direct | 2.57 | 0.002586 |
| Unbiased for 50 | 0.28 | 0.000292 |
| Equal-weight average of the two | 1.01 | 0.000989 |

Those draws reuse the same 120 AIFS verification times. The sensitivity is part of the finding. The numbers are much too selected for a headline error reduction across forecast systems.

**Beyond weather.** I reused 1,984 cases from the existing 31 public PathFM tasks. The 64 paths per case define the target. Sampling four keeps each trajectory intact across leads. The expected direct CRPS comparison reversed **7 of 31** full-ensemble rankings, including daily Seattle traffic, world tourism and world life expectancy. Several gaps were close to zero. The full comparison for world life expectancy favoured widening by 4.29% of the original model's CRPS, while the expected direct comparison favoured sharpening by 0.89%. These are choices between two postprocessing maps applied to one model.

| Method | Mean wrong choices per 31 | Mean cost as % of raw CRPS | Mean absolute gap error in percentage points |
|---|---:|---:|---:|
| Direct | 8.05 | 0.321 | 1.91 |
| Unbiased for 64 | 8.16 | 0.321 | 2.33 |
| Equal-weight average | 7.42 | 0.272 | 1.76 |
| Minimise worst MSE at one threshold | 17.47 | 0.867 | 14.10 |

[200 thinnings per task](../experiments/icml_routes/path_contrast.txt). Each task has 64 previously examined cases. Each series is scaled by its mean absolute history. We average across leads and cases before dividing by the original full-ensemble CRPS, then weight tasks equally. Sampling noise can offset the bias reduction. Optimising the worst case for a single threshold failed especially badly after integration. The simple average was added after the initial screen. It is the baseline I would insist on beating.

### What an ICML contribution would have to add

* **Theory.** Characterise the smallest archive for a score difference, the ambiguity that remains below it and the risk of selecting the worse model at finite sample size. Derive a rule for asking for more members versus more dates. For nonlinear methods outside the exact class, give valid intervals for the difference and allow abstention. The [candidate proof](icml_ensemble_identification.md) addresses identification. Selection guarantees remain open.
* **Method.** Estimate the variance of the integrated comparison across whole paths and independently sampled runs. Use it to decide how far to correct the direct estimate. Allow an extra sample from the full ensemble on a budgeted subset of dates. Fit the decision rule on separate systems and periods. Control the fraction of inconclusive comparisons, including how often the method declines close cases.
* **Decisive test.** Freeze an evaluation matrix of retention sizes 2, 4, 8, 16, nonlinear calibration families and strong fitted competitors. Include kernel smoothing, Gaussian EMOS, monotone calibration, quantile mapping and learned member interactions. Use realistic preselected pairs, multiple variables and geographically distinct observation networks. Measure error in score differences and loss from selecting the wrong method at a fixed access budget. Compare direct scoring, existing adjusted scores where valid, unbiased estimation, equal averaging and validation-tuned shrinkage. Split by issuing date and region. Resample runs or weather blocks jointly, preserving dependence.
* **Stop** if the ranking failures are confined to engineered symmetric examples or near ties, if gains disappear against simple shrinkage, or if realistic mismatches between historical and operational ensembles dominate the correction. A proof about finite differences alone is unlikely to clear the bar.

[Kimpara et al., ICML 2023](https://proceedings.mlr.press/v202/kimpara23a.html) already connect the degree of an implementable loss to sample counts. [Ferro](https://doi.org/10.1175/WAF1034.1) and [Ferro et al.](https://doi.org/10.1002/met.45) adjust ensemble scores for different sizes. [Roberts](https://arxiv.org/abs/2602.15830) directly studies size sensitivity in learned weather postprocessing. These are central baselines. This was a targeted search, with no claim of priority.

## 2. Choose a proper training loss for a limited archive

A fixed nonlinear probability transformation can make the ordinary Brier score expensive to estimate. The [second argument](icml_ensemble_identification.md) gives an alternative. Under the stated continuity and uniform sampling assumptions, a strictly proper binary loss can be implemented for a fixed increasing probability map at every ensemble size from a bounded number of draws exactly when the map is rational. The minimal count is one above the greater reduced degree of its numerator and denominator. For example, squaring and renormalising the odds takes three draws under a suitable loss. Comparisons must share a common score. This is a separate objective from evaluating ordinary CRPS.

**A negative check on training.** I fitted a one-parameter transformation of member pairs using four retained members per IFS run. I compared direct four-member CRPS, reweighting by the overlap frequencies expected at 50, and the disjoint-pair limit. [Full results](../experiments/icml_routes/weather_size.txt)

| Mean 50-member CRPS, °C | Raw | Direct fit | Fit for 50 | Disjoint | Gaussian fit |
|---|---:|---:|---:|---:|---:|
| Later IFS | 0.8460 | 0.7965 | 0.7968 | 0.7968 | 0.7694 |
| AIFS | 0.8274 | 0.7877 | 0.7914 | 0.7914 | 0.7840 |

The mathematical correction worked under enumerated thinning. It did not improve the trained forecast. A simple shift and affine variance model trained with the same four members won both comparisons. This experiment tests overlap reweighting. The proposed link-specific proper losses still need a learning experiment. I would try a learned distribution per small member subset, keep the same final transformation across models and measure performance against a member-independent model and a full-data teacher. [Classical overlap formulas](https://www3.stat.sinica.edu.tw/sstest/oldpdf/A24n34.pdf) mean that reweighting alone has little novelty.

## 3. Forecasting the value of the next report

For a fixed target time learn the joint law of the next issued report and the final observation, conditional on what is available now. Distinguish predictable changes in the report from changes that inform the outcome. A joint model supplies both the current predictive distribution and the distribution after seeing the next report. Under the true law, the conditional expected CRPS reduction equals the conditional expectation of the integrated squared change in those two conditional CDFs. That identity follows by expanding the square at each threshold. Raw model updates need not have this property.

**Test.** A Gaussian joint model of the next change in ensemble mean and the current temperature error used five bins of early spread within lead and hour. Relative to fitting by lead and hour alone, spread reduced CRPS for **the next revision** by 4.14% on later IFS and 1.59% on AIFS. Observing the new mean then reduced temperature CRPS by 3.02% and 2.52%. Combining both means beat a calibrated latest-only model by just 0.05% and 0.20%, with both seven-day block intervals spanning zero. [Results](../experiments/icml_routes/weather_updates.txt)

**Allocation test.** At a given threshold observe five votes, then split a remaining allowance of 5 or 15 between this run and the next. A joint histogram of both full vote counts and the outcome lets us average over all random draws exactly. For a ten-vote allowance and a hypothetical wait cost of 0.001 Brier units, the learned choice matched waiting only on disagreement. Both beat the best fixed split chosen in hindsight by 0.99% on IFS and 0.68% on AIFS. With zero fee the best fixed split won on both. At 0.005 the learned choice lost on AIFS. This measures a separate local information budget per event. Simulation cost and actual issue latency were never measured. [All costs and splits](../experiments/icml_routes/weather_budget.txt)

**The research opening** is which archives of partial reports permit evaluating an adaptive policy. A path asking for \(a\) current and \(b\) later votes has likelihood of degree at most \(a,b\) in the two counts under independent random permutations. For arbitrary policies up to total budget \(B\), nonadaptive logs covering all maximal feasible splits suffice if logging is random conditional on context. A missing split can hide a mixed moment, witnessed by a product of finite differences. Test this against ordinary replay, all-late, disagreement and optimal fixed schedules. [GLIM](https://proceedings.neurips.cc/paper/2021/hash/7f53f8c6c730af6aeb52e66eb74d8507-Abstract.html), [Tankov and Tinsi](https://arxiv.org/abs/2106.16047), [lagged ensembles](https://doi.org/10.1002/2017MS001204), [single-ensemble stopping](https://proceedings.neurips.cc/paper_files/paper/2016/hash/d1a21da7bca4abff8b0b61b87597de73-Abstract.html) and [retrospective acquisition evaluation](https://arxiv.org/abs/2312.01530) already cover much of the surrounding problem. I would fold this into route 1 unless a stronger result emerges.

## What we have and what to use next

**Local pilot.** Contains [ECMWF open data](https://www.ecmwf.int/en/forecasts/datasets/open-data) and [NOAA GHCNh](https://registry.opendata.aws/noaa-ghcnh/) station temperatures. We read 1,643 IFS and 130 AIFS runs. We took one eligible station in each of 18 shared 0.25° cells, matched exact 00 and 12 UTC observations and required complete perturbations at both initialisations 12 hours apart. Initial leads 24, 36 and 48 hours give later leads 12, 24 and 36 hours at the same valid time. Sample sizes count station, lead and valid time combinations. For all single-issue analyses only the first ensemble enters the forecast.

| Use | Verification period | Station, lead, time combinations | Distinct verification times |
|---|---|---:|---:|
| IFS estimation | 2 Mar 2024 to 30 Jun 2025 | 50,694 | 966 |
| Later IFS | 5 Jul 2025 to 2 Jun 2026 | 33,045 | 645 |
| AIFS transfer | 6 Sep to 9 Nov 2026 | 4,974 | 120 |

The local IFS coverage comes from private site extracts. We matched a public station to each selected cell. A public replication should select stations independently and retrieve the original public grids at those coordinates. No hospital targets enter these analyses. **No head-to-head IFS versus AIFS claim is supported** because local dates differ. Release timestamps are unverified. Missing station times, spatial dependence, repeated leads and the short autumn sample limit inference.

**S3 inventory.** Read-only checks of prefixes, sample object names and Zarr metadata found the following. I did not download forecast grids, validate completeness or write to the buckets.

* AIFS-ENS v1 global hindcasts initialised from ERA5 at 00, 06, 12 and 18 UTC. Each main temperature array declares 1,065 times × 4 members × 12 steps × 542,080 points. The 00 UTC attributes give 1 December 2023 to 30 October 2026 and a 72-hour horizon. A separate earlier archive exists. The metadata flags pre-2024 dates as in-sample, and records fixed member seeds. **These four members have no verified uniform-subset relationship to operational AIFS.**
* Dynamical archive prefixes for AIFS ENS and IFS ENS, Open-Meteo single runs for AIFS, IFS and ICON-EU, GRIB archives including GFS, plus French and German observation sources and manifests. One stored range or manifest cannot establish a full historical grid. Multiple distributors can carry the same model run.
* [Dynamical's AIFS catalogue](https://dynamical.org/catalog/ecmwf-aifs-ens-forecast-virtual/) lists six-hour initialisations from 1 July 2025 at 06 UTC. Its [IFS 0.25° product](https://dynamical.org/catalog/ecmwf-ifs-ens-forecast-15-day-0-25-degree/) lists daily 00 UTC runs. [Open-Meteo Single Runs](https://open-meteo.com/en/docs/single-runs-api) is useful for deterministic controls with explicit initialisation. Do not treat a deterministic run as a sampled member.

**First expansion.** Start with a manifest of 00 UTC initialisations across one common annual cycle beginning 2 July 2025. Verify the 50 perturbations, model version, lead, units, grid, missing fields and observation matches before pulling selected tiles. Use temperature plus an independently verified second variable such as wind speed. Compare controlled thinning within each operational system first, then test how calibration learned from the ERA5 hindcasts transfers. Diagnose the initialization and seed shift separately. If a valid larger ensemble generated under the same hindcast recipe is available, randomise the stored subset there as well. A small same-generator audit would settle much more than bulk data movement.

**Possible NeurIPS references.** The exact paper is unknown. The [2026 programme](https://neurips.cc/Downloads/2026) includes [Tyche](https://arxiv.org/abs/2605.06916) on one-step probabilistic weather generation, [Otter Weather](https://arxiv.org/abs/2606.26421) on efficient weather prediction and BlendCast on anticipating ensemble member skill. [Graph-EFM, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/492592890311679d7f71559148358973-Abstract-Conference.html) is another relevant model. Their connection here is the cost of obtaining and keeping many trajectories. For the scientific comparison, hold the verifying reference fixed, since [changing it can materially change apparent calibration of warm extremes](https://arxiv.org/abs/2612.07002).
