# Selection of the experiment

**18 December 2026. Choose the forecast origin experiment.** The same set of training labels can reverse the measured value of an update to a forecast. Test that effect directly. Any claim about how much ordinary foundation model benchmarks overstate skill would require evidence about original sampling frequencies that we do not have.

## Evidence supporting the decision

Each experiment uses the [development partition](TEST_LOCK.md). The [plot](results/experiments/icml_2027/exposure_pilot.pdf) compares the original 63-step training task with a stricter intervention that assigns the loss to the same 48 readings. In the latter, each forecast uses the same starting date and ends at 16:30 or midnight. All 15 extra readings precede the target day. Under four training presentations at the earlier time, moving to midnight raised CRPS by 12.1% (3.7 to 30.0) on SENSE and 9.5% (3.9 to 17.5) on Portuguese customers. One presentation did not reverse the average gain on either panel.

| Training condition, 16 presentations | Change in CRPS at midnight on SENSE | Change on Portuguese customers |
| --- | ---: | ---: |
| Earlier window, 16:30 | −5.8% [−10.3, −1.4] | −7.2% [−15.7, −0.5] |
| Evaluated labels, 16:30 | +49.2% [29.5, 86.6] | +33.7% [26.5, 41.7] |
| Evaluated labels, midnight | −38.3% [−52.2, −25.6] | −35.7% [−43.7, −29.3] |

Positive change in this table means greater loss. Paired 95% intervals over organisations or customers and time describe the fitted runs. See the [SENSE table](results/experiments/icml_2027/origins_sense_103_0.0001.csv) and [public comparison](results/experiments/icml_2027/origins_uci_103_0.0001.csv). The matched pilot used 595 cases at 54 sites in 14 trusts over 13 dates, and 768 public cases at 64 customers over 12 dates. The design of the next experiment spreads scheduled cases across dates, uses the same weekday for the earlier control and randomises each case independently. It includes three training assignments and a second public domain recorded after checkpoint release.

The result depends on how examples enter training. Holding 16 presentations fixed but rotating each target through all 16 possible origins reduced the apparent early advantage from 42.8% to 22.2% on SENSE and from 36.3% to 17.4% on Portuguese meters. The benefit then remained similar at midnight. This limits generalisation to benchmarks with arbitrary crop times. The independent architecture check with TinyTimeMixer found an early-exposure interaction in absolute error of 0.01485 [0.00802, 0.03198] and 0.00938 [0.00487, 0.01693], respectively, in units of historical mean demand. The absolute reversal on Portuguese customers was uncertain. A classifier that used forecast revisions was weaker than one with access to the untouched checkpoint in the early SENSE pilot (AUROC 0.801 and 0.828). Membership detection is not the proposed contribution.

## Assessment of alternatives

The scores reflect judgement on a scale from 1 to 5. Evidence is the size and consistency of the effect against strong controls, including tests on public data. A 5 for theory requires a result about the actual estimator or forecast experiment. The scores are intended to explain a choice, not to estimate acceptance probabilities.

| Direction | Novelty | Generality | Evidence | Theory | Feasibility | Reproducibility | Main issue |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Forecast origin and deliberate exposure | 4 | 5 | 5 | 4 | 5 | 5 | Repeated windows are experimental. The training policies of other models are unknown. |
| Cross-site dependence for peak forecasts | 3 | 4 | 1 | 3 | 4 | 3 | SENSE gain 0.23% [−0.32, 1.78] against a 448-member independence mixture. |
| Persistent jumps | 3 | 4 | 2 | 2 | 4 | 4 | No equipment labels. Additional history improves Brier scores 4.61% [2.35, 7.41] and 8.20% [5.53, 11.48], without isolating equipment events. |
| Daily capacity commitment | 2 | 4 | 2 | 3 | 5 | 4 | Simulated 90th percentile cost falls 2.13% [0.19, 4.48] on SENSE, with more shortfalls. UCI interval spans zero. |
| Weather by target | 3 | 4 | 3 | 3 | 4 | 2 | The gain on totals persists. Rank transfer gains disappear against uncensored scaled errors. |
| Intervals at other trusts | 3 | 4 | 1 | 2 | 4 | 4 | Local calibration reached 90.2% on SENSE and had lower interval scores. Group exchangeability is unverified. |
| Joint path correction | 3 | 4 | 2 | 3 | 4 | 4 | Learned scalar controls narrowed the gain. The point forecasts from the stronger temperature model remained more accurate. |
| Summary compatibility | 3 | 4 | 1 | 5 | 4 | 4 | Projection improved average CRPS by less than 0.1% on SENSE. |
| Finite ensembles | 3 | 4 | 1 | 3 | 4 | 3 | Earlier optimised assignments remove most of the measured advantage. No new pilot. |

The full [experiment record](EXPERIMENTS_LOG.md) gives comparator definitions. The [literature check](CONTAMINATION_PRIOR.md) identifies earlier dose experiments and context overlap studies. The key distinction is the change in forecast accuracy for identical outcomes, with training and evaluation times varied independently.
