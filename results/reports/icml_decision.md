# ICML decision after checking the correction ceiling

**25 December 2026 · Prioritise the [forecast audit](../papers/icml_forecast_audit/STATUS.md). Stop the [two-factor proposal](icml_forecast_uncertainty.md). Reserve one public test for the value of forecast weather.**

## Why stop

I had used the predictive value of two interval endpoints to motivate changing them. Those are different questions. The endpoint comparison gave a new learner more inputs. It did not establish that the original model had left a correctable error.

The [independent screen](../experiments/icml_scout/correction_ceiling/fev.txt) allowed a multiplier between 0.4 and 2.5 on each side of the median. I reproduced its 61-point grid on the same 30 tasks and 963 later cases, then removed both the upper limit and the grid. For each nonzero quantile distance, twice-pinball loss changes slope when the multiplier takes the quantile through the observation. Sorting these breakpoints gives the exact minimum over nonnegative multipliers, including the limiting case of zero. [Code](../../code/scripts/icml_routes/check_ceiling.py) · [Local output](../experiments/icml_routes/ceiling_exact.txt)

| Median task reduction in loss, positive is better | Chronos-3 | PathFM |
|---|---:|---:|
| One pair per task, later answers, original grid | +1.21% | +1.08% |
| One pair per task, later answers, continuous | +1.21% | +1.08% |
| One pair per task, earlier cases, continuous | −0.37% | −0.28% |
| One pair per lead per task, later answers, continuous | +4.33% | +4.32% |
| One pair per lead per task, earlier cases, continuous | −3.17% | −1.94% |

Four tasks accounted for 57% and 63% of the summed continuous task gains. Allowing lead-specific factors gave more room in hindsight, but estimates from earlier cases improved only 7/30 and 6/30 tasks. The [SENSE grid optima](../experiments/icml_scout/correction_ceiling/sense.txt) reached only 0.22% and 0.05% for Chronos-2 and PathFM.

The roughly 1% figure applies to a fixed pair and this score. It does not bound conditional methods. The other-family comparison is retrospective because [task-specific cutoffs](../experiments/icml_routes/fev_split.txt) allow training on later calendar dates in other datasets. Three quantiles also do not determine the others. In the [hospital reconstruction](../experiments/clinical_review/profiles/revision/supplements.tex) the same model gave 69.9% peak coverage with 13 levels and 78.5% with all 103. The evidence warrants ending this route without a general impossibility claim.

## First priority for the audit

The [current draft](../papers/icml_forecast_audit/main.pdf) has a mechanism and a tested remedy. Alternating training origins reduced absolute bias in all 24 main comparisons. The [library experiment](../papers/icml_forecast_audit/supplements.tex) raises a separate question. Would a team actually choose a better model if every candidate faced the same validation deadlines?

For the strongest additional test, score the **same candidate pool** twice. Compare the library's choice with the choice made at common deployment times with weights specified beforehand. Evaluate both winners on subsequent dates, with a single-deadline control. Keep the existing default-search MAE evidence distinct from a probabilistic score on candidates that actually supply distributions. Rescoring the existing winners at two spacings cannot by itself answer this selection question. Preserve the mixed results of the five follow-ups.

## One weather experiment worth doing

**How much does a weather distribution add once the demand model already sees a good temperature forecast?** The forecast itself can be valuable even if propagating its uncertainty adds very little.

* In [SENSE](../experiments/clinical_review/profiles/revision/supplementary_data_3.csv), adding issued ECMWF control temperature to Chronos-3 Large with meter history and holidays lowered week-long site-scaled CRPS from 9.7902 to 9.1745, a 6.29% relative reduction. All 77 sites improved. The paired change was −0.616 percentage points [−0.780, −0.483]. This is a strong baseline for the [existing ensemble work](../../code/scripts/hospital_rolling/ensemble_paths.py).
* On [GEFCom 2014](../experiments/icml_scout/trust_screen/plugin.jsonl), exact future temperature reduced scaled quantile loss by 33.6% relative to weather history alone. Chronos-2's own temperature prediction increased it by 1.5%. That test did not establish what an external forecast could achieve.
* Start with **GEFCom 2017**, eight zones and 20 weekly windows starting 14 August. The [existing screen](../experiments/icml_scout/trust_screen/tasks.jsonl) gives 0.8334 from load alone and 0.5014 with historical and exact future temperature. That 39.8% contrast includes history. Recompute the history-only comparator. Use hourly **ENTSO-E 2019**, six countries and 20 weeks, as a second test. Its previous 4.2% contrast changed several inputs including radiation. Hold them fixed.

Use identical histories and timestamps across arms. Compare weather history only, a single forecast, the ensemble mean, a mixture of demand distributions conditioned on each weather path, and exact future temperature as a diagnostic. Average predictive CDFs before extracting quantiles. Compare the mixture against a second mixture with the **same mean path** and past ensemble deviations drawn from the same season and lead. This tests whether the current ensemble identifies today's unusual risks beyond routine forecast uncertainty. Fit geographical mappings and any weather calibration before evaluation. Resolve time zones and publication delays before assigning a forecast to a window. Keep one weather run throughout the horizon.

Report paired scaled quantile loss and 80% coverage by lead day, pooling uncertainty by forecast week across zones. With 20 weeks, show each week's effect. [NOAA GEFSv12](https://noaa-gefs-retrospective.s3.amazonaws.com/Description_of_reforecast_data.pdf) is a retrospective reforecast. Use a prior 00 UTC cycle with an explicit availability assumption. An as-issued claim needs an operational archive, for example [TIGGE](https://www.ecmwf.int/en/forecasts/datasets/tigge-global-medium-range-ensemble-forecasts-multiple-nwp-centres-2006) after checking cycle coverage and release times, or the actual SENSE vintages.

[Weather ensemble postprocessing for load](https://users.ox.ac.uk/~mast0315/LoadEnsembles_JORS.pdf) already exists. If only the mean helps, retain the input result for the application. An ICML method needs a repeatable advantage from handling uncertainty over strong forecast-input baselines, plus a mechanism that carries to other problems. No NOAA acquisition or new hospital inference was launched for this decision.
