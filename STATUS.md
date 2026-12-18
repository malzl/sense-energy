# ICML 2027 forecasting study

**Development experiments in progress, 18 December 2026.** The investigators authorised the retrospective comparison on the current SENSE delivery. The most recent instruction gives priority to experiments and their evaluation. The existing paper remains unchanged. [TEST_LOCK.md](TEST_LOCK.md) records the current cases, the transfer subset, the historical overlap and the data hashes. No new final evaluation, submission or public release has occurred.

## Scientific status

The earlier local draft, `results/papers/icml_forecast_resolution/main.pdf`, studies how a finite set of marginal quantiles can restrict a forecast of the largest change. Its primary clinical comparison used all 21,240 eligible site-days across 77 sites in 18 trusts. The 19,700-case sensitivity check was also scored. Neither can serve as a previously unseen evaluation.

The earlier paper reported a reduction in CRPS for the largest change relative to optimised permutations of 0.06% in the clinical comparison with meter history alone (95% interval −0.72 to 0.72%) and 0.45% on public tasks (−0.99 to 2.58%). The clinical score increased by 0.34% with calendar and weather information (increase of 0.18 to 0.52%). These are previously reported exploratory comparisons in the draft appendix. They do not establish superiority to the strongest alternative. The new project has not selected a contribution.

## Evidence and access

The [development briefs](DIRECTIONS.md) and [experiment record](EXPERIMENTS_LOG.md) cover the direction search. The main comparison has 23,467 complete site-days, including 6,821 from four trusts excluded from development. The raw-only rebuild reproduces the hospital panel byte for byte. Roles of specific records in the controlled exposure experiment must be distinguished from conventional forecasts of later observations. All new experiments use CPU resources. Only aggregate comparisons are recorded.

The available earlier review concerns the aggregate-query paper. The requested review of the finite-ensemble paper was not located. New adversarial reviews are pending. The [local governance records](doc/data_governance.md) do not establish rights for external release of derived outputs. No external release is assumed.

The [SENSE catalogue](https://data.sdr-sense.org.uk/datasets) specifies UK processing for the hospital dataset. The [access FAQ](https://www.sdr-sense.org.uk/faqs) and [governance rules](https://www.sdr-sense.org.uk/data-ethics-and-governance) describe project-specific approval and possible screening. Researchers should request the [hospital consumption data](https://data.sdr-sense.org.uk/datasets/nhs_energy_consumption) through their institutional account, describe the intended use and processing environment, and comply with the applicable agreement and output rules. Restricted access alone cannot demonstrate that a model has never encountered related data.

## Completion audit

| Requirement | Evidence and status |
| --- | --- |
| Single submission PDF | Pending. The previous draft is unchanged. No revised `paper/main.pdf` is claimed. |
| Anonymity | Pending for the submission. No private records or identifiers are included in the new files. |
| Clean rebuild from raw data | Pending. The older archive reproduces selected analyses and aggregate comparisons. It does not meet the new end-to-end criterion. |
| One retrospective evaluation | The eligible case hash is recorded. No new final evaluation has run. |
| Evidence on SENSE and public data | Development experiments are in progress. Final analysis pending. |
| Independent internal critiques | Pending. No author-side mock review has been counted as a conference decision. |
| Status and venue record | This report and [VENUE.md](VENUE.md) record the current evidence and the official submission rules. |

The schedule and the metadata-only inventory code are tested in [the Phase 1 tests](code/tests/test_icml_phase_one.py). These tests use synthetic metadata, including a date beyond the previous cutoff. They require no private data and do not test forecasting performance.
