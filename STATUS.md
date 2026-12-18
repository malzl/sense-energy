# ICML 2027 forecasting study

**BLOCKED at Phase 1, 18 December 2026.** The current SENSE delivery ends on 8 May 2026. Previous experiments used the latest dates at every site in the clinical roster. We found no trust with a demonstrably untouched history. Further exploration is on hold. No new pilot, final forecast, test score, submission or public release has taken place under this request.

## Scientific status

The earlier local draft, `results/papers/icml_forecast_resolution/main.pdf`, studies how a finite set of marginal quantiles can restrict a forecast of the largest change. Its primary clinical comparison used all 21,240 eligible site-days across 77 sites in 18 trusts. The 19,700-case sensitivity check was also scored. Neither can serve as a previously unseen evaluation.

The earlier paper reported a reduction in CRPS for the largest change relative to optimised permutations of 0.06% in the clinical comparison with meter history alone (95% interval −0.72 to 0.72%) and 0.45% on public tasks (−0.99 to 2.58%). The clinical score increased by 0.34% with calendar and weather information (increase of 0.18 to 0.52%). These are previously reported exploratory comparisons in the draft appendix. They do not establish superiority to the strongest alternative. The new project has not selected a contribution.

## Decisions and access needed

1. **Evaluation.** Supply an authorised, previously unexamined delivery that extends beyond 8 May, or explicitly approve a retrospective reserve for the new study. A retrospective split can prevent further tuning but cannot erase earlier use. The proposed six-month schedule in [TEST_LOCK.md](TEST_LOCK.md) is a calendar reservation. It cannot be scored with the current data.
2. **Data use.** Supply the applicable SENSE electricity agreement or approved project terms and confirm the UK processing environment, research scope, output screening and rights for release of aggregates. [Local governance records](doc/data_governance.md) leave those conditions open. The mobility agreement covers a different dataset.
3. **Review.** Provide the external review of *Forecasting Rapid Changes with Finite Ensembles*. The local file `results/papers/icml_literature_review/review.md` assesses an earlier aggregate-query study. It cannot substitute for the requested review. The new compute budget and time limit for the direction search are also unspecified.

The [SENSE catalogue](https://data.sdr-sense.org.uk/datasets) specifies UK processing for the hospital dataset. The [access FAQ](https://www.sdr-sense.org.uk/faqs) and [governance rules](https://www.sdr-sense.org.uk/data-ethics-and-governance) describe project-specific approval and possible screening. Researchers should request the [hospital consumption data](https://data.sdr-sense.org.uk/datasets/nhs_energy_consumption) through their institutional account, describe the intended use and processing environment, and comply with the applicable agreement and output rules. Restricted access alone cannot demonstrate that a model has never encountered related data.

## Completion audit

| Requirement | Evidence and status |
| --- | --- |
| Single submission PDF | Pending. The previous draft is unchanged. No revised `paper/main.pdf` is claimed. |
| Anonymity | Pending for the submission. No private records or identifiers are included in the new files. |
| Clean rebuild from raw data | Pending. The older archive reproduces selected analyses and aggregate comparisons. It does not meet the new end-to-end criterion. |
| One locked evaluation | Blocked. Zero completed. [TEST_LOCK.md](TEST_LOCK.md) distinguishes the proposed schedule digest from the missing final case hash. |
| Evidence on SENSE and public data | Pending a valid split, direction search and frozen analysis. |
| Independent internal critiques | Pending. No author-side mock review has been counted as a conference decision. |
| Status and venue record | This report and [VENUE.md](VENUE.md) record the current evidence and the official submission rules. |

The schedule and the metadata-only inventory code are tested in [the Phase 1 tests](code/tests/test_icml_phase_one.py). These tests use synthetic metadata, including a date beyond the previous cutoff. They require no private data and do not test forecasting performance.
