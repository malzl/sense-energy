# ICML 2027 submission checks

Private author notes, 16 December 2026. This revision is local. No submission or public release has taken place.

## Files for review

| File | Contents |
|---|---|
| [Anonymous manuscript](main.pdf) | The paper ends on page 8. The Impact Statement, AI Disclosure Statement and references begin on page 8. The references end on page 11 and Appendices A–J occupy pages 12–37. |
| [Code and aggregate tables](reproduction.zip) | Optional supplement with aggregate tables, synthetic checks, public study code and scripts for all six figures. Confirm release conditions for the clinical aggregates before sharing. |
| [Title and abstract](OPENREVIEW.txt) | Matches the source with percent signs formatted for OpenReview. Confirm the full author list separately. |
| [Overleaf source](icml2027_source.zip) | Open main.tex. The article includes supplements.tex after the references. Keep private notes and earlier figure materials out of the review upload. |

The paper uses the [ICML author instructions](https://icml.cc/Conferences/2027/AuthorInstructions). The PDF is below 0.5 MB. The source archive produced an identical PDF in a separate directory with the same TeX installation and build date. The review version uses the original template with line numbers, the standard footer and anonymous metadata. There are no unresolved references or overfull boxes. The page layout produces some underfull vertical boxes.

## Scientific checks

- The chronological comparison retains the original test profiles and chooses configurations from earlier validation dates. The evaluation is retrospective. The aggregate audit verified the three half-hourly panels and the five primary benchmark tasks. The Shenzhen sensitivity and five further comparisons have separate roles in Appendix H.
- We checked reconstruction on 54,135 small cases, and the constructions for the dimension bounds in 561 settings. The score checks and 61,440 threshold interval checks passed. The storage audit reconciled all five aggregate rows in Table 4. The maximum absolute discrepancy in the saved reconstruction tests was below 1e-15 in units of the historical mean.
- Figures 2, 4 and 5 incorporate the selected fits. All six figures regenerated from the archive and matched the rendered manuscript inputs at 150 dpi. The earlier figure brief and handoff describe a prior revision.
- These checks use the installed environment and aggregate or synthetic inputs. They do not repeat every model fit, certify the proofs or verify rights to the data. Clinical replication requires permission, restricted preprocessing files and archived forecasts. PathFM comparisons also require the corresponding model and forecasts.

## Decisions for the authors

**Contribution type.** Select **Application-driven** in OpenReview. The peak at the meter changes when demand is reduced. The fixed energy budget determines the duration and power choices, the need to preserve information about competing high readings, and how the forecasts are assessed. The [positioning note](REVIEW_NOTES.md) explains the fit to the [official contribution criteria](https://icml.cc/Conferences/2027/ContributionTypes). The manuscript title is declarative. The OpenReview title and abstract match the PDF source.

**Reciprocal review.** You confirmed that neither author is eligible. Under the [quota and reciprocal review rules](https://icml.cc/Conferences/2027/ReciprocalReviewingAndSubmissionQuotas), this submission is exempt from designating a reviewer provided neither author appears on a second submission with no eligible coauthor. Each ineligible author can appear on at most two submissions in total. Check both OpenReview publication records and the full submission lists by abstract registration. If eligibility or authorship changes, revisit the designation. The overall caps are 20 papers per author and six designations per eligible reviewer. Three or more submissions require programme committee service.

**Overlap.** The current application refers to a separate analysis of level and timing on these records. The ICML study asks a separate question, provides distinct theory, runs public experiments and evaluates a hypothetical action. The journal and ISF project describes hospital demand, covariates and applied forecasting. The local comparison found no shared result tables or figure files. No companion paper is presented as under review. The actual submission status is unconfirmed. Compare the versions that will be under consideration together. A different title or venue does not resolve substantial similarity. If a related concurrent submission requires citation, discuss the difference in the body and include an anonymous PDF with the supplement. Previously published related work should be cited in the third person. See [review ethics](https://icml.cc/Conferences/2027/PeerReviewEthics), [concurrent submission guidance](https://icml.cc/Conferences/2027/PeerReviewFAQ) and the [call](https://icml.cc/Conferences/2027/CallForPapers). Check the publication terms for the planned ISF contribution separately.

**Author verification and release.** Review the claims, proofs, code, sources and the AI Disclosure Statement against the [generative AI policy](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors). The statement reports substantive Codex assistance and the checks actually run. It makes no claim that the authors have already completed their own verification. Confirm the SENSE permissions for the aggregate results, figures and code, including eventual public access. ICML expects accepted submissions and original supplementary material to become public on OpenReview. Recheck the anonymous files after any edits.

## Dates and actions

The [2027 call](https://icml.cc/Conferences/2027/CallForPapers) includes the fee update dated 15 December 2026. Dates below use Anywhere on Earth (AoE).

| Date | Action |
|---|---|
| 31 December 2026 | Suggested deadline to create any missing institutional OpenReview accounts. Confirm affiliations, publications, conflicts and current email addresses. |
| 8 January 2027 | [OpenReview submission site](https://openreview.net/group?id=ICML.cc/2027/Conference) opens. |
| 14 January 2027, 23:59 | Register a full title, substantive abstract and complete author list. Confirm the exemption and quotas. Authors can be reordered after this deadline but cannot be added or removed. |
| 22 January 2027, 23:59 | Submit the anonymous paper and any approved supplements together. Check the code of conduct, disclosure and contribution type. There is no later deadline for supplementary files. |
| 28 January 2027 | Pay the nonrefundable US$20 submission fee through OpenReview unless a waiver is granted. The stated Oxford affiliations imply the standard fee. ICML will desk reject a paper without payment or an approved waiver. |
| 23 February and 3 May 2027 | The call gives these dates for first-stage rejection notices and final decisions, respectively. |

During review do not promote the work as an ICML submission or refer to a public nonanonymous version in the review manuscript. If an author has multiple submissions, complete the requested self-ranking. If accepted, prepare the lay summary and final version and confirm how to present the work with the funder. Conference attendance is optional under ICML rules. The separate funding condition requires a presentation.
