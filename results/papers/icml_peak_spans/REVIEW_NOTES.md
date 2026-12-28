# ICML 2027 author review

[Manuscript](main.pdf) · [Overleaf source](icml2027_source.zip) · [Code and aggregate results](reproduction.zip) · [Figure brief](FIGURE_BRIEF.md) · [Submission checks](SUBMISSION_CHECKS.md)

## Recommended contribution type

**Application-driven.** The problem arises when an operator can change the maximum at the meter where it is measured. A fixed energy budget links duration and power. The need to compare resources with that budget determines the scientific question, the observations we need, the mathematical representation and the comparison of decisions. The new evaluation varies the set of actions and costs after the forecasts are issued. [ICML recognises application-driven contributions with substantive theoretical results](https://icml.cc/Conferences/2027/ContributionTypes).

The theory establishes exactly which information allows a forecaster to compare all expected reductions. It gives no general advantage to one estimator. Accurate trajectories and direct forecasts of all action values can also support the decisions. The actions are simulated. The SENSE extract establishes neither available power nor operating costs at any facility.

## How the paper is organised

A discharge can cover the highest reading yet leave a second high reading outside the window. The paper asks what an operator must retain from a trajectory forecast to compare schedules after the power limit, duration and cost become known.

Sections 1–3 develop the decision and the information required. Section 4 tests reconstruction and the importance of dependence on public data. Section 5 uses the SENSE records in a separate application. The discussion distinguishes numerical precision from accuracy on future observations. The appendices give proofs, the alternative encodings, forecast comparisons, costs and extensions to other schedules.

## What the evidence supports

- **Figure 1 and Proposition 3.1** show why the time and height of the peak, pairwise distributions and shorter contiguous distributions can leave the best start unresolved.
- **Theorems 3.2 and 3.3** distinguish unrestricted distributions from finite ensembles. For an ensemble of p indexed trajectories with equal weights and a longest window of H periods, the dimension of a continuous representation for all capacities lies between pH and 2pH. The practical list uses discrete endpoints. The dimension theorem alone does not establish a minimum in bytes.
- **Appendix D** checks the recovery of 693,493,200 values across five samples. The main clinical lists use 11.7% of the original storage with two bytes per endpoint. Storing only differences that can set the maximum outside the window requires less space on this sample. The counts measure repeated calculations on fixed ensembles.
- **Table 2** reports 28.59% of scheduled capacity used on ENTSO-E and 23.28% after a shuffle that preserves every marginal quantile. Only 20 dates are available. Appendix E shows why a proper score that identifies all expected reductions can still rank two imperfect forecasts differently for different costs.
- **Figure 2 and Table 6** distinguish the acute subset from the full clinical study. Across 77 sites, a fixed start uses 40.70% of capacity and daily selection from historical trajectories uses 46.58%. Fitted separate and nested spans give 47.40% and 47.38%. Enforcing nesting removes contradictions across bands with little change in the decisions.
- **Table 3** reports a different outcome. At a fixed energy budget with a choice of two or four hours, the mean simulated reduction is 4.55% of historical mean imports with a fixed schedule and 5.31% with daily selection. The data do not establish feasible reductions, costs or carbon savings at a hospital.

## What separates the two SENSE projects

The journal and ISF project asks how imports vary across sites, what covariates add and how forecasts of peaks and aggregate demand perform. The ICML project asks which properties of a time series determine the benefit of a time-limited reduction. It contributes the mathematical analysis, public tests and a separate simulated decision on the SENSE profiles. The 23,640 training profiles, 21,240 test profiles, Chronos-3 forecasts and historical error ranks overlap. The manuscript mentions the separate analysis without identifying the authors. The clinical test dates were previously examined. The new SENSE analysis is a retrospective application at the same sites.

The [SENSE description](https://www.sdruk.ukri.org/find-data/featured-datasets-and-tools/energy-use-in-nhs-hospitals/) covers the wider collection from 25 English trusts. The analysis uses a subset with complete records. Appendix C counts records in the extract rather than equating those records with the current public inventory. The journal and ISF materials have been left unchanged.

Before submission, check the mathematical proofs and originality, the clinical release conditions and the status of any overlapping submission. The computational checks and the remaining author responsibilities are in [the submission checklist](SUBMISSION_CHECKS.md).
