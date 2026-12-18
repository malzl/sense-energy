# ICML 2027 forecasting study

**UNCERTAIN, 18 December 2026.** The paper concerns the validity of forecast comparisons. It uses SENSE as the main study and public electricity and temperature records as replications. The final mock review fell below the requested standard. Neither release nor submission is authorised by this status note.

## What the evidence supports

We can hold the evaluation targets and their presentation count fixed and change the apparent benefit of waiting for an update. The design balances each case across four copies of the model. The paper derives an unbiased replacement contrast, the exact variance for this allocation and a sharp bound for the class of balanced averages of four evaluations. The main empirical result concerns additional training of Chronos-Bolt Tiny at concentrated forecast origins.

| Sample after 16 passes | Revision gain with disjoint early training | Gain after exposure at the early origin | Gain after exposure at the late origin | Interaction [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| SENSE, 572 days at 55 sites | 12.8% | −45.1% | 41.8% | 7.11 [5.38, 9.54] points |
| UCI, 828 days at 64 customers | 8.5% | −34.7% | 34.7% | 4.29 [3.00, 6.50] points |
| NOAA, 201 station cases | 15.3% | −89.0% | 58.5% | 2.06 [1.60, 2.58] °C |

The full clinical evaluation covers 23,467 complete site-days at 77 sites in 18 trusts. Four trusts were kept outside additional training. Lower CRPS is better. The percentages compare early and late scores within a condition. The interaction compares the changes in revision gain in original score units. Conditional intervals vary the weights of trusts or series and shared time blocks. The allocation analysis is separate.

## Where the claim ends

* The result does not quantify the frequency or size of bias in any public model or leaderboard. The intervention deliberately repeats labels. Post-release clinical outcomes rule out prior access to those targets by the original Chronos-Bolt weights.
* On the earlier clinical records the interaction was 9.34 points when all Bolt parameters were updated, 2.20 for the output block and 0.53 for Chronos-3 Base. The smaller interaction in Chronos-3 coincided with worse absolute scores after this custom training procedure. Clinical early peak CRPS rose from 18.50 to 59.49–62.04. This does not establish resistance to training overlap.
* The matched controls change the interpretation of sparse exposure. With disjoint examples matched to the time and weekday of every case, the mean change in revision gain on selected days was 2.82 points on SENSE and 1.84 in Portugal. The averages over all days were 0.48 and 0.58. These signs varied between draws for the full samples. A poorly matched historical replacement can move a comparison even when no target is repeated.
* For Chronos-3, the [separate threshold experiment](code/scripts/icml_scout/CHRONOS3_SCREEN.md) found a small decrease in count CRPS from queries about random subsets. That result does not support a new central claim. The earlier exploratory path comparison also requires a correction to donor timing before use.

## Evidence and reproducibility

The [directions](DIRECTIONS.md), [choice of experiment](DECISION.md), [inventory](TEST_LOCK.md), [analysis plan](ANALYSIS_PLAN.md), [experiment log](EXPERIMENTS_LOG.md), [claim map](CLAIMS.md) and [input protocol](code/scripts/icml_2027/INPUTS.md) describe the work. The investigators authorised full retrospective use of the current data. Earlier analyses covered some of these dates. The target index, allocation and output hashes are recorded in [the evaluation record](code/scripts/icml_2027/record.json). The original primary outputs were preserved and reproduced. A reproduction from raw records is a repeated computation. This was not an untouched prospective test.

The private author-side critiques do not predict the decision of ICML. Round one gave an overall weak accept with substantial requests about uncertainty and practical exposure. Round two gave a weak reject. Reviewers identified the sparse-control problem, asked for a variance comparison and questioned generalisation beyond one model. The revision adds the matched placebo, the breakdown by day, three joint draws, a sharp variance comparison and experiments with Chronos-3 Base and restricted updates.

In the third and final round all three mock reviewers and the mock area chair gave 3/6 (weak reject). They identified no fatal flaw in the controlled result. Their main concern was practical significance. They asked whether a documented training schedule changes an actual benchmark conclusion across update horizons. Sparse exposure gave small, inconsistent changes in the full sample. Three allocations with one optimisation seed give limited information about stability across fits. The reviewers also requested calendar matching in the rotating schedule comparison and a comparison of estimator precision at equal cost. These questions remain open. The scores come from an internal simulation of review.

The [single PDF](paper/main.pdf) has eight pages of main text and 35 pages in total. The automated anonymity check returned no findings. Reproduction used separate clean exports for the primary experiment and subsequent analyses. The verification of the [anonymous code archive](results/experiments/icml_2027/code.zip) used actual aggregate CSVs with source identifiers for the review copies in a temporary test directory. All 14 package tests passed. Public and full report construction worked, and the complete report matched the source tables and figures. The archive test did not retrain the models. The archive contains no results from the separate research directions.

A staged build from committed source finished at revision `3ecad3f`. The clean export reproduced the original primary evaluation record exactly. All 24 table sections passed, all figure files matched and the extracted text agreed on every page of the PDF. This was a staged build with raw computations in successive exports, rather than one uninterrupted run from an empty checkout of the last revision.

## Separate work on first events

The [retrospective Chronos-3 study](code/scripts/icml_scout/EVENT_TRANSFER.md) uses earlier public holidays from other sites. A combination of the local calendar and four aligned examples, with weights fitted on earlier holidays, reduced CRPS relative to the local calendar by 10.6% on SENSE and 7.1% in Portugal. CRPS increased by 1.5% for Seattle traffic. The more complex weighting supplied no clear benefit over equal weights. No change was made to the forecast revision paper on the basis of these results.

The [subsequent experiments](code/scripts/icml_scout/PROFILE_RESULTS.md) separate the choice of examples from the relationship between each history and its outcome. We tested 815 clinical site-days, 640 Portuguese electricity customer-days and 2,261 Seattle traffic sensor-days. For Chronos-3 Base, the gain from four profile matches relative to four random units was 0.5% [−10.8, 5.9] on SENSE and 6.9% [−0.1, 16.0] in Portugal. With the same four randomly selected examples from one earlier date, correcting deliberately misassigned outcomes lowered CRPS on both electricity panels. In Seattle the comparison reversed. This is evidence about how a model uses its inputs. It does not show that a new selection rule improves on strong practical alternatives.

With one week of local data, the mean example from all earlier events outside the target fold improved on the Chronos-3 Large calendar forecast by 21.9% [15.0, 30.3] on SENSE and 5.4% [−11.2, 14.9] in Portugal. The latter interval includes no benefit. In a separate comparison with up to 365 days available, continuous local records outperformed two compressed examples by mean score in all three panels. The [mathematical results](code/scripts/icml_scout/PROFILE_MINIMAX.md) apply to empirical distributions under stated assumptions. They do not guarantee improvement for Chronos. The submission status remains uncertain.

## Release and submission

The [conference record](VENUE.md) covers the venue and disclosure requirements. Before external submission, the authors need to check the final scientific and AI statements and any substantive overlap with concurrent work. The [local governance records](doc/data_governance.md) do not establish that derived research outputs may be released without screening. The local code archive contains no data, model weights, manuscript files or score tables. No external publication, repository push or submission has been made as part of this revision.

The [SENSE catalogue](https://data.sdr-sense.org.uk/datasets) specifies UK processing for the hospital dataset. The [access FAQ](https://www.sdr-sense.org.uk/faqs) and [governance rules](https://www.sdr-sense.org.uk/data-ethics-and-governance) describe project-specific approval and possible screening. Researchers should request the [hospital consumption data](https://data.sdr-sense.org.uk/datasets/nhs_energy_consumption) through their institutional account, describe the intended use and processing environment, and comply with the applicable agreement and output rules. Restricted access alone cannot demonstrate that a model has never encountered related data.
