# In-Sample Backtests Can Hide the Value of Forecast Updates

## ICML 2027 review draft of 29 December 2026

[Anonymised paper](main.pdf) · [Overleaf](overleaf.zip) · [Replication](replication.zip) · [Interactive comparisons](forecast_updates.html) · [Evidence](CLAIMS.md) · [Analysis plans](replication/plans/README.md)

The main text ends on page seven (the limit is eight pages), followed by declarations, references and thirteen appendices, 56 pages in all. The version before this revision (installed at 23:56 UTC on 28 December, eight pages of main text) is in `../icml_forecast_audit_archive/before_focus_20261229/`. The draft that held the same additions on eight pages is in `../icml_forecast_audit_archive/focus_draft_20261229/draft4_eight_pages/`. Earlier versions: `before_cpu_fits_20261228/` (17:26 UTC on 28 December) and `before_studies_O_P_20261228/` (27 December, 19:13 UTC).

## Revision of 29 December: the size of the update, the training mix without bias, and a main text of seven pages

Three requests of an author on 29 December. No network was fitted. Plans and outcomes are in `replication/practice/PROTOCOL.md` (studies Q and R, written before the numbers were computed).

| Request | What was done | In the paper |
| --- | --- | --- |
| Show what an error reduction of 2.5% means | From the forecasts kept on 28 December: the benefit of the midnight update for every half hour of the target day. It lies in the first six hours (24.5%, 19.5 to 31.6, in SENSE; 10.3% in Portugal; a third of the error in the first half hour) and is nil after 08:00. The bias is about the same all day, so the in-sample backtest shows losses for 18 hours in which nothing changes. Weighted by energy the update removes 9.6% (5.2 to 13.2) of the absolute error, 1.0 GWh a year at the 77 sites, 88% of it at four sites. Scale: the tenth entry of two public leaderboards lay 5.1 and 4.7% above the first on 29 December. In the eleven of 24 cases with a clear held-out benefit (2.8 to 36.5%) the in-sample backtest showed a median of 52% of it. | Abstract, introduction, Figure 1c (new panel), Section 4.3, Appendix E.7 with Table 20 |
| A corollary of Proposition 1: the training mix without bias | The difference in optimism is continuous in the weight on the earlier origin, so a mix without bias exists when the two single origins give biases of opposite sign; for a fixed G it is the share of the later origin in the sum of the two absolute biases. In the ridge regressions it lies at 0.50. In all 21 pairs of single-origin fits the bias after the earlier origin is the larger one. **Two parts of the proposal did not survive the check:** in the fitted regressions the mix lies at one half and not at 0.39 to 0.44, and the split of the two ends into a distance part and a norm part holds for a fixed G only (the fitted terms are 0.25 and -0.11 after 16:30). For networks the line is an illustration, because no network was trained at both origins with the budget of the single-origin pairs. | Section 4.2 (one paragraph), "What is left" in Section 5, Appendix D.4 |
| A focused main text of six to seven pages | The list of contributions went into two sentences of the introduction. Related work is two paragraphs. Sections 4.5, 6 and 7 are shorter. Figures 7 and 9 moved to the appendices that describe them. Every sentence that left the main text and was not already in an appendix is now there (Appendices D.1, E.3, C). The shorter related work no longer cites the work on look-ahead bias, benchmark overlap, forking sequences and transfer under distribution shift. | Whole main text |

**Predictions.** Seven were written before the numbers: five held, one held in the estimates only (large misses), one failed (what equal weights leave in ridge). Table 2 now lists 50 predictions: 36 held, nine in part, five failed.

**What the new numbers do not show.** The quarter of the error is the first six hours at 77 hospital sites for one model; over the day the benefit is 2.5%. The energy figure is carried by four large sites and is nil in Portugal. The leaderboard distances are a scale for the reader and no statement about those leaderboards. Nothing here widens the scope of the paper: the bias was measured after training at one origin and is close to zero with random origins.

**Abstract.** About 200 words. It gained the scale and the hospital figure and lost the ridge sentence.

**Checks.** `test_paper.py` has three new tests (`test_worth_of_the_update`, `test_leaderboards`, `test_mix_without_bias`), 53 in all. Tests of sentences that moved to an appendix now read the whole paper.

## Later on 29 December: three changes after an outside review

An outside review of the paper proposed a theorem, a method with adapters conditioned on the time of day, a rule for removing the bias without held-out fits, a new title and a new frame. We checked it against its own tables and our stored results (`../icml_forecast_audit_archive/review_20261229/`). The method, the rule and the reframing did not hold up and are not in the paper. Three points did, and an author asked for them.

| Change | What the paper now says | Where |
| --- | --- | --- |
| A removal version of Proposition 1 | For a date trained at both origins with weights, the errors of the fit without the date follow exactly from its in-sample errors, and to first order the difference in optimism has three terms. At equal weights it leaves the difference between the held-out errors of the two forecasts, weighted by their leverages. In the ridge regressions the mix without bias is 0.50 and 0.52 over the day, but 0.35 in SENSE and 0.57 in Portugal for the first six hours, where the update gains 32% and loses 9%. Proposition 1 gives one mix for every part of the day. | Proposition 2 and Table 8 in Appendix D.4 |
| Section 4.2 corrected | The sentence that the mix was 0.50 in both datasets now says that it is one half only at equal weighted held-out errors, with the values for the first six hours. | Section 4.2 |
| "What is left" says how much is distortion | After alternating, the interval of the bias excludes zero in nine of 24 cases, that of the gap between the two percentage benefits in two (COVID-19 cases, 7.2 and 5.9 points). The median gap fell from 9.0 points to 0.2. In the 19 cases with a clear held-out benefit the in-sample backtest shows a median of 96% of it. The relation between bias and gap was already Equation 12. | Section 5, Appendix E.1; the sentence left open in Appendix L.2 is answered for ridge regression |

**Predictions (study S of the protocol).** Three were written before the removal of single dates and the other penalties were computed: the removal lies within 0.03 of cross-fitting in 18 of 18 combinations (held), the bias at equal weights has the sign of the first-order remainder in six of six (held), and the mix for the first six hours lies below 0.45 in SENSE and above 0.52 in Portugal at two further penalties (three of four: 0.46 in SENSE with a penalty of 10). The cross-fitted values with a penalty of 1 were known from the review. Table 2 now lists 53 predictions: 38 held, ten in part, five failed.

**What this does not show.** The removal version is for ridge regression. For networks the paper still reports only that what is left follows the level of error. No network was fitted.

**Length.** The main text grew by about four lines and still ends on page seven. `test_paper.py` has 54 tests.

## Revision of 28 December: the two studies that the second review asked for

The second review had two requests that needed new fits: the searches with one validation objective (its point B) and the bias under other scores (its point F). Both ran in the night to 28 December, with predictions written before the fits (`replication/practice/PROTOCOL.md`, studies O and P). One part did not run that night and was fitted on the processor in the evening of 28 December, see the last row.

| Study | Result | In the paper |
| --- | --- | --- |
| P. Searches with one objective: all ten configurations of the 60 stored searches fitted again (600 fits, processor only) | By the objective of the library the new fits select the configuration of the search in 60 of 60 runs, daily windows in 56. Scored at every hour, the selection has hourly windows in 59 of 60. Scored at midnight and noon, in 49 (all 30 on traffic, 19 of 30 on load). On later days the selection at every hour had a 15 to 61% lower error at noon in all six combinations and a 10 to 19% higher error at midnight on traffic. All four predictions held. | Section 7 now says that the search prefers daily windows because of how it validates, which the rule written before the fits allows. New last paragraph and Table 6 in Appendix C, four rows in Table 2, contribution 4, limitations. |
| O. Fits repeated with every forecast kept, three scores (both graphics cards, 02:00 to 06:11 UTC; five cases on the processor, 22:28 to 23:42 UTC) | All 1,080 fits repeated on the graphics cards return the stored scores to the last digit and choose the same checkpoint. In all 24 cases the bias is positive under each score with every interval above zero (medians 9.4% CRPS, 9.4% pinball loss, 9.6% error of the median), and alternating reduces it in 24 of 24. Main experiment: 4.6, 4.5 and 4.6% in SENSE and 6.0, 5.8 and 5.7% in Portugal after training at 16:30, negative after training at midnight. | Appendix A.4 with Table 1, one sentence in Section 3, seven rows in Table 2, limitations. |
| **Chronos-Bolt Tiny on five datasets: new fits on the processor, not repetitions** | In the night the script for Chronos-Bolt Tiny stopped at its first SENSE fit: it reads a file of an earlier study from a folder that the wrapper had redirected (corrected). Its 200 fits on SENSE, Portugal, transactions, COVID-19 cases and admissions then ran on the processor at the request of the user (`replication/keep/bolt_cpu.py`). Dropout draws other random numbers there and forecasts are computed in 32-bit floats, so these fits are new. Of the 200, 173 chose the same checkpoint as the first fit and 170 had a mean CRPS within 1% of it (median distance 0.2%, largest 9.6% with another checkpoint). We had predicted at least 150 and at least 180, so the second part failed. In each of the five cases the bias under the CRPS lies inside the published interval (1.5, 9.7, 4.3, 4.6 and 4.7% against 1.4, 9.4, 4.3, 4.5 and 4.8%), as predicted. | Appendix A.4 says which cases are new fits and how far they are from the first ones; Table 1 covers 24 cases; two new rows in Table 2; the prediction on identical repetitions is listed as held for the fits on graphics cards only; one sentence in the limitations. An exact repetition of the five cases needs one graphics card for about half an hour. |

**Corrected in the evening of 28 December.** In the version installed at 17:26 UTC, Table 2 was longer than its page, so its last rows (three of the rows on the scores and the four on the searches) were not printed. The table now breaks across two pages, and the build refuses any float that is too large for a page.

**What the search result does not show.** Only the selection was repeated. The configurations and their numbers of steps are those that the library drew, with which a daily window is passed about 24 times as often. For NHITS on load, 34 of 100 losses of the new fits differ from the stored ones (those searches had run on two threads, the new fits on one); the selected configuration is the same in all ten searches. For the other five combinations all 500 losses agree to seven digits.

**Changes that the page limit forced.** The new sentences in Section 7 cost four lines. Two sentences on the chosen configurations were merged, the limitations lost the repetition of the step budgets, and one opening sentence was cut. No result was removed.

**Kept on disk, not in the package.** The deciles of every forecast of the 1,080 repeated fits are in `results/experiments/icml_comparison/keep/` (35 GB) and the forecasts of the 600 search fits in `results/experiments/icml_comparison/practice/library/matched/` (1.5 GB). The SENSE forecasts are by site and stay local.

**Checks.** `test_paper.py` has two new tests (`test_scores_of_repeated_fits`, `test_matched_search`) that tie every new number to the tables, 50 in all.

## Revision of 27 December: the claims are made exact

A second review (weak accept) found the central result convincing and several statements around it stronger than what the experiments estimate. Its points were implemented in the text and the figures. No model was fitted. Two analyses of stored results are new in the paper: the bias under three scores and, moved up from the appendix, the choice of the forecast origin for each site. The version before is in `../icml_forecast_audit_archive/before_claims_review_20261227/`.

| Point of the review | What was done |
| --- | --- |
| Title | *In-Sample Backtests Can Hide the Value of Forecast Updates*, without the subtitle. |
| Abstract with fewer claims | Bias (median 9%, 1 to 2% with default budgets, where random origins largely avoided it), alternation (22 of 24, almost no cost to the early forecast), one consequence (21 against 45 hospital sites). The ridge sentence now says that the dependence of optimism on the input is derived. The confirmation and the default search are no longer in the abstract. About 185 words, against 217. |
| A. What is new against Saleem et al. | Stated in the introduction and in the related work: their subject is the accuracy that a training schedule produces, ours is the comparison between two forecasts of one outcome that was in the training data. The second contribution is now that the bias is tied to each target and not to the origins covered. Specialisation of accuracy is called a related consequence. |
| B. The search: mechanism, not cause | "The reason lies in the validation" became "the validation gives the search a reason to prefer them". Section 7, Appendix C and the limitations say that the search was not repeated with one objective for all configurations, and that daily windows are also passed about 24 times as often. **The matched search itself was not run** (it needs about 600 new fits, see below). |
| C. A smaller benefit is not a loss | Figure 2 now shows the bias (top) and, below it, what alternating changes for the early forecast and for the update. The change in the benefit of updating moved to Appendix Figure 14. Section 6 says that a better early forecast also reduces the benefit, and that in all ten cases with a clearly smaller benefit both forecasts had improved. The third contribution is the avoidable cost: with the same data and budget, alternating improved the update in 22 of 24 cases. |
| D. Pretraining | Section 3: the comparison measures what including a target in fine-tuning adds, given the checkpoint, and neither measures nor removes an effect of pretraining. The guarantee for the later SENSE dates is limited to the Chronos-Bolt Tiny checkpoint. |
| E. Scope of the theory | Section 4.2 says that the proposition is exact for a fresh draw and that cross-fitting measures a removal, and gives the example in which the sign turns (−2σ²G). Section 4.3 and the limitations call the direction a finding of the experiments. |
| F. Other scores | The fits stored one CRPS per target and no forecasts, so nothing can be scored again without new fits. An earlier experiment had stored three scores: bias 7.3, 7.1 and 7.8% in SENSE and 7.7, 7.5 and 7.0% in Portugal under the CRPS, twice the mean pinball loss and the absolute error of the median (Appendix A.4, `tables/reversal_checks.csv`). |
| The decision in the main text | Section 4.3: in-sample losses chose the update at 21 of 77 sites, held-out losses at 45, with 1.8 and 3.2% less error on later dates (difference 1.4 points, 0.2 to 2.9). Both qualifications are there: no better than updating everywhere, no difference in Portugal. Marked as not planned. |
| Default budgets against default pipelines | Section 4.4, the caption of Figure 7 and Table 23: the 1 to 2% belong to a default budget with a single training origin, and random origins or sampled windows stay near zero. |
| Figure 1 | 95% intervals at midnight beside the three curves. Caption and introduction call the change of sign a matter of the estimates: the interval of the in-sample benefit includes zero (−5.4 to 0.5), that of the bias does not (3.1 to 6.7). |
| Appendix E.3, "same number of steps" | Now: the same budget of at most 1,000 steps and the same validation rule, not matched in steps (medians of 300, 200 and 800). |
| Conclusion | "The model is also most accurate there" became "what such training adds to accuracy is also largest near that origin". |
| "Only a held-out target removes the bias for certain" | Now: holding out removes the reuse of training outcomes if no window shares a reading with them, and does not remove changes over time (held-out benefits missed later ones by a median of 1.8 points). |
| Audit | Introduction and discussion say that no item compares two origins for the same target, so the audit documents incomplete reporting and not how often such backtests are run. |

**Changes that the page limit forced.** The new passages added about 70 lines. To stay within eight pages, the figure on accuracy by origin (Figure 5) moved to Appendix E.3, the paragraph on longer training became two sentences in Section 4.4, and several paragraphs were shortened. This follows the review, which asks that specialisation does not compete with the bias.

**Not done on 27 December, and why (both ran on 28 December, see above).** (1) The matched search: the stored searches keep their ten candidates and losses but no fitted models, so every candidate has to be fitted again (600 fits, about half a day on four cores, most of it PatchTST). (2) Scoring the main experiments again with the pinball loss: the forecasts were not stored, so this needs the fits again on a GPU. Both wait for a decision of the user, who had stopped GPU use and large processor jobs on 23 December.

**For the submission form.** The review recommends the contribution type *Datasets, Evaluations, and Benchmarks*.

## Revision of 25 December, afternoon: the bias leads again

A review of the version of this morning found that the further searches support the claim of the title (the bias of in-sample backtests) and weaken the claim that the draft had moved to the front (the cost of the default search). The order of the argument was changed back. No experiment was added and no number changed.

| Point of the review | What was done |
| --- | --- |
| Put the bias back in front | New order of the main text: models and measures (Section 3), the bias (Section 4: optimism at two origins, the ridge result, fine-tuned foundation models, size, other learners), the remedy (Section 5), accuracy by origin together with the former subsection on accuracy and optimism (Section 6), the default search (Section 7), discussion. Introduction, contributions, related work and conclusion follow this order. |
| Figure 1 shows the design and the curve for SENSE | Figure 1, as before the evening of 23 December. `visuals.design` draws it again from `tables/issue_values.csv`, byte for byte the earlier file. The library panels are panels a and b of Figure 3; the third one was already there as panel d. |
| Abstract | The text of the review, unchanged. It has 219 words, against about 170 before. |
| The search has one job | Section 7 has two paragraphs: the choice (56 of 60 runs) and the reason (every configuration is validated only where it was trained). The cost and the rule that failed are stated once, at its end, with Table 2. The six biases stay in Section 4.5. "Who is exposed" is kept and names the 56 of 60 runs. |
| Figure 2 | The bias is now the upper row and the change in the benefit of updating the lower one, as in the text. Same data and limits. |
| No further experiments | None was run. |

**Open, for the authors and not for an agent.** The review that the AI disclosure states: first the separation of training and held-out dates in the cross-fitting, the date of the confirmation plan, the proof of Proposition 1 and one headline number recomputed from stored losses (SENSE: 2.5%, −2.3%, bias 4.6%). A cold reader who sees only the title, the abstract and Figure 1 and says what the paper claims. The frame settled before the abstract is due on 14 January.

**Checks.** `test_paper.py` ties the new sentences to the stored results: all 24 biases positive, 60 of 60 choices better with hourly windows at every hour and 59 of 60 with daily ones at midnight alone, the cost at noon in four of six combinations and at midnight in five, and the three predictions of the rule (four, three and three of five).

## Revision of 25 December, morning: default searches with more networks and a second dataset

The library example rested on one network and one dataset. The user approved further searches on the processor. They ran from 23 December, 20:26 UTC, to 24 December, 21:23 UTC, with DLinear, NHITS and PatchTST on hourly load and on hourly traffic in Madrid (500 tasks, none failed). The predictions and a rule for the paper were written down before the first run (`replication/practice/PROTOCOL.md`, study N).

| Prediction, for each of the five new combinations | Outcome |
| --- | --- |
| Daily windows are chosen in at least eight of ten runs | Held in four of five. NHITS on traffic had seven. |
| At every hour of the same days, hourly windows have the lower loss for at least eight of ten choices | Held in all five, for all 50 choices |
| Hourly windows lower the held-out error at noon | Held on traffic (by 44 to 71%). Failed for DLinear and PatchTST on load. |
| The bias is positive with daily windows and less than half as large with hourly ones | Held for DLinear and PatchTST on load and for NHITS on traffic. Failed for DLinear and PatchTST on traffic, where the intervals include zero. |

**What follows for the paper.** The rule asked for the first, third and fourth prediction to hold in at least four of the five combinations. The third and fourth held in three. The paper therefore does not call the behaviour a pattern of the library. It says that the default search usually picks one training origin per day (56 of 60 runs), that its validation cannot show what this costs, and that the cost depends on the network and the data.

**A result against the earlier wording.** For NHITS on load, hourly windows were better at midnight too. In all five new combinations daily windows are better there, by a clear margin. A model that is used at midnight only is therefore well served by them. The paper says so in Section 7 and Appendix C.

**Changed places.** Abstract, introduction, first contribution, Section 7 (last paragraph), Section 4.5, discussion, limitations, Appendix C with the new Table 5 and Figure 3, and Tables 2 and 3 (now 32 predictions: 22 held, six held in part, four failed). To stay within eight pages, a few short sentences elsewhere in the main text were cut. All of them repeated other passages, except for the comparison of window spacing with a learning rate.

## Revision of 23 December, evening: models specialise to their training origin

Two sets of notes asked for a new line of argument and for fewer caveats in the prose. The paper no longer treats the in-sample comparison as a mistake that people make. It now says that forecasting models specialise to their training origin, in accuracy and in what they remember, and that default tools do not show it. No model was trained. One analysis is new (accuracy at every forecast origin), and it uses stored losses.

### What the paper argued in that version (the order changed again on 25 December, see the top)

1. **Selection** (Section 7, then Figure 1, now Figure 3a,b,d). A default search chose one training origin per day in 56 of 60 runs, because it scores every configuration only where it was trained. In four of six combinations of network and dataset, training at every hour lowered the error at noon by 38 to 71%.
2. **Accuracy** (Section 6, Figures 5 and 2, now the lower row). Models fine-tuned at one origin fall behind elsewhere, so a later update is worth less. Ten of 24 intervals lie below zero and none above.
3. **Memory** (Section 4, Figures 2, now the upper row, and 7). Optimism has its peak at the same origin, so an in-sample backtest hides more of the benefit.
4. **What helps** (Section 5, Figure 9). Treat every origin at which the model will be used alike in training, validation and backtests, and hold out the outcomes.

### First set of notes

| Point | What was done |
| --- | --- |
| New thesis and new order of the argument | Abstract, introduction, contributions, conclusion and the order of Sections 7 to 5 |
| The default search belongs in the main text and in Figure 1 | Section 7 and the figure that was then Figure 1 (now Figure 3a,b,d), which shows the two spacings, the validation at two sets of origins, and the errors at midnight and noon |
| "Who is exposed", and what is not claimed | A paragraph in the introduction with three cases: a default search, training for a daily deadline, and replaying a model on its own training dates. It ends with the sentence that the experiments show existence under defaults and size under controlled training, and not how common this is. |
| Audit off page 1 | The introduction keeps one number (nine of 15 libraries can score training dates). The discussion uses the audit for one finding: 11 of 30 studies and 12 of 16 tutorials do not state their training origins. |
| One line on the defaults | Section 8: 12 of 15 libraries protect by default, and the default search of one of them undoes this. |
| Call the library example an existence proof | Done on 23 December, replaced on 25 December by the results of the further searches. "30 of its 36 models" carries "as we read from its code". |
| Lead with the ten intervals and the large losses, drop "17 of 24" | Done, also in the appendix |
| Alternation is a control and no new method | Said in Section 5 |
| Pretraining stays an open question | One clause in the limitations and Appendix K |

### Second set of notes

| Point | What was done |
| --- | --- |
| Cut: reversals, variance split, per-site rule, gradient estimator, the sentence about the audit on page 1 | All gone from the main text. The variance split is gone from the appendix too. The others stay there in full, the per-site rule for both datasets, and the null result of the audit in plain words (Appendix M). |
| One table of plans and outcomes | Tables 2 and 3. Of 28 predictions, 21 held, three held in part and four failed (32 since 25 December). The [plans](replication/plans/README.md) are now part of the replication package. |
| Metric switch and failed prediction in one sentence | Last sentence on plans in Section 3 |
| Dependence and unadjusted intervals once | "Scoring and uncertainty" in Section 3 |
| Exceptions and intervals into the tables | Done, except for the main estimates |
| Two sentences to rephrase | "The bias needs neither gradient descent nor pretraining", and the training regime stands next to the median of 9.3%. |
| Keep the failed prediction, eight passes against validation, the pretraining test and the AI disclosure | All kept. The disclosure is shorter and now says how the bibliography was checked. |

### Where the text departs from the notes

- **Title.** The notes proposed two new titles. The user prefers the old one, so it stays. It names the in-sample backtest first, and the text therefore ties both effects to the value of waiting.
- **In-sample scores add to the loss. They do not conceal it.** The loss of accuracy is missed by validation at the training origins. Scores on training dates then hide more of the benefit. The paper keeps the two apart.
- **The rule.** "Compare errors only between inputs on which the model was trained alike" would forbid valid comparisons on held-out dates. The rule is to treat all origins of use alike and to hold out the outcomes.
- **"Often" and not "rarely".** The audit shows that training origins are often not stated (11 of 30 studies). It does not show that they are rarely stated.
- **The update gains less, it does not get worse.** In most cases fine-tuning at the earlier origin improves the later forecast too, but by less than the early one.

### New in this version

- **Accuracy at every origin** (Figure 5, Table 15, `replication/practice/skill_curves.py`). Over 17 origins, the excess error on later dates and the share of optimism left have a correlation of −0.83 to −0.98. This was not planned. It uses the stored losses of the main experiment and agrees with the separately stored summaries.
- **A failed expectation that earlier versions did not report.** The plan for Chronos-2 expected that accuracy gained on later dates would carry over to midnight better than optimism. This held in SENSE and failed in Portugal (Table 2).
- **Concurrent work.** [Saleem et al.](https://www.mdpi.com/2571-9394/8/6/124) (3 December 2026) show for models trained from scratch that windows spaced by the period of the data raise the error over all phases. They cover neither fine-tuned foundation models nor optimism, backtests or a library search. The related work says what each paper adds. By the rules of ICML, papers public for less than two months before the deadline count as concurrent.
- **Six further references** on training windows, memorisation and fine-tuning, and one that was in the bibliography without being cited (Patton and Timmermann, 2012).
- **Check sheet for the audit.** The discussion now relies on the 23 items coded as "not stated", so the [sheet](audit_check/audit_check.pdf) covers them as well (73 claims instead of 50).

### Rules of ICML 2027 (official pages, read on 23 December)

- The main text may have eight pages. Longer papers are rejected automatically. Impact Statement, AI Disclosure Statement, references and appendices do not count.
- The AI Disclosure Statement is mandatory. It has to name the tasks and say how outputs were verified. Misleading statements can lead to desk rejection.
- OpenReview profiles should exist by 31 December 2026. The abstract is due on 14 January and the paper on 22 January 2027 (anywhere on Earth). The list of authors is fixed after the abstract deadline. The fee of 20 US dollars is due on 28 January.

### Still open

- *A person has to go through the [check sheet for the audit](audit_check/audit_check.pdf).* An AI agent coded every item once.
- *The authors have to confirm the sentence in the AI disclosure that they reviewed the derivations, code and results.*
- *A human reader who does not know the paper.*
- **Longer training with hourly windows.** With the number of steps from the search, a network passes over hourly windows about 24 times less often than over daily ones. Whether longer training would close the difference at midnight has not been tested.
- The 960 fits with sampled windows and later-origin-only training on the eight datasets have not been run.

The sections below record earlier rounds. Their section, table and figure numbers are those of the version installed at 18:14 UTC on 23 December or of earlier ones.

## Revision of 23 December, after the fifth round (review of the third version)

The review recommends acceptance and asks for rewording only. No model was trained. Every point was first checked against the stored results. All of them were right.

| Point of the review | What was done |
| --- | --- |
| 1. The abstract hides that the default budgets were trained at one origin | The abstract now says "if training used a single forecast time". |
| 2. The abstract leaves out what holds with held-out evaluation | It now names the smaller real benefit of waiting (17 of 24 cases), the library search that selected such training, and the planned test. The introduction explains why held-out data did not prevent the choice of the search, and a fourth contribution covers the real benefit. Section 5.6 adds that ten of the 24 intervals for the change lie below zero and none above. |
| 3. Equation 2 is an identity and no finding | The contributions give what it showed: 1 to 68% acquired, 23 to 100% of it lost. Section 5.3 says that the four fifths depend on which experiments were run. |
| 4. Causal wording for networks | "As the ridge result predicts" in Section 5.5 and "as the ridge result allows" in Section 6. Appendix J.2 and Table 32 say that the gradient estimates agree with what is left in three cases and are too imprecise in the other 23, and that the level of error is an untested alternative. |
| 5. Present the bias as a threshold | In the abstract, the introduction, Section 3.1, Section 5.4 and the caption of Figure 4. |
| 6. The prediction on the length of the archive failed | Section 4 and Appendix D.2 say so. Unrounded, the planned measure changed by factors of 2.20 and 2.02 after one pass and 2.19 in SENSE after two. By the bias, adopted later, they are 1.98, 1.80 and 1.93, which is borderline. The exact two in Table 13 comes from rounding. |
| 7. Less on the straight line | Gone from the main text and from Figure 5a. Section 5.5 opens with the two opposite signs (5.8 and −4.3%). Appendix F.2, Figure 8 and Table 21 now show the two groups of dates, and one paragraph says that a nearly straight line is mostly arithmetic. |
| 8. The title covers one direction | Subtitle added: *Optimism Depends on the Input*. |
| (a) "Up to 13%" left after equal training | 14%, the largest value over every number of passes (T0 gamma, COVID-19 cases, 16 passes). A test now searches all comparisons with equal training. |
| (b) Chronos-2 at the higher rate | Both places give 0.21 times the optimism in SENSE and 0.29 in Portugal. |
| (c) Three of the 19 reversals repeat others | Each comparison now counts once. Besides the seven-zone subset, the count held 35 exact repeats, where several rules had chosen the same number of passes in every fold. Now 825 comparisons (872 before), 363 trained at the earlier origin (382), 189 with a clear held-out benefit (197), 44 of these with the in-sample backtest against it (47) and 16 clearly so (19). |
| (d) Daily windows win at midnight on the validation days, hourly ones in cross-fitting | Appendix K.3 names the two differences. On the 28 validation days, by which the search had chosen each configuration with daily windows, hourly windows were only 1% better at midnight in cross-fitting, against 7% on all other days. The fits of the search also saw no later day. The split by period is new and was not planned. It uses the stored losses. |
| (e) Heading of Section 5.2 | *Optimism grows with training* |
| (f) Related work | Two paragraphs, on optimism and on leakage in backtests |

The review did not check the references, model releases and library versions. All 45 references were checked on 23 December (see below).

**Abstract.** 173 words in eight sentences. The version of 16:47 UTC had cut it from 281 to 153 words at the user's request. What the review asked to add accounts for the difference.

**Alternatives for the title.** Without the subtitle, the title is that of the last version. *In-Sample Backtests Misjudge Forecast Updates*. *In-Sample Backtests Favour Familiar Inputs*, which covers both directions and the context length. *In-Sample Backtests Undervalue Later Forecasts*. *Optimism Does Not Cancel Between Two Forecasts*.

**Still open.** The points at the end of the next section: a person for the [check sheet of the audit](audit_check/audit_check.pdf), the sentence on the authors' review in the AI disclosure, and a human reader who does not know the paper.

The sections below record earlier rounds with their numbers. Superseded since then are the 19 of 872 comparisons, the role of the straight line and the "up to 13%".

## Revision of 23 December, after the fourth round (two reviews)

One review had read every draft and asked for a single further test. The other recommended acceptance and named seven concerns about the framing, the metric and the reach of the network argument. No model was trained for this round except short replays of saved fits.

| Request | What was done | What it shows |
| --- | --- | --- |
| Test the proposition on the networks: bias against the share of dates at each origin | Study I, `shares.py`: seven configurations, seven shares, one budget for all shares in a fold (Figure 8, Table 21, Figure 5a, one paragraph in Section 5.5) | For the five pretrained configurations the bias lies on the straight line to within 1.3 points (0.5 on average, 2 of 50 intervals exclude zero). With 70% of the dates at 16:30 about half of the bias is left (54%, range 32 to 74). For the two small models trained from random weights the bias sags up to 3.5 points below the line. The reason is its divisor, the held-out loss at 16:30, which is 61 to 87% higher without any date trained there. The difference in optimism itself, with one divisor for all shares, follows the line in all seven configurations (mean deviation 2 to 11% of the distance between the two ends). An early draft had already found the line on these fits, so this is not a blind test, and the appendix says so. |
| The gap in points has no upper bound | The *bias* is now the measure throughout: difference in optimism over the held-out loss of the early forecast (Equation 2). Tables show it next to both benefits, and Appendix C.1 relates it to the gap. | The planned test reads 26 and 60% instead of 47 and 146 points, and the median over the 24 cases is 9.3% instead of 9.0 points. The in-sample backtest favours the update only if the held-out benefit exceeds the bias, which the gap could not say. Conclusions change in four places, listed below. |
| No organising principle; plot against the cumulative learning rate | The bias is exactly the optimism acquired at the training origin times the share of it that is lost at the other one. Sections 5.2 and 5.3 and Figure 3 follow the two factors. | The learning rate summed over passes describes changes of the schedule closely (a falling rate gives 0.94 to 1.13 times the optimism of a constant one) and tenfold changes of the rate only roughly (0.21 to 1.61 times). Different models do not share a curve: at the same sum Chronos-2 has three to five times the optimism of Chronos-Bolt Tiny. The first factor accounts for 81% of the variance of the logarithm of the bias over 40 comparisons (Table 22). The sum leaves out the batch size. |
| The remaining bias under balanced training is attributed to the size term (now called norm term) without a test | Study L, `size_term.py`: the gradient analogue for all 24 alternating fits and the two fits with random origins (Appendix J.2) | The planned criterion is met. In the three cases named in the plan, which kept the largest bias of all 26, the estimated share of optimism lost is 58, 71 and 30% (median over all cases 26%) and the estimated bias 13.7, 9.1 and 13.3%, against 14.2, 12.0 and 13.2% measured. The other 23 add little support: the rank correlation is 0.33 over all cases and 0.20 without the three, because estimates from 64 targets are imprecise. Both are said in Section 5.5 and Appendix J.2. |
| The theory for networks promises more than it shows | The abstract, the contributions and Section 3.3 claim the direction and the dependence on training, not the size. The abstract names the conditions of the proposition. | |
| The section on checks offers no usable diagnostic | Cut to one paragraph in the discussion and presented as a negative result | |
| List every case in which the two backtests disagree with both intervals away from zero | Table 29 and Appendix H.5 | 19 of 872 comparisons. All of them reject a helpful update after training at the earlier origin. The opposite error could hardly occur in these comparisons, as Appendix H.5 explains. The comparisons share data and models, so the count describes these experiments and estimates no rate. |
| The boosted trees are weak evidence of exposure | Section 5.2 and Appendix D.5 say that a forecaster who plans to update would add rows from midnight, and that the trees show the mechanism only | |
| The title no longer fits | New title, without fine-tuning | See the alternatives below. |
| The plan is dated by the authors only | Said in Section 4 and Appendix E | |
| The library search compares losses at different sets of origins | Study M, `library_example.py validate`: the ten chosen configurations fitted with both spacings and scored on the same days | Scored at every hour, hourly windows win in ten of ten, although the search prefers daily ones in all ten. Scored at midnight alone, daily windows still win in nine of ten. So the search prefers them because it scores them only where they were trained. The paper reports both. |
| Smaller points | "Exactly" now has its conditions; the two closed forms for ridge regression are named (Proposition 1 and the removal formula) wherever they appear; the ratio for Chronos-Bolt Tiny is the same in the text and the appendix (8 to 43 times); the duplicate sentence on 9.6 and 10.2% is gone. | |

**What the change of measure did to earlier statements.**
- B1 (16 times as many dates change the result by less than a factor of two, up to four passes) failed for the gap and holds for the bias. The largest ratios are 1.98 and 1.93, after one and two passes in SENSE.
- Under the alternating schedule nine intervals now exclude zero instead of two, all on the side of the early forecast. The median is 1.2%.
- With random origins the main experiment keeps a small bias in SENSE (1.3%, 0.2 to 2.7). It was not distinguishable before.
- With sampled windows, the bias toward the full history (0.7 and 0.6%) now just includes zero in both datasets.

**Cold read.** An AI agent that knew no earlier version read this draft and made 25 points. All were checked against the tables. It found the equations, the proof and nearly every number correct. These points changed the paper:

| Point | Change |
| --- | --- |
| The reason given for the straight line was wrong. The draft said that the size term stays fixed while the distance term scales with the share. In the ridge regressions both terms change with the share. | Section 3.2 and Appendix F.2 derive the line from the bias of the two groups of dates, which would have to be constant. They are not: each grows as its group shrinks, for ridge regressions and networks alike, and over all dates the two changes nearly cancel. The line is therefore an empirical result. |
| Abstract and contributions did not say that the bias belongs to models trained at one origin | Said in both places, also for the default budgets |
| The count of reversals looked like a property of all data | The 19 cases come from eight pairs of model and dataset, all with electricity data. The counts cover every model trained at the earlier origin: 382 comparisons, 197 with a clear held-out benefit, 47 of these with the in-sample backtest against it, 19 clearly so (before: 330, 170, 40 and 19). |
| The default budgets changed no decision, which the text left out | Said in Section 5.2 with both benefits |
| "Validation does not limit the bias", "a single origin in between is not enough" and "each model follows one curve" said more than the data show | Limited to Chronos-Bolt Tiny, to training at 17:00 (at 20:00 the intervals include zero) and to changes of the schedule |
| The abstract gave only the 26 and 60% of the planned eight passes | It now also gives the bias after fewer passes (see the second read) |
| "Size term" reads like the size of a model | Now *norm term* |
| Figure 3 used shape and fill in two senses, and its 40 comparisons were not listed | Redrawn, with the comparisons in Table 22 |
| Fine-tuning can shrink the absolute benefit while the percentage rises (Chronos-2 in SENSE) | Said in Appendix C.1 |
| Terms used before their definition, compressed sentences, two meanings of the letters B, e and m | Rewritten |

**Second read.** After these changes another AI agent, again without knowledge of earlier versions, looked only for errors of reasoning and contradictions. It made 12 points. All were checked, and all led to a change:

| Point | Change |
| --- | --- |
| The straight line belongs to the difference in optimism, not to the bias, which divides by a loss that itself depends on the share. The paper blamed the sag of the two small models on the groups of dates. | Section 3.2, Section 5.5 and Appendix F.2 rewritten. `shares.py` now also reports the difference with one divisor. Figure 8 shows it, and Table 21 gives both. The measured deviations of the ridge regressions (7.2 and 19.8%) are stated beside the predicted ones. |
| "Any other change of input" contradicted Appendix B.4, where added readings leave no bias in a linear model | "Other changes of input", with the exception named in Section 3.2 and in Appendix I |
| "Training alike removes most of the bias" is a median, and the advice left out the exceptions | "Usually", with the count (more than half removed in 22 of 24 cases), up to 13% left, and 6.0 of 17.1% left for temperature with random origins, which the paper had not mentioned |
| The 16 and 15% held for validation at 16:00 alone, whereas the paper chooses by the mean over both origins | 8 and 15% after one pass, by the rule of the paper. The other rule is in Appendix E. |
| Section 4 did not say that a planned prediction failed under the planned measure | Said there |
| The jump from 9 to 26 and 60% read like an effect of the data | "A fourth model" in the abstract and the contributions |
| "No case of the opposite error": it could hardly occur, and the 382 comparisons overlap | Sentence removed, reason given in Appendix H.5, overlap stated |
| The summed learning rate needs a fixed batch size and fails at a rate that damages the model | Both said in Section 5.2 |
| Adapters looked protective, and three medians looked inconsistent | Bias of adapters at the validated setting added (2.8 to 4.2%), medians named as such |
| The default budgets depend on the number of series | "A year of about 80 series" in the abstract |
| The right sign of the gradient estimate was no test, because all fits had been trained at the earlier origin | Removed from the discussion, said in Appendix J.2 |
| "Every experiment with a fixed budget" was not true of Table 22 | Corrected, with the split of the variance when the missing 28 fits are added (82 and 18%) |

**Also new.** On the eight datasets, the two backtests preferred different forecasts in 13 of 24 cases after training at the earlier origin and in none after alternating (Section 5.5).

**Open.**
- *A person has to go through the [check sheet for the audit](audit_check/audit_check.pdf).* The introduction uses only its main count (no study or tutorial compares origins for the same target) and says that an AI agent coded the items. The review noted that 13 rows of Table 34 still rest on one reading by an AI agent.
- *The authors have to confirm the sentence in the AI disclosure that they reviewed the derivations, code and results.*
- The first review has no further experiment to suggest and recommends a reader who comes to the paper cold. AI agents have done this twice (see above). A person who does not know the paper should still read it.
- The 960 fits with sampled windows and later-origin-only training on the eight datasets have not been run.

## Revision of 23 December, after the third review

The third review saw no need for further experiments on the central claim and named three improvements, the last one optional.

| Request | What was done | What it shows |
| --- | --- | --- |
| State the ridge result as a proposition | Proposition 1 (Section 3.2), proof in Appendix B.1, both terms for every ridge fit in Table 1, code in `replication/practice/ridge_terms.py` | The identity in the review is right for training at one origin and at both. The paper states it for any mix of training origins, so one line also covers dates divided between two origins, where each date keeps its own distance term. One expectation of the review does not hold in these fits: the size term does not vanish for a shifted window. It takes back 32 to 54% of the distance term, because the daily cycle moves against the window and inputs that the model was not fitted to are longer in its own norm. The sum of the two terms still agrees with cross-fitting (80 to 98% of the optimism at 16:30 predicted, 76 to 100% measured). |
| Have a person verify the audit | [Check sheet](audit_check/audit_check.pdf) of 11 pages with 50 claims, each beside its link and source lines. Answers can also be typed into [a table](audit_check/audit_check.csv). | **Open, because it needs a person.** A second AI agent that did not know the codes read the four studies again. Two train on one row per day. The other two (Aliullah, Marchesi et al.) give a spacing without saying that it holds for the training windows. The introduction now speaks of two studies and possibly two more. The 15 library rows and the count of 30 of 36 models were compared with the stored sources once more and hold. |
| Optional: one worked example in an unmodified library | NeuralForecast 3.4.1 on hourly load in eight zones, default search of its NHITS network with ten seeds (Appendix K.3, Table 35), planned in `replication/practice/PROTOCOL.md`, part H | All ten default searches chose training windows a day apart, so every training forecast started at midnight. With them, in-sample forecasts from the library say that an update at noon raises the error from 6.1 to 12.0% of the mean load, while on held-out days the two forecasts are about equal (11.6 and 12.0%). The gap is positive in all ten runs (95 points for the mean errors, 15 to 1,042 in single runs). With hourly windows the same configurations have a gap of 0.6 points, and the update lowers the held-out error by 31%. Both planned predictions held. The fourth paragraph of the introduction now opens with this case. It is one library, one network and one dataset, and a forecaster still has to decide to score the model on its training dates, so it shows that the bias can arise this way and not how often it does. |

**Corrected on the way.** Of the four load zones that the last version called the same series, only three are equal up to scale. The fourth follows them closely (correlation 0.9995). The wording is corrected and no estimate changes, because the split sets all four aside.

## Revision of 23 December, after the second review

The review (weak accept, borderline) said that the effect was measured in a regime of our own making, that nobody was shown to make the mistake, and that the paper lacked an explanation. Each request and what came of it:

| Request | What was done | What it shows |
| --- | --- | --- |
| Realistic training: every day at 16:30, library budgets | Study A: 160 fits of Chronos-Bolt Tiny with AutoGluon's default budget on all days (Appendix D.3) | The gap is about 1.4 points, not 9. It reverses after training at midnight and vanishes with random origins or sampled windows. Chronos-2 at the default settings of its own library (study E, one repetition, 12 to 20 passes at a tenth of the learning rate) has 1.7 points in SENSE (0.6 to 3.9) and 1.6 in Portugal (0.4 to 4.1). |
| How the gap scales with dates, passes and model size | Studies B to D: 1 to 16 passes over all days, a quarter and a sixteenth, four sizes of Chronos-Bolt (Figure 3, Tables 13 and 15) | The gap follows the passes over each target: with all days 0.9 and 1.3 points after one pass and 9.6 and 8.8 after 16, with a sixteenth of the days 7.5 and 7.8 after 16. Held-out error at 16:30 kept falling through all 16 passes, so validation would not have stopped earlier. The planned prediction on archive size (B1) failed at one pass, where more dates gave a larger gap. At equal passes the gap grows with the size of the network, from 7.5 and 7.8 points for the smallest Chronos-Bolt to 17.3 and 14.7 for the largest after 16 passes. The largest reached its lowest error after half as many passes, with about the same gap as the smallest at its own best. |
| Models that train at one origin by design | LightGBM with rows built at 16:30 (Table 17) | The gap was 2.4 and 2.0 points with the library default and 22.4 and 23.9 with a larger model (255 leaves, number of trees chosen by validation). Adding rows from midnight cut it to 3.0 and 1.1 at no cost at 16:30. |
| Theory that predicts the gap | Closed form for ridge regression at a second input (Section 3.2, Appendix B); first-order version for networks (Section 3.3) | Matches cross-fitting at 17 origins. The identity itself is known (Zhang and Zhang 2022) and cited as such. |
| A diagnostic without held-out fits | Dip of the in-sample error at the training origin (Table 31); gap estimated from gradients (Appendix J.2) | The in-sample error dips at the training origin by 2.3 to 3.4%, which reveals where a model was trained but not how large the bias is. The gap estimated from gradients points the right way in all 24 cases. For TimesFM 3.0 it is 0.6 to 3.8 times the measured gap and for T0 gamma 1.0 to 6.2 times (medians 1.2 to 2.9). For Chronos-Bolt Tiny it is 9 to 47 times too large in the median, so its size cannot be trusted without a check. |
| A second axis, and pretraining contamination | Context length (Table 30); small model trained from random weights | After four passes with the full history, the in-sample backtest overstated the benefit of that history by 2.4 and 2.5 points, and training on the last 96 readings turned the bias around (planned, D1 held). Sampled windows still left 0.8 and 0.7 points. The pretraining test was inconclusive: a small model trained from random weights overstated the benefit by 2.8 points in SENSE (−2.1 to 6.9) and 0.5 in Portugal (−1.2 to 2.2). Two of its three planned predictions failed (G2, an interval above zero, and G3, less than half as much bias with mixed lengths), and the paper says so in the limitations and in Appendix I. |
| Patch alignment, positions at the main learning rate | Appendix B.5, Table 2 | Chronos-2 regains 80% of its optimism one whole patch away, against 47% at half a patch. Fixed positions keep more than 90% in models trained from scratch and 60 to 76% in Chronos-Bolt Tiny, although in SENSE hiding the new readings alone gives the same 59 to 60%. |
| Prevalence | Audit of 30 studies, 16 tutorials and 15 libraries (Appendix K) | No published case, and no study that compares forecast origins for the same target at all. Four libraries can space training windows a day apart, nine can score a model on its training dates. |
| Confirmation fixed in advance on new data and a new model | TimesFM 2.5 on Madrid traffic and load in 11 zones (Appendix E), plan in `replication/practice/CONFIRM.md` | The three primary hypotheses held in both datasets: gap 47 and 146 points after eight passes at 16:00, −22 and −51 after midnight, 1 and 8 with random origins. After one pass it was already 10 and 15. One of the secondary hypotheses failed in part: with random origins a small dip (4 to 5%) remained at 16:00, the edge of their range. A follow-up that exchanged models and data shows that the model is the main reason for these wide gaps: on the same data TimesFM 2.5 has a gap four to seven times that of Chronos-Bolt Tiny after one pass, also in SENSE and Portugal (3.8 and 4.7 points against 0.6 and 0.8). |
| Claim reversals only where both intervals exclude zero; count independent units; intervals for site selection | Sections 5.4 and 5.1, Appendices C.5 and F | Two such reversals: T0 gamma in Portugal, and TimesFM 2.5 for load in the confirmation (in-sample −127%, held out +19%). Ten model and dataset combinations instead of 28 comparisons, median gap 4.3. Choosing sites by held-out losses is no better than updating everywhere. |

**Against the paper's own case.** The headline of 9.0 points belongs to many passes over few dates. At the default budgets of two libraries the bias is about a sixth of that (1.4 to 1.7 points), and low-rank adaptation, AutoGluon's default for Chronos-2, left 0.3 to 0.4 points. We found no published study with the error, so the text calls the result a warning and not a correction.

**Figures and captions.** All figures were redrawn or checked against one vocabulary: vermillion circle for the earlier origin and in-sample errors, blue triangle for the later origin, green square for several origins, black for held-out errors and grey for later dates, filled symbols for SENSE and open ones for Portugal where both share a panel. Figure 1 now shows the two inputs as plain bars. The second panel of Figure 3 sets archive size against model: the lines for all days, a quarter and a sixteenth lie almost on top of each other, and those of TimesFM 2.5 lie several times higher. The heat map in the appendix has a colour bar and no cell values, boxes or number rows, because Table 23 holds the means. Every caption opens with its finding and then says what is shown and what it means. A test ties the numbers in the main text to the stored tables.

**An outside read.** A separate AI agent that had not worked on the draft read it as a first-time reader and listed 30 points. All were checked against the data or the code and worked in. The ones that changed a statement:
- Equation 4 is now called an approximation. It gives the direction of the bias and mostly its decline across origins, not its size.
- Training at both origins shrinks the bias but need not remove it, because the two forecasts still differ in their own gradient terms. "Makes the comparison fair" became "nearly fair".
- Window sampling does not remove the bias in comparisons of context length: 0.8 and 0.7 points were left at the default budget.
- The share of optimism left at the far end of the evening is 40 to 83%, not "about half".
- The held-out benefits in Section 5.1 now carry their intervals. In Portugal the interval includes zero, so the gap is better established than the benefit.
- Validation at both origins would have stopped the passes after two to eight, with 1.6 to 4.5 points of bias left. Validation at 16:30 would not have stopped them.
- The audit found no study that compares forecast origins at all, so it cannot show how common the mistake is. Two search strings were added after the first titles had been seen, and the text now says so.
- The dip is measured against the in-sample loss, which a forecaster has, and not against the held-out loss. It is 2.3 to 3.4% instead of 2.0 to 2.9%.
- Passes over a target are called passes and optimiser steps are called steps throughout, and each symbol has one meaning.

**A second outside read.** Another AI agent read the finished draft with its appendices and listed 35 points. The factual ones were checked against the data and the code before anything was changed. The main text was then shortened again to eight pages. What the paper now says differently:
- Sampled windows do not "visit every origin" in the main experiment. None of them predicts a target from later than 16:30. Their small gap comes from little optimism at both origins, at most 14% of that after training at 16:30.
- Alternating the origin leaves two clear exceptions, COVID-19 cases with TimesFM 3.0 and T0 gamma (5.9 and 7.2 points, a third and a half of the bias).
- The gap follows the passes only at a fixed batch size and learning rate. On hourly temperature it was 16.4 points in batches of 32 and 3.0 in batches of 128 after a similar number of passes.
- The boosted trees with gaps of 22 to 24 points are a larger model as well as a validated one. The text had only mentioned validation.
- The planned test names its hypotheses, says that the split into seven zones and four similar ones was not planned, and reports that validation at 16:00 would have stopped earlier, with gaps of 26 and 15 points in place of 47 and 146. For traffic the update was worse on held-out days too.
- Percentages widen a gap when the in-sample loss becomes small. Relative to the held-out loss, the median over the 24 cases is 9.3 points instead of 9.0, but 47 and 146 become 26 and 60, and 22 and 24 become 15 and 16 (Appendix C.1).
- The gradients at the pretrained weights reproduce the decline of optimism in four of eight cases and fall too fast in the other four.
- Models trained at random origins also show a dip, at the first origin of their range, which had not been predicted.

**References.** The review asked for a spot check of the 2026 preprints. All 45 entries were checked on 23 December: the seven arXiv entries against arXiv, the journal, conference and book entries against Crossref, OpenAlex or Open Library (authors, titles, volumes, pages), and the links of the model cards, datasets and libraries by opening them. No entry had to be changed.

**Moved.** The table of benefits on later dates by training method (Table 3) went to Appendix C.1, so the main text has five figures and no table.

**Not run.** The gradient estimates use the mean clipping factor of a pass. The exact factor of every batch was computed for Chronos-Bolt Tiny only, where it changed the estimated gap by 2% in the median. For the other two models it was dropped, with a note in the plan.

**Cut.** The figure on growth and later dates (its first panel moved into Figure 3), the comparison of retained optimism against captured benefit in the main text, and the count of 28 comparisons.

**Open.**
- *The authors have to confirm the sentence in the AI disclosure that they reviewed the derivations, code and results.* It now covers a new derivation, new studies and an audit coded by an AI agent.
- The review of 22 December (evening) recommended that the authors write the introduction and discussion in their own words. That still holds.
- *Sampled windows and later-origin-only training on the eight datasets (960 fits) have not been run.* The code is ready (`code/scripts/icml_comparison/domains/arms.py`), and the estimate is about five hours on one free card.
- *A person has to go through the [check sheet for the audit](audit_check/audit_check.pdf).* It covers the four studies with one training origin, the 15 libraries and the count of 30 of 36 models, and should take a few hours. Until then the limitations keep the sentence that an AI agent coded the audit once. A second, human coding of all 30 studies would make the counts citable without it.

## Earlier versions

The following notes describe past revisions. Figure, table and section numbers in them refer to the corresponding earlier PDFs.

## Revision of 22 December (evening), after the review

**One idea.** The paper now rests on optimism in the sense of Efron (1986): held-out loss minus in-sample loss. Optimism depends on the forecast origin, so it does not cancel when two origins are compared. Title, abstract, introduction and all section titles say this.

**New result, from saved scores.** The review asked for the equal-exposure comparison to be split by the origin at which each date was trained. The halves have opposite signs in all 28 comparisons: a median of +6.1 points for dates trained at 16:30 and −5.6 for dates trained at midnight, all intervals excluding zero. The earlier reading, that assigning one origin per date removes the bias, was wrong: the two biases cancel in the average. Section 5.4 is rewritten accordingly. Varying the origin within each target does shrink the bias: under the alternating schedule each half has a smaller gap than under single-origin training in all 24 cases.

**Added.**
- Figure 5 and Tables 12 and 17 (the split), Figure 4 (growth of the gap with training, and both backtests against later dates).
- Table 18: pretrained CRPS and the benefit of updating on later dates for the pretrained model and both schedules. The held-out estimate was closer to the later benefit in 20 of 24 cases (median error 1.8 against 9.8 points).
- References to Efron (1986), Kapoor and Narayanan (2023), Sarkar and Vafa (2025) and Xiao and Cheng (2026).

**Cut.** The separate low-rank experiment (old Appendix C.3), the paragraph on a shift of 16 readings, the initial comparison on one split (old Appendix B.5, now one sentence in B.1), the old Figure 4, and the scatter of retained optimism against captured benefit (old Figure 6, now two sentences in C.1). The low-rank results and the audit notes are in `replication/README.md`.

**Terms.** Forecast origin, optimism, in-sample gap, held out and later dates are used throughout the text, figures, tables, interactive page and READMEs.

## Narrative revision of 22 December (afternoon)

At the user's request ("very AI generated, little structure, core narrative and motivation missing"), the main text was restructured and rewritten. Every number, table and appendix result is unchanged, and the build checks pass (110 tests, no overfull boxes or undefined references).

- **One storyline.** The sequence is now problem, then mechanism, then generality, then remedy, then the decision on new dates. The introduction opens with the concrete decision (16:30 against midnight), explains why the advantage from seeing a target might be expected to cancel and why it does not, and states three refutable contributions. Section 3 holds both identities. The results subsections have declarative titles that chain into the argument.
- **Figure 1** now carries the headline result: panel b shows the training records against withheld records and later dates for Chronos-Bolt Tiny in SENSE. The 2×2 per-reading figure moved to Appendix B (label `fig:decision` kept).
- **Figures share one style** (`figure_style.py`): one font, two text sizes, no white marker halos, no bold facet titles or striped backgrounds, and issue-time axes labelled with clock times. Colours are fixed throughout: training records and early-only training in vermillion, withheld records in ink, later dates in blue, and varied issue times in green.
- **Captions** start with the finding, then say what is plotted.
- **Length.** The main text now ends on page 7.
- **Sources.** The writing guidance applied is in `../icml_forecast_audit_archive/writing_best_practices.md`.
- **Backup.** The previous text, figures, scripts and archives are in `../icml_forecast_audit_archive/before_narrative_rework_20261222/`.

## Generality and the value of forecast updates

Figure 5 on page 7 compares three time series foundation models on eight datasets. For all 24 comparisons after full fine-tuning at the earlier time, the estimated benefit on training records was smaller than on the same records held out. All intervals for the difference were above zero. Alternating the time for each target between epochs reduced the median absolute discrepancy from 8.96 to 0.90 percentage points. The effect on forecast accuracy varied. Figure 8 in Appendix E compares both issue times on later dates.

The [replication instructions](replication/domains/README.md) identify all new data and calculations. The 960 fits use a common procedure. The 840 public fits cover seven datasets. For the 120 SENSE fits we provide aggregate estimates. The article distinguishes this study from the detailed electricity experiments in Appendix B and the equal exposure comparison in Appendix C. The [interactive comparison](forecast_updates.html) covers the earlier electricity experiments in Appendix C.

## Draft of 21 December 2026

## Comparing issue times before and after fine-tuning

The current PDF has 22 pages. The local revision preserves the afternoon rewrite of the decision problem and the revised design figure. The [previous review version](archive/2026-12-21-before-chronos2.zip) contains the text, PDF and both archives from that revision.

The main result is clearest in Portugal. Chronos-2 achieved 87% of the gain available after retraining on later dates. The training records still favoured 16:30 over every one of the 15 updates. This separates how well a model forecasts new days from how much advantage a forecast retains on days used during fine-tuning.

- We evaluated the initial Chronos-Bolt Tiny and Chronos-2 weights on later dates and retained the earlier 320 Chronos-Bolt fits. Forty replays recover missing intermediate forecasts for random issue times. Both endpoints and validation choices match the original fits. These replays do not count as additional repetitions.
- Chronos-2 contributed 160 fits, with four methods, four repetitions, five groups and two datasets. The study uses default full optimisation settings and a common validation criterion. The separate comparison across rates and epochs supplies Figure 5. The two comparisons use different training procedures.
- On 2025 hourly air temperatures, 80 Chronos-Bolt fits repeat the comparison with the same numbers of readings. The data include 204 pairs at 61 stations and 969 later forecasts at 58 stations. The loss is measured in degrees Celsius.
- The [public instructions](replication/README.md) identify all results. Both Portuguese summaries reproduced from the public inputs and the saved public scores. The replication package contains aggregate SENSE statistics only.

## Text rework of 21 December (afternoon)

At the user's request, `main.tex` now holds the user's rewritten text: a new abstract and introduction, Section 3 retitled "Evaluation and decision problem" with subsections, and new captions. Results, numbers, Table 1, citations and appendices are unchanged, and the build checks pass. The main text now runs to the end of page 8 (previously seven pages), with declarations from page 9. Figure 1a is retitled "Two issue times" to match its caption. `overleaf.zip` and `replication.zip` carry these two changes. The previous `main.tex`, `main.pdf`, archives and Figure 1 are in `../icml_forecast_audit_archive/before_text_rework_20261221/`.

## What changes in practice

An evaluation on new dates answers how much the incumbent model gains at midnight. To decide whether to train for that time, compare the two midnight forecasts with the same early forecast on the same subsequent dates. For Chronos-Bolt Tiny at the 77 SENSE sites, the midnight update reduced CRPS by 3.2%. With retraining the reduction reached 7.4%. In Portugal the reductions were 1.2% and 6.0%. The smaller Portuguese estimate has an interval that includes zero. For Chronos-2 in SENSE the existing model already captured most of the benefit.

All 19,950 subsequent SENSE site-days postdate the verified Chronos-Bolt Tiny weights. Both datasets were analysed retrospectively. The article distinguishes documented use of forecast updates from the unmeasured prevalence of evaluation on training records. The forecasts at 16:30 and midnight describe the study design.

## Changes after review

We reanalysed saved scores from 320 fits and the separate 5,600 fits. No new training was required. For the matched comparison the two training schedules had identical target counts and a common validation choice of rate and epoch. All 28 absolute gaps narrowed. For the eight Chronos-Bolt comparisons the median fell from 6.3 to 0.5 points and each change in the mean training gain was under 0.05 scaled CRPS units. These are descriptive summaries on shared data.

Joint resampling included the four complete repetitions, organisations and 14-day periods. With only four repetitions, the resulting intervals are sensitivity estimates. A preference for the early forecast on training records and for midnight on withheld records occurred in 92.5% of the draws in SENSE and 74.0% in Portugal. The 0.5% improvement in early CRPS in SENSE when issue times varied has an interval that includes zero.

Figures 1 to 4 now show the operational comparison, results on different dates, transfer across half hours and matched exposure. Appendix D examines prolonged training, positions and the limits of an explanation based on index distance. The original theoretical material and earlier experiments remain in the [archived draft](archive/2026-12-20-review.zip) and research files.

## Reproduction

The two new analyses reproduced the Portuguese rows exactly from the public input and saved fold losses. Both archives together rebuild all 19 pages without new training. The 106 automated tests passed. The standalone Overleaf archive gave the same rendering on every page. The original score files and individual results remain private. The authors should review the changes and disclosure before submission.

## Notes on earlier drafts

The remaining notes describe previous versions, including experiments that are no longer in the paper. Figure numbers, page counts and archive checks below refer to those versions.

## Predicting the gap from one randomised fit

The model generally favoured the setting it saw on each training date. The four scores from a fit with equal shares predicted how much the benefit of changing settings differed between training dates and the same dates held out. The reversal of the preferred issue time illustrates one consequence of a large gap.

[Figure 3](figures/gap_comparison.pdf) on page 5 reports all 90 comparisons with a prediction from an equal share fit and an estimate from five refits. Across 70 unequal shares, the prediction gave the direction of the gap in 66, with a mean absolute error of 1.21 percentage points compared with 4.43 points when assuming no gap. With the share fixed at 70%, the corresponding errors across 40 comparisons were 0.77 and 3.39 points. The 20 comparisons with equal shares all have a prediction of zero by construction. The averages describe repeated measurements of the same training runs and dates.

The [figure data](replication/tables/gap_comparison.csv), [mean scores](replication/tables/preference.csv) and [calculation](replication/gap_comparison.py) use existing experiments. This revision added no training runs, models or benchmarks. All four means and both measured gains were recalculated from saved scores for both datasets. Low-rank adaptation has a measured gap only. There was no separate randomised fit with equal shares.

## Why the preference arises

[Figure 9](figures/score_reuse.pdf) compares the 40 measurements at a 70% share with the two results for low-rank adaptation. We calculated the percentage reduction in mean CRPS from the scores on dates held out to the scores on those same dates in training. Each setting received equal weight before taking the ratio. The Pearson correlation with the measured gap was 0.94 for SENSE and 0.89 for Portugal. The two axes share scores and the observations at successive passes share training runs. See the [aggregate inputs](replication/tables/score_reuse.csv), [figure script](replication/score_reuse.py) and [checks](replication/test_score_reuse.py).

The four issue time experiments saved mean scores by group, fold and assignment. They did not save the fitted weights or masked predictions. This prevents a separate evaluation with the new readings removed at 17:00 and 20:00 without refitting. Figure 5 documents the change in the gain from exposure when input and output positions use the target day as a common reference. It does not isolate a causal effect of moving the input positions alone. No models were fitted for this revision.

## When to expect a reversal

The opening distinguishes pretraining from fine-tuning. The 22% reduction in mean error in SENSE compares the model fine-tuned with equal shares against the initial model on later dates. The 3.9% increase and 4.6% reduction compare the two issue times at 70% early forecasts on the same target dates under different training status. The comparison measures forecast accuracy. It does not estimate the operational cost of delaying a decision.

The training share alone predicted the direction of the gap in 67 of the 70 comparisons with unequal shares. The practical question is how often the estimated gap is large enough to change a choice. Section 5.3 compares the ranking at equal weights with that at the proposed weights using the existing four scores. In 40 comparisons with 70% or 90% early forecasts, this predicted a change of ranking in 13. After refitting, the ranking changed in 11 of those 13 and one of the other 27. In the other 20 comparisons of issue times and ten of history lengths at unequal shares, both evaluations agreed. These descriptive counts use repeated measurements of the same models. They do not estimate the prevalence of reversals in practice. Appendix E and `replication/test_gap_comparison.py` give the calculation.

The evidence is strongest when an organisation repeatedly fine-tunes a model at fixed issue times and then chooses settings on the same records. The effect appears before the full 16 passes. Training dates understated the benefit of updating after four passes in both electricity datasets. Appendix G.3 distinguishes learning rates for full fine-tuning from those for low-rank adaptation, as well as examples processed from repeats of the same input.

At the documented low-rank settings with fixed issue times, both evaluations favoured midnight. Training dates understated the benefit by 0.48 percentage points in SENSE (95% interval 0.17–1.07) and 0.78 in Portugal (0.25–1.71). Relative to the initial model, the mean CRPS across issue times on dates held out fell by 23.6% and 7.5%. The procedures differ in sampling, loss and budget as well as trainable weights. See [the aggregate results](replication/tables/lora.csv).

With the library sampler, increasing history length from 336 to 2,048 half hours reduced CRPS by 20.1% and 20.0% in the earlier and later periods in SENSE. The reductions were 15.3% and 15.9% in Portugal. Across both history comparisons, both datasets and the two ways of choosing forecast origins, all eight intervals for the change in the difference between periods included zero. See Appendix G.5, Table 20 and the [sampling procedure](replication/history/README.md).

Five of ten fev-bench tasks with declared overlap and five of the other 90 reversed with a margin above 5% at both time steps. The first five tasks come from three sources. These task counts describe sensitivity to the representation. A dataset declaration cannot identify training on individual dates.

## Current structure

Sections 3 and 4 introduce the random assignment and the experiments. Sections 5.1–5.5 present the preference on training dates, the reversal, the prediction across models and settings, reasons for a larger or smaller preference and a short comparison of released models. Section 6 discusses scope and limitations. The guide on page 11 links each part of the argument to the corresponding appendix.

Figure 3 replaces the previous plot of the share of pairs that favoured the trained setting. Those results remain in Appendix C. Figure 4 shows changes in the gap across shares after 16 passes. Table 1 compares input schedules and positions at different issue times. Figure 5 reports means for the trained and other times below each group of estimates.

## Choosing settings for one model

The comparison concerns how much history to supply, when to issue the forecast and how to represent each observation. The paper recommends comparing these settings on the same dates after the last observation used for pretraining or fine-tuning. Section 5.5 distinguishes the input time step from the frequency at which observations were collected. Repeating half-hourly wind readings reduced CRPS by 84.4% on the full KDD turbine comparison and increased it by 9.4% on later British wind data. The overlap declaration for KDD refers to ten-minute data. It cannot establish exposure to individual dates.

## The hospital decision

Evaluation on training dates reversed the preferred issue time in the two electricity datasets. For history length, seven days still gave lower mean CRPS than two, although the estimated gain fell by 7.8 percentage points in SENSE and 8.3 in Portugal when the model used two days for 70% of training forecasts. Across 77 clinical sites and 80 Portuguese customers, we compared forecasts at 16:30 with midnight updates. At 70% early training examples and 16 passes, the update increased mean CRPS by 3.9% in SENSE and 7.2% in Portugal on training dates. Withholding the same dates gave reductions of 4.6% and 5.1%. This reversal makes the 70% comparison more informative about the choice of forecast than the 90% comparison, where the withheld estimates are close to zero.

With equal training shares, reuse understated the benefit of updating by 1.03 percentage points in SENSE and 0.96 in Portugal, with both intervals spanning zero. At 90% early examples the corresponding differences were 18.32 and 23.27 percentage points. At 10% early examples reuse overstated the benefit by 12.78 and 11.90 percentage points. Figure 4 and Table 11 give all five training shares.

One model trained with equal shares per panel correctly anticipated the preferred forecast on training dates at 10%, 30%, 70% and 90% early examples. The eight comparisons are retrospective. The direct calculation used five folds at each of five shares, which required 25 refits per panel. The balanced fit alone does not estimate accuracy on new dates.

## Evidence across issue times and released forecasts

Figure 5 compares the four forecasts for each date with the forecasts from models that did not train on the corresponding group. With both inputs and outputs indexed relative to midnight, the extra advantage of the assigned time falls by 78.3% on SENSE and 80.8% in Portugal. The mean paired reductions in scaled CRPS on later dates were 0.100 points in SENSE (95% interval −0.029 to 0.230) and 0.094 in Portugal (−0.265 to 0.454). Both intervals include zero. They address variation over three random assignments and fits on fixed records. See Appendix F.5. See [the four-time experiment](replication/issue_times/README.md) for all 96 balanced fits. The primary two-task comparison uses 77 clinical sites. The four-time experiment uses 72 in training and all 77 on later dates.

With about 70% of forecasts issued at 16:30, keeping positions fixed relative to midnight reduced the difference between estimates on dates held out and training dates of the update benefit from 16.8 to 7.9 percentage points in SENSE and from 19.7 to 5.6 in Portugal. The pooled estimates still favoured 16:30 on training dates and midnight on dates held out. Table 18 reports the 48 additional fits. Both training schedules used the same numerical precision throughout.

[The new comparison](replication/benchmarks/README.md) covers 19,934 cases on 100 fev-bench tasks and 5,139 cases on 97 GIFT-Eval tasks. On the ten fev-bench tasks for which TimesFM 2.5 reports overlap, CRPS relative to TimesFM 3 went from 27.4% lower to 4.0% higher after tripling each reading. Five rankings in this group reversed with score ratios above 1.05 in both directions, as did five among the other 90 tasks. Only 13 of 32 reversals on tasks that permitted a split by date recurred in both halves. Neither the order of the models nor its sensitivity to repetition establishes access to particular dates.

[The separate research note](../../experiments/icml_comparison/followup/README.md) also covers the other experiments. The simulation of procurement timing remains separate from the manuscript.

## Evidence for the revised interpretation

The [GIFT-Eval study](https://arxiv.org/pdf/2410.10393) considers four history lengths for Moirai in Appendix A. Table 23 shows a reversal between Large and Small on Seattle traffic at 480 and 720 steps across training corpora. It does not report a Seattle winner by history length. The related work section uses history selection as motivation and Appendix E.4 reports the corresponding experiment in the electricity data.

At 70% early training after 16 passes, seven balanced fits predict a mean gap of 9.4 points in SENSE (sample SD 0.5) and 10.3 in Portugal (0.3). The four fivefold estimates average 8.0 (2.2) and 9.2 (2.1). For issue time, the mean absolute error across eight schedules was 3.03 for the full calculation and 3.97 for the simpler approximation. For history length, the approximation came closer in both panels, at 7.83 in Portugal and 6.17 in SENSE. Only the full calculation was specified as the primary prediction before the history refits.

The SENSE comparison with variable inputs uses a common training weight across issue times and a different order of examples. Its baseline is 9.39 points. Compare it with 2.10 under variable inputs. The 8.54 estimate uses the original schedule. With fixed inputs and extra earlier dates, 55 of 77 sites had positive gap even though the pooled estimate was −0.78 points.

## Checks from the third review

The [four schedules](replication/README_vary_fold.md) use the same selected dates and 16 exposures per date. When only the selected dates enter training, varying history length and issue time at the same training volume reduces gap by 7.29 points in SENSE [4.17, 12.31] and 8.61 in Portugal [3.30, 15.78]. The reduction is positive at 63 of 77 clinical sites and 63 of 80 customers. Both comparisons vary history and issue time together.

For fixed examples alone the gap was 9.39 points in SENSE and 12.53 in Portugal with the common loss rule. With variable history lengths, issue times and nine additional earlier windows per example it was 0.37 and 0.32 points. The reductions were 9.02 [5.38, 14.43] and 12.21 [5.02, 22.86]. The changes persisted after omitting any one trust or customer from scoring. The contribution of each change is less certain. With the earlier records held fixed, the difference between fixed and variable examples was 3.41 points in Portugal but sensitive to one trust in SENSE. See Figure 8 and Table 16.

The primary [recorded prediction](replication/history_prediction.json) concerned Portugal after 16 passes with 70% two-day and 30% seven-day histories. The prediction file was recorded on 19 December at 13:40:46 UTC and its SHA-256 digest appeared in the working conversation before the ten Portuguese and ten English refits. The digest verifies the contents. It does not provide an independent public timestamp. Both panels had been studied previously. For future predictions, obtain an independent timestamp for a digest of a non-identifying file before the comparison fits and retain the verification receipt. A timestamp obtained now could not verify the order of the existing experiment.

| Panel | Predicted gap | Measured gap with conditional 95% interval | Measured minus predicted |
| --- | ---: | ---: | ---: |
| Portugal | 7.20 | 8.27 [3.30, 15.46] | 1.08 |
| SENSE | 5.54 | 7.81 [0.57, 11.92] | 2.27 |

Values are percentage points. Rounding follows the calculation. Seven days remained preferable in both evaluations. The predictions overestimated the benefit on training dates by 4.00 and 2.90 points. The simpler approximation with a fixed denominator was closer on this comparison. The issue time experiment in Figure 4 is still retrospective.

For issue time we added six full balanced fits and three new fivefold assessments per panel. Every balanced fit predicted that the 16:30 forecast would win on training dates at 70% early training after 16 passes. The measured gap ranged from 4.86 to 9.90 points in SENSE and from 7.60 to 12.32 in Portugal. The [training repeat results](replication/README_refits.md) concern the same dates and are separate from the conditional intervals. Figure 7 and Table 14 give the full comparison.

The KDD repetition result did not recur on data after the release of TimesFM 2.5. CRPS increased by 9.37% on national wind generation and by an estimated 0.92% on SENSE in kWh. The interval included zero for SENSE in kWh. Scaling by the historical site mean gave an increase of 11.45%. The comparison cannot identify the original training windows. See [the control results](replication/tables/released_control.csv) and Table 22.

## Checks from the second review

We repeated the comparison at 70% early training with full fine-tuning of Chronos-2. At 16 passes and a learning rate of 0.000001, reuse understated the benefit by 1.35 percentage points in SENSE and 3.68 in Portugal. The mean score favoured midnight in both evaluations. At 0.00001 the estimates were 9.36 and 10.13 percentage points, compared with predictions of 8.56 and 9.93 from the balanced fits. Mean scores favoured 16:30 on training dates and midnight on dates held out. In SENSE the interval for the training comparison included zero. Table 19 reports both rates, including earlier checkpoints.

The earlier training stage matters. At four passes the fixed Chronos-Bolt Tiny comparisons show gaps of 3.19 and 5.52 percentage points at a 70% early share. In a separate matched fivefold check with variable histories and issue times plus nine new historical windows per selected date, estimates were 0.40 and 0.73. Both intervals include zero. At four passes, the differences between these three schedules also include zero with 28-day periods. This check limits generalisation to other sampling schemes.

On the same withheld dates, both early and midnight forecasts had lower average error after 16 passes than before training at a 90% early share. The early forecast improved more. Table 10 separates this relative change from deterioration between four and 16 passes. Figure 6 gives the direction of gap by series.

Proposition I.1 establishes exactly when optimally clipped scores give the distance in Theorem 3.1. A flat interval at the cutoff can separate strict excesses without changing equality. The stronger condition proposed in the comments fails even for the four-entry example in Appendix I.1. Only six of 108 primary assessments yielded a strict gap.

Appendix H verifies the released-model example from archived forecasts. The KDD wind results compare two representations of identical readings. Sequence length, forecast steps and output aggregation change together. Neither that comparison nor different benchmark rankings establish training exposure.

## Limits of the prediction

The mean advantage of the assigned tasks specifies how a pooled comparison changes when the fitted forecasts stay fixed and the two assignment groups receive different weights. Predicting how the comparison changes after retraining requires additional assumptions. This part of the study is retrospective. The two extreme shares informed development of the calculation. One balanced fit per panel correctly predicted the direction of gap at all eight unequal schedules after 16 passes, with a mean absolute error of 3.03 percentage points. A prediction of zero gap gives 12.46 percentage points. These schedules share data and describe two panels. The method is a sensitivity analysis, with no guarantee of correction after retraining.

The simultaneous randomisation bound covers the comparisons enumerated in Appendix B. It concerns a change in relative accuracy within pairs. Appendix I.1 connects the bound to the change in sensitivity when large contrasts are clipped. Intervals for reuse versus withholding describe variation across groups and periods conditional on the fitted models. The analyses do not attribute any examples to original pretraining.

When only one in ten examples came from the dates selected for evaluation, with variable issue times and histories over one or two passes, recovery ranged from 49.4% to 52.1%. None of twelve assessments crossed the threshold. In the corresponding fixed schedule three crossed. TinyTimeMixer also showed small changes. Repeated presentation of fixed examples to Chronos-Bolt is the setting in which the large differences were measured.

## Checks and access

The preceding revision added ten Chronos-2 fits for fixed issue times and two for random forecast origins on GPU 0. The assignment vectors, folds, target dates and sites for all ten fits matched the earlier full fine-tuning experiment. The public scripts reproduced the five Portuguese assignments, histories and forecast origins from the original UCI archive. An independent pass through the sampler reproduced the recorded locations of all 64,000 draws across the continuous series. We recalculated the reported gains from the saved scores. Only aggregates for SENSE are in the archives.

The third revision ran 40 fits for the four training schedules, 22 for history length, 12 additional balanced fits for issue time and 30 additional fivefold refits on GPU 0. The repeated sampling experiments matched all 394,740 individual scores previously recorded at passes 1, 2 and 4. The second revision added 24 Chronos-2 fits and 30 fivefold fits with matched window schedules on GPU 0. The earlier revision added 52 fits for the share and replay comparisons, 12 for common loss weights and 12 for random historical windows. The repeated 90% folds and balanced models matched their original scores at the shared checkpoints. The 472 public rows in ten tables matched calculations from saved forecasts exactly. A separate check verified the arithmetic and threshold decisions for 164 public comparisons of the two tests.

Both archives passed clean extraction. The anonymous source rebuilt without unresolved references or overfull boxes. All 62 tests passed, including the checks of forecast rankings and Figure 9. The two additional experiments require `peft==0.22.0`, now listed in `replication/requirements.txt`. I ran the tests with this package isolated from the shared environment. PEFT emitted one deprecation warning about future support for PyTorch 2.5.1. The ten existing figures were unchanged. Figure 9 reproduced byte for byte, and Table 1 and the 19 generated appendix tables matched the LaTeX from the replication scripts. The new benchmark results were checked from their task scores. The estimates and fold summaries for the four issue times matched a separate calculation from the original output files. This verification used saved results and did not repeat all training from fresh downloads.

The clinical records require separate [SENSE access](https://www.sdruk.ukri.org/find-data/featured-datasets-and-tools/energy-use-in-nhs-hospitals/). The anonymous packages contain only aggregate clinical results. Clinical observations, assignments, identifiers, fitted weights and individual forecasts are excluded. Verify release permissions under the data agreement before external distribution. No material has been published, submitted, committed or pushed in this revision.
