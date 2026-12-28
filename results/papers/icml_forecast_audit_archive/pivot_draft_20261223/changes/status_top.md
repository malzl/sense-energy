# In-Sample Backtests Can Hide the Value of Waiting: Optimism Depends on the Input

## ICML 2027 review draft of 23 December 2026

[Anonymised paper](main.pdf) · [Overleaf](overleaf.zip) · [Replication](replication.zip) · [Interactive comparisons](forecast_updates.html) · [Evidence](CLAIMS.md) · [Analysis plans](replication/plans/README.md)

The main text has eight pages (the limit is eight), followed by declarations, references and thirteen appendices, PAGES pages in all. Nothing has been committed. The version before this revision (installed at 18:14 UTC on 23 December) is in `../icml_forecast_audit_archive/before_pivot_20261223/`.

## Revision of 23 December, evening: models specialise to their training origin

Two sets of notes asked for a new line of argument and for fewer caveats in the prose. The paper no longer treats the in-sample comparison as a mistake that people make. It now says that forecasting models specialise to their training origin, in accuracy and in what they remember, and that default tools do not show it. No model was trained. One analysis is new (accuracy at every forecast origin), and it uses stored losses.

### What the paper now argues

1. **Selection** (Section {sec:search}, Figure {fig:library}). A default search chose one training origin per day in all ten runs, because it scores every configuration only where it was trained. Trained at every hour, the same configurations had an error at noon that was 38% lower.
2. **Accuracy** (Section {sec:skill}, Figures {fig:specialise} and {fig:updates}, top). Models fine-tuned at one origin fall behind elsewhere, so a later update is worth less. Ten of 24 intervals lie below zero and none above.
3. **Memory** (Section {sec:memory}, Figures {fig:updates}, bottom, and {fig:training}). Optimism has its peak at the same origin, so an in-sample backtest hides more of the benefit.
4. **What helps** (Section {sec:alike}, Figure {fig:divided}). Treat every origin at which the model will be used alike in training, validation and backtests, and hold out the outcomes.

### First set of notes

| Point | What was done |
| --- | --- |
| New thesis and new order of the argument | Abstract, introduction, contributions, conclusion and the order of Sections {sec:search} to {sec:alike} |
| The default search belongs in the main text and in Figure 1 | Section {sec:search} and Figure {fig:library}, which shows the two spacings, the validation at two sets of origins, and the errors at midnight and noon |
| "Who is exposed", and what is not claimed | A paragraph in the introduction with three cases: a default search, training for a daily deadline, and replaying a model on its own training dates. It ends with the sentence that the experiments show existence under defaults and size under controlled training, and not how common this is. |
| Audit off page 1 | The introduction keeps one number (nine of 15 libraries can score training dates). The discussion uses the audit for one finding: 11 of 30 studies and 12 of 16 tutorials do not state their training origins. |
| One line on the defaults | Section {sec:discussion}: 12 of 15 libraries protect by default, and the default search of one of them undoes this. |
| Call the library example an existence proof | In Section {sec:search} and in the limitations. "30 of its 36 models" carries "as we read from its code". |
| Lead with the ten intervals and the large losses, drop "17 of 24" | Done, also in the appendix |
| Alternation is a control and no new method | Said in Section {sec:alike} |
| Pretraining stays an open question | One clause in the limitations and Appendix {app:context} |

### Second set of notes

| Point | What was done |
| --- | --- |
| Cut: reversals, variance split, per-site rule, gradient estimator, the sentence about the audit on page 1 | All gone from the main text. The variance split is gone from the appendix too. The others stay there in full, the per-site rule for both datasets, and the null result of the audit in plain words (Appendix {app:audit}). |
| One table of plans and outcomes | Tables {tab:plans} and {tab:unplanned}. Of 28 predictions, 21 held, three held in part and four failed. The [plans](replication/plans/README.md) are now part of the replication package. |
| Metric switch and failed prediction in one sentence | Last sentence on plans in Section {sec:experiments} |
| Dependence and unadjusted intervals once | "Scoring and uncertainty" in Section {sec:experiments} |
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

- **Accuracy at every origin** (Figure {fig:specialise}, Table {tab:skill}, `replication/practice/skill_curves.py`). Over 17 origins, the excess error on later dates and the share of optimism left have a correlation of −0.83 to −0.98. This was not planned. It uses the stored losses of the main experiment and agrees with the separately stored summaries.
- **A failed expectation that earlier versions did not report.** The plan for Chronos-2 expected that accuracy gained on later dates would carry over to midnight better than optimism. This held in SENSE and failed in Portugal (Table {tab:plans}).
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
- **More default searches.** The library example has one network and one dataset. Searches with other networks and other hourly data would show whether it is a pattern. This needs processor time, which the user has paused.
- The 960 fits with sampled windows and later-origin-only training on the eight datasets have not been run.

The sections below record earlier rounds. Their section, table and figure numbers are those of the version installed at 18:14 UTC on 23 December or of earlier ones.

