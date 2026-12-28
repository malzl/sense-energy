# Fine-Tuning at One Forecast Origin Biases In-Sample Backtests Toward That Origin

## ICML 2027 review draft of 22 December 2026 (night)

[Anonymised paper](main.pdf) · [Overleaf](overleaf.zip) · [Replication](replication.zip) · [Interactive comparisons](forecast_updates.html) · [Evidence](CLAIMS.md)

The main text has [[MAINPAGES]] pages (the limit is eight), followed by declarations, references and eleven appendices, [[PAGES]] pages in all. Nothing has been committed. The version before this revision is in `../icml_forecast_audit_archive/before_regime_revision_20261222/`.

## Revision of 22 December (night), after the second review

The review (weak accept, borderline) said that the effect was measured in a regime of our own making, that nobody was shown to make the mistake, and that the paper lacked an explanation. Each request and what came of it:

| Request | What was done | What it shows |
| --- | --- | --- |
| Realistic training: every day at 16:30, library budgets | Study A: 160 fits of Chronos-Bolt Tiny with AutoGluon's default budget on all days (Appendix {app:default}) | The gap is about 1.4 points, not 9. It reverses after training at midnight and vanishes with random origins or sampled windows. |
| How the gap scales with dates, passes and model size | Studies B to D: 1 to 16 passes over all days, a quarter and a sixteenth, four sizes of Chronos-Bolt (Figure {fig:passes}, Tables {tab:passes} and {tab:size}) | [[B]] |
| Models that train at one origin by design | LightGBM with rows built at 16:30 (Table {tab:trees}) | [[TREES]] |
| Theory that predicts the gap | Closed form for ridge regression at a second input (Section {sec:ridge}, Appendix {app:ridge}); first-order version for networks (Section {sec:gradient}) | Matches cross-fitting at 17 origins. The identity itself is known (Zhang and Zhang 2022) and cited as such. |
| A diagnostic without held-out fits | Dip of the in-sample error at the training origin (Table {tab:dip}); gap estimated from gradients (Appendix {app:gradients}) | [[GRADIENTS]] |
| A second axis, and pretraining contamination | Context length (Table {tab:context}); small model trained from random weights | [[CONTEXT]] |
| Patch alignment, positions at the main learning rate | Appendix {app:patches}, Table {tab:layout} | Chronos-2 regains 80% of its optimism one whole patch away, against 47% at half a patch. Fixed positions keep more than 90% in models trained from scratch and 60 to 76% in Chronos-Bolt Tiny. |
| Prevalence | Audit of 30 studies, 16 tutorials and 15 libraries (Appendix {app:audit}) | No published case. Four libraries can space training windows a day apart, nine can score a model on its training dates. |
| Confirmation fixed in advance on new data and a new model | TimesFM 2.5 on Madrid traffic and load in 11 zones (Appendix {app:confirm}), plan in `replication/practice/CONFIRM.md` | [[CONFIRM]] |
| Claim reversals only where both intervals exclude zero; count independent units; intervals for site selection | Sections {sec:domains} and {sec:transfer}, Appendices {app:choicesites} and {app:crossmodels} | One such reversal (T0 gamma in Portugal). Ten model and dataset combinations instead of 28 comparisons, median gap 4.3. Choosing sites by held-out losses is no better than updating everywhere. |

**Against the paper's own case.** The headline of 9.0 points belongs to many passes over few dates. At a library's default budget the bias is about a seventh of that, and AutoGluon's default for Chronos-2 (low-rank adaptation) left 0.3 to 0.4 points. We found no published study with the error, so the text calls the result a warning and not a correction.

**Cut.** The figure on growth and later dates (its first panel moved into Figure {fig:passes}), the comparison of retained optimism against captured benefit in the main text, and the count of 28 comparisons.

**Open.**
- *The authors have to confirm the sentence in the AI disclosure that they reviewed the derivations, code and results.* It now covers a new derivation, new studies and an audit coded by an AI agent.
- The review of 22 December (evening) recommended that the authors write the introduction and discussion in their own words. That still holds.
- *Sampled windows and later-origin-only training on the eight datasets (960 fits) have not been run.* The code is ready (`code/scripts/icml_comparison/domains/arms.py`), and the estimate is about five hours on one free card.
- The audit has one coder. A second, human coding of the 30 studies would make its counts citable without the caveat.

