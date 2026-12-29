# Sources of the version installed on 29 December 2026

The paper after three requests of 29 December: the size of an update in units a reader can place (study Q), the training mix without bias (study R), and a main text of seven pages instead of eight. Built from `draft4/` with the scripts beside it: `check4.sh` (54 text tests), `final_build4.sh` (170 tests, then `install`), `save_draft4.sh`. The scripts use a scratch folder; set `S` in each to a copy of this folder to run them again.

`draft4/` is the version installed at 13:04 UTC, which adds three changes after an outside review to the version of 12:13 UTC (that one is in `../before_removal_20261229/`): Proposition 2 with Table 8 in Appendix D.4 (the mix without bias when single dates are removed, by part of the day), the corrected sentence on the mix in Section 4.2, and a "What is left" that reports the gap between the two percentage benefits beside the bias. Script `code/scripts/icml_comparison/practice/ridge_mix.py`, study S of the protocol, check of the review in `../review_20261229/`. 54 text tests, 170 in the full build. `draft4_eight_pages/` holds the text of the state an hour earlier (`main.tex`, `supplements.tex`, `references.bib` and the matching `test_paper.py`; every other file is as in `draft4/`), with the same additions on eight pages of main text: it still has the list of contributions, the longer related work, Figures 3 and 4 in the main text and the longer Sections 4.5, 6 and 7. The version before this revision is in `../before_focus_20261229/`, its sources in `../studies_O_P_draft_20261228/`.

## What changed against the version of 28 December

- **Figure 1** has a third panel: the benefit of the midnight update for each half hour of the target day, in-sample, held out and on later dates, with 95% bands (`replication/visuals.py`, table `practice/tables/worth_steps.csv`).
- **Abstract and introduction** give the size of the update at the hospital sites (a quarter of the error in the first six hours of the next day) and a scale for percentages (the distance between the first and the tenth entry of two public leaderboards).
- **Section 4.2** has a paragraph on the training mix without bias, Appendix D.4 the derivation and the checks, "What is left" in Section 5 two sentences.
- **Appendix E.7** is new (time of day, large misses, energy, leaderboards), with Table 19.
- **Table 2** lists 53 predictions (38 held, ten in part, five failed), ten of them new.
- **Main text of seven pages.** The list of contributions became two sentences of the introduction, related work two paragraphs. Figures on training budgets and on divided dates moved to Appendices F.2 and H.2. Sentences that left the main text and were not in an appendix were added to Appendices D.1, E.3 and C.

## New scripts and tables

| Script | Table | Runs on |
| --- | --- | --- |
| `code/scripts/icml_comparison/keep/worth.py` | `keep/tables/worth_blocks.csv`, `worth_steps.csv`, `worth_misses.csv` | the kept forecasts of the main experiment (local, by site), about ten minutes on four cores |
| `code/scripts/icml_comparison/practice/ridge_root.py` | `practice/tables/ridge_root.csv` | the ridge regressions for 21 weights on 16:30, four minutes on four cores |
| `code/scripts/icml_comparison/practice/leaderboards.py` | `practice/tables/leaderboards_20261229.csv` | the public results of fev-bench (github.com/autogluon/fev, commit of 28 December) and GIFT-Eval (Hugging Face space, commit of 29 December) |

Plans and outcomes: `code/scripts/icml_comparison/practice/PROTOCOL.md`, studies Q and R, with dated copies in `../protocol_snapshots/`.

## Open

- The abstract has about 200 words.
- No network was trained at both origins with the budget of the single-origin pairs, so the mix without bias is derived and checked for ridge regression only.
- The statement on leaderboards carries a date and should be computed again before submission.
