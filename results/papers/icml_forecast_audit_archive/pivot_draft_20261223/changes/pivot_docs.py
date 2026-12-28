"""Write the guides of this version from those of the last one (draft3/docs) and the installed status file."""
from pathlib import Path
S = Path("/tmp/claude-1018/s/533246995823/scratchpad")
P = Path("/home/malzn/sense-energy/results/papers/icml_forecast_audit")
A = Path("/home/malzn/sense-energy/results/papers/icml_forecast_audit_archive")
OLD, NEW = S / "draft3/docs", S / "draft4/docs"


def change(name, pairs):
    t = (OLD / name).read_text()
    for a, b in pairs:
        assert t.count(a) == 1, (name, t.count(a), a[:100])
        t = t.replace(a, b)
    (NEW / name).write_text(t)


# ---------------------------------------------------------------- package README
t = (OLD / "README.md.in").read_text()
first = t[t.index("A backtest on training dates favours"):t.index("## Build the paper from the supplied data")]
rows = t[t.index("| Figure {fig:design} |"):t.index("| Bias in every table, Table {tab:reversals} |")]
change("README.md.in", [
    (first, """This package reproduces the results of *In-Sample Backtests Can Hide the Value of Waiting: Optimism Depends on the Input*. The paper shows that forecasting models specialise to their training origin, the time from which they learned to forecast, and that default tools do not show what this costs. The package covers

- the default search of a forecasting library, which chose a single training origin per day, and the cost of that choice,
- the accuracy and the optimism (held-out minus in-sample loss) of fine-tuned models at every forecast origin,
- the bias of an in-sample backtest, which is the optimism of the early forecast minus that of the update, in per cent of the held-out loss of the early forecast,
- three foundation models on eight datasets and a confirmation with a fourth model on two more,
- an audit of studies, tutorials and libraries.

Aggregate results are supplied for every dataset and code for the public ones. The SENSE observations, individual losses and trained weights remain private. The [analysis plans](plans/README.md) are included as they were written, and Tables {tab:plans} and {tab:unplanned} of the paper compare them with the results.

"""),
    (rows, """| Figure {fig:library}, Table {tab:example} | Default search of an unmodified library, how it validates and what its choice costs (separate environment, no GPU) | [Practice study](practice/README.md) |
| Figure {fig:specialise}, Table {tab:skill} | Accuracy on later dates and optimism at every forecast origin | `practice/skill_curves.py`, `practice/saved_curves.py`, `practice/tables/skill_curves_*.csv` |
| Figures {fig:training}, {fig:transfer} and {fig:confirm}, Tables {tab:terms}, {tab:layout}, {tab:passes} to {tab:crossed}, {tab:context} and {tab:dip} | Passes, archive size and default budgets, Proposition 1, optimism at a second input, boosted trees, confirmation, context length, checks without held-out dates | [Practice study](practice/README.md) |
| Tables {tab:plans} and {tab:unplanned} | Predictions and what became of them | [Plans](plans/README.md), `practice/PROTOCOL.md`, `practice/CONFIRM.md` |
"""),
    ("| Figure {fig:passes}b, Table {tab:factors} | Both factors of the bias in 40 comparisons | `bias.py` (`compared`), `practice/tables.py` |",
     "| Figure {fig:factors}, Table {tab:factors} | Both factors of the bias in 40 comparisons | `bias.py` (`compared`), `practice/figures.py`, `practice/tables.py` |"),
    ("| Figures {fig:domains} and {fig:laterdomains}, Tables {tab:windows}, {tab:domainbenefits} and {tab:domainlater} | Backtests on eight datasets and accuracy on later dates |",
     "| Figures {fig:updates} and {fig:laterdomains}, Tables {tab:windows}, {tab:domainbenefits} and {tab:domainlater} | Benefit of updating, bias of the backtests and accuracy on later dates for eight datasets |"),
    ("| Figure {fig:exposure}, Table {tab:epochs} | Bias split by the training origin of each date or target |",
     "| Figures {fig:divided} and {fig:halves}, Table {tab:epochs} | Bias split by the training origin of each date or target |"),
    ("| Tables {tab:full} to {tab:var} | Chronos-Bolt Tiny by training method", "| Tables {tab:full} and {tab:distance} to {tab:var} | Chronos-Bolt Tiny by training method"),
    ("The package includes earlier analyses and tests for continuity. The table above identifies the analyses in the current manuscript. The numbers in earlier technical notes refer to older drafts.",
     "The package also holds earlier experiments that are not part of the paper, with their tests and notes. The table above lists what the paper uses. Numbers of figures and tables in the older notes (`README_*.md`, `practice/PROTOCOL.md`) refer to older drafts."),
    ("For the eight datasets in Sections {sec:domains} and {sec:origins} and Appendix {app:domains}", "For the eight datasets in Sections {sec:skill}, {sec:domains} and {sec:alike} and Appendix {app:domains}"),
])

# ---------------------------------------------------------------- practice README
change("practice_README.md.in", [
    ("# Training budgets, input similarity and checks\n\nThese scripts cover how the bias of an in-sample backtest changes with",
     "# Default search, training budgets, input similarity and checks\n\nThese scripts cover the default search of a forecasting library, accuracy and optimism by forecast origin, how the bias of an in-sample backtest changes with"),
    ("# figures {fig:transfer}, {fig:passes}, {fig:confirm} and {fig:shares} and those of Appendix {app:gradients}",
     "# figures {fig:library}, {fig:specialise}, {fig:training}, {fig:transfer}, {fig:confirm}, {fig:shares} and {fig:factors} and those of Appendix {app:gradients}"),
    ("| Figure {fig:transfer}, Table {tab:layout}, Appendix {app:ridge} |",
     """| Figure {fig:library}, Appendix {app:example}, Table {tab:example} | `library_example.py`, `library_report.py` | `library.csv`, `library_searches.csv`, `library_validation.csv` |
| Figure {fig:specialise}, Table {tab:skill} | `skill_curves.py`, `saved_curves.py` | `skill_curves_*.csv`, `saved_curves_*.csv` |
| Figure {fig:transfer}, Table {tab:layout}, Appendix {app:ridge} |"""),
    ("| Appendix {app:example}, Table {tab:example} | `library_example.py`, `library_report.py` | `library.csv`, `library_searches.csv`, `library_validation.csv` |\n", ""),
    ("| Bias in all tables, Figure {fig:passes}, Table {tab:reversals} |", "| Bias in all tables, Figure {fig:factors}, Table {tab:reversals} |"),
    ("| Tables {tab:passes}, {tab:default} and {tab:size} | `fits.py`", "| Figure {fig:training}, Tables {tab:passes}, {tab:default} and {tab:size} | `fits.py`"),
    ("The columns `min_run` and `max_run` give the range over the repetitions.",
     "The columns `min_run` and `max_run` give the range over the repetitions. In `skill_curves_*.csv`, `at` is the forecast origin in half hours after 16:30 (−1 is 16:00 and 15 is midnight), `excess_later` and `excess_held` the CRPS above that of the model trained at random origins, in per cent, on later and on held-out dates, `gain_later` the reduction relative to the weights before fine-tuning, and `link` the correlation over the 17 origins between the excess and the share of optimism left."),
    ("`saved_curves.py` and `site_rules.py` use the fits of the main experiment", "`saved_curves.py`, `skill_curves.py` and `site_rules.py` use the fits of the main experiment"),
])

# ---------------------------------------------------------------- eight datasets
change("domains_README.md.in", [
    ("Figures {fig:domains} and {fig:laterdomains} and Tables {tab:windows}, {tab:domainbenefits} and {tab:domainlater} use the supplied aggregate results. Table {tab:epochs} gives the bias after each number of passes. Figure {fig:exposure}b and Table {tab:epochs} use the same fits, split by the origin at which each target was trained first.",
     "Figures {fig:updates} and {fig:laterdomains} and Tables {tab:windows}, {tab:domainbenefits} and {tab:domainlater} use the supplied aggregate results. Table {tab:epochs} gives the bias after each number of passes. Figure {fig:halves} and Table {tab:epochs} use the same fits, split by the origin at which each target was trained first."),
    ("The second rebuilds Figures {fig:domains} and {fig:laterdomains} and checks", "The second rebuilds Figures {fig:updates} and {fig:laterdomains} and checks"),
    ("`python -B origin_split.py` rebuilds Figure {fig:exposure} and, with `--tables`, prints Table {tab:epochs}, and `python -B practice/figures.py passes` rebuilds Figure {fig:passes}.",
     "`python -B origin_split.py` rebuilds Figures {fig:divided} and {fig:halves} and, with `--tables`, prints Table {tab:epochs}, and `python -B practice/figures.py training` rebuilds Figure {fig:training}."),
])
(NEW / "issue_times_README.md.in").write_text((OLD / "issue_times_README.md.in").read_text())

# ---------------------------------------------------------------- claims
old = (OLD / "CLAIMS.md.in").read_text().split("\n")
row = {k: next(r for r in old if r.startswith("| " + k)) for k in (
    "**Proposition 1.**", "**One fit is enough", "Optimism of fine-tuned networks peaks", "**Main experiment.**", "The layout of the input", "**Passes, not dates.**",
    "**Summed learning rate.**", "**Size within a family.**", "**The model sets much of the size.**", "**Default budget on all days.**", "After training at the earlier origin, the bias was positive",
    "**Decisions.**", "**Confirmation.**", "The held-out benefit was closer", "**Dividing the dates", "**What is left after equal training", "**A second kind of input.**", "**Pretraining: open.**",
    "**No substitute for held-out dates.**", "Choosing sites by held-out losses", "The same identity describes", "The Chronos-Bolt Tiny weights predate", "For hourly air temperature", "Under prolonged training")}


def moved(key, *pairs):
    r = row[key]
    for a, b in pairs:
        assert r.count(a) == 1, (key, r.count(a), a)
        r = r.replace(a, b)
    return r


head = """# Evidence for the main claims

Terms follow the paper of 23 December 2026. A *training origin* is a time from which a model learned to forecast. *Optimism* at a forecast origin is the held-out loss minus the in-sample loss. The *bias* of an in-sample backtest is the optimism of the early forecast minus that of the update, in per cent of the held-out loss of the early forecast. A positive bias counts against the update. Earlier versions reported the *gap*, the held-out benefit minus the in-sample benefit in percentage points. The electricity experiment (Appendix {app:half}) and the eight-dataset study (Appendix {app:domains}) each use four repetitions, and the main 95% intervals also resample repetitions. Table and figure numbers refer to the current PDF. The rows follow the order of the paper. Claims marked *planned* were written down before the fits, in [these plans](replication/plans/README.md). Tables {tab:plans} and {tab:unplanned} of the paper list every prediction with its outcome, and every experiment without one.
"""
table = [
    "| Finding | Manuscript | Reproduction files |", "| --- | --- | --- |",
    "| **A default search can settle on one training origin.** The search of NeuralForecast 3.4.1 for its NHITS network chose training windows a day apart in ten of ten runs on hourly load. It scores every configuration only at its own training origins, where hourly windows looked 10 to 28% worse. Scored at every hour of the same validation days, hourly windows were 26 to 48% better for all ten configurations. Scored at midnight alone, daily windows won for nine. (*planned*: hourly windows win at common origins. It held at every hour and failed at midnight alone. How often the search would pick daily windows was left open.) An existence proof with one network and one dataset. | §{sec:search}, Figure {fig:library}a,b, Appendix {app:example} | [Searches](replication/practice/tables/library_searches.csv), [common scoring](replication/practice/tables/library_validation.csv), [runs](replication/practice/library_example.py), [tests](replication/practice/test_library_example.py) |",
    "| **What this choice costs.** On held-out days hourly windows lowered the error by 38% at noon (27 to 47) and by 6% at midnight (0.9 to 10.6). With daily windows the noon update brought nothing (11.6 and 12.0% of the mean load), and the in-sample errors were 6.1 and 12.0%, a bias of 48% (30 to 64) against 3.0% (1.2 to 5.5) with hourly windows. (*planned*: the bias is positive with daily windows and less than half as large with hourly ones. The comparison of the held-out errors between the two spacings was not planned.) | §{sec:search}, §{sec:lost}, Figure {fig:library}c, Table {tab:example} | [Estimates](replication/practice/tables/library.csv), [report](replication/practice/library_report.py), [tests](replication/practice/test_library_example.py) |",
    "| **Accuracy fades away from the training origin.** Compared with training at random origins, Chronos-Bolt Tiny trained at 16:30 had a CRPS on later dates that was 4.6% (SENSE) and 3.4% (Portugal) higher at midnight, and trained at midnight one that was 5.6 and 4.3% higher at 16:30. Chronos-2 fell behind by 1.6 to 2.8% in the middle of the evening and made up half or more of this toward the far end. The excess and the share of optimism left have a correlation of −0.83 to −0.98 over the 17 origins in the eight cases. Only one of the eight models was clearly better than the reference at its own origin. (not planned, from stored losses) | §{sec:skill}, §{sec:transfer}, Figure {fig:specialise}, Table {tab:skill} | [Curves](replication/practice/tables/skill_curves_sense_bolt.csv), [calculation](replication/practice/skill_curves.py), [tests](replication/practice/test_skill_curves.py) |",
    "| **Fine-tuning at the earlier origin reduces the benefit of a later update.** Chronos-Bolt Tiny trained at 16:30: 3.2 and 1.2% on later dates against almost 8% before fine-tuning, and 0.2 and −2.4% with the default budget on all days. Across three models and eight datasets, ten of the 24 intervals for the change lie below zero and none above. The largest losses are 18.9 to 6.9% for traffic speeds and 6.5 to −3.9% for retail transactions, both with Chronos-Bolt Tiny. | §{sec:skill}, Figure {fig:updates} (top), Tables {tab:policy}, {tab:default} and {tab:domainlater} | [Joint estimates](replication/tables/issue_values.csv), [eight datasets](replication/domains/tables/estimates.csv) (`change_in_benefit`), [default budget](replication/practice/tables/later_default.csv) |",
    "| **Longer training at one origin widens the gap.** From the first to the 16th pass over all days of a year, the held-out error at 16:30 fell by 5 and 6% and the error at midnight rose by 15.0 and 10.7%. The mean over both origins was lowest after two passes. | §{sec:skill}, Figure {fig:training}a, Table {tab:passes} | [Estimates](replication/practice/tables/studies_passes.csv), [fits](replication/practice/fits.py) |",
    moved("**Proposition 1.**"),
    moved("**One fit is enough"),
    "| **The two factors of the bias.** By definition, bias = optimism acquired at the training origin (in per cent of the held-out loss) × share of it lost at the other origin. Over 40 comparisons the first ranges from 1 to 68% and the second from 23 to almost 100%. | §{sec:trainrecords}, Figure {fig:factors}, Table {tab:factors} | [All comparisons](replication/practice/tables/factors.csv), [calculation](replication/practice/factors.py), [tests](replication/practice/test_factors.py) |",
    moved("Optimism of fine-tuned networks peaks", ("One reading removes 14 to 20%. Away from the peak it falls to 38 to 47%", "Away from the peak it falls to 38 to 47%"), ("§{sec:transfer}, §{sec:lost}, Figure {fig:transfer}, Table {tab:distance}", "§{sec:transfer}, Figures {fig:specialise} (bottom) and {fig:transfer}, Table {tab:distance}")),
    moved("**Main experiment.**", ("| §{sec:transfer}, Tables", "| §{sec:domains}, Tables")),
    moved("After training at the earlier origin, the bias was positive", ("Figure {fig:domains}", "Figure {fig:updates} (bottom)")),
    moved("**Confirmation.**"),
    moved("**The model sets much of the size.**", ("| §{sec:domains}, Table {tab:crossed}", "| Appendix {app:crossed}, Table {tab:crossed}")),
    moved("**Passes, not dates.**"),
    moved("**Summed learning rate.**", ("Figure {fig:passes}a", "Figure {fig:training}b")),
    moved("**Size within a family.**", ("| §{sec:passes}, Table {tab:size}", "| Appendix {app:size}, Table {tab:size}")),
    moved("**Default budget on all days.**", ("| §{sec:passes}, Table {tab:default}", "| §{sec:passes}, Figure {fig:training}c, Table {tab:default}")),
    "| **The bias needs neither gradient descent nor pretraining.** LightGBM trained on rows built at 16:30 had a bias of 2.1 and 1.9% with the library default and 15.0 and 16.3% with a larger model. After training at midnight it was −8.4 and −13.1%, and with rows from both origins 4.3 and 2.1%. The network of the library example started from random weights. (*planned* for the larger model at 16:30, held) | §{sec:lost}, Table {tab:trees} | [Estimates](replication/practice/tables/studies_trees.csv), [fits](replication/practice/trees.py) |",
    moved("**A second kind of input.**", ("| §{sec:origins}, Table {tab:context}", "| §{sec:lost}, Appendix {app:context}, Table {tab:context}")),
    moved("The layout of the input"),
    moved("**Dividing the dates", ("§{sec:origins}, Figures {fig:exposure}a and {fig:shares}", "§{sec:alike}, Figures {fig:divided} and {fig:shares}")),
    "| **Alternating the origin of every target corrects both effects.** On later dates it lowered the CRPS of the update in 22 of 24 cases (median 2.7%, up to 14.0%). The early forecast changed by at most 1.2%, except for one case in which it improved by 5.4%. The median absolute bias fell from 9.3 to 1.2%. Nine of 24 intervals still exclude zero, all on the side of the early forecast, and COVID-19 cases kept the most, 3.6 to 12.3%. In-sample and held-out backtests preferred the same forecast in all 24 cases, against 11 of 24 after training at the earlier origin. With random origins 1.0 to 2.2% was left on the electricity datasets, 6.0 of 17.1% on hourly temperature and 13.2 of 60.0% on load. A control and not a new method. | §{sec:alike}, Figures {fig:updates} and {fig:laterdomains}, Tables {tab:domainbenefits}, {tab:epochs} and {tab:domainlater} | [Eight datasets](replication/domains/tables/estimates.csv), [targets by first origin](replication/practice/tables/bias_targets.csv), [weighting](replication/practice/tables/bias_weighting.csv) |",
    moved("**What is left after equal training", ("| §{sec:origins}, Appendix {app:gradients}", "| §{sec:alike}, Appendix {app:gradients}, Table {tab:sizeterm}")),
    moved("**Decisions.**", ("| §{sec:domains}, Appendix {app:reversals}, Table {tab:reversals}", "| Appendix {app:reversals}, Table {tab:reversals}")),
    moved("The held-out benefit was closer", ("| §{sec:domains}, Table {tab:domainlater}", "| Appendix {app:laterdomains}, Table {tab:domainlater}")),
    "| **Training origins are often not stated.** The text of 11 of 30 studies and of 12 of 16 tutorials does not say where the training windows start or how far apart they are. No item compares forecast origins for the same target, so the sample cannot show how often such a comparison is biased. Coded once by an AI agent. The [check sheet](audit_check/audit_check.pdf) for a person covers all 73 claims behind these counts and has not been filled in. | §{sec:discussion}, Appendix {app:audit}, Table {tab:audit} | [Studies](replication/practice/audit/papers.csv), [tutorials](replication/practice/audit/tutorials.csv) |",
    "| **Libraries.** Twelve of 15 train on random or on all origins by default, four let the user space the training windows, and nine can score a model on its training dates, none with a warning about the training origin. The searches of 30 of 36 models in NeuralForecast offer the forecast horizon as one of two spacings. Read from the source code, and run only for NHITS. | §1, §{sec:discussion}, Appendix {app:libraries}, Table {tab:libraries} | [Libraries](replication/practice/audit/libraries.csv) |",
    moved("**No substitute for held-out dates.**", ("| §6, Appendix {app:checks}", "| §{sec:discussion}, Appendix {app:checks}"), ("but part of the dip is skill", "but part of the dip is accuracy")),
    moved("**Pretraining: open.**", ("| §6, Appendix {app:context}", "| §{sec:discussion}, Appendix {app:context}")),
    moved("Choosing sites by held-out losses", ("| §{sec:transfer}, Appendix {app:choicesites}", "| Appendix {app:choicesites}")),
    moved("The same identity describes"), moved("The Chronos-Bolt Tiny weights predate"), moved("For hourly air temperature"),
    moved("Under prolonged training", ("| §6, Figure {fig:times}", "| Appendix {app:four}, Figure {fig:times}")),
]
tail = "\n".join(old[37:])
assert tail.startswith("For reproducibility use the [current instructions]"), tail[:80]
(NEW / "CLAIMS.md.in").write_text(head + "\n" + "\n".join(table) + "\n\n" + tail)

# ---------------------------------------------------------------- status
was = (A / "before_pivot_20261223/STATUS.md").read_text()
i = was.index("## Revision of 23 December, after the fifth round")
top = (S / "status_top.md").read_text()
(NEW / "STATUS.md.in").write_text(top + was[i:])
print("guides written")
