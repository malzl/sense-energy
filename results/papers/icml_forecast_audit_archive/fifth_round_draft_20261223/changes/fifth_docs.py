"""Guides after the fifth round: STATUS and CLAIMS templates of draft3. Runs on the templates of the 16:47 version (draft2)."""
from pathlib import Path

S = Path("/tmp/claude-1018/s/533246995823/scratchpad")
D = S / "draft3/docs"


def edit(name, pairs):
    s = (S / "draft2/docs" / name).read_text()
    for a, b in pairs:
        assert s.count(a) == 1, (name, s.count(a), a[:110])
        s = s.replace(a, b)
    (D / name).write_text(s)


status = (S / "draft2/docs/STATUS.md.in").read_text()
i = status.index("The main text has eight pages")
j = status.index("## Revision of 23 December, after the fourth round")
new = """The main text has eight pages (the limit is eight), followed by declarations, references and eleven appendices, PAGES pages in all. Nothing has been committed. The version before this revision (installed at 16:47 UTC on 23 December) is in `../icml_forecast_audit_archive/before_fifth_round_20261223/`.

## Revision of 23 December, after the fifth round (review of the third version)

The review recommends acceptance and asks for rewording only. No model was trained. Every point was first checked against the stored results. All of them were right.

| Point of the review | What was done |
| --- | --- |
| 1. The abstract hides that the default budgets were trained at one origin | The abstract now says "if training used a single forecast time". |
| 2. The abstract leaves out what holds with held-out evaluation | It now names the smaller real benefit of waiting (17 of 24 cases), the library search that selected such training, and the planned test. The introduction explains why held-out data did not prevent the choice of the search, and a fourth contribution covers the real benefit. Section {sec:real} adds that ten of the 24 intervals for the change lie below zero and none above. |
| 3. Equation {eq:bias} is an identity and no finding | The contributions give what it showed: 1 to 68% acquired, 23 to 100% of it lost. Section {sec:lost} says that the four fifths depend on which experiments were run. |
| 4. Causal wording for networks | "As the ridge result predicts" in Section {sec:origins} and "as the ridge result allows" in Section 6. Appendix {app:gradients} and Table {tab:sizeterm} say that the gradient estimates agree with what is left in three cases and are too imprecise in the other 23, and that the level of error is an untested alternative. |
| 5. Present the bias as a threshold | In the abstract, the introduction, Section {sec:trainrecords}, Section {sec:domains} and the caption of Figure {fig:domains}. |
| 6. The prediction on the length of the archive failed | Section {sec:experiments} and Appendix {app:passes} say so. Unrounded, the planned measure changed by factors of 2.20 and 2.02 after one pass and 2.19 in SENSE after two. By the bias, adopted later, they are 1.98, 1.80 and 1.93, which is borderline. The exact two in Table {tab:passes} comes from rounding. |
| 7. Less on the straight line | Gone from the main text and from Figure {fig:exposure}a. Section {sec:origins} opens with the two opposite signs (5.8 and −4.3%). Appendix {app:matched}, Figure {fig:shares} and Table {tab:shares} now show the two groups of dates, and one paragraph says that a nearly straight line is mostly arithmetic. |
| 8. The title covers one direction | Subtitle added: *Optimism Depends on the Input*. |
| (a) "Up to 13%" left after equal training | 14%, the largest value over every number of passes (T0 gamma, COVID-19 cases, 16 passes). A test now searches all comparisons with equal training. |
| (b) Chronos-2 at the higher rate | Both places give 0.21 times the optimism in SENSE and 0.29 in Portugal. |
| (c) Three of the 19 reversals repeat others | Each comparison now counts once. Besides the seven-zone subset, the count held 35 exact repeats, where several rules had chosen the same number of passes in every fold. Now 825 comparisons (872 before), 363 trained at the earlier origin (382), 189 with a clear held-out benefit (197), 44 of these with the in-sample backtest against it (47) and 16 clearly so (19). |
| (d) Daily windows win at midnight on the validation days, hourly ones in cross-fitting | Appendix {app:example} names the two differences. On the 28 validation days, by which the search had chosen each configuration with daily windows, hourly windows were only 1% better at midnight in cross-fitting, against 7% on all other days. The fits of the search also saw no later day. The split by period is new and was not planned. It uses the stored losses. |
| (e) Heading of Section {sec:passes} | *Optimism grows with training* |
| (f) Related work | Two paragraphs, on optimism and on leakage in backtests |

The review did not check the references, model releases and library versions. All 45 references were checked on 23 December (see below).

**Abstract.** 173 words in eight sentences. The version of 16:47 UTC had cut it from 281 to 153 words at the user's request. What the review asked to add accounts for the difference.

**Alternatives for the title.** Without the subtitle, the title is that of the last version. *In-Sample Backtests Misjudge Forecast Updates*. *In-Sample Backtests Favour Familiar Inputs*, which covers both directions and the context length. *In-Sample Backtests Undervalue Later Forecasts*. *Optimism Does Not Cancel Between Two Forecasts*.

**Still open.** The points at the end of the next section: a person for the [check sheet of the audit](audit_check/audit_check.pdf), the sentence on the authors' review in the AI disclosure, and a human reader who does not know the paper.

The sections below record earlier rounds with their numbers. Superseded since then are the 19 of 872 comparisons, the role of the straight line and the "up to 13%".

"""
status = status[:i] + new + status[j:]
for a, b in [("# In-Sample Backtests Can Hide the Value of Waiting\n", "# In-Sample Backtests Can Hide the Value of Waiting: Optimism Depends on the Input\n"),
             ("The largest ratios are 1.97 and 1.93, after one and two passes in SENSE.", "The largest ratios are 1.98 and 1.93, after one and two passes in SENSE.")]:
    assert status.count(a) == 1, a
    status = status.replace(a, b)
k = status.index("**Alternatives for the title.** *In-Sample Backtests Misjudge Forecast Updates*. *In-Sample Backtests Favour Familiar Inputs*. *In")
status = status[:k] + status[status.index("**Open.**", k):]
(D / "STATUS.md.in").write_text(status)

edit("CLAIMS.md.in", [
    ("| **The bias is a product.** Bias = optimism acquired at the training origin (in per cent of the held-out loss) × share of it lost at the other origin. Over 40 comparisons the first ranges from 1 to 68% and the second from 23 to almost 100%. The first accounts for 81% of the variance of the logarithm of the bias.",
     "| **Both factors vary, the first more.** By definition, bias = optimism acquired at the training origin (in per cent of the held-out loss) × share of it lost at the other origin. Over 40 comparisons the first ranges from 1 to 68% and the second from 23 to almost 100%. Among these 40, the first accounts for 81% of the variance of the logarithm of the bias, a figure that depends on which experiments were run."),
    ("(*planned*: B2 held. B1 failed for the gap and holds for the bias.)",
     "(*planned*: B2 held. B1, a change below a factor of two between a sixteenth and all of the days, failed by the planned measure, the gap, with 2.20 and 2.02 after one pass and 2.19 in SENSE after two. By the bias, adopted later, the factors are 1.98, 1.80 and 1.93, which is borderline.)"),
    ("and one of 1e-4 0.21 to 1.04 times.", "and one of 1e-4 0.21 to 1.04 times (Chronos-2 0.21 and 0.29)."),
    ("| **Decisions.** In 872 comparisons of two origins, the two backtests have opposite signs with both intervals away from zero in 19. All 19 reject a helpful update after training at the earlier origin. They come from eight pairs of model and dataset, all with electricity data. After such training the held-out benefit was clear in 197 of 382 comparisons, and the in-sample backtest favoured the early forecast in 47 of these.",
     "| **Decisions.** In 825 comparisons of two origins, each counted once, the two backtests have opposite signs with both intervals away from zero in 16. All 16 reject a helpful update after training at the earlier origin. They come from eight pairs of model and dataset, all with electricity data. After such training the held-out benefit was clear in 189 of 363 comparisons, and the in-sample backtest favoured the early forecast in 44 of these."),
    ("[rows](replication/practice/tables.py) (`reversals`)", "[rows](replication/practice/tables.py) (`distinct`, `reversals`)"),
    ("| **A straight line in the share of dates.** For five pretrained configurations the bias over all dates lies within 1.3 points of the line between the two single origins (0.5 on average). With 70% of the dates at 16:30, 54% of the bias is left (the line gives 51%). For two small models trained from random weights it sags up to 3.5 points below the line, because its divisor depends on the share. With one divisor the difference in optimism follows the line in all seven configurations (mean deviation 2 to 11% of the distance between the two ends, 8 of 140 intervals exclude zero). Dates trained at 16:30 have a positive bias and dates trained at midnight a negative one in all 140 combinations each. The difference of a group grows as the group shrinks (from 5.3 to 9.2% and from −3.5 to −7.2%), and over all dates the two changes nearly cancel. (not a blind test)",
     "| **Dividing the dates between two origins leaves both groups biased.** Dates trained at 16:30 have a positive bias and dates trained at midnight a negative one in all 140 combinations each (138 and 129 intervals exclude zero). At equal shares the medians of five pretrained configurations are 5.8 and −4.3%, and 1.3% over all dates. The bias of a group grows as the group shrinks (from 5.3 to 8.1% and from −3.4 to −6.8%). With 70% of the dates at 16:30, 54% of the bias over all dates is left (32 to 74). Over all dates the bias is a weighted average of the two groups, so that it lies near a straight line in the share is mostly arithmetic. (not a blind test)"),
    ("[Results](replication/practice/tables/shares_uci.csv), [calculation](replication/practice/shares.py), [tests](replication/practice/test_factors.py)",
     "[Results](replication/practice/tables/shares_uci.csv), [calculation](replication/practice/shares.py), [tests](replication/practice/test_paper.py) (`test_shares_of_dates`)"),
    ("| **What is left after equal training fits the norm term where it is largest.** In the three cases named in the plan,", "| **What is left after equal training agrees with the norm term where it is largest.** At most 14.2% was left (T0 gamma, COVID-19 cases, 16 passes). In the three cases named in the plan,"),
    ("Noticed afterwards: the share of optimism left follows", "The ridge result proves the norm term for ridge regression only. Noticed afterwards, as an untested alternative: the share of optimism left follows"),
    ("3.2 and 1.2% on later dates against almost 8% before, and none with the default budget on all days. | §{sec:real}, Tables {tab:policy} and {tab:default} | [Joint estimates](replication/tables/issue_values.csv),",
     "3.2 and 1.2% on later dates against almost 8% before, and none with the default budget on all days. Across three models and eight datasets it shrank in 17 of 24 cases. Ten of the 24 intervals for the change lie below zero and none above. | §{sec:real}, Tables {tab:policy}, {tab:default} and {tab:domainlater} | [Joint estimates](replication/tables/issue_values.csv), [eight datasets](replication/domains/tables/estimates.csv) (`change_in_benefit`),"),
    ("and scored at midnight alone for one.", "and scored at midnight alone for one. In cross-fitting over the whole year hourly windows are 6% better at midnight (0.9 to 10.6), but only 1% on the validation days and 7% on the others (not planned)."),
])
print("written")
