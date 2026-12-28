"""Bring the guides (status, claims, package notes) in line with the revision. Starts from the installed templates."""
import re
import shutil
import sys
from pathlib import Path

S = Path("/tmp/claude-1018/s/533246995823/scratchpad")
sys.path.insert(0, str(S))
D = S / "draft2/docs"
for f in ("CLAIMS", "README", "STATUS", "domains_README", "issue_times_README", "practice_README"):
    shutil.copy(S / f"draft/docs/{f}.md.in", D / f"{f}.md.in")
size = (S / "size_docs.txt").read_text().split("\n===\n") if (S / "size_docs.txt").exists() else ["[[SIZE STATUS]]", "[[SIZE CLAIM]]"]
TITLE = "In-Sample Backtests Can Hide the Value of Waiting"


def load(name):
    return (D / name).read_text()


def swap(s, a, b, n=1):
    assert s.count(a) == n, (s.count(a), a[:90])
    return s.replace(a, b)


# ---------------------------------------------------------------- status
s = load("STATUS.md.in")
s = swap(s, "# Fine-Tuning at One Forecast Origin Biases In-Sample Backtests Toward That Origin\n", f"# {TITLE}\n")
i, j = s.index("The main text has eight pages (the limit is eight)"), s.index("## Revision of 23 December, after the third review")
s = s[:i] + f"""The main text has eight pages (the limit is eight), followed by declarations, references and eleven appendices, PAGES pages in all. Nothing has been committed. The version before this revision is in `../icml_forecast_audit_archive/before_factors_revision_20261223/`.

## Title and abstract, evening of 23 December

At the user's request the paper has a new title and a short abstract. The title says in plain words what Figure {{fig:design}} shows. The abstract went from 281 to 153 words. The formatting instructions of ICML 2025, the latest I found, ask for roughly 4 to 6 sentences. It now has seven. Left out are the planned test (26 and 60% after eight passes, 8 and 15% after one, Section {{sec:domains}}), the search of the library (Section 1 and Appendix {{app:example}}), the two terms of the proposition (Section {{sec:ridge}}) and the number of series behind the default budgets (Section {{sec:passes}}). The rows below that speak of the abstract describe the longer version. No result changed. The version before is in `../icml_forecast_audit_archive/before_title_20261223/`.

## Revision of 23 December, after the fourth round (two reviews)

One review had read every draft and asked for a single further test. The other recommended acceptance and named seven concerns about the framing, the metric and the reach of the network argument. No model was trained for this round except short replays of saved fits.

| Request | What was done | What it shows |
| --- | --- | --- |
| Test the proposition on the networks: bias against the share of dates at each origin | Study I, `shares.py`: seven configurations, seven shares, one budget for all shares in a fold (Figure {{fig:shares}}, Table {{tab:shares}}, Figure {{fig:exposure}}a, one paragraph in Section {{sec:origins}}) | For the five pretrained configurations the bias lies on the straight line to within 1.3 points (0.5 on average, 2 of 50 intervals exclude zero). With 70% of the dates at 16:30 about half of the bias is left (54%, range 32 to 74). For the two small models trained from random weights the bias sags up to 3.5 points below the line. The reason is its divisor, the held-out loss at 16:30, which is 61 to 87% higher without any date trained there. The difference in optimism itself, with one divisor for all shares, follows the line in all seven configurations (mean deviation 2 to 11% of the distance between the two ends). An early draft had already found the line on these fits, so this is not a blind test, and the appendix says so. |
| The gap in points has no upper bound | The *bias* is now the measure throughout: difference in optimism over the held-out loss of the early forecast (Equation {{eq:bias}}). Tables show it next to both benefits, and Appendix {{app:gap}} relates it to the gap. | The planned test reads 26 and 60% instead of 47 and 146 points, and the median over the 24 cases is 9.3% instead of 9.0 points. The in-sample backtest favours the update only if the held-out benefit exceeds the bias, which the gap could not say. Conclusions change in four places, listed below. |
| No organising principle; plot against the cumulative learning rate | The bias is exactly the optimism acquired at the training origin times the share of it that is lost at the other one. Sections {{sec:passes}} and {{sec:lost}} and Figure {{fig:passes}} follow the two factors. | The learning rate summed over passes describes changes of the schedule closely (a falling rate gives 0.94 to 1.13 times the optimism of a constant one) and tenfold changes of the rate only roughly (0.21 to 1.61 times). Different models do not share a curve: at the same sum Chronos-2 has three to five times the optimism of Chronos-Bolt Tiny. The first factor accounts for 81% of the variance of the logarithm of the bias over 40 comparisons (Table {{tab:factors}}). The sum leaves out the batch size. |
| The remaining bias under balanced training is attributed to the size term (now called norm term) without a test | Study L, `size_term.py`: the gradient analogue for all 24 alternating fits and the two fits with random origins (Appendix {{app:gradients}}) | {size[0]} |
| The theory for networks promises more than it shows | The abstract, the contributions and Section {{sec:gradient}} claim the direction and the dependence on training, not the size. The abstract names the conditions of the proposition. | |
| The section on checks offers no usable diagnostic | Cut to one paragraph in the discussion and presented as a negative result | |
| List every case in which the two backtests disagree with both intervals away from zero | Table {{tab:reversals}} and Appendix {{app:reversals}} | 19 of 872 comparisons. All of them reject a helpful update after training at the earlier origin. The opposite error could hardly occur in these comparisons, as Appendix {{app:reversals}} explains. The comparisons share data and models, so the count describes these experiments and estimates no rate. |
| The boosted trees are weak evidence of exposure | Section {{sec:passes}} and Appendix {{app:trees}} say that a forecaster who plans to update would add rows from midnight, and that the trees show the mechanism only | |
| The title no longer fits | New title, without fine-tuning | See the alternatives below. |
| The plan is dated by the authors only | Said in Section {{sec:experiments}} and Appendix {{app:confirm}} | |
| The library search compares losses at different sets of origins | Study M, `library_example.py validate`: the ten chosen configurations fitted with both spacings and scored on the same days | Scored at every hour, hourly windows win in ten of ten, although the search prefers daily ones in all ten. Scored at midnight alone, daily windows still win in nine of ten. So the search prefers them because it scores them only where they were trained. The paper reports both. |
| Smaller points | "Exactly" now has its conditions; the two closed forms for ridge regression are named (Proposition 1 and the removal formula) wherever they appear; the ratio for Chronos-Bolt Tiny is the same in the text and the appendix (8 to 43 times); the duplicate sentence on 9.6 and 10.2% is gone. | |

**What the change of measure did to earlier statements.**
- B1 (16 times as many dates change the result by less than a factor of two, up to four passes) failed for the gap and holds for the bias. The largest ratios are 1.97 and 1.93, after one and two passes in SENSE.
- Under the alternating schedule nine intervals now exclude zero instead of two, all on the side of the early forecast. The median is 1.2%.
- With random origins the main experiment keeps a small bias in SENSE (1.3%, 0.2 to 2.7). It was not distinguishable before.
- With sampled windows, the bias toward the full history (0.7 and 0.6%) now just includes zero in both datasets.

**Cold read.** An AI agent that knew no earlier version read this draft and made 25 points. All were checked against the tables. It found the equations, the proof and nearly every number correct. These points changed the paper:

| Point | Change |
| --- | --- |
| The reason given for the straight line was wrong. The draft said that the size term stays fixed while the distance term scales with the share. In the ridge regressions both terms change with the share. | Section {{sec:ridge}} and Appendix {{app:matched}} derive the line from the bias of the two groups of dates, which would have to be constant. They are not: each grows as its group shrinks, for ridge regressions and networks alike, and over all dates the two changes nearly cancel. The line is therefore an empirical result. |
| Abstract and contributions did not say that the bias belongs to models trained at one origin | Said in both places, also for the default budgets |
| The count of reversals looked like a property of all data | The 19 cases come from eight pairs of model and dataset, all with electricity data. The counts cover every model trained at the earlier origin: 382 comparisons, 197 with a clear held-out benefit, 47 of these with the in-sample backtest against it, 19 clearly so (before: 330, 170, 40 and 19). |
| The default budgets changed no decision, which the text left out | Said in Section {{sec:passes}} with both benefits |
| "Validation does not limit the bias", "a single origin in between is not enough" and "each model follows one curve" said more than the data show | Limited to Chronos-Bolt Tiny, to training at 17:00 (at 20:00 the intervals include zero) and to changes of the schedule |
| The abstract gave only the 26 and 60% of the planned eight passes | It now also gives the bias after fewer passes (see the second read) |
| "Size term" reads like the size of a model | Now *norm term* |
| Figure {{fig:passes}} used shape and fill in two senses, and its 40 comparisons were not listed | Redrawn, with the comparisons in Table {{tab:factors}} |
| Fine-tuning can shrink the absolute benefit while the percentage rises (Chronos-2 in SENSE) | Said in Appendix {{app:gap}} |
| Terms used before their definition, compressed sentences, two meanings of the letters B, e and m | Rewritten |

**Second read.** After these changes another AI agent, again without knowledge of earlier versions, looked only for errors of reasoning and contradictions. It made 12 points. All were checked, and all led to a change:

| Point | Change |
| --- | --- |
| The straight line belongs to the difference in optimism, not to the bias, which divides by a loss that itself depends on the share. The paper blamed the sag of the two small models on the groups of dates. | Section {{sec:ridge}}, Section {{sec:origins}} and Appendix {{app:matched}} rewritten. `shares.py` now also reports the difference with one divisor. Figure {{fig:shares}} shows it, and Table {{tab:shares}} gives both. The measured deviations of the ridge regressions (7.2 and 19.8%) are stated beside the predicted ones. |
| "Any other change of input" contradicted Appendix {{app:layout}}, where added readings leave no bias in a linear model | "Other changes of input", with the exception named in Section {{sec:ridge}} and in Appendix {{app:context}} |
| "Training alike removes most of the bias" is a median, and the advice left out the exceptions | "Usually", with the count (more than half removed in 22 of 24 cases), up to 13% left, and 6.0 of 17.1% left for temperature with random origins, which the paper had not mentioned |
| The 16 and 15% held for validation at 16:00 alone, whereas the paper chooses by the mean over both origins | 8 and 15% after one pass, by the rule of the paper. The other rule is in Appendix {{app:confirm}}. |
| Section {{sec:experiments}} did not say that a planned prediction failed under the planned measure | Said there |
| The jump from 9 to 26 and 60% read like an effect of the data | "A fourth model" in the abstract and the contributions |
| "No case of the opposite error": it could hardly occur, and the 382 comparisons overlap | Sentence removed, reason given in Appendix {{app:reversals}}, overlap stated |
| The summed learning rate needs a fixed batch size and fails at a rate that damages the model | Both said in Section {{sec:passes}} |
| Adapters looked protective, and three medians looked inconsistent | Bias of adapters at the validated setting added (2.8 to 4.2%), medians named as such |
| The default budgets depend on the number of series | "A year of about 80 series" in the abstract |
| The right sign of the gradient estimate was no test, because all fits had been trained at the earlier origin | Removed from the discussion, said in Appendix {{app:gradients}} |
| "Every experiment with a fixed budget" was not true of Table {{tab:factors}} | Corrected, with the split of the variance when the missing 28 fits are added (82 and 18%) |

**Also new.** On the eight datasets, the two backtests preferred different forecasts in 13 of 24 cases after training at the earlier origin and in none after alternating (Section {{sec:origins}}).

**Alternatives for the title.** *In-Sample Backtests Misjudge Forecast Updates*. *In-Sample Backtests Favour Familiar Inputs*. *In-Sample Backtests Undervalue Later Forecasts*. *Optimism Does Not Cancel Between Two Forecasts*.

**Open.**
- *A person has to go through the [check sheet for the audit](audit_check/audit_check.pdf).* The introduction uses only its main count (no study or tutorial compares origins for the same target) and says that an AI agent coded the items. The review noted that 13 rows of Table {{tab:libraries}} still rest on one reading by an AI agent.
- *The authors have to confirm the sentence in the AI disclosure that they reviewed the derivations, code and results.*
- The first review has no further experiment to suggest and recommends a reader who comes to the paper cold. AI agents have done this twice (see above). A person who does not know the paper should still read it.
- The 960 fits with sampled windows and later-origin-only training on the eight datasets have not been run.

""" + s[j:]
(D / "STATUS.md.in").write_text(s)

# ---------------------------------------------------------------- claims
s = load("CLAIMS.md.in")
i, j = s.index("Terms follow the paper of 23 December 2026."), s.index("For reproducibility use the [current instructions]")
rows = [
    ("**Proposition 1.** For ridge regression with fixed inputs and independent noise, the expected bias between two inputs is a distance term plus a norm term. Training at one origin leaves the squared distance between the two inputs, and training at both cancels it exactly. After training at one origin the distance term was 1.3 to 2.1 times the optimism there, the norm term took back 32 to 54% of it, and their sum (80 to 98%) agreed with cross-fitting (76 to 100%). When the dates are divided, each group loses 94 to 97% of its optimism at the other origin (λ = 1, 90 to 98% measured).",
     "§{sec:ridge}, Appendices {app:proof} and {app:ridgedata}, Table {tab:terms}", "[Calculation](replication/practice/ridge_terms.py), [shares](replication/practice/ridge_shares.py), [results](replication/practice/tables/ridge_terms_uci.csv), [tests](replication/practice/test_ridge_terms.py)"),
    ("**One fit is enough for a ridge regression.** The optimism left at a second origin follows from one fit (removal formula). It matched cross-fitting at 17 origins (median error of the held-out loss 0.13%, largest 1.8%), and the share left followed the relative cross-leverage (correlation 0.996 over 72 settings).",
     "§{sec:ridge}, Figure {fig:transfer}, Appendix {app:ridge}", "[Calculation](replication/practice/ridge.py), [results](replication/practice/tables/ridge_uci.csv), [tests](replication/practice/test_ridge.py)"),
    ("**The bias is a product.** Bias = optimism acquired at the training origin (in per cent of the held-out loss) × share of it lost at the other origin. Over 40 comparisons the first ranges from 1 to 68% and the second from 23 to almost 100%. The first accounts for 81% of the variance of the logarithm of the bias.",
     "§{sec:trainrecords}, §{sec:lost}, Figure {fig:passes}b, Table {tab:factors}", "[All comparisons](replication/practice/tables/factors.csv), [calculation](replication/practice/factors.py), [tests](replication/practice/test_factors.py)"),
    ("Optimism of fine-tuned networks peaks at the training origin, 16:30 or midnight. One reading removes 14 to 20%. Away from the peak it falls to 38 to 47%, and in seven of eight cases part of it returns toward the far end of the evening.",
     "§{sec:transfer}, §{sec:lost}, Figure {fig:transfer}, Table {tab:distance}", "[Curves](replication/practice/tables/saved_curves_uci_bolt.csv), [calculation](replication/practice/saved_curves.py)"),
    ("**Main experiment.** Chronos-Bolt Tiny trained at 16:30: bias 4.6% in SENSE (3.1 to 6.7) and 6.0% in Portugal (3.6 to 9.8), larger than the held-out benefits of 2.5 and 1.6%. After training at midnight −2.9 and −4.8%. Over five pretrained configurations the bias is positive in ten of ten combinations after 16:30 (median 4.3%) and negative in ten of ten after midnight (median −2.5%).",
     "§{sec:transfer}, Tables {tab:full}, {tab:c2gaps} and {tab:crossmodels}", "[All comparisons](replication/practice/tables/factors.csv), [resampling](replication/practice/tables/bias_resampled.csv), [tests](replication/practice/test_paper.py)"),
    ("The layout of the input decides how much is lost: with fixed positions, models trained from scratch (which never used the new readings) kept more than 90% at midnight, and Chronos-Bolt Tiny 60 and 76% (in SENSE hiding the new readings alone gives 59%). Chronos-2 regained 80 and 83% one whole patch away.",
     "§{sec:lost}, Table {tab:layout}, Appendix {app:patches}", "[Shares](replication/practice/tables/positions.csv), [curves](replication/practice/tables/saved_curves_sense_c2.csv)"),
    ("**Passes, not dates.** With all days the bias grew from 0.9 and 1.2% after one pass to 7.3 and 6.6% after 16, and with a sixteenth of the days it ended at 7.2 and 7.0%. The intervals for the difference between archive sizes included zero at every number of passes. Over three models and eight datasets the median rose from 1.0 to 12.3%. (*planned*: B2 held. B1 failed for the gap and holds for the bias.)",
     "§{sec:passes}, Tables {tab:passes} and {tab:epochs}", "[Estimates](replication/practice/tables/factors.csv), [differences](replication/practice/tables/bias_contrasts.csv), [fits](replication/practice/fits.py)"),
    ("**Summed learning rate.** At equal sums a falling rate gives 0.94 to 1.13 times the optimism of a constant one, a rate of 1e-6 0.88 to 1.61 times and one of 1e-4 0.21 to 1.04 times. The curves of different models lie far apart. The batch size is not part of the sum, and at 1e-3 the pattern breaks because training damages the models.",
     "§{sec:passes}, Figure {fig:passes}a, Appendix {app:size}", "[Settings](replication/practice/tables/factors_grid.csv.gz), [tests](replication/practice/test_paper.py) (`test_summed_rate`)"),
    ("**Size within a family.** After 16 passes over a sixteenth of the days the bias was 7.2 and 7.0% for Chronos-Bolt Tiny and 14.6 and 11.7% for Chronos-Bolt Base (difference 7.5, 5.1 to 10.6, and 4.7, 1.5 to 7.3). At the lowest error of each it was about the same. (no prediction)",
     "§{sec:passes}, Table {tab:size}", "[Differences](replication/practice/tables/bias_contrasts.csv), [fits](replication/practice/fits.py)"),
    ("**The model sets much of the size.** On the same data, TimesFM 2.5 had four to six times the bias of Chronos-Bolt Tiny after one pass and four to nine times after eight. Its optimism after one pass was 5 to 19% of the held-out loss, against 1 to 4%. (follow-up to the confirmation, no prediction)",
     "§{sec:domains}, Table {tab:crossed}", "[Estimates](replication/practice/tables/crossed.csv), [fits](replication/practice/crossed.py)"),
    ("**Default budget on all days.** Bias 1.4% in both datasets after training at 16:30, −0.8 and −1.1% after midnight, within 0.3% with random origins or sampled windows (*planned*, A1 to A3 held). In-sample and held-out backtests agreed on the better forecast. Chronos-2 at the default settings of its library: 2.1% (0.9 to 4.1) and 1.7% (0.5 to 4.1), one repetition (*planned*, E, no separate prediction).",
     "§{sec:passes}, Table {tab:default}", "[Chronos-Bolt Tiny](replication/practice/tables/studies_default.csv), [Chronos-2](replication/practice/tables/studies_chronos2.csv)"),
    ("**Boosted trees.** LightGBM trained on rows built at 16:30 had a bias of 2.1 and 1.9% with the library default and 15.0 and 16.3% with a larger model. After training at midnight it was −8.4 and −13.1%, and with rows from both origins 4.3 and 2.1%. This shows the mechanism, not how often it occurs. (*planned*, F1 held)",
     "§{sec:passes}, Table {tab:trees}", "[Estimates](replication/practice/tables/studies_trees.csv), [fits](replication/practice/trees.py)"),
    ("After training at the earlier origin, the bias was positive for three models on eight datasets, in all 24 cases and with every interval above zero (median 9.3%). With validation at the earlier origin alone the median was 9.5%.",
     "§{sec:domains}, Figure {fig:domains}, Table {tab:domainbenefits}", "[All comparisons](replication/practice/tables/factors.csv), [checks](replication/domains/paper_tables.py)"),
    ("**Decisions.** In 872 comparisons of two origins, the two backtests have opposite signs with both intervals away from zero in 19. All 19 reject a helpful update after training at the earlier origin. They come from eight pairs of model and dataset, all with electricity data. After such training the held-out benefit was clear in 197 of 382 comparisons, and the in-sample backtest favoured the early forecast in 47 of these.",
     "§{sec:domains}, Appendix {app:reversals}, Table {tab:reversals}", "[All comparisons](replication/practice/tables/factors.csv), [rows](replication/practice/tables.py) (`reversals`)"),
    ("**Confirmation.** TimesFM 2.5 trained at 16:00 had a bias of 26% (21 to 31) for Madrid traffic and 60% (49 to 68) for load in 11 zones after the eight passes fixed beforehand. Validation at both origins would have stopped after one pass, at 8 and 15%. After training at midnight it was −19 and −44%, with random origins 1.8 and 13.2%. For load the in-sample backtest said that updating raises CRPS by 127%, while held out it lowered it by 19%. (*fixed in advance*, dated by us and not registered publicly: C1 to C4 and C6 held. C5 held for training at 16:00 and failed for random origins, where a dip of 4 to 5% was still the largest.)",
     "§{sec:domains}, Table {tab:confirm}, Appendix {app:confirm}", "[Plan](replication/practice/CONFIRM.md), [estimates](replication/practice/tables/confirm.csv)"),
    ("The held-out benefit was closer than the in-sample benefit to the benefit on later dates in 20 of 24 cases (median absolute error 1.8 against 9.8 points). It missed badly for traffic speeds and COVID-19 cases.",
     "§{sec:domains}, Table {tab:domainlater}", "[Estimates](replication/domains/tables/estimates.csv), [checks](replication/domains/paper_tables.py) (`guide`)"),
    ("**A straight line in the share of dates.** For five pretrained configurations the bias over all dates lies within 1.3 points of the line between the two single origins (0.5 on average). With 70% of the dates at 16:30, 54% of the bias is left (the line gives 51%). For two small models trained from random weights it sags up to 3.5 points below the line, because its divisor depends on the share. With one divisor the difference in optimism follows the line in all seven configurations (mean deviation 2 to 11% of the distance between the two ends, 8 of 140 intervals exclude zero). Dates trained at 16:30 have a positive bias and dates trained at midnight a negative one in all 140 combinations each. The difference of a group grows as the group shrinks (from 5.3 to 9.2% and from −3.5 to −7.2%), and over all dates the two changes nearly cancel. (not a blind test)",
     "§{sec:origins}, Figures {fig:exposure}a and {fig:shares}, Table {tab:shares}", "[Results](replication/practice/tables/shares_uci.csv), [calculation](replication/practice/shares.py), [tests](replication/practice/test_factors.py)"),
    ("Alternating the origin of every target cut the median absolute bias from 9.3 to 1.2%. Nine of 24 intervals still exclude zero, all on the side of the early forecast. In-sample and held-out backtests then preferred the same forecast in all 24 cases, against 11 of 24 after training at the earlier origin. More than half of the bias was removed in 22 of 24 cases, and COVID-19 cases kept the most, 3.6 to 12.3%. With random origins 1.0 to 2.2% was left on the electricity datasets, 6.0 of 17.1% on hourly temperature and 13.2 of 60.0% on load. Alternating brings optimism at the two origins close together and does not lower it (9.6% of the held-out loss with one origin, 10.2% when alternating).",
     "§{sec:origins}, Figure {fig:domains}, Tables {tab:domainbenefits} and {tab:epochs}", "[Targets by first origin](replication/practice/tables/bias_targets.csv), [weighting](replication/practice/tables/bias_weighting.csv)"),
    (size[1], "§{sec:origins}, Appendix {app:gradients}", "[Estimates](replication/practice/tables/size_terms.csv), [calculation](replication/practice/size_term.py), [report](replication/practice/size_report.py), [tests](replication/practice/test_size_term.py)"),
    ("**A second kind of input.** After four passes with the full history, the in-sample backtest was biased toward it by 2.2% in both datasets. Training on the last 96 readings turned this around (1.4 and 1.2% in their favour). At the default budget random origins left 1.0 and 0.8% toward the full history, and sampled windows 0.7 and 0.6% with intervals that just include zero. (*planned*, D1 held)",
     "§{sec:origins}, Table {tab:context}", "[Estimates](replication/practice/tables/studies_passes.csv)"),
    ("**Pretraining: open.** A small model trained from random weights on sampled windows was biased toward the full history by 3.2% (−3.4 to 9.4) and 0.4% (−1.5 to 2.2), and with mixed lengths by 1.8 and 0.3%. (*planned*: G2 and G3 failed; G1 held with wide intervals)",
     "§6, Appendix {app:context}", "[Estimates](replication/practice/tables/studies_scratch.csv), [fits](replication/practice/fits.py)"),
    ("Fine-tuning at 16:30 only narrows the real benefit of updating: 3.2 and 1.2% on later dates against almost 8% before, and none with the default budget on all days.",
     "§{sec:real}, Tables {tab:policy} and {tab:default}", "[Joint estimates](replication/tables/issue_values.csv), [default budget](replication/practice/tables/later_default.csv)"),
    ("**No substitute for held-out dates.** In-sample errors dip at the training origin by 2.3 to 3.4%, but part of the dip is skill and models trained at random origins dip at the edge of their range. A bias estimated from the gradients of one fit was 0.6 to 6.2 times the measured one for TimesFM 3.0 and T0 gamma and 8 to 43 times in the median for Chronos-Bolt Tiny. (no pass criterion)",
     "§6, Appendix {app:checks}, Table {tab:dip}", "[Curves](replication/practice/tables/saved_curves_sense_bolt.csv), [estimates](replication/practice/tables/gradients.csv), [calculation](replication/practice/gradients.py)"),
    ("Choosing sites by held-out losses gained 3.2% in SENSE, more than by in-sample losses (1.8%) and no more than updating everywhere (3.2%). In Portugal no rule was distinguishable.",
     "§{sec:transfer}, Appendix {app:choicesites}", "[Rules](replication/practice/tables/site_rules_sense.csv), [calculation](replication/practice/site_rules.py)"),
    ("**An example in an unmodified library.** The default search of NeuralForecast 3.4.1 for its NHITS network chose training windows a day apart in ten of ten runs on hourly load. The in-sample forecasts of the library then said that a noon update raises the error from 6.1 to 12.0% of the mean load, while held out the two forecasts were about equal (11.6 and 12.0%), a bias of 48% (30 to 64). With hourly windows it was 3.0% (1.2 to 5.5). (*planned*, H1 and H2 held) The search scores daily windows at midnight only. Scored at every hour, hourly windows win for all ten configurations, and scored at midnight alone for one.",
     "§1, Appendix {app:example}, Table {tab:example}", "[Estimates](replication/practice/tables/library.csv), [searches](replication/practice/tables/library_searches.csv), [common scoring](replication/practice/tables/library_validation.csv), [runs](replication/practice/library_example.py), [tests](replication/practice/test_library_example.py)"),
    ("None of 30 studies and 16 tutorials (coded once by an AI agent, not yet checked by a person) compares forecast origins for the same target, on training dates or on later ones, so the sample cannot show how common the mistake is. Twelve of 15 libraries train on random or all origins, four can space windows a day apart, nine can score a model on its training dates.",
     "§6, Tables {tab:audit} and {tab:libraries}", "[Studies](replication/practice/audit/papers.csv), [libraries](replication/practice/audit/libraries.csv)"),
    ("The same identity describes optimism on training dates and the gain from fine-tuning on later dates.",
     "Equations {eq:offdiag} and {eq:fine}, Table {tab:gains}", "[Calculation](replication/issue_summary.py), [checks](replication/test_issue_extension.py)"),
    ("The Chronos-Bolt Tiny weights predate the 19,950 later SENSE site-days.",
     "§{sec:experiments}, Appendix {app:sources}", "[Original release](https://huggingface.co/amazon/chronos-bolt-tiny/tree/6904c2c38d12fb281d38cbf589c9171bfc050066), [file digest](replication/inputs.py), [date separation](replication/forward.py)"),
    ("For hourly air temperature the bias was 17.1% (12.6 to 22.3), and 39% of the optimism remained after seven hours.",
     "Appendix {app:weather}, Table {tab:weather}", "[Experiment](replication/issue_weather.py), [scores](replication/tables/issue_values.csv), source `noaa`"),
    ("Under prolonged training at ten times the main learning rate, fixed positions removed about 80% of the excess optimism at the training origin, mostly by raising it elsewhere. Targets trained only at 17:00 still favoured the 16:30 forecast over the one at midnight by 18% in both datasets. For targets trained only at 20:00 the intervals include zero.",
     "§6, Figure {fig:times}, Tables {tab:positions} and {tab:intermediate}", "[Means at four origins](replication/issue_times/tables/balanced.csv), [intermediate origins](replication/practice/tables/bias_intermediate.csv), [checks](replication/test_comparison_checks.py)"),
]
head = """Terms follow the paper of 23 December 2026. *Optimism* at a forecast origin is the held-out loss minus the in-sample loss. The *bias* of an in-sample backtest is the optimism of the early forecast minus that of the update, in per cent of the held-out loss of the early forecast. A positive bias counts against the update. Earlier versions reported the *gap*, the held-out benefit minus the in-sample benefit in percentage points. The electricity experiment (Appendix {app:half}) and the eight-dataset study (Appendix {app:domains}) each use four repetitions, and the main 95% intervals also resample repetitions. Table and figure numbers refer to the current PDF. The analysis plans of the studies marked *planned* are `replication/practice/PROTOCOL.md` and `CONFIRM.md`.

| Finding | Manuscript | Reproduction files |
| --- | --- | --- |
"""
s = s[:i] + head + "\n".join(f"| {a} | {b} | {c} |" for a, b, c in rows) + "\n\n" + s[j:]
(D / "CLAIMS.md.in").write_text(s)

# ---------------------------------------------------------------- package notes
s = load("README.md.in")
s = swap(s, "A backtest on training dates favours the forecast origin at which a model was fine-tuned. This package reproduces the evidence for that statement. It estimates the optimism of a model at each forecast origin (held-out minus in-sample loss) and the in-sample gap (the benefit of updating on held-out dates minus the benefit on the same dates in training). It covers the main experiment on two electricity datasets, three models on eight datasets, the growth of the gap with training, a confirmation on two further datasets, and an audit of studies, tutorials and libraries.",
         "A backtest on training dates favours the forecast that a model was trained to make. This package reproduces the evidence for that statement. It estimates the optimism of a model at each forecast origin (held-out minus in-sample loss) and the bias of an in-sample backtest (the optimism of the early forecast minus that of the update, in per cent of the held-out loss of the early forecast). It covers the main experiment on two electricity datasets, three models on eight datasets, the growth of the bias with training, a confirmation on two further datasets, and an audit of studies, tutorials and libraries.")
s = swap(s, "| Table {tab:example} | Example in an unmodified library (separate environment, no GPU) | [Practice study](practice/README.md) |\n",
         "| Table {tab:example} | Example in an unmodified library (separate environment, no GPU) | [Practice study](practice/README.md) |\n"
         "| Bias in every table, Table {tab:reversals} | One row per comparison with both benefits, the bias and its two factors | `bias.py`, `practice/factors.py`, `practice/tables/factors.csv` |\n"
         "| Figure {fig:shares}, Table {tab:shares} | Bias and difference in optimism by the share of dates trained at each origin | `practice/shares.py`, `practice/ridge_shares.py`, `practice/tables/shares_*.csv` |\n"
         "| Figure {fig:passes}b, Table {tab:factors} | Both factors of the bias in 40 comparisons | `bias.py` (`compared`), `practice/tables.py` |\n")
s = swap(s, "| Figure {fig:exposure}, Tables {tab:halves} and {tab:epochs} | In-sample gap split by the training origin of each date or target | `exposure_halves.py`, `domains/halves.py`, `origin_split.py`, `tables/exposure_halves.csv`, `domains/tables/halves.csv` |",
         "| Figure {fig:exposure}, Table {tab:epochs} | Bias split by the training origin of each date or target | `practice/shares.py`, `practice/bias_parts.py`, `origin_split.py`, `practice/tables/bias_targets.csv` |")
s = swap(s, "| `interval_table.py`, `tables/repetitions.csv` |", "| `interval_table.py`, `practice/tables/bias_resampled.csv` |")
s = swap(s, "| Appendix {app:matched} | Common learning rate and number of passes for two schedules | `comparison_checks.py`, `tables/exposure.csv` |\n", "")
s = swap(s, "`tables/intermediate.csv`, `test_comparison_checks.py`", "`practice/tables/bias_intermediate.csv`, `test_comparison_checks.py`")
s = swap(s, "and `gap` the in-sample gap.", "`gap` the held-out benefit minus the in-sample benefit in percentage points, which earlier drafts reported, and `bias` the measure of the paper.")
s = swap(s, "Appendix {app:training} reports its gaps in one sentence, and none of its fits enter the other results.", "Appendix {app:training} mentions it in one sentence, and none of its fits enter the results.")
(D / "README.md.in").write_text(s)

s = load("practice_README.md.in")
s = swap(s, "These scripts cover how the in-sample gap changes with", "These scripts cover how the bias of an in-sample backtest changes with")
s = swap(s, "nice -n 10 python -B practice/figures.py           # figures {fig:transfer} and {fig:passes} and those of Appendix {app:gradients}",
         "nice -n 10 python -B practice/figures.py           # figures {fig:transfer}, {fig:passes}, {fig:confirm} and {fig:shares} and those of Appendix {app:gradients}")
s = swap(s, "| Figure {fig:passes}, Tables {tab:passes}, {tab:default} and {tab:size} |",
         "| Bias in all tables, Figure {fig:passes}, Table {tab:reversals} | `factors.py`, `bias_parts.py` | `factors.csv`, `factors_grid.csv.gz`, `bias_*.csv` |\n"
         "| Figure {fig:shares}, Table {tab:shares} | `shares.py`, `ridge_shares.py` | `shares_*.csv`, `ridge_shares_*.csv` |\n| Tables {tab:passes}, {tab:default} and {tab:size} |")
s = swap(s, "| Table {tab:rates} | earlier fits of the main experiment's dates | `rates.csv` |", "| Table {tab:rates} | earlier fits of the main experiment's dates | `factors_grid.csv.gz` |")
s = swap(s, "| Figure {fig:passes}b, Table {tab:crossed} |", "| Table {tab:crossed} |")
s = swap(s, "`similarity.py`, `gradients.py`, `clipping.py`, `steps.py` and the two report scripts | `similarity.csv`, `gradients.csv` |",
         "`similarity.py`, `gradients.py`, `clipping.py`, `steps.py`, `size_term.py` and the three report scripts | `similarity.csv`, `gradients.csv`, `gradient_steps.csv`, `size_terms.csv` |")
s = swap(s, "`library.csv`, `library_searches.csv` |", "`library.csv`, `library_searches.csv`, `library_validation.csv` |")
s = swap(s, "`gap` their difference in points, `R_early`", "`gap` their difference in points, `bias` the measure of the paper (difference in optimism in per cent of the held-out loss of the early forecast), `acquired` and `kept` the optimism at the earlier origin and the share of it left at the later one, `R_early`")
s = swap(s, "nice nf/bin/python -B library_example.py fit 1 2 3 4 5 6 7 8 9 10\n", "nice nf/bin/python -B library_example.py fit 1 2 3 4 5 6 7 8 9 10\nnice nf/bin/python -B library_example.py validate 1 2 3 4 5 6 7 8 9 10     # both spacings on common validation days\n")
s = swap(s, "`clipping.py` adds the clipping factor of each target's own batch,", "`size_term.py` does the same for fits that alternated the origin, which leaves the norm term alone. `clipping.py` adds the clipping factor of each target's own batch,")
s = swap(s, "Tests on the public panel:", "`factors.py` collects every comparison in one table (`python factors.py practice`, then `trees`, `planned`, `domains`, `main`, `grid` and `merge`). `bias_parts.py` repeats the summaries that earlier versions reported as a gap and checks that the gap comes out again.\n\nTests on the public panel:")
(D / "practice_README.md.in").write_text(s)

s = load("domains_README.md.in")
s = swap(s, "Figure {fig:passes}a gives the gap after each number of passes.", "Table {tab:epochs} gives the bias after each number of passes.")
s = swap(s, "prints Tables {tab:halves} and {tab:epochs},", "prints Table {tab:epochs},")
s = swap(s, "The gap is the held-out benefit minus the in-sample benefit, in percentage points.", "The gap is the held-out benefit minus the in-sample benefit, in percentage points. The paper reports the bias instead, which is in `../practice/tables/factors.csv`.")
(D / "domains_README.md.in").write_text(s)
s = load("issue_times_README.md.in")
s = swap(s, "The final column is the in-sample gap.", "The final column is the bias, from `../practice/tables/bias_intermediate.csv`.")
(D / "issue_times_README.md.in").write_text(s)

for name in ("domains_README.md.in", "issue_times_README.md.in"):
    s = load(name)
    print(name, [s[max(0, m.start() - 70) : m.end() + 50].replace("\n", " ") for m in re.finditer(r"\bgaps?\b|halves\}", s)])
for name in ("STATUS", "CLAIMS", "README", "practice_README"):
    print(name, sorted(set(re.findall(r"\{((?:fig|tab|app|sec|eq):[^}]*)\}", load(f"{name}.md.in").split("## Earlier versions")[0]))).__len__(), "references")
