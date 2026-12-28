"""Appendix after the fifth review round. Starts from the version installed at 16:47 UTC on 23 December and writes draft3."""
import sys
from pathlib import Path

S = Path("/tmp/claude-1018/s/533246995823/scratchpad")
BASE = Path("/home/malzn/sense-energy/results/papers/icml_forecast_audit_archive/before_fifth_round_20261223/supplements.tex")
sys.path[:0] = [str(S / "draft3/replication/practice"), str(S / "draft3/replication")]
import tables as T  # noqa: E402

t = BASE.read_text()


def sw(a, b):
    global t
    assert t.count(a) == 1, (t.count(a), a[:110])
    t = t.replace(a, b)


def between(a, b, new):
    global t
    assert t.count(a) == 1 and t.count(b) == 1, (t.count(a), t.count(b), a[:80], b[:80])
    i, j = t.index(a), t.index(b)
    assert i < j
    t = t[:i] + new + t[j:]


def body(label, rows):
    """Replace the rows between the head and the foot of the table with this label."""
    global t
    k = t.index(f"\\label{{{label}}}")
    i = t.index("\\midrule\n", k) + len("\\midrule\n")
    j = t.index("\n\\bottomrule", i)
    t = t[:i] + rows + t[j:]


# ------------------------------------------------------------------ B.1: dates divided between two origins
between(r"If every date is trained at one origin only and a share $\alpha$ of the dates,", "Summed over dates, the norm term is the trace of",
        r"""If every date is trained at one origin only, the distance term of each date has its full size and points toward the training origin of that date. When some dates are trained at $s$ and the others at $t$, the two groups offset each other in the average over all dates, but the difference of each group remains (Appendix~\ref{app:matched}).

""")

# ------------------------------------------------------------------ C.1
sw(r"We checked them for both measures, and the outcome differs for one, on the length of the archive (Appendix~\ref{app:passes}).",
   r"We checked them for both measures. The outcome of one depends on the measure. The bias changed by less than a factor of two with the length of the archive, though only just, and the gap by more (Appendix~\ref{app:passes}).")

# ------------------------------------------------------------------ D.2: the prediction that failed
sw(r"We had predicted that 16 times as many dates would change the gap in percentage points by less than a factor of two for up to four passes. This failed after one pass and in SENSE also after two. For the bias the factor stayed just below two, with 0.9\% against 0.5\% in SENSE and 1.2\% against 0.7\% in Portugal after one pass. The intervals",
   r"We had predicted that 16 times as many dates would change the gap in percentage points by less than a factor of two for up to four passes. This prediction failed. After one pass the factor was 2.20 in SENSE and 2.02 in Portugal, and after two passes it was 2.19 in SENSE. For the bias, which we adopted as a measure after seeing these results, the same factors were 1.98, 1.80 and 1.93, so by this measure the outcome is borderline. The intervals")

# ------------------------------------------------------------------ D.4: Chronos-2 at the higher rate
sw(r"The shortfall at the higher rate was largest for Chronos-2, which then had about a quarter of the optimism. The sum therefore",
   r"The shortfall at the higher rate was largest for Chronos-2, which had 0.21 times the optimism in SENSE and 0.29 times in Portugal. The sum therefore")

# ------------------------------------------------------------------ F.2: the two groups first
between(r"Proposition~\ref{prop:terms} makes the difference in optimism over all dates a straight line", "\\begin{figure}[htbp]\n\\centering\n\\fig{shares}",
        r"""We used the schedules above that assign 10, 30, 50, 70 and 90\% of the dates to 16:30 and the two single origins. Each date kept its origin in every pass, and every date entered the loss once per pass. In each fold we chose one learning rate and one number of passes for all seven shares, by the validation loss at both origins averaged over the shares, so that the schedules differ in the share alone.

Each group of dates stayed biased toward its own origin (Figure~\ref{fig:shares}). For the dates trained at each origin we compared the in-sample losses with the held-out losses of the same dates. Over all configurations, datasets, rate schedules and shares, the bias was positive for the dates trained at 16:30 in all 140 combinations and negative for the dates trained at midnight in all 140. The interval excluded zero in 138 and 129 of them. With equal shares and a constant rate, the medians over the ten pretrained combinations were 5.8 and $-4.3$\%, and 1.3\% over all dates.

The bias of a group grows as the group shrinks. With a constant rate, the median over the pretrained combinations was 5.3\% for the dates trained at 16:30 when they were 90\% of all dates and 8.1\% when they were 10\%. For the dates trained at midnight it was $-3.4$\% when they were 90\% and $-6.8$\% when they were 10\%.

Over all dates the bias passes from the value of one single origin to that of the other (Table~\ref{tab:shares}). Because it is an average of two groups weighted by their shares, it has to lie near a straight line unless the groups change strongly, so its near-linearity says little about the models. For the five pretrained configurations it stayed within 1.3 points of this line with a constant rate and within 2.1 with a falling one. For the two models trained from random weights it fell up to 3.5 points below the line. The bias is divided by the held-out loss at 16:30, and for these models this loss was 61 to 87\% higher without any date trained there than with all dates. With 70\% of the dates at 16:30, the pretrained configurations kept a median of 54\% of the bias of 16:30 alone (range 32 to 74).

The ridge regressions behave in the same way. At every share, each group loses 94 to 97\% of its optimism at the other origin according to the proposition with $\lambda=1$ (90 to 98\% measured). The difference in optimism of a group again grows as the group shrinks, to 1.2 to 1.5 times its value at a single origin for a group of 10\% (1.3 to 2.7 times measured), because inputs from a rarer origin have more leverage (Figure~\ref{fig:shares}h).

""")
between(r"\caption{\textbf{The difference in optimism changes almost in a straight line", "\n\\label{fig:shares}",
        r"\caption{\textbf{Dates trained at one origin stay biased toward it at every share.} \textbf{a--g,} Bias over the dates trained at 16:30 (circles), the dates trained at midnight (triangles) and all dates (squares), against the share of dates trained at 16:30, for seven configurations with a constant learning rate and one budget for all shares. The two groups lie on opposite sides of zero and offset each other only in the average over all dates. The last two configurations (\textbf{f} and \textbf{g}) started from random weights. \textbf{h,} Difference in optimism between 16:30 and midnight for the same groups in the ridge regression with $\lambda=1$, in per cent of its value when every date is trained at 16:30. Symbols show the measurement by cross-fitting and dotted lines the prediction of Proposition~\ref{prop:terms}. Filled symbols are SENSE and open ones Portugal. Bars give 95\% intervals.}")
between(r"\caption{\textbf{The bias of pretrained models stays close to a straight line between the two single origins.", "\n\\label{tab:shares}",
        r"\caption{\textbf{Over all dates the bias passes from one single origin to the other, while each group keeps its own sign.} Bias in per cent over all dates by the share of dates trained at 16:30, with a constant learning rate. Off is the mean absolute deviation of the five inner shares from the line through the two outer ones, in percentage points. The next two columns give the bias of the dates trained at each origin at equal shares. Loss is the held-out loss at 16:30 without any date trained there, as a multiple of the loss with all dates trained there. The last two configurations started from random weights. LoRA denotes low-rank adaptation.}")
sw(r"""& & \multicolumn{8}{c}{Bias by share of dates at 16:30 (\%)} & \multicolumn{2}{c}{One divisor} & \\
\cmidrule(lr){3-10}\cmidrule(lr){11-12}
Model & Dataset & 0 & 10 & 30 & 50 & 70 & 90 & 100 & Off & Off & Mean & Loss\\
""", r"""& & \multicolumn{8}{c}{All dates, by share at 16:30 (\%)} & \multicolumn{2}{c}{Groups at 50\%} & \\
\cmidrule(lr){3-10}\cmidrule(lr){11-12}
Model & Dataset & 0 & 10 & 30 & 50 & 70 & 90 & 100 & Off & 16:30 & Midnight & Loss\\
""")
body("tab:shares", T.share_line())

# ------------------------------------------------------------------ H.5: every comparison once
sw(r"We searched 872 comparisons, which cover all models, datasets, training origins and budgets of Appendices~\ref{app:half} to~\ref{app:domains} and~\ref{app:example} and often several numbers of passes of the same fits. Nineteen qualify.",
   r"We searched 825 comparisons, which cover all models, datasets, training origins and budgets of Appendices~\ref{app:half} to~\ref{app:domains} and~\ref{app:example} and often several numbers of passes of the same fits. A comparison counts once if several rules chose the same number of passes in every fold. The subset of seven load zones in Table~\ref{tab:confirm} is left out, because it repeats the fits for all 11. Sixteen comparisons qualify.")
sw(r"The 872 comparisons share data and models, so these counts describe our experiments and do not estimate a rate. The 19 come from eight pairs of model and dataset, all with electricity data. In 382 of the 872 the model",
   r"The 825 comparisons share data and models, so these counts describe our experiments and do not estimate a rate. The 16 come from eight pairs of model and dataset, all with electricity data. In 363 of the 825 the model")
sw(r"lay above zero in 197 of these and below zero in 40. The in-sample benefit was negative in 47 of the 197.", r"lay above zero in 189 of these and below zero in 39. The in-sample benefit was negative in 44 of the 189.")
sw(r"only one of the 169 comparisons with a negative bias", r"only one of the 160 comparisons with a negative bias")
sw(r"\caption{\textbf{In 19 comparisons, the in-sample backtest clearly rejected an update that clearly helped.}", r"\caption{\textbf{In 16 comparisons, the in-sample backtest clearly rejected an update that clearly helped.}")
body("tab:reversals", T.reversals())

# ------------------------------------------------------------------ J.2: what the ridge result proves and what it suggests
sw(r"After training at both origins, gradients accounted for the remaining bias in the three cases where it was largest and were too imprecise to judge the others.",
   r"After training at both origins, estimates from gradients agreed with the remaining bias in the three cases where it was largest and were too imprecise to judge the others.")
sw(r"Training every target at both origins cancels the distance term, so the bias that is left should come from the norm term. For a network, this is about half the difference between the squared lengths of the two gradients, as the optimiser scales them.",
   r"In ridge regression, training every target at both origins cancels the distance term and leaves the norm term. The first-order argument of Section~\ref{sec:gradient} suggests the same for a network, where the norm term is about half the difference between the squared lengths of the two gradients, as the optimiser scales them.")
sw(r"The intervals of the estimated and the measured share overlap in all 26 cases, so no case contradicts the norm term, but a test of the smaller biases would need more targets.",
   r"The intervals of the estimated and the measured share overlap in all 26 cases. No case contradicts the norm term, but only three support it, and a test of the smaller biases would need more targets.")
sw(r"so the norm term of a network can reflect the level of error as well as the input. We have not tested this reading further.",
   r"so what is left in a network can reflect the level of error as well as the input. We have not tested which of the two explains it.")
sw(r"\caption{\textbf{The norm term estimated from gradients accounts for the remaining bias where this is largest. Elsewhere the estimates are too imprecise to tell.}",
   r"\caption{\textbf{The norm term estimated from gradients agrees with the remaining bias where this is largest. Elsewhere the estimates are too imprecise to tell.}")
sw(r"After alternating, the distance term cancels and the estimated bias is the norm term alone. With random origins it cancels only approximately.",
   r"In the estimates, the distance term cancels after alternating, so that the norm term alone is left, and cancels approximately with random origins.")

# ------------------------------------------------------------------ K.3: two results at midnight
sw(r"In a comparison that we had not planned, the same configurations trained on hourly windows had a held-out error that was 38\% lower at noon (27 to 47) and 6\% lower at midnight (0.9 to 10.6).",
   r"In a comparison that we had not planned, the same configurations trained on hourly windows had a held-out error that was 38\% lower at noon (27 to 47) and 6\% lower at midnight (0.9 to 10.6). On the validation days, in contrast, daily windows had won at midnight. The two comparisons differ in their days and in their training data. On these 28 days, by which the search had chosen each configuration for its loss with daily windows, hourly windows were only 1\% better at midnight in cross-fitting, against 7\% on all other days. The fits of the search also saw no day after the validation days, whereas cross-fitting trains on days before and after a held-out block.")

for bad in ("872", "382 ", "Nineteen", "One divisor", "about a quarter of the optimism", "accounted for the remaining bias"):
    assert bad not in t, bad
(S / "draft3/paper/supplements.tex").write_text(t)
print("supplement", len(t.split()), "words")
