"""Write the new supplements.tex from the installed one: text blocks and table rows are replaced, the rest is kept."""
import re
import sys
from pathlib import Path

sys.path.insert(0, "/tmp/claude-1018/s/533246995823/scratchpad")
from load_tables import ROWS

P = Path("/tmp/claude-1018/s/533246995823/scratchpad/draft2/paper")
t = Path("/home/malzn/sense-energy/results/papers/icml_forecast_audit_archive/before_factors_revision_20261223/supplements.tex").read_text()


def swap(a, b, n=1):
    global t
    assert t.count(a) == n, (t.count(a), a[:100])
    t = t.replace(a, b)


def between(start, end, new):
    """Replace from start (inclusive) to end (exclusive)."""
    global t
    assert t.count(start) == 1, (t.count(start), start[:80])
    i = t.index(start)
    j = t.index(end, i + len(start))
    t = t[:i] + new + t[j:]


def rows(label, first="\\midrule\n", last="\\bottomrule"):
    """Replace the rows of a table by the output of its generator."""
    global t
    i = t.index(f"\\label{{{label}}}")
    a = t.index(first, i) + len(first)
    b = t.index(last, a)
    t = t[:a] + ROWS[label] + "\n" + t[b:]


def caption(label, new):
    """Replace the caption that precedes a label."""
    global t
    i = t.index(f"\\label{{{label}}}")
    a = t.rindex("\\caption{", 0, i)
    t = t[:a] + "\\caption{" + new + "}\n" + t[i:]


for k in ("passes", "default", "size", "rates", "trees", "context", "confirm", "crossed", "example", "layout", "resample", "domainbenefits", "epochs", "intermediate"):
    rows(f"tab:{k}")
for k in ("full", "c2gaps"):
    rows(f"tab:{k}", first="\\toprule\n")
i = t.index("\\label{tab:crossmodels}")
a, b = t.index("\\begin{tabular*}", i), t.index("\\end{tabular*}", i) + len("\\end{tabular*}")
t = t[:a] + ROWS["tab:crossmodels"] + t[b:]

# ---------------------------------------------------------------- B: ridge regression
between("Suppose date $i$ is trained at $s$ with weight $w$ and at $t$ with weight $1-w$.", "\\subsection{Removing dates from a ridge regression}", r"""Suppose date $i$ is trained at $s$ with weight $w$ and at $t$ with weight $1-w$. The distance term is then $(2w-1)\,\|x_i(s)-x_i(t)\|_G^2$. It is proportional to the imbalance between the two origins, vanishes for $w=\tfrac12$ and points toward $t$ for $w<\tfrac12$. Since $G$ is positive definite for $\lambda>0$, it is otherwise zero only if the two inputs coincide.

The same factor appears if every date is trained at one origin only and a share $w$ of the dates, chosen at random, at $s$. The distance term of each date then has its full size and points toward the training origin of that date. For a fixed $G$, its expected mean over the dates is $2w-1$ times the mean of $\|x_i(s)-x_i(t)\|_G^2$. The size term depends on $w$ only through $G$, which contains the inputs used in training.

Summed over dates, the size term is the trace of $G\,(X_s^\top X_s-X_t^\top X_t)$, where the rows of $X_s$ and $X_t$ are the inputs at the two origins. It vanishes if the inputs at both origins have the same second moments. With several outputs, as in our regressions, $\sigma^2$ is the sum of their noise variances.

""")
swap("Table~\\ref{tab:terms} splits the bias between 16:30 and midnight into the two terms of Proposition~\\ref{prop:terms}.", "Table~\\ref{tab:terms} splits the difference in optimism between 16:30 and midnight into the two terms of Proposition~\\ref{prop:terms}.")
swap("The sum of the two terms, 80 to 98\\%, was close to the 76 to 100\\% measured by cross-fitting.", "The sum of the two terms, 80 to 98\\%, was close to the 76 to 100\\% measured by cross-fitting. For $\\lambda=1$ it leaves 5\\% of the optimism at midnight in SENSE and 6\\% in Portugal. This is an expectation over the noise. The removal formula of Appendix~\\ref{app:deletion}, which uses the observed outcomes, leaves 6 and 8\\% for the same regressions (Figure~\\ref{fig:transfer} and Table~\\ref{tab:layout}).")
swap("both groups kept their distance term, with opposite signs, and a bias of 87 to 103\\% toward their own origin (72 to 120\\% measured). A regression trained at all 17 origins, the counterpart of random origins, had a predicted bias of 0.1 to 2.9\\%.", "both groups kept their distance term, with opposite signs, and a difference of 87 to 103\\% toward their own origin (72 to 120\\% measured). For a regression trained at all 17 origins, the counterpart of random origins, the predicted difference was 0.1 to 2.9\\%.")
swap("Sum is the predicted bias, and Measured is the bias found by cross-fitting (five folds, four repetitions).", "Sum is the predicted difference, and Measured the one found by cross-fitting (five folds, four repetitions).")
swap("The first row in each block gives the closed form for a ridge regression with $\\lambda=1$.", "The first row in each block applies the removal formula of Appendix~\\ref{app:deletion} to a ridge regression with $\\lambda=1$.")

# ---------------------------------------------------------------- C: main experiment
between("\\subsection{The gap in percentage points and the benefit of retraining}", "Fine-tuning at one origin also changes the benefit of updating on later dates.", r"""\subsection{The bias, percentage benefits and the benefit of retraining}
\label{app:gap}

The bias $B$ of Equation~\eqref{eq:bias} expresses the difference between the two absolute benefits in Equation~\eqref{eq:offdiag} in per cent of the held-out loss of the early forecast. Let $b_{\mathrm{in}}$ and $b_{\mathrm{out}}$ be the in-sample and held-out benefits in per cent, and let $\rho=R(s)/L_{\mathrm{out}}(s)$ be the optimism of the early forecast as a fraction of its held-out loss. Dividing Equation~\eqref{eq:offdiag} by $L_{\mathrm{in}}(s)=(1-\rho)\,L_{\mathrm{out}}(s)$ gives
\begin{equation}
 b_{\mathrm{in}}=\frac{b_{\mathrm{out}}-B}{1-\rho}
 \qquad\text{and}\qquad
 b_{\mathrm{out}}-b_{\mathrm{in}}=\frac{B-\rho\,b_{\mathrm{out}}}{1-\rho}.
 \label{eq:percent}
\end{equation}
The first equation shows that the in-sample backtest favours the update only if its held-out benefit exceeds the bias. The second gives the gap between the two percentages, which grows without limit as the in-sample loss of the early forecast approaches zero. In the planned test of Appendix~\ref{app:confirm} the gap was 47 percentage points for traffic and 146 for load, where the bias was 26 and 60\%. In one run of the library example in Appendix~\ref{app:example} it was 1,042 points, where the bias was 90\%. Losses are not negative, so the first factor of the bias cannot exceed 100\%.

On the eight datasets of Section~\ref{sec:domains} the choice matters little. The median was 9.3\% for the bias and 9.0 points for the gap, and both were positive in all 24 cases. The plans of our experiments stated their hypotheses for the gap. We checked them for both measures, and the outcome differs for one, on the length of the archive (Appendix~\ref{app:passes}).

""")
swap("let $m^\\star$ be the loss at midnight of a model fine-tuned at midnight on the same dates.".replace("let", "Let"), "Write $e$ and $m$ for the mean losses at 16:30 and at midnight, and let $m^\\star$ be the loss at midnight of a model fine-tuned at midnight on the same dates.")
swap("An initial comparison on a single division of the dates gave in-sample gaps of 6.0 points in SENSE and 5.0 in Portugal after training Chronos-Bolt Tiny at 16:30 only, and 0.1 in both with sampled windows. None of its fits enter the estimates in this paper.", "An initial comparison on a single division of the dates had pointed the same way. None of its fits enter the estimates in this paper.")
swap("The first difference is a real loss in the benefit of updating and the second a bias in the backtest (Equations~\\ref{eq:fine} and~\\ref{eq:offdiag}).", "The first difference is a real loss in the benefit of updating (Equation~\\ref{eq:fine}). The second is the bias of the backtest before it is divided by the held-out loss (Equation~\\ref{eq:bias}).")
caption("tab:c2gaps", r"""\textbf{The bias of Chronos-2 changes sign with the training origin and shrinks when training covers several origins.} Reduction in CRPS when the same model updates its 16:30 forecast at midnight, on training dates, on the same dates held out and on later dates, and the bias of the in-sample backtest (Equation~\ref{eq:bias}). The last column gives the median number of steps selected across 20 fits. Brackets give 95\% intervals from joint resampling.""")
caption("tab:full", r"""\textbf{The bias of Chronos-Bolt Tiny is positive after training at an early origin and negative after training at midnight.} Reduction in CRPS when the same model updates its 16:30 forecast at midnight, on training dates, on the same dates held out and on later dates, and the bias of the in-sample backtest (Equation~\ref{eq:bias}). Neither a longer loss window nor fixed positions remove the bias, whereas sampled windows and random origins remove most of it. Brackets give 95\% intervals from joint resampling, and the last column gives the range of the bias across four repetitions.""")
swap("The intervals in Tables~\\ref{tab:full}--\\ref{tab:aligned} keep the fitted models fixed. The main comparison also resamples whole repetitions.", "The intervals in Tables~\\ref{tab:distance} and~\\ref{tab:aligned} keep the fitted models fixed. Those of the bias also resample whole repetitions.")
swap("training at random origins reduced the in-sample gap by 3.9 points in SENSE (2.9 to 5.3) and 5.5 in Portugal (3.2 to 9.5) relative to training at 16:30 only. The intervals for the remaining gaps included zero in both datasets (Table~\\ref{tab:full}).", "training at random origins reduced the bias by 3.3 points in SENSE (1.9 to 4.8) and 4.6 in Portugal (2.4 to 8.0) relative to training at 16:30 only. The interval for the remaining bias included zero in Portugal but not in SENSE (Table~\\ref{tab:full}).")
swap("In the percentages of Table~\\ref{tab:full}, fixed positions reduced the gap from 4.8 to 3.9 points in SENSE and from 6.5 to 2.8 in Portugal.", "In the percentages of Table~\\ref{tab:full}, fixed positions reduced the bias from 4.6 to 3.9\\% in SENSE and from 6.0 to 2.7\\% in Portugal.")
swap("The gap, its reduction and the additional benefit of retraining are in percentage points and the other entries in per cent.", "The reduction in bias and the additional benefit of retraining are in percentage points and the other entries in per cent.")
swap("The in-sample benefit of updating was 16.4 points too low (95\\% interval 11.6 to 22.4) after training at 09:00 only (Table~\\ref{tab:weather}). It was still positive, at 3.3\\%, but the held-out benefit was six times as large. The gap is much wider than the 3.0 points of the same model on the same targets in Table~\\ref{tab:domainbenefits}.", "After training at 09:00 only, the bias against the update was 17.1\\% (95\\% interval 12.6 to 22.3). The in-sample benefit was still positive, at 3.3\\%, but the held-out benefit was six times as large (Table~\\ref{tab:weather}). The bias is much larger than the 4.0\\% of the same model on the same targets in Table~\\ref{tab:domainbenefits}.")

# ---------------------------------------------------------------- D: passes, budgets, size, trees
between("We trained Chronos-Bolt Tiny at 16:30 on all days, on a random quarter of them", "\\begin{table}[htbp]\n\\centering\\footnotesize\n\\caption{\\textbf{The gap grows with the passes", r"""We trained Chronos-Bolt Tiny at 16:30 on all days, on a random quarter of them and on a random sixteenth, and scored it after 1, 2, 4, 8 and 16 passes (Table~\ref{tab:passes}). Optimism at 16:30 depended mainly on the number of passes. It lay between 1.3 and 2.0\% of the held-out loss after one pass and between 8.5 and 12.2\% after 16. The bias grew with it, from between 0.5 and 1.2\% to between 6.0 and 7.3\%.

We had predicted that 16 times as many dates would change the gap in percentage points by less than a factor of two for up to four passes. This failed after one pass and in SENSE also after two. For the bias the factor stayed just below two, with 0.9\% against 0.5\% in SENSE and 1.2\% against 0.7\% in Portugal after one pass. The intervals for the differences between the two archives include zero after every number of passes. As predicted, the bias fell with the number of dates when the number of steps was fixed. Between 100 and 180 steps make one pass over all days, four over a quarter and 16 over a sixteenth, and the bias was then 0.9, 2.4 and 7.2\% in SENSE and 1.2, 2.3 and 7.0\% in Portugal.

Validation at the training origin would not have stopped the passes. Held-out error at 16:30 fell with every doubling for all archive sizes, by 5 to 7\% from the first pass to the last. At midnight it rose when all days were used, by 15.0\% in SENSE and 10.7\% in Portugal over the same range. A forecaster who validates at both origins would therefore have stopped earlier. The mean held-out error over the two was lowest after two passes over all days, after four or eight over a quarter and after eight over a sixteenth, and the bias was then between 1.6 and 4.4\%. Without such a stop, the held-out benefit of updating fell from 4.6\% after one pass over all days to $-15.4$\% after 16 in SENSE, and from 0.4\% to $-17.1$\% in Portugal.

""")
caption("tab:passes", r"""\textbf{The bias grows with the passes over each target for every archive size.} Chronos-Bolt Tiny trained at 16:30 with batches of 128 and a constant learning rate of $10^{-5}$, by the share of the days used and the number of passes over them. The upper block gives the bias and the lower one its first factor, the optimism at 16:30, both in per cent of the held-out loss at 16:30. The third column gives the range of training targets over the 20 fits. Brackets give 95\% intervals.""")
swap("We had predicted a positive gap after training at 16:30, a negative one after training at midnight, both with intervals that exclude zero, and less than one point with random origins or sampled windows. This held in both datasets. After training at 16:30, the gap was 1.4 points in SENSE (0.6 to 2.6) and in Portugal (0.8 to 2.3). It was positive in each of the four repetitions. After training at midnight it was $-1.1$ and $-1.2$ points. With random origins and with sampled windows it stayed within 0.2 points of zero.",
     "We had predicted a positive bias after training at 16:30, a negative one after training at midnight, both with intervals that exclude zero, and less than one point with random origins or sampled windows. This held in both datasets. After training at 16:30, the bias was 1.4\\% in SENSE (0.6 to 2.6) and in Portugal (0.8 to 2.2). It was positive in each of the four repetitions. After training at midnight it was $-0.8$ and $-1.1$\\%. With random origins and with sampled windows it stayed within 0.3\\% of zero.")
swap("The gap after training at 16:30 is small in absolute terms but not relative to the benefit in question.", "The bias after training at 16:30 is small in absolute terms but not relative to the benefit in question.")
swap("Chronos-2 had a similar gap at the default settings of its own library,", "Chronos-2 had a similar bias at the default settings of its own library,")
swap("in one repetition of the five folds, the gap was 1.7 points in SENSE (0.6 to 3.9) and 1.6 in Portugal (0.4 to 4.1).", "in one repetition of the five folds, the bias was 2.1\\% in SENSE (0.9 to 4.1) and 1.7\\% in Portugal (0.5 to 4.1).")
swap("At 16:30, the same fits overstated the benefit of the full history over the last 96 readings (Appendix~\\ref{app:context}) by 2.8 points (1.3 to 5.4) and 2.6 (1.0 to 6.5).", "In a comparison of context lengths at 16:30 (Appendix~\\ref{app:context}), the same fits were biased toward the full history over the last 96 readings by 2.5\\% (1.0 to 5.3) and 2.4\\% (0.7 to 6.3).")
caption("tab:default", r"""\textbf{With default budgets on a full year of days, the bias is about one and a half to two per cent.} Reduction in CRPS from updating at midnight (\%) on the scored days, in-sample and held out, and the bias of the in-sample backtest. Models were fine-tuned on all days with the default budget of 1,000 steps, Chronos-Bolt Tiny with batches of 32 and an initial learning rate of $10^{-5}$ and Chronos-2 with batches of 256 and $10^{-6}$. The rate fell linearly to zero. The last column gives the reduction on later dates from the 16:30 forecast of the model trained at 16:30 to the midnight forecast of the model in each row. Chronos-Bolt Tiny has four repetitions and Chronos-2 one, which was not scored on later dates. Brackets give 95\% intervals.""")
swap("Dataset & Model & Trained at & In-sample & Held out & Gap (points) & Later dates\\\\", "Dataset & Model & Trained at & In-sample & Held out & Bias & Later dates\\\\")
between("At the same number of passes, larger networks had larger gaps.", "\\begin{table}[htbp]\n\\centering\\footnotesize\n\\caption{\\textbf{At the same number of passes, larger networks leave larger gaps.}", r"""At the same number of passes, larger networks had a larger bias. We trained the three larger Chronos-Bolt models like Chronos-Bolt Tiny on a sixteenth of the days and had made no prediction. After 16 passes the bias rose with the number of parameters, from 7.2 to 14.6\% in SENSE and from 7.0 to 11.7\% in Portugal (Table~\ref{tab:size}). That of Chronos-Bolt Base exceeded that of Chronos-Bolt Tiny by 7.5 points (5.1 to 10.6) and 4.7 (1.5 to 7.3).

The larger networks also forecast better, so the model a forecaster would prefer is the one with the larger bias at a given number of passes. They need fewer passes, however. The mean held-out error over both origins was lowest after four passes for Chronos-Bolt Base and after eight for the three smaller models. At these points the bias was between 3.9 and 6.7\% and did not rise with size. It was 4.2 and 4.6\% for the largest model and 3.9 and 4.4\% for the smallest.

""")
caption("tab:size", r"""\textbf{At the same number of passes, larger networks have a larger bias.} Bias in per cent for the four sizes of Chronos-Bolt, trained at 16:30 on a sixteenth of the days with the settings of Table~\ref{tab:passes}. The number of parameters is in millions. Brackets give 95\% intervals.""")
swap("Table~\\ref{tab:rates} gives the gap after eight passes over the non-overlapping dates. It grew with the learning rate up to $10^{-4}$. At $10^{-3}$, held-out losses rose by 12 to 55\\% for every model trained in full, and the pattern broke down. Full fine-tuning of Chronos-2 at $10^{-5}$ left a gap of 13.2 points in SENSE and 15.0 in Portugal. Low-rank adaptation of rank eight at the same rate left 0.3 and 0.4, and at $10^{-3}$ it left 13.7 and 14.4. With adapters, the gap also grew with their rank.",
     "Table~\\ref{tab:rates} gives the bias after eight passes over the non-overlapping dates. It grew with the learning rate up to $10^{-4}$. At $10^{-3}$, held-out losses rose by 12 to 55\\% for every model trained in full, and the pattern broke down. Full fine-tuning of Chronos-2 at $10^{-5}$ left a bias of 12.1\\% in SENSE and 12.2\\% in Portugal. Low-rank adaptation of rank eight at the same rate left 0.3 and 0.4\\%, and at $10^{-3}$ it left 12.5 and 11.7\\%. With adapters, the bias also grew with their rank.")
caption("tab:rates", r"""\textbf{Up to a learning rate of $10^{-4}$, the bias grows with the rate and with the number of trained weights.} Bias in per cent after eight passes over the non-overlapping dates of the main experiment, for models trained at 16:30 with batches of 128 and a constant learning rate. At $10^{-3}$, training in full raised the held-out losses of every model. The loss covered the 63 readings after the forecast origin. Trained weights in millions. LoRA denotes low-rank adaptation. One repetition of the five folds. Brackets give 95\% intervals for dates and organisations.""")
swap("\\subsection{Gradient-boosted trees}\n", r"""\paragraph{The summed learning rate.}
Equation~\eqref{eq:gradient} suggests that the optimism at the training origin depends on the learning rate summed over the passes. For a constant rate this sum is the rate times the number of passes. For a rate that falls linearly from $\eta_0$ to zero over 16 passes it is $\eta_0\,(e-e^2/32)$ after $e$ passes, and for a complete default budget it is half the initial rate times the number of passes. Figure~\ref{fig:passes}a plots optimism against this sum for the settings of Appendix~\ref{app:crossmodels} and the experiments of this appendix.

We compared settings at equal sums by interpolating the curve for a constant rate of $10^{-5}$ on logarithmic axes. With a rate falling from $10^{-5}$, the seven configurations of Appendix~\ref{app:crossmodels} had 0.94 to 1.13 times the optimism of the constant rate. With a constant rate of $10^{-6}$ it was 0.88 to 1.61 times and with $10^{-4}$ 0.21 to 1.04 times as large. The shortfall at the higher rate was largest for Chronos-2, which then had about a quarter of the optimism. The sum therefore describes changes of the schedule closely and tenfold changes of the rate only roughly.

The curves of different models lie far apart. At equal sums, Chronos-2 had 3.1 to 5.1 times the optimism of Chronos-Bolt Tiny with all weights trained and 0.02 to 0.15 times with adapters of rank eight. The sum also leaves out the batch size. The default budget of AutoGluon, with batches of 32, had 1.5 times the optimism of one pass over the same days with batches of 128 in SENSE and 1.2 times in Portugal, at about the same sum.

\subsection{Gradient-boosted trees}
""")
between("We had predicted a positive gap for the larger model,", "\\begin{table}[htbp]\n\\centering\\footnotesize\n\\caption{\\textbf{Larger boosted trees favour the origin", r"""We had predicted a positive bias for the larger model, with an interval above zero, and found it in both datasets (Table~\ref{tab:trees}). After training at 16:30 it was 15.0\% in SENSE and 16.3\% in Portugal, and it was similar in all four repetitions (14.0 to 16.1\% and 15.1 to 17.3\%). Optimism at 16:30 amounted to 30\% of the held-out error in SENSE and 28\% in Portugal, against 14\% and 11\% at midnight. We had made no prediction for the library default, whose bias was 2.1 and 1.9\%.

We had also planned two further ways of training the larger model, again without a prediction. Training at midnight turned the bias around, to $-8.4$ and $-13.1$\%. That model forecasts poorly from 16:30, an origin it never saw in training, so updating it lowered the held-out error by 54\% in SENSE and 26\% in Portugal. With one row from each origin for every reading, the bias fell to 4.3 and 2.1\%. Compared with training at 16:30 only, the held-out error then rose by 0.1\% and 0.2\% at 16:30 and fell by 9.4\% and 8.1\% at midnight. A forecaster who plans to update would build the rows in this way. The model trained at 16:30 only therefore shows that the bias needs neither gradient descent nor pretraining, and not how often it occurs.

""")
caption("tab:trees", r"""\textbf{Larger boosted trees favour the origin they were trained at by 8 to 16\%.} Reduction in absolute error from recomputing the features at midnight (\%), in-sample and held out, and the bias of the in-sample backtest, for LightGBM trained to predict the median on all days. The library default grows 100 trees with 31 leaves at a learning rate of 0.1. The larger model has 255 leaves and a rate of 0.05, and its number of trees was chosen on a validation group. Trees gives the median over fits. Every row rests on four repetitions. Brackets give 95\% intervals.""")
swap("Dataset & Size & Trained at & Trees & In-sample & Held out & Gap (points)\\\\", "Dataset & Size & Trained at & Trees & In-sample & Held out & Bias\\\\")

# ---------------------------------------------------------------- E: confirmation
swap("The plan with its time stamp and all later notes is in the replication package.", "The plan and all later notes are in the replication package. We dated them ourselves and did not register them publicly.")
swap("The three primary hypotheses concern the gap after eight passes in both datasets.", "The three primary hypotheses concern the bias after eight passes in both datasets, which the plan measured as the gap in percentage points (Appendix~\\ref{app:gap}).")
swap("The secondary hypotheses were that the gap grows between the first and the eighth pass,", "The secondary hypotheses were that the bias grows between the first and the eighth pass,")
between("The three primary hypotheses held in both datasets (Table~\\ref{tab:confirm} and Figure~\\ref{fig:confirm}).", "The prediction for the dip held only in part.", r"""The three primary hypotheses held in both datasets (Table~\ref{tab:confirm} and Figure~\ref{fig:confirm}). After eight passes at 16:00, the bias was 25.7\% for traffic and 60.0\% for load. After training at midnight it was $-19.3$ and $-44.1$\%. With random origins it was 1.8 and 13.2\%, or 7 and 22\% of the bias after training at 16:00. Giving the four similar zones a common weight left the estimates for load unchanged and widened the interval after training at 16:00 to 47 to 69\%.

The bias is so large because the in-sample error at the training origin became small. For load, eight passes at 16:00 lowered the CRPS of the early forecast on training days from 6.7 to 2.5, while that of the update stayed near 5.5. The in-sample backtest therefore suggested that waiting raises CRPS by 127\%. On held-out days waiting lowered it by 19\%, and on later dates by 21\%. For traffic, training at 16:00 harmed the update, which was 17\% worse than the early forecast both held out and on later dates. The in-sample backtest put this loss at 65\%.

Copies of a target act like further passes. The model normalises each history, so the four similar zones showed it almost the same target four times in every pass. We had noticed these zones before the first fit but had not planned to analyse them separately. Their bias was 28.1\% after one pass and 73.3\% after eight. In the other seven zones it was 10.3\% (6.6 to 14.1) and 54.4\% (41.3 to 62.8), and the three primary hypotheses held there as well (last rows of Table~\ref{tab:confirm}). After one pass, with four views of each target, the bias of the similar zones lay between those of the others after two passes (20.0\%) and four (35.5\%).

Eight passes are more than validation would have chosen. Held-out CRPS at 16:00 was lowest after four passes for traffic and after one for load, where the bias was 16.3\% (12.4 to 20.4) and 15.3\% (10.2 to 21.3).

The bias grew between the first and the eighth pass by 18.2 points (14.7 to 21.6) for traffic and by 44.7 (37.8 to 49.2) for load, as predicted. """)
caption("fig:confirm", r"""\textbf{On new data and with a new model, the bias again followed the training origin and grew with every pass.} \textbf{a,} Bias after one to eight passes over each target, for TimesFM~2.5 trained at 16:00 only, at midnight only or at random origins between them. Filled symbols show Madrid traffic and open ones load in 11 zones. \textbf{b, c,} Optimism at each hourly forecast origin after eight passes. It peaks at the origin used in training. With random origins it is nearly level for traffic and falls by about 30\% from 16:00 to midnight for load. The target day is the same at every origin. Shading shows 95\% intervals.""")
caption("tab:confirm", r"""\textbf{After eight passes at 16:00, the in-sample backtest was biased against the update by 26\% for traffic and 60\% for load.} Reduction in CRPS from updating the 16:00 forecast at midnight (\%), on training days, on the same days held out and on later dates, and the bias of the in-sample backtest, for TimesFM~2.5 trained at one origin or at origins drawn at random between 16:00 and midnight. The last block leaves out the four zones with nearly the same series. Brackets give 95\% intervals.""")
swap("Dataset & Trained at & In-sample & Held out & Gap (points) & Later dates\\\\", "Dataset & Trained at & In-sample & Held out & Bias & Later dates\\\\")
between("These gaps are several times as wide as those in the main text after as many passes.", "\\begin{table}[htbp]\n\\centering\\footnotesize\n\\caption{\\textbf{On the same data, TimesFM~2.5 had a much larger gap", r"""This bias is several times as large as that of the models in Section~\ref{sec:domains} after as many passes. Across those three models and eight datasets, the median was 1.0\% after one pass and 6.1\% after eight. Both the model and the data were new here, so we exchanged them. Chronos-Bolt Tiny was trained at 16:00 on the two new datasets, with the same folds, seeds and order of targets. TimesFM~2.5 was trained at 16:30 on SENSE and Portugal, on a quarter and on a sixteenth of the days as in Appendix~\ref{app:passes}, in one repetition. We decided on this comparison after the results above and predicted no direction.

Model and data both mattered, and the model mattered more (Table~\ref{tab:crossed}). On the same data, the bias of TimesFM~2.5 was four to six times that of Chronos-Bolt Tiny after one pass and four to nine times after eight. Between datasets, the bias after one pass was two to four times as large for traffic and load as for SENSE and Portugal, with either model.

The two models differ most in how much they learn from a pass. After the first, the optimism of TimesFM~2.5 at the training origin was 13\% of the held-out loss for traffic, 19\% for load, 5\% in SENSE and 6\% in Portugal. For Chronos-Bolt Tiny it was 4, 3, 1 and 2\%. After eight passes, TimesFM~2.5 also carried a smaller share of its optimism over to midnight, 10 to 23\% against 22 to 41\%. Both differences increase its bias. The number of parameters does not explain them. TimesFM~3.0 and T0~gamma are larger, with 331 and 256 million, and on SENSE and Portugal their bias was 1.5 to 2.9\% after one pass and 8.8 to 13.5\% after eight.

For TimesFM~2.5, too, a longer archive offered no protection. With a sixteenth of the days its bias was 3.7\% in SENSE and 5.0\% in Portugal after one pass and 28.3 and 27.4\% after eight, against 3.7, 4.4, 36.1 and 31.1\% with a quarter. Nor did a sensible number of passes remove it. With a quarter of the days, the mean held-out loss over the two origins was lowest after two passes, where the bias was 7.5\% in SENSE (5.4 to 10.6) and 8.8\% in Portugal (5.3 to 14.6).

""")
caption("tab:crossed", r"""\textbf{On the same data, TimesFM~2.5 had a much larger bias than Chronos-Bolt Tiny.} Bias in per cent after training at the earlier origin only, by the number of passes. In SENSE and Portugal both models trained on the same quarter of the days. TimesFM~2.5 has one repetition there, all other rows four. Brackets give 95\% intervals.""")

# ---------------------------------------------------------------- F: across models
caption("tab:crossmodels", r"""\textbf{The bias was positive for all seven model configurations after training at 16:30.} In and Out give the in-sample and held-out benefit of updating with the same model, and Bias the bias of the in-sample backtest. Later gives the benefit on later dates, and Refit the reduction from the 16:30 forecast to the midnight forecast of a separate model trained at midnight. All entries are percentages. Decay denotes a linear reduction in the learning rate. LoRA denotes low-rank adaptation.""")
swap("After training at 16:30 only, the gap was positive in all ten, between 1.7 and 7.1 points with a median of 4.3. After training at midnight only, it was negative in all ten, between $-5.3$ and $-1.3$ with a median of $-3.2$. With sampled windows it lay between $-0.2$ and 0.8. For both single origins, the conditional interval excluded zero in every row of Table~\\ref{tab:crossmodels}, without adjustment for multiple comparisons.",
     "After training at 16:30 only, the bias was positive in all ten, between 1.6 and 6.8\\% with a median of 4.3\\%. After training at midnight only, it was negative in all ten, between $-4.4$ and $-1.3$\\% with a median of $-2.5$\\%. With sampled windows it lay between $-0.1$ and 0.9\\%. The conditional interval excluded zero in all 28 rows of Table~\\ref{tab:crossmodels} after training at 16:30 and in 25 of 28 after training at midnight, without adjustment for multiple comparisons.")
swap("Their gaps were larger, 12.7 and 14.0 points for the linear model and 21.8 and 27.7 for the PatchTST variant, but the update from these models is no realistic option.", "Their bias was larger, 6.6\\% in both datasets for the linear model and 10.6 and 12.0\\% for the PatchTST variant, but the update from these models is no realistic option.")
between("\\subsection{One origin per date}", "\\section{Positions and forecast origins}", r"""\subsection{A share of the dates at each origin}
\label{app:matched}

Proposition~\ref{prop:terms} predicts a straight line for the bias over all dates when a share of them is trained at 16:30 and the others at midnight. We tested this with the schedules above that assign 10, 30, 50, 70 and 90\% of the dates to 16:30 and with the two single origins. Each date kept its origin in every pass, and every date entered the loss once per pass. In each fold we chose one learning rate and one number of passes for all seven shares, by the validation loss at both origins averaged over the shares, because a separate choice for each share would bend the curve. An early draft of this paper had already found the rule approximately right on the same fits, so this is not a blind test.

For the five pretrained configurations, the straight line was a good description (Figure~\ref{fig:shares} and Table~\ref{tab:shares}). With a constant learning rate, the bias at the five inner shares lay within 1.3 points of the line between the two single origins and deviated from it by 0.5 on average. With a falling rate the two numbers were 2.1 and 0.6. The interval for the deviation excluded zero in 3 of these 100 comparisons. The two models trained from random weights deviated more, by up to 3.5 points and 1.5 on average, always below the line, and 11 of their 40 intervals excluded zero.

With 70\% of the dates at 16:30, the line leaves a median of 51\% of the bias of 16:30 alone, and the pretrained configurations kept 54\% (range 32 to 74). The distance term alone would leave 40\%. The mean of the two single-origin values estimates the size term, which was 0.6 to 3.2 points in favour of the early forecast in all 14 cases. For the ridge regression the size term has the opposite sign (Table~\ref{tab:terms}). There the prediction of the proposition is also almost straight, although $G$ changes with the share, and 70\% of the dates at 16:30 leave 35\% of the bias in SENSE and 36\% in Portugal (42 and 31\% measured).

The line describes the average of two groups that never agree. For the dates trained at each origin we compared the in-sample losses with the held-out losses of the same dates. Over all configurations, datasets, rate schedules and shares, the bias was positive for the dates trained at 16:30 in all 140 combinations and negative for the dates trained at midnight in all 140. The interval excluded zero in 138 and 129 of them. With equal shares and a constant rate, the medians over the ten pretrained combinations were 5.8 and $-4.3$\%, and 1.3\% over all dates.

\begin{figure}[htbp]
\centering
\fig{shares}
\caption{\textbf{The bias changes almost in a straight line with the share of dates trained at each origin.} \textbf{a--g,} Bias over all dates against the share trained at 16:30, with the other dates trained at midnight, for seven configurations with a constant learning rate and one budget for all shares. Grey lines join the two single origins, as the proposition predicts for fixed fitted weights. The five pretrained configurations stay close to them, and the two models trained from random weights (\textbf{f} and \textbf{g}) sag below. \textbf{h,} Difference in optimism between 16:30 and midnight for the ridge regression with $\lambda=1$, relative to its value when every date is trained at 16:30, predicted by the proposition and measured by cross-fitting (circles). Bars give 95\% intervals.}
\label{fig:shares}
\end{figure}

\begin{table}[htbp]
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{\textbf{Between the two single origins, the bias of pretrained models stays close to a straight line.} Bias in per cent over all dates by the share of dates trained at 16:30, with a constant learning rate. Off is the mean absolute deviation of the five inner shares from the line through the two outer ones, and Size is the mean of the two outer values, an estimate of the size term, both in percentage points. The last two configurations started from random weights. LoRA denotes low-rank adaptation.}
\label{tab:shares}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrrr@{}}
\toprule
& & \multicolumn{7}{c}{Dates trained at 16:30 (\%)} & & \\
\cmidrule(lr){3-9}
Model & Dataset & 0 & 10 & 30 & 50 & 70 & 90 & 100 & Off & Size\\
\midrule
""" + ROWS["tab:shares"] + r"""
\bottomrule
\end{tabular*}
\end{table}

Drawing a new origin for each date reduces the bias further than a fixed division. With 70\% of the dates assigned to 16:30, a new origin at every pass within each group reduced the median absolute bias from 3.3 to 2.0\% relative to fixed origins.

""")

# ---------------------------------------------------------------- G: positions
swap("In-sample backtests were biased even when the target was trained at neither origin.} For dates trained at an intermediate origin, the first two numeric columns give the absolute reduction in scaled CRPS from 16:30 to midnight, and the next the held-out reduction minus the in-sample reduction. The last column gives the in-sample gap in percentage points.", "In-sample backtests were biased even when the target was trained at neither origin.} For dates trained at an intermediate origin, the first two numeric columns give the absolute reduction in scaled CRPS from 16:30 to midnight, and the next the held-out reduction minus the in-sample reduction. The last column gives this difference as the bias, in per cent of the held-out loss at 16:30.")
swap("Dataset & Positions & Trained at & In-sample & Held out & Difference & Gap (points)\\\\", "Dataset & Positions & Trained at & In-sample & Held out & Difference & Bias (\\%)\\\\")
swap("With positions relative to the forecast origin, the pooled gap was 11.7 points in SENSE and 11.8 in Portugal (Table~\\ref{tab:intermediate}). It came mainly from dates trained at 17:00, which lies much closer to 16:30 than to midnight. Fixed positions reduced the pooled gap in both datasets but did not remove it.\n\n", "With positions relative to the forecast origin, the pooled bias was 11.0\\% in SENSE and 10.2\\% in Portugal (Table~\\ref{tab:intermediate}). It came mainly from dates trained at 17:00, which lies much closer to 16:30 than to midnight. Fixed positions reduced the pooled bias to 9.0 and 4.2\\%, and only the interval for Portugal then included zero.\n")

# ---------------------------------------------------------------- H: eight datasets
swap("\\subsection{In-sample gaps}", "\\subsection{Bias of the in-sample backtests}")
caption("tab:domainbenefits", r"""\textbf{After training at the earlier origin, the in-sample backtest was biased against the update in every case.} The first two numeric columns give the percentage reduction in CRPS from updating after training at the earlier origin only. The last two give the bias of the in-sample backtest for each schedule, in per cent of the held-out loss at the earlier origin. Brackets give pointwise 95\% intervals from 3,999 paired draws. These fits use a constant learning rate and up to 16 passes, and those in Appendix~\ref{app:half} a declining rate over 1,000 steps.""")
swap("\\multicolumn{2}{c}{In-sample gap (percentage points)}\\\\", "\\multicolumn{2}{c}{Bias (\\%)}\\\\")
between("Alternating the origin reduced the absolute gap in all 24 comparisons,", "\\begin{table}[htbp]\n\\centering\\small\n\\caption{\\textbf{The gap grows with training at one origin", r"""Alternating the origin reduced the absolute bias in all 24 comparisons, and the paired intervals for the reduction excluded zero in 21. Without the electricity datasets, the median absolute bias fell from 9.3 to 0.9\%. The 24 intervals after training at the earlier origin stayed above zero when we gave every series in the same 14-day period a common weight, which allows for dependence between series. The cloud workloads cover a single month of later dates, so their intervals say little about variation over time.

\paragraph{Validation at the training origin only.}
The number of passes was chosen by the mean validation loss at both origins. A forecaster who trains at one origin may validate only there. Choosing it by the loss at the earlier origin changed 103 of the 480 fits trained there. The bias stayed positive in all 24 cases with intervals above zero, between 1.1 and 21.5\%, and its median hardly moved, from 9.3 to 9.5\%. The alternating schedule kept a median absolute bias of 1.2\%.

\paragraph{Level of in-sample errors.}
Alternating the origin brings optimism at the two origins close together but does not reduce it. After 16 passes, mean optimism over the two origins was 9.6\% of the held-out loss after training at the earlier origin only and 10.2\% when the origin alternated (medians over 24 combinations).

\paragraph{Training duration and order of origins.}
Table~\ref{tab:epochs} follows the bias over training. With a single origin it grows from each checkpoint to the next. Under the alternating schedule its median stays near one per cent or below, also when both schedules share one number of passes in each fold (10.1 against 1.1\%).

The halves of the targets in the alternating schedule differ only in the origin they met first. After one pass each target had been trained at one origin. Targets trained at the earlier origin then had a positive bias in all 24 comparisons and those trained at the later origin a negative one in 23, like the two groups in Figure~\ref{fig:exposure}a. After 16 passes the signs of the halves differed in six, and one of the 24 intervals for the difference excluded zero.

""")
caption("tab:epochs", r"""\textbf{The bias grows with training at one origin and stays small when each target alternates.} Medians over 24 combinations of model and dataset, in per cent, of the bias after training at the earlier origin only and of the absolute bias under the alternating schedule. The alternating schedule is shown for all targets and for the halves first trained at the earlier and at the later origin. Opposite counts combinations in which the bias of the halves had opposite signs, and Differ those in which the 95\% interval for their difference excluded zero. Validation is the number of passes chosen for each schedule and fold.""")
swap("\\section{Context length}\n\\label{app:context}\n", r"""\subsection{Comparisons in which the two backtests disagree}
\label{app:reversals}
Table~\ref{tab:reversals} lists every comparison of two origins in this paper in which the in-sample and the held-out benefit have opposite signs and both 95\% intervals exclude zero. We searched 872 comparisons, which cover all models, datasets, training origins and budgets of Appendices~\ref{app:half} to~\ref{app:domains} and~\ref{app:example} and often several numbers of passes of the same fits. Nineteen qualify. In all of them the model had been trained at the earlier origin, and the in-sample backtest rejected an update that lowered the error on held-out dates.

The 872 comparisons share data and models, so these counts describe our experiments and do not estimate a rate. After training at the earlier origin, which 330 of them did, the interval for the held-out benefit lay above zero in 170. The in-sample benefit was negative in 40 of these. None of the 330 comparisons of context lengths in Appendix~\ref{app:context} qualifies. The table leaves out the 5,600 single settings of learning rate and passes from which validation chose in Appendix~\ref{app:crossmodels}. Another 76 of these would qualify.

\begin{table}[htbp]
\centering\footnotesize
\caption{\textbf{In 19 comparisons, the in-sample backtest clearly rejected an update that clearly helped.} Reduction in CRPS from updating (\%), in-sample and held out, and the bias of the in-sample backtest, for every comparison of two origins in which the two backtests disagree in sign and both intervals exclude zero. All models were trained at the earlier origin. Passes gives their number or, where validation chose it, the rule: by the loss at both origins, by the loss at the earlier origin, one number shared by both schedules, or together with the learning rate. Limits shown as 0.0 lie just beyond zero. Brackets give 95\% intervals.}
\label{tab:reversals}
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lllrrr@{}}
\toprule
Dataset & Model & Passes & In-sample & Held out & Bias\\
\midrule
""" + ROWS["tab:reversals"] + r"""
\bottomrule
\end{tabular*}
\end{table}

\section{Context length}
\label{app:context}
""")

# ---------------------------------------------------------------- I: context length
between("The bias again favours the input used in training. After four passes over a quarter of the days with the full history,", "The training length also changed the real benefit,", r"""The bias again favours the input used in training. In Equation~\eqref{eq:bias}, the forecast from the short history now takes the place of the early forecast, and we turn the sign so that positive values favour the full history. After four passes over a quarter of the days with the full history, the bias toward it was 2.2\% in SENSE (1.1 to 4.0) and 2.2\% in Portugal (1.0 to 3.8). After as many passes with the last 96 readings, the bias was 1.4\% (0.2 to 3.0) and 1.2\% (0.3 to 2.3) in favour of these. Both grew with the number of passes. After 16 the bias reached 5.1\% in both datasets with the full history and 5.1 and 6.6\% with the short one, while after one or two passes three of the four intervals of the second still included zero.

""")
swap("With the default budget on all days, the in-sample backtest overstated the benefit of the full history by 1.1 points in SENSE (0.3 to 2.2) and 0.9 in Portugal (0.3 to 1.9) after training at random origins, and by 0.8 (0.1 to 1.6) and 0.7 (0.0 to 1.4) after training on sampled windows.",
     "With the default budget on all days, the bias toward the full history was 1.0\\% in SENSE (0.1 to 2.1) and 0.8\\% in Portugal (0.2 to 1.9) after training at random origins. After training on sampled windows it was 0.7\\% ($-0.1$ to 1.5) and 0.6\\% ($-0.1$ to 1.4), so there the evidence is weaker.")
between("Neither prediction held, and the test is inconclusive.", "\\begin{table}[htbp]\n\\centering\\footnotesize\n\\caption{\\textbf{The in-sample backtest favours the context length", r"""Neither prediction held, and the test is inconclusive. After training on the full history, the bias toward it was 3.2\% in SENSE ($-3.4$ to 9.4) and 0.4\% in Portugal ($-1.5$ to 2.2), and mixed lengths still left 1.8 and 0.3\%. The intervals are eight times as wide in SENSE and more than twice as wide in Portugal as those of the pretrained network trained on sampled windows, so a bias of several per cent cannot be ruled out in SENSE. These models also had little optimism to lose. At 16:30 it came to 3\% of the held-out loss in SENSE and 1\% in Portugal, and that loss was still falling, by 22 and 10\% over the last eight passes. As predicted, the bias between 16:30 and midnight stayed below one per cent in both versions, though with similarly wide intervals.

""")
caption("tab:context", r"""\textbf{The in-sample backtest favours the context length used in training.} Reduction in CRPS at 16:30 from using the full history of 336 readings in place of the last 96 (\%), in-sample and held out, and the bias of the in-sample backtest toward the full history, in per cent of the held-out loss with the last 96 readings. The first two models trained on a quarter of the days. Sampled windows used all days. The last two rows of each block show models trained from random weights. In the last three rows of each block the interval of the bias includes zero. Brackets give 95\% intervals.""")
swap("Dataset & Training & Budget & In-sample & Held out & Overstated by\\\\", "Dataset & Training & Budget & In-sample & Held out & Bias\\\\")

# ---------------------------------------------------------------- J: checks
swap("It does not give the size of the in-sample gap.", "It does not give the size of the bias.")
swap("Equation~\\eqref{eq:gradient} predicts how optimism falls as the origin moves away from the training origin, and how large it is. The decline was right in half of the cases that we tested, and the size was of the right order for two of three models.",
     "Equation~\\eqref{eq:gradient} predicts how optimism falls as the origin moves away from the training origin, and how large it is. The decline was right in half of the cases that we tested. The size was of the right order for two of three models and far too large for the third. [[SIZELEAD]]")
between("\\paragraph{Size of the gap.}", "A direct check shows why the sum is too large for Chronos-Bolt Tiny.", r"""\paragraph{Size of the bias.}
The sum in Equation~\eqref{eq:gradient} also gives the optimism itself. We replayed one fit per model and dataset from Section~\ref{sec:domains}, trained at the earlier origin, and took the gradients of 64 training targets at the pretrained weights and after 1, 2, 4, 8 and 16 passes. The step size includes the scaling by Adam and the mean factor by which clipping shrank the batch gradients of a pass. With the exact factor of each batch, the estimates for Chronos-Bolt Tiny changed by 3.5\% in the median. Adding the estimated optimism to the in-sample losses of the same fit gives an estimate of the bias without any held-out date (Figure~\ref{fig:gradients}).

The estimated bias was positive in all 24 cases and after every number of passes, as the measured one was, but its size depended on the model. It was 0.6 to 3.8 times the measured bias for TimesFM~3.0 and 1.0 to 6.2 times for T0~gamma. The median ratio over the eight datasets lay between 1.2 and 1.5 for the first and between 1.8 and 2.9 for the second. For Chronos-Bolt Tiny it was 38 after one pass, 43 after two, 26 after four, 16 after eight and 8 after 16, and single cases ranged from 2 to 229. The estimate ranked the eight datasets much as cross-fitting did only for TimesFM~3.0 from four passes on, with rank correlations of 0.60 to 0.90. For T0~gamma they lay between 0.19 and 0.64 and for Chronos-Bolt Tiny between $-0.33$ and 0.14.

""")
caption("fig:gradients", r"""\textbf{Gradients give a bias of the right order for TimesFM~3.0 and T0~gamma but a far too large one for Chronos-Bolt Tiny.} Bias estimated from the gradients of one fit, without any held-out date, against the bias measured by cross-fitting, after 1, 4 and 16 passes at the earlier origin. Each point is one of the eight datasets. On the grey line the two would agree. Both axes are logarithmic.""")
swap("\\section{Audit of studies, tutorials and libraries}\n", r"""\paragraph{The size term.}
[[SIZETEXT]]

\begin{table}[htbp]
\centering\footnotesize
\caption{\textbf{[[SIZECAP]]} Share of the optimism at the earlier origin that is left at the later one, and bias of the in-sample backtest, after 16 passes that alternated between the two origins (Chronos-Bolt Tiny, TimesFM~3.0 and T0~gamma) or eight passes with random origins (TimesFM~2.5). The estimates come from the gradients of 64 training targets in one fit. In these fits the distance term cancels, so the estimated bias is the size term alone. Measured values come from cross-fitting, with 95\% intervals in brackets.}
\label{tab:sizeterm}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrr@{}}
\toprule
& & \multicolumn{2}{c}{Optimism left (\%)} & \multicolumn{2}{c}{Bias (\%)}\\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Model & Dataset & Estimated & Measured & Estimated & Measured\\
\midrule
""" + ROWS["tab:sizeterm"] + r"""
\bottomrule
\end{tabular*}
\end{table}

\section{Audit of studies, tutorials and libraries}
""")

# ---------------------------------------------------------------- K: library example
between("The search chose windows a day apart in all ten runs. It validates each configuration at its own spacing,", "To compare in-sample and held-out errors, we fitted each chosen configuration", r"""The search chose windows a day apart in all ten runs. It validates each configuration at its own spacing, so the losses it compares refer to midnight alone in one case and to every hour of the day in the other. To see how much this matters, we fitted the ten chosen configurations again as in the search, each with both spacings, and scored all of them on the same 28 validation days. In the comparison that the library makes, daily windows had the lower loss for all ten configurations, and the loss of hourly windows was 10 to 28\% higher. Scored at every hour, hourly windows had the lower loss for all ten, by 26 to 48\%. Scored at midnight alone, daily windows won for nine of the ten. We had predicted that hourly windows would win for most configurations under common scoring, which held for every hour but not for midnight. The search thus prefers daily windows because it scores them only at the origin where they were trained.

""")
between("With windows a day apart, the in-sample backtest suggested that the noon update raises the error from 6.1 to 12.0\\%", "Daily windows leave a single training origin,", r"""With windows a day apart, the in-sample backtest suggested that the noon update raises the error from 6.1 to 12.0\% of the mean load (Table~\ref{tab:example}). On the same days held out, the two forecasts were about equally accurate, at 11.6 and 12.0\%. The bias against the update was 47.9\% (29.9 to 64.2). It was positive in every run and ranged from 14 to 90\%, the largest for a network whose in-sample error at midnight had fallen to 1.0\%. With windows an hour apart, the bias was 3.0\% (1.2 to 5.5). The two backtests then put the benefit of the update at 30.6 and 31.3\%. These percentages differ by less than the bias, because the in-sample error of the midnight forecast, by which the first is divided, was also too low. The plan had predicted a positive bias with daily windows and one less than half as large with hourly windows, and both held.

""")
caption("tab:example", r"""\textbf{With the training windows chosen by the default search, in-sample forecasts from the library make the noon update look far worse than it is.} Mean absolute error between noon and midnight, in per cent of the mean load of a zone, for the forecast issued at midnight and its update at noon, and the bias of the in-sample backtest. The search always chose windows a day apart, which start every training forecast at midnight. The same configurations trained on windows an hour apart have a small bias, and their update is worth much more. Means over ten searches, five folds and eight zones. Brackets give 95\% intervals over searches, zones and 14-day periods.""")

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import load_tables  # noqa: E402
from reader_supp import edit  # noqa: E402
t = edit(t, (load_tables.P.factors_eight(), load_tables.P.factors_other()))
left = re.sub(r"\\(ref|label|eqref)\{[^}]*\}", "", t)
print("gap:", [left[max(0, m.start() - 60) : m.end() + 30].replace("\n", " ") for m in re.finditer(r"\bgaps?\b", left)])
print("open:", re.findall(r"\[\[[A-Z]+\]\]", t))
(P / "supplements.tex").write_text(t)
