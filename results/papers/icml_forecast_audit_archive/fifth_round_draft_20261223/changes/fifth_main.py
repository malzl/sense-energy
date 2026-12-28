"""Main text after the fifth review round. Starts from the version installed at 16:47 UTC on 23 December and writes draft3."""
import re
from pathlib import Path

S = Path("/tmp/claude-1018/s/533246995823/scratchpad")
BASE = Path("/home/malzn/sense-energy/results/papers/icml_forecast_audit_archive/before_fifth_round_20261223/main.tex")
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


# ------------------------------------------------------------------ title and abstract
sw(r"\icmltitle{In-Sample Backtests Can Hide the Value of Waiting}", r"\icmltitle{In-Sample Backtests Can Hide the Value of Waiting:\\ Optimism Depends on the Input}")
between("Forecasters replay past dates", "\n\\end{abstract}",
        r"Forecasters replay past dates to decide whether a later, better-informed forecast is worth waiting for. If the model was trained on those dates, the comparison can be biased, although both forecasts share the model and the outcome. Optimism, the shortfall of in-sample errors, is largest for the input used in training, and we derive the resulting bias in closed form for ridge regression. After training three foundation models at the earlier of two forecast times on eight datasets, an in-sample backtest favoured the later forecast only if it was more than 9\% better on held-out dates (median). A planned test with a fourth model confirmed the bias. With the default number of steps in two libraries, the threshold was 1 to 2\% if training used a single forecast time. Such training also reduced the real benefit of waiting in 17 of 24 cases, yet the default search of one library selected it. Holding out the target for both forecasts avoids the bias, and training equally at both times usually removes most of it.")

# ------------------------------------------------------------------ 5.6: how clear the smaller benefit is
sw(r"Across the eight datasets, the benefit shrank in 17 of 24 cases (Table~\ref{tab:domainlater}).",
   r"Across the eight datasets, the benefit shrank in 17 of 24 cases. Ten of the 24 intervals for the change lie below zero and none above (Table~\ref{tab:domainlater}).")

# ------------------------------------------------------------------ introduction
sw(r"The backtest missed by almost twice the benefit it was meant to measure, and the miss is better established than the benefit (Section~\ref{sec:transfer}).",
   r"This backtest would have favoured the update only if it had lowered the held-out error by more than 4.6\%, almost twice what it did (Section~\ref{sec:transfer}).")
sw(r"whereas on held-out days the two forecasts were about equally accurate (Appendix~\ref{app:example}). None of 30 recent studies and 16 tutorials, coded once by an AI agent, compares forecast origins for the same target (Appendix~\ref{app:audit}), so we cannot say how common the mistake is, and our results are meant as a warning. Leakage is usually studied for its effect on a single score \citep{kapoor2023}. Here it biases a comparison.",
   r"""whereas on held-out days the two forecasts were about equally accurate (Appendix~\ref{app:example}). Held-out data did not prevent the choice of these windows. The search compares its configurations on later days, but it scores each one only at the origins at which it was trained, so it judged daily windows at midnight alone (Section~\ref{sec:discussion}).

None of 30 recent studies and 16 tutorials, coded once by an AI agent, compares forecast origins for the same target (Appendix~\ref{app:audit}). We therefore cannot say how common the mistake is, and our results on it are meant as a warning. Leakage is usually studied for its effect on a single score \citep{kapoor2023}. Here it biases a comparison.""")
between(r"\item \textbf{The bias is a product of two factors.}", r"\end{itemize}",
        r"""\item \textbf{The bias appeared for every model and dataset.} After training at the earlier origin, in-sample backtests undervalued the update in all 24 combinations of three foundation models and eight datasets and in a planned test with a fourth model on two others. Over 40 comparisons, the optimism acquired in training ranged from 1 to 68\% of the held-out loss, and the share of it lost at the other origin from 23 to 100\% (Sections~\ref{sec:transfer}--\ref{sec:domains}).
\item \textbf{A target has to be held out, or trained alike at every compared origin.} If the dates are divided between two origins, each group stays biased toward its own. Training each target at both origins removed more than half of the bias in 22 of the 24 cases (Section~\ref{sec:origins}).
\item \textbf{Training at one origin also reduces the real benefit of updating.} On later dates, it was smaller than before fine-tuning in 17 of the 24 cases. A held-out backtest shows this loss but cannot undo it (Section~\ref{sec:real}).
""")

# ------------------------------------------------------------------ related work
sw(r"\paragraph{Optimism and leakage.}", r"\paragraph{Optimism.}")
sw(r"which is what a backtest of a forecast update compares. Pretrained language models can show look-ahead bias",
   "which is what a backtest of a forecast update compares.\n\n" + r"\paragraph{Leakage in backtests.}" + "\n"
   + r"Holding out later data avoids the bias, as does purging training labels that overlap with the evaluation period \citep{lopezdeprado2018}. Pretrained language models can show look-ahead bias")
between(r"\paragraph{Backtesting.}", r"\section{Why optimism depends on the input}", "")

# ------------------------------------------------------------------ 3.1: the bias as a threshold
sw(r"A positive bias counts against the update, and the in-sample backtest favours the update only if its held-out benefit exceeds $B$. For a model trained at $s$,",
   r"The bias acts as a threshold. The in-sample backtest favours the update only if its held-out benefit exceeds $B$, so a positive bias counts against the update. For a model trained at $s$,")

# ------------------------------------------------------------------ 3.2 and 3.3: no straight line
between(r"If instead a share $\alpha$ of the dates is trained at $s$ and the rest at $t$,", "A single new reading can set two inputs far apart.",
        r"""If instead some dates are trained at $s$ and the others at $t$, the distance term of each date keeps its full size, and each group of dates favours its own origin. The two biases can offset each other in the average over all dates, but neither disappears.

""")
sw(r"When the dates are divided, each group still loses 94 to 97\% of its optimism at the other origin, and the predicted difference over all dates stays close to a straight line (Appendix~\ref{app:matched}).",
   r"When the dates are divided between the origins, each group still loses 94 to 97\% of its optimism at the other one (Appendix~\ref{app:matched}).")
sw(r"grow with the summed learning rate however large the archive, change about linearly with the share of dates trained at each origin and arise for other changes of input as well. Training every target at both origins should shrink it, though not always to zero, because the norm term remains.",
   r"grow with the summed learning rate however large the archive, and arise for other changes of input as well. If the dates are divided between two origins, each group should stay biased toward its own. Training every target at both origins should shrink the bias, though not always to zero, as in ridge regression.")

# ------------------------------------------------------------------ 4: the prediction that failed
sw(r"Our plans measured the bias as the plain difference between the percentage benefits. One prediction, that 16 times as many dates change the bias by less than a factor of two, failed by that measure and holds narrowly by Equation~\eqref{eq:bias} (Appendix~\ref{app:passes}).",
   r"Our plans measured the bias as the plain difference between the percentage benefits, and we adopted Equation~\eqref{eq:bias} after the results. One prediction, that 16 times as many dates change the bias by less than a factor of two, failed by the planned measure and is borderline by the new one (Appendix~\ref{app:passes}).")

# ------------------------------------------------------------------ 5.2
sw(r"\subsection{Optimism grows with the summed learning rate}", r"\subsection{Optimism grows with training}")
sw(r"\caption{\textbf{The bias is the optimism acquired in training times the share of it that is lost at the other origin.}",
   r"\caption{\textbf{The bias grows with training, and comparisons differ more in the optimism acquired than in the share of it that is lost.}")
sw(r"At the same sum, a falling rate gave 0.94 to 1.13 times the optimism of a constant one. A rate of $10^{-4}$ mostly gave less than one of $10^{-5}$, down to a fifth for Chronos-2, and one of $10^{-3}$ damaged fully trained models and broke the pattern (Appendix~\ref{app:size}).",
   r"At the same sum, a falling rate gave 0.94 to 1.13 times the optimism of a constant one. Tenfold changes of the rate are described only roughly. A rate of $10^{-4}$ mostly gave less than one of $10^{-5}$, for Chronos-2 only 0.21 and 0.29 times as much, and one of $10^{-3}$ damaged fully trained models and broke the pattern (Appendix~\ref{app:size}).")

# ------------------------------------------------------------------ 5.3
sw(r"On a logarithmic scale, the optimism acquired accounts for about four fifths of the variance of the bias (Appendix~\ref{app:factors}).",
   r"On a logarithmic scale, the optimism acquired accounts for about four fifths of the variance of the bias, a figure that depends on which experiments were run (Appendix~\ref{app:factors}).")

# ------------------------------------------------------------------ 5.4
sw(r"where 15 of the 24 intervals include zero and the other nine still favour the early forecast. Validation chose",
   r"where 15 of the 24 intervals include zero and the other nine still favour the early forecast. An in-sample backtest favours the update only if its held-out benefit exceeds the bias. Validation chose")
sw(r"with intervals above zero and a median of 9.3\% (Figure~\ref{fig:domains}). The models share their data,",
   r"with intervals above zero and a median of 9.3\%, the benefit that an update had to exceed to be favoured (Figure~\ref{fig:domains}). The models share their data,")
sw(r"This paper makes 382 comparisons of two origins for models trained at the earlier one, many of them for the same fits after different numbers of passes. In 197 of them the interval for the held-out benefit lay above zero. The in-sample backtest favoured the early forecast in 47 of these, and in 19 its interval excluded zero as well (Table~\ref{tab:reversals}). The 19 cases come from",
   r"This paper makes 363 comparisons of two origins for models trained at the earlier one, many of them for the same fits after different numbers of passes. In 189 of them the interval for the held-out benefit lay above zero. The in-sample backtest favoured the early forecast in 44 of these, and in 16 its interval excluded zero as well (Table~\ref{tab:reversals}). The 16 cases come from")

# ------------------------------------------------------------------ 5.5
sw(r"\textbf{a,} Bias against the share of dates trained at 16:30 instead of midnight. Over all dates it follows the dashed line between the single origins, but the dates trained at each origin keep a bias of their own. Thin lines",
   r"\textbf{a,} Bias against the share of dates trained at 16:30 instead of midnight. The dates trained at each origin stay biased toward it at every share, and the two biases offset each other only in the average over all dates. Thin lines")
between("Dividing the dates between two origins is not enough. We trained", "Training every target at both origins removes most of the bias,",
        r"""Dividing the dates between two origins is not enough, because each group stays biased toward its own. With half of the dates trained at 16:30 and half at midnight, the median bias of five pretrained configurations on the two electricity datasets was 5.8\% for the first group and $-4.3$\% for the second (Figure~\ref{fig:exposure}a). The signs were the same at every share that we tried (Appendix~\ref{app:matched}). Over all dates the two biases offset each other and left 1.3\%, so any selection with more dates from one origin would be biased again. With 70\% of the dates at 16:30, about half of the bias was left.

""")
sw(r"Training every target at both origins removes most of the bias, because the distance term of each target cancels.", r"Training every target at both origins removes most of the bias, as the ridge result predicts.")
sw(r"COVID-19 cases kept the most, with 3.6 to 12.3\% left for the three models. Estimates of the norm term from gradients come within three points of the largest remainders but are too imprecise for the smaller ones (Appendix~\ref{app:gradients}).",
   r"COVID-19 cases kept the most, with 3.6 to 12.3\% left for the three models. In ridge regression, the norm term would remain. Its estimates from gradients come within three points of the three largest remainders but are too imprecise for the others, and what is left also follows the level of error (Appendix~\ref{app:gradients}).")

# ------------------------------------------------------------------ 6
sw("\\section{Discussion}\n", "\\section{Discussion}\n\\label{sec:discussion}\n")
sw(r"Even equal training left up to 13\% in our experiments, because only the distance term cancels.", r"Even equal training left up to 14\% in our experiments, as the ridge result allows.")
sw(r"In the NeuralForecast example, the search judged daily windows at midnight alone, because it validates each configuration at its own training origins. Hourly windows had the lower error in all ten runs when scored at every hour, but in only one when scored at midnight (Appendix~\ref{app:example}).",
   r"A search can also lead there, as in the NeuralForecast example, because it validates each configuration at its own training origins. On the same days, hourly windows had the lower error in all ten runs when scored at every hour, but in only one when scored at midnight (Appendix~\ref{app:example}). Configurations with different training origins should therefore be validated at the same ones.")

# ------------------------------------------------------------------ 7
between("If that is the earlier forecast, the value of waiting", "\n\n\\clearpage\n\\hypertarget{declstart}",
        r"If that is the earlier forecast, the value of waiting for new data is understated or hidden altogether. The bias grows with training, and it also appeared when only the length of the history changed. It disappears when the target is held out for every compared forecast. Held-out data cannot, however, restore the benefit of updating that a model loses when it is trained at a single origin.")

for bad in ("straight line", "distance term of each target cancels", "382", "197", "13\\% in our"):
    assert bad not in t, bad
(S / "draft3/paper/main.tex").write_text(t)
a = re.search(r"\\begin\{abstract\}\n(.*?)\n\\end\{abstract\}", t, re.S)[1]
print("abstract", len(a.split()), "words,", len(re.findall(r"\.(?:\s|$)", a)), "sentences; main text", len(t.split()), "words")
