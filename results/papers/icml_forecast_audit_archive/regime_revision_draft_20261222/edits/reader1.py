"""Corrections after the outside read, part 1: abstract, introduction, related work, method, design."""
import sys
sys.path.insert(0, "/tmp/claude-1018/s/533246995823/scratchpad/rev")
from doc import Doc
P = "/tmp/claude-1018/s/533246995823/scratchpad/draft/paper/main.tex"
m = Doc(P); s = open(P).read()
old = s[s.index("\\begin{abstract}\n") + len("\\begin{abstract}\n"):s.index("\n\\end{abstract}")]
m.sub(old, "Forecasters replay past dates to decide whether a later, better-informed forecast is worth waiting for. "
  "If the model was fine-tuned on those dates, the advantage of having seen them might seem to cancel, because both forecasts use the same parameters and predict the same outcome. "
  "We show that it does not. Fine-tuning at one forecast origin, the time at which a forecast is made, lowers in-sample error most at that origin, so the backtest favours it. "
  "For ridge regression, the optimism of the in-sample error at another origin follows in closed form from the similarity of the two inputs, and a first-order argument suggests the same for neural networks. "
  "After fine-tuning at the earlier origin, in-sample backtests undervalued the later forecast in all 24 combinations of three foundation models and eight datasets, by a median of 9.0 percentage points, and a test planned in advance on new data confirmed the bias. "
  "It grows with every pass over a target and depends on the model. "
  "With the default number of steps of a common library, spread over a year of daily targets from about 80 series, it was 1.4 points for a small network, whereas for large boosted trees it exceeded 20. "
  "Training at the later origin reverses the bias, and a comparison of context lengths was biased in the same way. "
  "Holding out the target at every compared origin avoids it, and training every target at each of them removes most of it.")
# introduction
m.sub("When it forecasts the same day from midnight, the history is longer, every target lies closer, and part of what it learned about that day is lost.",
      "When it forecasts the same day from midnight, the history is longer, every reading to be predicted lies closer, and part of what it learned about that day is lost.")
m.para("Training at a single origin is easy to arrive at.",
  r"Training at a single origin is easy to arrive at. A forecast issued once a day suggests a model trained at that hour, which is what four of 30 recent studies appear to do although other origins were possible (Appendix~\ref{app:audit}). For day-ahead horizons, the automatic search of one open-source library tries a spacing of one training window per day as one of two settings \citep{neuralforecast}. Backtesting on the training dates is just as easy, because the archive that supplied them is the one at hand. The guide of another library shows how to run such a backtest in order to detect overfitting \citep{skforecast}. None of the 30 studies and of 16 tutorials compares forecast origins for the same target, so we cannot say how common the mistake is, and our results are meant as a warning. Evaluating on training data is a form of leakage \citep{kapoor2023}, which is usually studied for its effect on a single score. Here it reaches both forecasts and still biases the comparison between them.")
m.para(r"\item \textbf{Optimism depends on the input.}",
  r"""\item \textbf{Optimism depends on the input.} For ridge regression, a known influence formula gives the optimism left at a second forecast origin in closed form, from the similarity of the two inputs, and it agrees with cross-fitted losses at 17 origins. A first-order argument suggests the same dependence for fine-tuned networks and gives the direction of the bias (Section~\ref{sec:method}).
\item \textbf{The bias follows the training origin and grows with training.} It appears in all 24 combinations of three foundation models and eight datasets and in a test fixed in advance on new data. Its size depends on the model, the data and the training settings. After a single pass it ranged from below 1 to 10 points. For a small network at the default number of steps of a common library, spread over a large archive, it is 1.4 points. After many passes over a small archive it can exceed the benefit being measured, and for large boosted trees it reaches 22 to 24 points (Sections~\ref{sec:transfer}--\ref{sec:domains}).
\item \textbf{A target has to be held out, or trained without favouring one of the compared origins.} Training each target at both origins removes most of the bias. Dividing the dates between the origins only cancels it on average, and window sampling, which protects comparisons of origins, still biases comparisons of context length (Section~\ref{sec:origins}).
\end{itemize}""")
# method
m.sub("shortens the lead of every target, its distance from the origin, by 15 steps", "shortens the lead of every target reading, its distance from the origin, by 15 steps")
m.sub("A positive gap means that the in-sample backtest makes the update look worse than it is.",
      r"A positive gap means that the in-sample backtest makes the update look worse than it is. The bias does not hinge on the use of percentages. In absolute CRPS, the in-sample benefit fell short just as consistently (Appendices~\ref{app:gap} and~\ref{app:domaingaps}).")
m.sub("The inner product takes the place of the cross-leverage. The approximation ignores",
      "The inner product takes the place of the cross-leverage. At the training origin it is a squared length, up to the scaling. At another origin the two gradients point in different directions, which usually makes it smaller, so less optimism is left. The approximation ignores")
m.sub("Only the difference between the two squared gradient norms remains, so the bias should shrink, though not always to zero.",
      "Only the difference between their squared lengths remains, so the bias should shrink, though not always to zero.")
# design
m.sub("and rotating these roles gives each date three in-sample losses and one held-out loss. We repeated the procedure four times with new splits and optimisation seeds.",
      "and rotating these roles gives each date three in-sample losses and one held-out loss. We repeated the procedure four times with new splits and optimisation seeds. Other series may train on a day that is held out for one of them. This would lower held-out errors most at the training origin, so that we would understate the gap. The calendar blocks used below exclude it.")
m.sub("Sampled windows come from anywhere in the history, as in the AutoGluon and Chronos-2 libraries \\citep{agcode,c2fit}.",
      "Sampled windows take their origin from anywhere in the record, as the AutoGluon and Chronos-2 libraries do \\citep{agcode,c2fit}, which here means up to 16:30.")
m.sub("They describe variation over these dates, splits and seeds and are not adjusted for multiple comparisons (Appendix~\\ref{app:uncertainty}).",
      "They describe variation over these dates, splits and seeds and are not adjusted for multiple comparisons. Intervals called conditional keep the fitted models fixed (Appendix~\\ref{app:uncertainty}).")
m.save()
