"""Write the new main.tex from the installed one: text blocks between markers are replaced, the rest is kept."""
from pathlib import Path
import re

P = Path("/tmp/claude-1018/s/533246995823/scratchpad/draft2/paper")
old = Path("/home/malzn/sense-energy/results/papers/icml_forecast_audit_archive/before_factors_revision_20261223/main.tex").read_text()
t = old


def swap(a, b, n=1):
    global t
    assert t.count(a) == n, (t.count(a), a[:90])
    t = t.replace(a, b)


def between(start, end, new):
    """Replace from start (inclusive) to end (exclusive)."""
    global t
    i = t.index(start)
    j = t.index(end, i + len(start))
    assert t.count(start) == 1, start[:80]
    t = t[:i] + new + t[j:]


swap("\\icmltitlerunning{Fine-Tuning at One Forecast Origin Biases In-Sample Backtests Toward That Origin}",
     "\\icmltitlerunning{In-Sample Backtests Can Hide the Value of Waiting}")
swap("\\icmltitle{Fine-Tuning at One Forecast Origin\\texorpdfstring{\\\\}{ }Biases In-Sample Backtests Toward That Origin}",
     "\\icmltitle{In-Sample Backtests Can Hide the Value of Waiting}")
swap("backtesting, optimism, look-ahead bias, leakage, fine-tuning, probabilistic forecasting}",
     "backtesting, optimism, in-sample evaluation, look-ahead bias, leakage, probabilistic forecasting}")

between("\\begin{abstract}", "\\section{Introduction}", r"""\begin{abstract}
Forecasters replay past dates to decide whether a later, better-informed forecast is worth waiting for. If the model was trained on those dates, the advantage of having seen them might seem to cancel, because both forecasts share the parameters and the outcome. It does not. A model learns an outcome through the input from which it was trained to predict it, and its in-sample error is most flattering for that input. For ridge regression with fixed inputs and independent noise of equal variance, the expected bias in squared error toward the training input is proportional to the squared distance between the two inputs, as the model weights them, plus the difference in their size. Fine-tuned networks follow the same pattern. The bias points toward the forecast origin used in training, grows with the learning rate summed over all passes and changes in a straight line as training dates move from one origin to the other. In-sample backtests undervalued the later forecast in all 24 combinations of three foundation models and eight datasets, by a median of 9\% of the held-out error. In a test planned in advance on new data the bias was 26 and 60\%, but at the default budgets of two libraries it was only 1.4 to 2.1\%. For hourly load, the default model search of a public library chose training windows that cause the bias in all ten runs. Holding out the target for every compared forecast avoids the bias, and training each target alike at every compared origin removes most of it.
\end{abstract}

""")

swap("The backtest is in-sample if the model was fine-tuned on the dates it is replayed on.", "The backtest is in-sample if the model was trained on the dates it is replayed on.")
swap("A model fine-tuned at 16:30 has seen each training day only from histories that end at 16:30.", "A model trained at 16:30 has seen each training day only from histories that end at 16:30.")
swap("The in-sample backtest therefore favours the origin used in training.", "The in-sample backtest therefore favours the forecast that the model was trained to make.")
swap("The backtest was off by 4.8 percentage points, about twice the benefit it was meant to measure.", "The backtest missed by almost twice the benefit it was meant to measure.")

between("\\begin{itemize}", "\\section{Related work}", r"""\begin{itemize}
\item \textbf{Optimism depends on the input.} For ridge regression, the expected bias between two forecasts of one outcome is a difference in distance from the mean training input plus a difference in size (Proposition~\ref{prop:terms}). A first-order argument suggests the same dependence for networks (Section~\ref{sec:method}).
\item \textbf{The bias is a product of two factors.} The first is the optimism acquired at the training origin, which grows with the learning rate summed over all passes and differs widely between models. The second is the share of it that is lost at the other origin, which depends on how far apart the two inputs lie. The product was positive in all 24 combinations of three foundation models and eight datasets and in a test fixed in advance on new data (Sections~\ref{sec:transfer}--\ref{sec:domains}).
\item \textbf{A target has to be held out, or trained alike at every compared origin.} The bias changes in a straight line with the share of dates trained at each origin, so dividing the dates only offsets two opposite biases. Training each target at both origins removes most of it (Section~\ref{sec:origins}).
\end{itemize}

""")
swap("Two forecast origins of one fine-tuned model meet that condition.", "Two forecast origins of one trained model meet that condition.")

between("\\section{Why optimism depends on the origin}", "\\subsection{Optimism at a second input}", r"""\section{Why optimism depends on the input}
\label{sec:method}

\subsection{The bias of a comparison}
\label{sec:trainrecords}

Consider a series recorded every half hour and a target day of 48 readings (Figure~\ref{fig:design}a). The \emph{early forecast} is made at 16:30 on the previous day from 336 readings. The \emph{update} is made at midnight from 351 readings, by the same model with the same parameters. Moving the origin from 16:30 to midnight lengthens the history by 15 readings and shortens the lead of every target reading, its distance from the origin, by 15 steps. With mean loss $L(s)$ at the early origin $s$ and $L(t)$ at the later origin $t$, the \emph{benefit} of updating is the percentage reduction $100\,[1-L(t)/L(s)]$.

Let $L_{\mathrm{in}}$ be the mean loss on dates used for training and $L_{\mathrm{out}}$ the mean loss on the same dates in fits that held them out. The \emph{optimism} at an origin is the difference $R(t)=L_{\mathrm{out}}(t)-L_{\mathrm{in}}(t)$, so that
\begin{equation}
 L_{\mathrm{in}}(s)-L_{\mathrm{in}}(t)=L_{\mathrm{out}}(s)-L_{\mathrm{out}}(t)-[R(s)-R(t)].
 \label{eq:offdiag}
\end{equation}
Optimism that is equal at the two origins cancels. We express what remains in per cent of the held-out loss of the early forecast and call it the \emph{bias} of the in-sample backtest,
\begin{equation}
 B=100\,\frac{R(s)-R(t)}{L_{\mathrm{out}}(s)}
 =\underbrace{100\,\frac{R(s)}{L_{\mathrm{out}}(s)}}_{\text{acquired}}\;\underbrace{\Big[1-\frac{R(t)}{R(s)}\Big]}_{\text{share lost}}.
 \label{eq:bias}
\end{equation}
A positive bias counts against the update, and the in-sample backtest favours the update only if its held-out benefit exceeds $B$. For a model trained at $s$, the first factor is the optimism acquired at the training origin and the second the share of it that is lost at the other origin. Changes in demand over time cannot produce the bias, because both sides use the same dates. The plain difference between the two percentage benefits is slightly larger and has no upper limit, because the in-sample loss in its denominator shrinks with training (Appendix~\ref{app:gap}).

""")

between("The first part is the covariance penalty of", "\\subsection{Fine-tuned networks}", r"""The first part is the covariance penalty of \citet{efron2004}, and the second follows by expanding the squares (Appendix~\ref{app:proof}). We call the first line of Equation~\eqref{eq:terms} the distance term and the second the size term. If every date is trained at $s$, the distance term is $\|x_i(s)-x_i(t)\|_G^2$, which is zero only if the two inputs coincide. The backtest then favours the training origin, unless the other input is so much longer that the size term outweighs the distance. If every date is trained at both origins with equal weight, $m_i$ lies halfway between the inputs, the distances cancel exactly and only the size term is left.

If a share $w$ of the dates is trained at $s$ and the rest at $t$, the distance term of each date still points toward its own training origin. Summed over all dates, the two groups leave a fraction $2w-1$ of it. As long as $G$ changes little with $w$, the bias is then a straight line in $w$. Nothing here is specific to forecast origins, so the proposition also covers a change in the length of the history.

A single new reading can set two inputs far apart. When inputs count back from the forecast origin, as in the models we study, each new reading moves all earlier ones by one position. In ridge regressions with $\lambda=1$ trained at 16:30 on two electricity datasets, about a third of the optimism is left after half an hour and less than a tenth at midnight (Figure~\ref{fig:transfer}). The proposition puts the share lost at midnight at 95\% in SENSE and 94\% in Portugal, and cross-fitting gives 93 and 96\%. Here the size term takes back about two fifths of the distance term. With every date trained at both origins, the predicted bias is below 1\% of the optimism at 16:30 and the cross-fitted one at most 3\% (Appendix~\ref{app:ridgedata}).

""")

between("where $k$ runs over the passes,", "\\section{Experimental design}", r"""where $k$ runs over the passes, the gradients are taken before each step, $\eta_k$ is the step size divided by the batch size and $P_k$ is the scaling applied by the optimiser. At the training origin the sum grows with the learning rate summed over the passes, which drives the first factor of Equation~\eqref{eq:bias}. The second depends on how much smaller the inner product is at the other input. The product has the form of $\Omega_i(t)$, with gradients in place of inputs, so a distance and a size term separate two origins here as well. The approximation ignores how the steps on different dates interact. We use it for the direction of the bias and its dependence on training and do not claim that it gives the size (Appendix~\ref{app:gradients}).

The argument makes predictions that Section~\ref{sec:application} tests. The bias should point toward whichever origin was used in training, grow with the summed learning rate however large the archive, change in a straight line with the share of dates trained at each origin and arise for any other change of input. Training every target at both origins should shrink it, though not always to zero, because the size term remains.

""")

swap("which would make us understate the gap.", "which would make us understate the bias.")
swap("To see how the gap scales, we also trained", "To see how the bias scales, we also trained")
swap("We therefore fixed the hypotheses of a confirmation in advance and tested them with TimesFM~2.5 on hourly traffic in Madrid and hourly load in 11 zones, with forecasts at 16:00 and midnight (Appendix~\\ref{app:confirm}). We had scored pretrained models on both datasets before but had not fine-tuned any on them.",
     "We therefore fixed the hypotheses of a confirmation in advance and tested them with TimesFM~2.5 on hourly traffic in Madrid and hourly load in 11 zones, with forecasts at 16:00 and midnight (Appendix~\\ref{app:confirm}). The plan is in the replication package, dated by us and not registered publicly.")

between("Figure~\\ref{fig:transfer} follows the optimism of Chronos-Bolt Tiny", "\\subsection{The bias appears for every model and dataset}", r"""Figure~\ref{fig:transfer} follows the optimism of Chronos-Bolt Tiny and Chronos-2 through the evening. It peaks at the origin used in training, whether that is 16:30 or midnight, and fades as the origin moves away.

In a backtest of a model trained at 16:30, the optimism missing at midnight counts against the update. In SENSE, Chronos-Bolt Tiny acquired an optimism of 8.6\% of the held-out loss at 16:30 and lost 53\% of it by midnight. The product is a bias of 4.6\% (95\% interval 3.1 to 6.7). Updating at midnight lowered CRPS by 2.5\% held out (0.0 to 5.0) but appeared to raise it by 2.3\% in-sample (Appendix Figure~\ref{fig:decision}). In Portugal the held-out benefit was 1.6\% ($-2.3$ to 6.9) and the bias 6.0\% (3.6 to 9.8). In both datasets the bias was larger than the benefit and better established. After training at midnight it was $-2.9$ and $-4.8$\%, so the update looked better than it was.

Such a backtest can mislead a choice. When each SENSE site kept or updated its forecast according to its in-sample losses, CRPS on later dates fell by 1.8\% relative to never updating, against 3.2\% when held-out losses decided or every site updated. In Portugal no rule was clearly best (Appendix~\ref{app:choicesites}).

The direction of the bias does not depend on the model. Across five configurations of four pretrained models on the two datasets, the bias was positive in all ten combinations after training at 16:30 and negative in all ten after training at midnight, with medians of 4.3 and $-2.5$\% (Appendix~\ref{app:crossmodels}). Leads 1 to 15, which a model trained at 16:30 uses at midnight without having trained them, do not explain it. Adding them to the loss changed the bias of Chronos-Bolt Tiny by at most 0.2 points (Table~\ref{tab:full}).

\subsection{Optimism is acquired with the summed learning rate}
\label{sec:passes}

\begin{figure*}[t]
\centering
\fig{factors}
\caption{\textbf{The bias is the optimism acquired in training times the share of it that is lost at the other origin.} \textbf{a,} Optimism at the training origin, in per cent of the held-out loss, against the learning rate summed over all passes, for models trained at 16:30 (geometric means of the two electricity datasets). Each model follows its own curve under constant, falling and default rates. Open symbols show Chronos-2 with low-rank adapters. \textbf{b,} Both factors for 40 comparisons after training at the earlier origin. Grey curves join points with a bias of 1, 3, 10 and 30\%. \textbf{c,} Bias with 95\% intervals for four training recipes on all days of a year. Circles mark training at 16:30 only, squares random origins (Chronos-Bolt Tiny) or rows from both origins (LightGBM).}
\label{fig:passes}
\end{figure*}

The first factor grows with every pass over a target. For three models on eight datasets, the median bias rose from 1.0\% after one pass to 12.3\% after 16. For Chronos-Bolt Tiny trained on every day of a year, it grew from about 1 to about 7\%, and with a sixteenth of the days it ended equally high (Appendix~\ref{app:passes}). A longer archive helps only because a fixed budget then covers each target fewer times.

The learning rate enters in the same way. Plotted against the rate summed over all passes, the optimism of each model falls close to one curve over about three orders of magnitude (Figure~\ref{fig:passes}a). At the same sum, a falling rate gave 0.94 to 1.13 times the optimism of a constant one. A rate of $10^{-4}$ mostly gave less than one of $10^{-5}$, down to a fifth for Chronos-2 (Appendix~\ref{app:size}). The model sets the height of the curve. At the same sum, Chronos-2 acquired three to five times the optimism of Chronos-Bolt Tiny with all weights trained, but less than a sixth of it with low-rank adapters (LoRA), the default for this model in AutoGluon.

Default budgets are small by this measure. AutoGluon trains Chronos-Bolt for 1,000 steps with batches of 32. This makes 88 passes over one year of daily targets from a single series, but only about two over the 80 or so series of each of our datasets. The bias was then 1.4\% in both SENSE (0.6 to 2.6) and Portugal (0.8 to 2.2), of the same order as the effect it distorts. Held out, the update lowered CRPS by 1.8\% in SENSE and raised it by 2.3\% in Portugal. The bias changed sign after training at midnight and stayed within 0.3\% of zero with random origins or sampled windows (Appendix~\ref{app:default}). Chronos-2 passes each target 12 to 20 times at the default settings of its library, though at a tenth of the learning rate, and had a similar bias of 2.1\% in SENSE (0.9 to 4.1) and 1.7\% in Portugal (0.5 to 4.1).

Validation at the training origin does not limit the bias. The held-out error of Chronos-Bolt Tiny at 16:30 kept falling through all 16 passes, whereas its mean over both origins was lowest after two to eight, where the bias was 1.6 to 4.4\%. Larger networks acquire more optimism per pass but need fewer passes, and at its lowest error Chronos-Bolt Base, with 205 million weights, had about the same bias (Appendix~\ref{app:size}).

Neither gradient descent nor pretraining is needed for the bias. LightGBM trained on rows of features built at 16:30, and updated by recomputing the features at midnight, had a bias of about 2\% at the library default and of 15.0 and 16.3\% with larger trees. Adding rows built at midnight cut the latter to 4.3 and 2.1\%. A forecaster who plans to update would add them, so the trees show the mechanism and say little about practice (Appendix~\ref{app:trees}).

\subsection{The share lost depends on how inputs shift}
\label{sec:lost}

The second factor is the share of the optimism that does not reach the other origin. In Figure~\ref{fig:transfer}, one new reading removes 14 to 20\% of the optimism of the two networks, and between 17 and 60\% is lost at the other end of the evening. Chronos-2 reads patches of 16 readings, and part of its optimism returns as the shift nears a whole patch, which groups the same readings as in training (Appendix~\ref{app:patches}).

The layout of the input decides how far a shift moves it. If every reading and target keeps its position at all origins, the inputs at two origins differ only in the new readings. The share of optimism left at midnight then rose from at most 10\% to more than 90\% for three small models trained from scratch, which had never used the new readings. For Chronos-Bolt Tiny it rose from 42 to 76\% in Portugal and from 46 to 60\% in SENSE, where hiding the new readings alone did as much (Table~\ref{tab:layout}).

Models differ less in this factor than in the first. Across the 40 comparisons of Figure~\ref{fig:passes}b, the share lost ranged from 23\% to almost all of the optimism, whereas the optimism acquired ranged from 1 to 68\% of the held-out loss. The first factor accounts for about four fifths of the variation in the logarithm of the bias.

""")

between("After training at the earlier origin, the in-sample gap was positive", "\\subsection{Training must treat the compared origins alike}", r"""After training at the earlier origin, the bias was positive for all three foundation models on all eight datasets, with intervals above zero and a median of 9.3\% (Figure~\ref{fig:domains}). The models share their data, so the 24 cases are not independent. A bias of this size distorts how much an update is worth even where both backtests favour it. For hourly temperature, updating reduced the CRPS of T0~gamma by 10.4\% in-sample and by 20.1\% held out.

The bias can also reverse a decision. This paper compares the two origins 330 times for models trained at the earlier one. In 170 of these comparisons the interval for the held-out benefit lay above zero. The in-sample backtest favoured the early forecast in 40 of them, and in 19 its interval excluded zero as well (Table~\ref{tab:reversals}). We found no case of the opposite error.

A test planned in advance confirmed the pattern on new data (Appendix~\ref{app:confirm}). TimesFM~2.5, which we had not used before, was trained at 16:00 on hourly traffic in Madrid and on hourly load in 11 zones of a utility. After the eight passes fixed beforehand, the bias against its midnight update was 26\% (21 to 31) for traffic, where the update was also 17\% worse on held-out days, and 60\% (49 to 68) for load. Validation at 16:00 would have stopped after four passes and one, with a bias of 16 and 15\%. Without four zones that share almost the same load curve, a split we had not planned, it was 54\%. The bias turned negative after training at midnight. With random origins it was 1.8 and 13.2\%, the second still above zero.

The bias is so large here mainly because of the model. After one pass, the optimism of TimesFM~2.5 at the training origin was 5 to 19\% of the held-out loss, against 1 to 4\% for Chronos-Bolt Tiny on the same data. It also kept only 10 to 23\% of it at midnight after eight passes (Appendix~\ref{app:crossed}).

The held-out estimate was the better guide to later dates (Table~\ref{tab:domainlater}). It missed the benefit observed there by 1.8 points in the median, against 9.8 for the in-sample estimate, and had the wrong sign in seven of the 24 cases, against 14. For traffic speeds, it missed a benefit of 7 to 10\%, because held-out dates still belong to the earlier period.

""")

swap("\\caption{\\textbf{In-sample backtests made the update look worse than it was for every model and dataset.} In-sample gap after training at the earlier origin only (circles), where every interval lies above zero, and when the origin alternated from one pass to the next (squares), where all but two intervals include zero. Validation chose the number of passes. Bars are 95\\% intervals. Table~\\ref{tab:windows} lists the forecast origins.}",
     "\\caption{\\textbf{In-sample backtests undervalued the update for every model and dataset.} Bias after training at the earlier origin only (circles), where every interval lies above zero, and when the origin alternated from one pass to the next (squares), where 15 of the 24 intervals include zero and the other nine still favour the early forecast. Validation chose the number of passes. Bars are 95\\% intervals.}")

between("\\subsection{Training must treat the compared origins alike}", "\\subsection{The real benefit of updating shrinks as well}", r"""\subsection{Training must treat the compared inputs alike}
\label{sec:origins}

\begin{figure*}[t]
\centering
\fig{origin_split}
\caption{\textbf{Dividing the dates between two origins offsets two opposite biases, whereas alternating the origin of each target removes most of both.} \textbf{a,} Bias against the share of dates trained at 16:30 instead of midnight. Over all dates it follows the dashed line between the single origins, but the dates trained at each origin keep their own bias. Thin lines show five pretrained configurations on two electricity datasets, thick lines their medians. \textbf{b,} Every target alternates between the origins, which shrinks both biases. Points are datasets.}
\label{fig:exposure}
\end{figure*}

Dividing the dates between two origins is not enough. Figure~\ref{fig:exposure}a tests the straight line that the proposition predicts for the share of dates trained at 16:30. For five pretrained configurations on the two electricity datasets, the bias over all dates lay within 1.3 points of the line between the two single origins and within 0.5 on average. With 70\% of the dates at 16:30, the distance term alone would leave 40\% of the bias. About half was left, because training at midnight biased the backtest less than training at 16:30. At equal shares, the bias over all dates was close to zero only because two groups offset each other. Dates trained at 16:30 had a median bias of 5.8\% and dates trained at midnight one of $-4.3$\%, so any selection with more dates from one origin would be biased again. For two small models trained from random weights, the bias sagged up to 3.5 points below the line (Appendix~\ref{app:matched}).

Training every target at both origins removes most of the bias, because the distance term of each target cancels. Alternating the origin from one pass to the next reduced the median absolute bias across the 24 cases from 9.3 to 1.2\% (Figure~\ref{fig:domains}), and from 12.3 to 1.2\% when both schedules ran for exactly 16 passes. Nine intervals still exclude zero, all on the side of the early forecast. COVID-19 cases kept the most, with 3.6 to 12.3\% left for the three models. [[SIZEMAIN]] On the electricity datasets, random origins left 1.0 to 2.2\%. Sampled windows left 0.4 to 0.8\%, because they are spread over the whole record and train each target rarely.

A fair comparison does not make the scores right. After 16 passes, in-sample errors were too low by about a tenth of the held-out loss under either schedule (Appendix~\ref{app:domaingaps}).

The same reasoning applies to other inputs that differ between two forecasts. We tested context length with Chronos-Bolt Tiny. Held out, the full history of 336 readings lowered CRPS at 16:30 by 35.9\% in SENSE and 26.0\% in Portugal compared with the last 96 alone. After four passes with the full history, the in-sample backtest was biased toward it by 2.2\% in both datasets. Training on the last 96 readings alone turned the bias around, to 1.4 and 1.2\% in their favour (Table~\ref{tab:context}). Random origins, which protect a comparison of origins, do not help here, because they always provide at least 335 readings. With the default budget they left a bias of 1.0\% (0.1 to 2.1) and 0.8\% (0.2 to 1.9) toward the full history.

""")

between("Before fine-tuning, updating Chronos-Bolt Tiny at midnight reduced CRPS on later dates by almost 8\\% in both datasets.", "\\section{Discussion}", r"""Before fine-tuning, updating Chronos-Bolt Tiny at midnight reduced CRPS on later dates by almost 8\% in both datasets. Fine-tuning at 16:30 improved both forecasts, but the early one more, and left a benefit of 3.2\% in SENSE and 1.2\% in Portugal (Table~\ref{tab:policy}). Chronos-2 lost nothing in SENSE and about a third in Portugal. Across the eight datasets, the benefit shrank in 17 of 24 cases (Table~\ref{tab:domainlater}).

A held-out backtest of such a model is free of the bias, but it measures how well this model uses the new readings, which can be much less than they are worth. For Chronos-Bolt Tiny, retraining at midnight more than doubled the benefit. A model trained at both origins can serve both forecasts. Across the eight datasets, alternating the origin lowered the CRPS of the update in 22 of 24 cases, by a median of 2.7\% (Appendix Figure~\ref{fig:laterdomains}). The early forecast can suffer, however. With the default budget, random origins raised the CRPS of Chronos-Bolt Tiny at 16:30 by 1.8 and 2.6\%.

""")

between("\\paragraph{Hold out the target at every compared origin.}", "\\clearpage\n\\hypertarget{declstart}", r"""\paragraph{Hold out the target for every compared forecast.}
Two forecasts of one outcome can carry different amounts of optimism, so the outcome has to be held out for both. Cross-fitting does this while every date still trains some of the fits. Purging the evaluation period from the training data or replaying archived forecasts is equally safe.

\paragraph{Or train alike on every compared input.}
If in-sample errors have to be compared, each target should have been trained equally often with every input in the comparison. A single origin in between is not enough. After 16 passes at ten times the usual learning rate, targets trained only at 17:00 still favoured the 16:30 forecast over the one at midnight by 18\% (Appendix~\ref{app:neither}).

\paragraph{In-sample errors are no substitute.}
We looked for a sign of the bias that needs no held-out dates and found none that could replace them (Appendix~\ref{app:checks}). The in-sample error dips at the training origin, but so does the held-out error to a lesser degree, and in the planned test models trained at random origins dipped at the edge of their range. An estimate from the gradients of one fit had the right sign in all 24 cases. Its size was 0.6 to 6.2 times the measured bias for two models and typically 8 to 43 times for the third.

\paragraph{Where the bias arises.}
Most software avoids the bias between forecast origins by default. Of 15 forecasting libraries, twelve train on random or on all origins (Appendix~\ref{app:libraries}). The bias threatens models that leave these defaults, such as one trained for a daily deadline or a network whose training windows lie a day apart. In our example, the search validates each configuration at its own training origins and so judged daily windows at midnight alone. Scored at every hour of the same month, hourly windows had the lower error in all ten runs (Appendix~\ref{app:example}). Nine libraries can score a fitted model on its training dates, and we found no warning that this favours the training origin. A study that compares origins should state where its training windows start.

\paragraph{Limitations.}
The proposition is exact only for ridge regression with fixed inputs and independent noise, and for networks our argument gives no reliable size. Our medians describe our settings, because the size of the bias depends on the model, the data and the training. Whether series seen in pretraining bias such comparisons remains open, because our one test, a small model trained from random weights, was inconclusive (Appendix~\ref{app:context}). The audit was coded once, by an AI agent.

\section{Conclusion}

A model remembers an outcome best from the input with which it learned it. A backtest on training dates therefore favours the forecast that the model was trained to make, even though both forecasts share the model and the outcome. The bias grows with the optimism that training builds up and with the share of it that the other input does not receive. It extends to other changes of input and disappears when the target is held out for every forecast that is compared.

""")
swap("A model that has seen a target from one forecast origin can favour that origin even when another would be more accurate in use.",
     "An in-sample backtest can favour the forecast origin used in training even when another would be more accurate in use.")
swap("Anthropic Claude contributed to the analysis of the in-sample gap by training origin,", "Anthropic Claude contributed to the analysis of the in-sample bias by training origin,")
swap("The two networks still have 40 to 83\\% of their optimism at the far end of the evening, the ridge regression ($\\lambda=1$) less than a tenth. Chronos-2 reads patches of 16 readings, and its curve rises again as the shift nears a whole patch, which groups the same readings as in training (Appendix~\\ref{app:patches}). For the ridge, the closed form from a single fit (Appendix~\\ref{app:deletion}) agrees with cross-fitting (open circles) to within five percentage points.",
     "The two networks still have 40 to 83\\% of their optimism at the far end of the evening, the ridge regression ($\\lambda=1$) less than a tenth. For the ridge, the removal formula of Appendix~\\ref{app:deletion}, which needs only one fit, agrees with cross-fitting (open circles) to within five percentage points.")
swap("3. Why optimism depends on the forecast origin}", "3. Why optimism depends on the input}")
swap("Among 30 recent studies, two train at one fixed origin although others were possible, and two more may do so (Appendix~\\ref{app:audit}). None of these studies or of 16 tutorials compares forecast origins for the same target, so we cannot say how common the mistake is, and our results are meant as a warning.",
     "None of the 30 recent studies and 16 tutorials that we read compares forecast origins for the same target (Appendix~\\ref{app:audit}), so we cannot say how common the mistake is, and our results are meant as a warning.")
swap(" In applied work, overlap between training and evaluation data is a common source of overstated accuracy \\citep{kapoor2023}.", "")
swap("The non-overlapping dates are few. After training at 16:30, the chosen checkpoints had passed over them 4 to 8 times for Chronos-Bolt Tiny and 22 to 36 times for Chronos-2 (medians). To see how the bias scales, we also trained",
     "The non-overlapping dates are few, so each was used many times. To see how the bias scales, we also trained")
import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from reader_main import edit  # noqa: E402
t = edit(t)
assert "gap" not in re.sub(r"\\ref\{[^}]*\}|\\label\{[^}]*\}", "", t).replace("app:gap", ""), [m.start() for m in re.finditer("gap", t)]
(P / "main.tex").write_text(t)
print(len(t.split()), "words", t.count("[["), "open")
