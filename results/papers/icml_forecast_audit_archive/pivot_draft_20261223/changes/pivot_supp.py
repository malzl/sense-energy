"""Build the restructured appendix from the installed one (draft3). Every replacement must match exactly once."""
import re, subprocess, sys
S="/tmp/claude-1018/s/533246995823/scratchpad/"
t=open(S+"draft3/paper/supplements.tex").read()

def sub(a,b,n=1):
    global t
    assert t.count(a)==n,(t.count(a),a[:120])
    t=t.replace(a,b)

def rows(name):
    out=subprocess.run(["/home/malzn/sense-energy/.venv/bin/python","-B","practice/tables.py",name],cwd=S+"stage/replication",capture_output=True,text=True,check=True).stdout
    assert out.startswith(f"%{name}\n"); return out.split("\n",1)[1].rstrip("\n")

# ---------------------------------------------------------------- sections
parts=re.split(r"(?=^\\section\{)",t,flags=re.M)
head,parts=parts[0],parts[1:]
sec={re.search(r"\\label\{(app:\w+)\}",p).group(1):p for p in parts}
assert list(sec)==["app:data","app:ridge","app:half","app:regime","app:confirm","app:crossmodels","app:four","app:domains","app:context","app:checks","app:audit"],list(sec)

# ---------------------------------------------------------------- B. plans
plans=r"""\section{Experiments, plans and outcomes}
\label{app:plans}

Table~\ref{tab:plans} lists the predictions that we had written down before the fits, and what became of them. Table~\ref{tab:unplanned} lists the experiments and analyses for which we had written none. The plans are in the replication package. We dated them ourselves and did not register them publicly. Except for the confirmation, each plan was written with the results of earlier experiments on the same data in view, so a prediction that held there is weaker evidence than one that held in the confirmation. The predictions about the bias refer to the difference between the two percentage benefits (Appendix~\ref{app:gap}). We adopted the bias of Equation~\eqref{eq:bias} after the results, because that difference has no upper limit. The outcomes agree for both measures except where the table says otherwise.

\begin{table}[!htbp]
\centering\footnotesize
\caption{\textbf{Of 28 written predictions, 21 held, three held in part and four failed.} All were written before the fits that they concern, and the dates are those of the plans in December 2026. In the confirmation, the first three predictions were the primary ones.}
\label{tab:plans}
\setlength{\tabcolsep}{4pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}>{\ragged}p{0.24\linewidth}>{\ragged}p{0.49\linewidth}>{\ragged}p{0.225\linewidth}@{}}
\toprule
Experiment & Prediction & Outcome\\
\midrule
Main experiment, Chronos-Bolt Tiny (App.~\ref{app:half}), 20~Dec. & In-sample and later benefits have opposite signs after training at 16:30 & Held\\
 & The bias stays positive with all 63 leads in the loss & Held\\
 & Retraining at midnight gains more than updating alone & Held\\
 & Optimism is largest at the training origin, lower after one reading and lower still after seven, and does not clearly return 16 readings after 16:00 & Held\\
 & Fixed positions bring optimism at the two origins closer together & Held in Portugal, unclear in SENSE\\
 & Sampled windows and random origins reduce the bias, and sampled windows cost more accuracy at 16:30 & Held\\
\addlinespace[2pt]
Main experiment, Chronos-2 (App.~\ref{app:half}), 21~Dec. & Random origins leave a smaller bias than a single one & Held\\
 & Chronos-2 loses less than Chronos-Bolt Tiny by updating without retraining & Held\\
 & Accuracy gained on later dates carries over to midnight better than optimism & Held in SENSE, failed in Portugal\\
\addlinespace[2pt]
TimesFM~3.0 and T0~gamma on electricity (App.~\ref{app:domains}), 21~Dec. & The bias is positive after training at the earlier origin and smaller when the origin alternates & Held\\
\addlinespace[2pt]
Default budget (App.~\ref{app:default}), 22~Dec. & The bias is positive after training at 16:30, negative after training at midnight and below one point with random origins or sampled windows & Held\\
\addlinespace[2pt]
Passes and archive size (App.~\ref{app:passes}), 22~Dec. & With 16 times as many dates, the bias changes by less than a factor of two for up to four passes & Failed by the planned measure (2.20), borderline by the bias (1.98)\\
 & With a fixed number of steps, the bias falls as dates are added & Held\\
\addlinespace[2pt]
Boosted trees (App.~\ref{app:trees}), 22~Dec. & The bias of the larger model is positive & Held\\
\addlinespace[2pt]
Context length (App.~\ref{app:context}), 22~Dec. & The bias favours the history used in training & Held\\
\addlinespace[2pt]
Pretraining (App.~\ref{app:context}), 22~Dec. & Without pretraining, the bias between origins is below one point & Held, with wide intervals\\
 & The bias toward the full history is clear in both datasets & Failed\\
 & Mixed histories cut this bias by more than half & Failed\\
\addlinespace[2pt]
Confirmation (App.~\ref{app:confirm}), 22~Dec. & After eight passes at 16:00 the bias is positive & Held\\
 & After eight passes at midnight it is negative & Held\\
 & With random origins it is less than half as large as after training at 16:00 & Held\\
 & It grows from the first to the eighth pass & Held\\
 & The in-sample error dips most at 16:00 after training there & Held\\
 & It does not do so with random origins & Failed\\
 & Optimism is higher one patch before the training origin than four hours to either side of that point & Held\\
\addlinespace[2pt]
Library example (App.~\ref{app:example}), 23~Dec. & The bias is positive with daily windows and less than half as large with hourly ones & Held\\
 & Scored at common origins, hourly windows have the lower validation loss in most runs & Held at every hour, failed at midnight alone\\
\addlinespace[2pt]
Norm term in networks (App.~\ref{app:gradients}), 23~Dec. & Three named cases lose a larger estimated share of optimism than the median case, and estimate and measurement are positively correlated & Held\\
\bottomrule
\end{tabular*}
\end{table}

\begin{table}[htbp]
\centering\footnotesize
\caption{\textbf{For the other experiments and analyses we had written no prediction.} The right column says when we decided on them.}
\label{tab:unplanned}
\setlength{\tabcolsep}{4pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}>{\ragged}p{0.60\linewidth}>{\ragged}p{0.37\linewidth}@{}}
\toprule
Experiment or analysis & Decided\\
\midrule
Eight datasets (App.~\ref{app:domains}) & 21~Dec., before any score on the new datasets. The plan was last edited three minutes after the first fits had started\\
\addlinespace
Chronos-Bolt models of other sizes (App.~\ref{app:size}), Chronos-2 with default settings (App.~\ref{app:default}), trees at the library default, trained at midnight and at both origins (App.~\ref{app:trees}), how often the default search picks daily windows (App.~\ref{app:example}) & 22 and 23~Dec., before the fits\\
\addlinespace
Exchange of model and data (App.~\ref{app:crossed}) & 22~Dec., after the confirmation and before its own fits\\
\addlinespace
Shares of dates (App.~\ref{app:matched}), comparisons in which the backtests disagree (App.~\ref{app:reversals}) & 23~Dec., after a first look at the stored losses\\
\addlinespace
Audit (App.~\ref{app:audit}) & Rules before any title was read, two search strings after the first titles\\
\addlinespace
Ridge regressions (App.~\ref{app:ridgedata}), input layouts (App.~\ref{app:layout}), hourly temperature (App.~\ref{app:weather}), learning rates and adapters (App.~\ref{app:size}), comparison across models (App.~\ref{app:crossmodels}), positions (App.~\ref{app:four}) & Exploratory. The focus on 16 passes in App.~\ref{app:four} was chosen after the results\\
\addlinespace
Accuracy by forecast origin and its correlation with optimism (App.~\ref{app:skill}), hourly against daily windows in cross-fitting (App.~\ref{app:example}), similar load zones and the number of passes that validation would choose (App.~\ref{app:confirm}), validation at one origin and common weights (App.~\ref{app:domaingaps}), gradient estimates for TimesFM~2.5 trained at 16:00 and the remaining bias against the level of error (App.~\ref{app:gradients}) & After the results of the experiments to which they belong\\
\bottomrule
\end{tabular*}
\end{table}

"""

# ---------------------------------------------------------------- C. library example (from the audit section)
t=sec["app:audit"]
i=t.index("\\subsection{An example in an unmodified library}")
old_example,t=t[i:],t[:i]
table=old_example[old_example.index("\\begin{table}"):]
cap=r"\caption{\textbf{With the training windows chosen by the default search, in-sample forecasts from the library make the noon update look far worse than it is.} "
assert table.count(cap)==1
table=table.replace(cap,r"\caption{\textbf{With the training windows chosen by the default search, waiting until noon brings nothing on held-out days and looks harmful in-sample.} ")
example=r"""\section{A default search on hourly load}
\label{app:example}

\paragraph{Search.}
We used NeuralForecast 3.4.1 without changes and the hourly load of Appendix~\ref{app:confirm}, leaving out three of the four similar zones. One model forecasts the load between noon and midnight, first at midnight and again at noon. The automatic search for the NHITS network \citep{nhits} draws ten configurations and keeps the one with the lowest validation loss. We ran it with a horizon of 24 hours, the last 28 days of the first year for validation and every other setting at its default, for ten seeds. Each configuration spaces its training windows either an hour or a day apart. In the second case every training forecast starts at midnight, because the series do. The search chose windows a day apart in all ten runs, although only three to seven of the ten configurations in a run had them.

The searches for other networks of the library have the same choice. For 30 of 36 models, one of the two spacings on offer equals the forecast horizon (Appendix~\ref{app:libraries}). We read this from the code and ran only the search for NHITS.

\paragraph{Validation.}
The search validates each configuration at its own spacing, so the losses it compares refer to midnight alone in one case and to every hour of the day in the other. To see how much this matters, we fitted the ten chosen configurations again as in the search, each with both spacings, and scored all of them on the same 28 validation days (Figure~\ref{fig:library}b). In the comparison that the library makes, daily windows had the lower loss for all ten configurations, and the loss of hourly windows was 10 to 28\% higher. Scored at every hour, hourly windows had the lower loss for all ten, by 26 to 48\%. Scored at midnight alone, daily windows had the lower loss for nine of the ten. The search thus prefers daily windows because it scores them only at the origin where they were trained.

\paragraph{Cost of daily windows.}
We then fitted each chosen configuration to four fifths of the year in rotation, holding out blocks of 28 days, once with each spacing. On held-out days, hourly windows lowered the error by 38\% at noon (27 to 47) and by 6\% at midnight (0.9 to 10.6). On the validation days, in contrast, daily windows had won at midnight. The two comparisons differ in their days and in their training data. On these 28 days, by which the search had chosen each configuration for its loss with daily windows, hourly windows were only 1\% better at midnight in cross-fitting, against 7\% on all other days. The fits of the search also saw no day after the validation days, whereas cross-fitting trains on days before and after a held-out block.

\paragraph{In-sample backtest.}
The in-sample forecasts come from the function \texttt{predict\_insample} and all others from \texttt{cross\_validation} applied to the fitted model. With windows a day apart, the in-sample backtest suggested that the noon update raises the error from 6.1 to 12.0\% of the mean load (Table~\ref{tab:example}). On the same days held out, the two forecasts were about equally accurate, at 11.6 and 12.0\%. The bias against the update was 47.9\% (29.9 to 64.2). It was positive in every run and ranged from 14 to 90\%, the largest for a network whose in-sample error at midnight had fallen to 1.0\%. With windows an hour apart, the bias was 3.0\% (1.2 to 5.5). The two backtests then put the benefit of the update at 30.6 and 31.3\%. These percentages differ by less than the bias, because the in-sample error of the midnight forecast, by which the first is divided, was also too low.

Daily windows leave a single training origin, and there are 24 times fewer of them. Because the budget is a number of steps, the network passes over them 61 to 727 times instead of 3 to 31 times. It starts from random weights, so the bias does not need pretraining.

"""+table.rstrip("\n")+"\n\n"

# ---------------------------------------------------------------- M. audit
sub("We looked for backtests that compare forecast origins on training dates. Inclusion criteria,",
    "We examined how recent studies and tutorials describe their training origins and whether they compare forecast origins. Inclusion criteria,")
a=t.index("No item compares forecast origins for the same target,"); b=t.index("An AI agent coded every item once")
null=t[a:b]; t=t[:a]+t[b:]
sub(r"\caption{\textbf{No study or tutorial in the sample compared forecast origins for the same target.} ",
    r"\caption{\textbf{Many studies and tutorials do not state their training origins, and none compares forecast origins for the same target.} ")
a=t.index("The training origins are often left open. Eleven studies"); b=t.index("\\subsection{Libraries}")
t=t[:a]+r"""\paragraph{Training origins.}
Eleven of the 30 studies and 12 of the 16 tutorials do not say where their training windows start. For eight of these tutorials the code of the library shows that windows start at random or at every step, and for the other four the code is not public.

Four studies are coded as training at one fixed origin. Two of them fit a separate model to each hour or block of hours, with one row per day. The other two fine-tune foundation models and give a spacing of one or four days without saying that it holds for the training windows. A second AI agent, which did not know the codes, read the four texts again and also found the spacing unclear in these two. A stricter reader would code them as not stated.

\paragraph{Comparisons of forecast origins.}
"""+null.strip()+r""" Of the 11 studies without stated training origins, nine evaluate on later dates only. One tutorial chooses its checkpoint on the last window of the series used for training, although it reports its error on later dates.

"""+t[b:]
sub("Appendix~\\ref{app:example} shows what follows from this in one case.","Appendix~\\ref{app:example} shows what followed in one case.")
sec["app:audit"]=t.rstrip("\n")+"\n"

# ---------------------------------------------------------------- D. optimism at a second input
t=sec["app:ridge"]
sub("The held-out loss predicted from a single fit differed",r"""\begin{figure}[htbp]
\centering
\fig{origins}
\caption{\textbf{Optimism peaks at the training origin and falls faster in ridge regression than in the fine-tuned networks.} Optimism at each half-hourly origin as a percentage of its value at the training origin, for models trained at 16:30 and at midnight on two electricity datasets. At the far end of the evening, the two networks (CRPS) still have 40 to 83\% of it and the ridge regression (squared error, $\lambda=1$) less than a tenth. For the ridge, the removal formula of Appendix~\ref{app:deletion}, which needs only one fit, agrees with cross-fitting (open circles) to within five percentage points. Shading shows 95\% intervals.}
\label{fig:transfer}
\end{figure}

The held-out loss predicted from a single fit differed""")
sub("The one exception is Chronos-Bolt Tiny in Portugal after training at 16:30, whose share is lowest at midnight.",
    "The one exception is Chronos-Bolt Tiny in Portugal after training at 16:30, whose share is lowest at midnight. The accuracy of Chronos-2 on later dates follows the same course, with the largest loss in mid-evening (Table~\\ref{tab:skill}).")
sec["app:ridge"]=t

# ---------------------------------------------------------------- E. main experiment
t=sec["app:half"]
sub("The plans of our experiments stated their hypotheses for the gap. We checked them for both measures. The outcome of one depends on the measure. The bias changed by less than a factor of two with the length of the archive, though only just, and the gap by more (Appendix~\\ref{app:passes}).",
    "Our plans stated their predictions for the gap, and Table~\\ref{tab:plans} gives their outcomes.")
sub("On the eight datasets of Section~\\ref{sec:domains} the choice matters little.","On the eight datasets of Appendix~\\ref{app:domains} the choice matters little.")
sub("\\subsection{Estimation across forecast origins}\n",r"""\subsection{Accuracy across forecast origins}
\label{app:skill}

Figure~\ref{fig:specialise} compares models trained at one origin with the same model trained at random origins, at every half hour from 16:00 to midnight. The reference has the same number of steps, the same dates and the same validation rule. Table~\ref{tab:skill} gives its values at the two ends. At their own origin, the models trained at one origin were clearly better than the reference in one of eight cases and clearly worse in one. From there to the other end of the evening, the excess error rose in all eight, with an interval above zero in seven. The largest loss lay within two hours of the other end for Chronos-Bolt Tiny, and between 20:00 and 21:30 for Chronos-2.

The loss of accuracy follows the loss of optimism. Over the 17 origins, the excess error on later dates and the share of optimism left, measured on training dates, had a correlation between $-0.83$ and $-0.98$. The two quantities come from different dates and share only the fitted models. The 17 origins of a curve are not independent, so the intervals in the table resample repetitions, series and periods and not origins.

All of these models forecast later dates better than the pretrained model at every origin. Across the eight cases and 17 origins, fine-tuning lowered CRPS by 3.0 to 23.8\% relative to the initial weights, but by less than it could have where the model had not been trained.

\begin{table}[htbp]
\centering\footnotesize
\caption{\textbf{Accuracy falls away from the training origin in step with optimism.} Excess CRPS on later dates relative to the same model trained at random origins (\%), at the training origin and at the other end of the evening (midnight after training at 16:30 and 16:30 after training at midnight). The next two columns give the increase from the training origin to the other end and to the worst of the 17 origins. The worst origin is found in the data and again in every resample, so this column is positive by construction. The last column is the correlation over the 17 origins between the excess CRPS and the share of optimism left. Brackets give 95\% intervals.}
\label{tab:skill}
\setlength{\tabcolsep}{2pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lllrrrrr@{}}
\toprule
& & & \multicolumn{2}{c}{Excess CRPS (\%)} & \multicolumn{2}{c}{Increase (points)} & \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Model & Dataset & Trained at & Own origin & Other end & Other end & Worst origin & Correlation\\
\midrule
"""+rows("skill")+r"""
\bottomrule
\end{tabular*}
\end{table}

\subsection{Estimation across forecast origins}
""")
sec["app:half"]=t

# ---------------------------------------------------------------- F. passes, archive size, budgets
t=sec["app:regime"]
sub(" The analysis plan, with hypotheses, was written before the first fit and is in the replication package. It is a planned follow-up and not a blind test, because the results of the other experiments were known.","")
sub("We had predicted that 16 times as many dates would change the gap in percentage points by less than a factor of two for up to four passes. This prediction failed. After one pass the factor was 2.20 in SENSE and 2.02 in Portugal, and after two passes it was 2.19 in SENSE. For the bias, which we adopted as a measure after seeing these results, the same factors were 1.98, 1.80 and 1.93, so by this measure the outcome is borderline. The intervals for the differences between the two archives include zero after every number of passes. As predicted, the bias fell with the number of dates when the number of steps was fixed.",
    "At the same number of passes, 16 times as many dates changed the bias by up to a factor of 1.98, reached in SENSE after one pass, and the difference between the two percentage benefits by up to 2.20. This contradicts our prediction of less than two for the second measure (Table~\\ref{tab:plans}). The intervals for the differences between the two archives include zero after every number of passes. With a fixed number of steps, the bias fell as dates were added.")
sub("We had predicted a positive bias after training at 16:30, a negative one after training at midnight, both with intervals that exclude zero, and less than one point with random origins or sampled windows. This held in both datasets. After training at 16:30,","After training at 16:30,")
sub(" We had planned this fit without a separate prediction.","")
sub("We trained the three larger Chronos-Bolt models like Chronos-Bolt Tiny on a sixteenth of the days and had made no prediction.","We trained the three larger Chronos-Bolt models like Chronos-Bolt Tiny on a sixteenth of the days.")
sub("Figure~\\ref{fig:passes}a plots optimism","Figure~\\ref{fig:training}b plots optimism")
sub("We had predicted a positive bias for the larger model, with an interval above zero, and found it in both datasets (Table~\\ref{tab:trees}). After training at 16:30 it was 15.0\\% in SENSE and 16.3\\% in Portugal,",
    "The larger model had a clear bias in both datasets (Table~\\ref{tab:trees}). After training at 16:30 it was 15.0\\% in SENSE and 16.3\\% in Portugal,")
sub("We had made no prediction for the library default, whose bias was 2.1 and 1.9\\%.","The library default had a bias of 2.1 and 1.9\\%.")
sub("We had also planned two further ways of training the larger model, again without a prediction. Training at midnight turned the bias around,","Training the larger model at midnight turned the bias around,")
sub("A forecaster who plans to update would build the rows in this way. The model trained at 16:30 only therefore shows that the bias needs neither gradient descent nor pretraining, and not how often it occurs.",
    "A forecaster who plans to update would build the rows in this way. The bias therefore needs neither gradient descent nor pretraining.")
sec["app:regime"]=t

# ---------------------------------------------------------------- G. confirmation
t=sec["app:confirm"]
sub("The plan and all later notes are in the replication package. We dated them ourselves and did not register them publicly.","The plan and all later notes are in the replication package (Table~\\ref{tab:plans}).")
sub("We had noticed these zones before the first fit but had not planned to analyse them separately. Their bias","Their bias")
sub(" We read these numbers of passes off the held-out days themselves, and they were not part of the plan."," These numbers of passes were read off the held-out days themselves.")
sub(", although we had not planned this comparison.",".")
sub("This bias is several times as large as that of the models in Section~\\ref{sec:domains} after as many passes. Across those three models and eight datasets,","This bias is several times as large as that of the three models on the eight datasets of Appendix~\\ref{app:domains} after as many passes. There,")
sub(" We decided on this comparison after the results above and predicted no direction.","")
sec["app:confirm"]=t

# ---------------------------------------------------------------- H. comparison across models
t=sec["app:crossmodels"]
a=t.index("Table~\\ref{tab:factors} lists the comparisons of Figure~\\ref{fig:passes}b."); b=t.index("\\begin{table}[htbp]",a)
t=t[:a]+r"""Figure~\ref{fig:factors} and Table~\ref{tab:factors} give the two factors of Equation~\eqref{eq:bias} for 40 comparisons. They cover the main experiments in which validation, a library or a plan had fixed the training budget, always for models trained at the earlier origin. The 28 validated fits of Table~\ref{tab:crossmodels} are not among them. The optimism acquired ranged from 1 to 68\% of the held-out loss and the share lost at the other origin from 23\% to almost all of it.

\begin{figure}[htbp]
\centering
\includegraphics[width=0.62\linewidth]{figures/factors.pdf}
\caption{\textbf{Comparisons differ more in the optimism acquired than in the share of it that is lost.} Both factors of the bias for the 40 comparisons of Table~\ref{tab:factors}, after training at the earlier origin. NHITS belongs to the library example of Appendix~\ref{app:example}. Grey curves join points with a bias of 1, 3, 10 and 30\%.}
\label{fig:factors}
\end{figure}

"""+t[b:]
sec["app:crossmodels"]=t

# ---------------------------------------------------------------- I. positions
t=sec["app:four"]
sub(" We chose retrospectively to focus on the results after 16 passes."," We focus on the results after 16 passes.")
sec["app:four"]=t

# ---------------------------------------------------------------- J. eight datasets
t=sec["app:domains"]
sub("Sections~\\ref{sec:domains} and~\\ref{sec:origins} report experiments on 9,030 earlier","Sections~\\ref{sec:skill} to~\\ref{sec:alike} report experiments on 9,030 earlier")
sub("Table~\\ref{tab:domainbenefits} gives the estimates behind Figure~\\ref{fig:domains}.","Table~\\ref{tab:domainbenefits} gives the estimates behind the lower half of Figure~\\ref{fig:updates}.")
sub("like the two groups in Figure~\\ref{fig:exposure}a.","like the two groups in Figure~\\ref{fig:divided}.")
sub("After 16 passes the signs of the halves differed in six, and one of the 24 intervals for the difference excluded zero.\n",r"""After 16 passes the signs of the halves differed in six, and one of the 24 intervals for the difference excluded zero. Figure~\ref{fig:halves} shows both halves for the validated number of passes.

\begin{figure}[htbp]
\centering
\includegraphics[width=0.62\linewidth]{figures/halves.pdf}
\caption{\textbf{After several alternating passes, it hardly matters which origin a target met first.} Bias of the in-sample backtest under the alternating schedule for the targets first trained at the earlier origin, for those first trained at the later one and for all targets, after the validated number of passes. Each point is one of the eight datasets, and lines span their range.}
\label{fig:halves}
\end{figure}
""")
sub("Fine-tuning at the earlier origin improved both forecasts but the early one more. It reduced the CRPS of the early forecast in 19 comparisons and of the update in 20, by medians of 6.3\\% and 3.1\\%. As a result, the benefit of updating was smaller than with the pretrained model in 17 of 24 comparisons, and ten of the 24 intervals for the change lay below zero and none above.",
    "Fine-tuning at the earlier origin usually improved both forecasts, but the early one more. It reduced the CRPS of the early forecast in 19 comparisons and of the update in 20, by medians of 6.3\\% and 3.1\\%. As a result the benefit of updating fell. Ten of the 24 intervals for its change lie below zero and none above (Figure~\\ref{fig:updates}). For transactions with Chronos-Bolt Tiny, the early forecast improved by 12.1\\% and the update by 2.4\\%.")
sec["app:domains"]=t

# ---------------------------------------------------------------- K. context length
t=sec["app:context"]
sub("as the training origin does in Section~\\ref{sec:real}","as the training origin does in Section~\\ref{sec:skill}")
sub(" We had predicted that the first version would overstate the benefit of the full history in both datasets and that mixed lengths would cut this bias by more than half.","")
sub("Neither prediction held, and the test is inconclusive. After training on the full history,","The test is inconclusive, and our two predictions about the history failed (Table~\\ref{tab:plans}). After training on the full history,")
sub("As predicted, the bias between 16:30 and midnight stayed","The bias between 16:30 and midnight stayed")
sec["app:context"]=t

# ---------------------------------------------------------------- L. checks without held-out dates
t=sec["app:checks"]
sub("Equation~\\eqref{eq:gradient} predicts how optimism falls as the origin moves away from the training origin, and how large it is. The decline was right in half of the cases that we tested. The size was of the right order for two of three models and far too large for the third.",
r"""For a network, let $\ell_i(t)$ be the loss of the forecast of date $i$ from origin $t$ at the current weights. A gradient step on date $i$ at origin $s$ lowers $\ell_i(t)$ by about the step size times the inner product of the two gradients. Adding the steps that used the date gives the approximation \citep{pruthi2020}
\begin{equation}
 R_i(t)\approx\sum_{k}\eta_k\,\big\langle\nabla\ell_i(t),\,P_k\nabla\ell_i(s)\big\rangle ,
 \label{eq:gradient}
\end{equation}
where $k$ runs over the passes, the gradients are taken before each step, $\eta_k$ is the step size divided by the batch size and $P_k$ is the scaling applied by the optimiser. For a given batch size, the sum at the training origin grows with the learning rate summed over the passes, which drives the first factor of Equation~\eqref{eq:bias}. The second depends on how much smaller the inner product is at the other input. The product has the form of $\Omega_i(t)$ in Proposition~\ref{prop:terms}, with gradients in place of inputs, so a distance and a norm term separate two origins here as well. The approximation ignores how the steps on different dates interact.

Equation~\eqref{eq:gradient} predicts how optimism falls as the origin moves away from the training origin, and how large it is. The decline was right in half of the cases that we tested. The size was of the right order for two of three models and far too large for the third.""")
sub("We replayed one fit per model and dataset from Section~\\ref{sec:domains}, trained at the earlier origin,","We replayed one fit per model and dataset from Appendix~\\ref{app:domains}, trained at the earlier origin,")
sub("The first-order argument of Section~\\ref{sec:gradient} suggests the same","Equation~\\eqref{eq:gradient} suggests the same")
sub("Our plan, written before the replays, named three cases with a clear remaining bias, which are COVID-19 cases for T0~gamma and for TimesFM~3.0 and load for TimesFM~2.5. The explanation counted as supported if each of them had a larger estimated share of optimism lost than the median case and if the estimated and the measured share were positively rank-correlated over all 26 cases.\n\nBoth conditions were met (Table~\\ref{tab:sizeterm}). The estimated share lost was 58, 71 and 30\\% in the three named cases,",
    "Before the replays we named three cases with a clear remaining bias, which are COVID-19 cases for T0~gamma and for TimesFM~3.0 and load for TimesFM~2.5.\n\nThe estimated share lost was 58, 71 and 30\\% in these three cases,")
sub("Their estimated bias was 13.7, 9.1 and 13.3\\%, against 14.2, 12.0 and 13.2\\% measured.","Their estimated bias was 13.7, 9.1 and 13.3\\%, against 14.2, 12.0 and 13.2\\% measured (Table~\\ref{tab:sizeterm}).")
sub("The remaining bias also follows the level of error, which we noticed only after seeing the measured shares. After 16","The remaining bias also follows the level of error. After 16")
sec["app:checks"]=t

order=["app:data",None,"example","app:ridge","app:half","app:regime","app:confirm","app:crossmodels","app:four","app:domains","app:context","app:checks","app:audit"]
out=head+"".join(plans if k is None else example if k=="example" else sec[k].rstrip("\n")+"\n\n" for k in order)
out=re.sub(r"\n{3,}","\n\n",out).rstrip("\n")+"\n"
open(S+"draft4/paper/supplements.tex","w").write(out)
print(len(out.split()),"words;",out.count("\\section{"),"sections")
for pat in (r"had (not )?planned",r"had predicted",r"no prediction",r"[Aa]s predicted",r"only after",r"17 of (the )?24",r"variance",r"fig:(domains|exposure|passes|design)\b",r"sec:(real|gradient|origins|method|application)\b",r"we had"):
    for m in re.finditer(pat,out): print(pat,"|",out[max(0,m.start()-70):m.end()+70].replace("\n"," "))
