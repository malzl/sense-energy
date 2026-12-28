"""Corrections to the appendix after the cold read, applied to the text that new_supp.py has assembled."""


def edit(t, factors):
    def sw(a, b, n=1):
        nonlocal t
        assert t.count(a) == n, (t.count(a), a[:110])
        t = t.replace(a, b)

    def between(a, b, new):
        nonlocal t
        assert t.count(a) == 1 and t.count(b) == 1, (t.count(a), t.count(b), a[:70], b[:70])
        i, j = t.index(a), t.index(b)
        assert i < j, a[:70]
        t = t[:i] + new + t[j:]

    # ----------------------------------------------------------------------- A.2
    sw(r"so in the main experiment another series can train on a day that is held out. The experiments in Appendices~\ref{app:regime} and~\ref{app:confirm} exclude this.",
       r"so in the main experiment another series can train on a day that is held out. What the fit learns there would make us understate the bias. The experiments in Appendices~\ref{app:regime} and~\ref{app:confirm} exclude this.")

    # ------------------------------------------------------------------ B.1, B.2
    between(r"The same factor appears if every date is trained at one origin only and a share $w$ of the dates,", "Summed over dates, the size term is the trace of",
            r"""If every date is trained at one origin only and a share $\alpha$ of the dates, chosen at random, at $s$, the distance term of each date has its full size and points toward the training origin of that date. For a fixed $G$, its expected mean over the dates is $2\alpha-1$ times the mean of $\|x_i(s)-x_i(t)\|_G^2$ and the norm term does not depend on $\alpha$, so the expected bias over all dates is a straight line in $\alpha$. In a fitted regression $G$ contains the training inputs and changes with $\alpha$, and both terms change with it (Appendix~\ref{app:matched}).

""")
    sw("Summed over dates, the size term is the trace of", "Summed over dates, the norm term is the trace of")
    between(r"Let $B$ be a set of dates,", r"\begin{equation}" + "\n" + r" e_B(s)=",
            r"""Let $J$ be a set of dates, $X_J(t)$ their inputs at origin $t$ and $H_J(t)=X_J(t)\,G\,X_J(s)^\top$. The in-sample errors at origin $t$ are $r_J(t)=y_J-X_J(t)\hat\beta$. Removing $J$ from the fit changes the coefficients to $\hat\beta-GX_J(s)^\top e_J(s)$, where
""")
    sw(r" e_B(s)=\big(I-H_B(s)\big)^{-1}r_B(s)", r" e_J(s)=\big(I-H_J(s)\big)^{-1}r_J(s)")
    sw(r"are the errors at the training origin of the fit without $B$ \citep{ding2026}. Multiplying by $X_B(t)$", r"are the errors at the training origin of the fit without $J$ \citep{ding2026}. Multiplying by $X_J(t)$")
    sw(r" e_B(t)=r_B(t)+H_B(t)\,e_B(s).", r" e_J(t)=r_J(t)+H_J(t)\,e_J(s).")
    sw(r"Every term on the right comes from the fit that includes $B$, so one fit gives the optimism $\|e_B(t)\|^2-\|r_B(t)\|^2$ at all origins.",
       r"Every term on the right comes from the fit that includes $J$, so one fit gives the optimism $\|e_J(t)\|^2-\|r_J(t)\|^2$ at all origins.")
    sw(r"To first order in the leverages, its expectation is the $2\sigma^2h_i(t)$ of Proposition~\ref{prop:terms}. Neither result makes the training origin the most optimistic one for every single date, because the size term of a date can outweigh its distance term.",
       r"To first order in the leverages, its expectation is $2h_i(t)$ times the mean product of the two held-out errors. If the regression is well specified, these errors share little more than the noise of the outcome, and the result is the $2\sigma^2h_i(t)$ of Proposition~\ref{prop:terms}. Otherwise they also share misfit, which changes the level of the optimism. The share that is lost is affected much less, as the agreement of the predicted with the measured differences in Table~\ref{tab:terms} shows. Neither result makes the training origin the most optimistic one for every single date, because the norm term of a date can outweigh its distance term.")

    # ----------------------------------------------------------------------- B.3
    sw(r"The size term had the opposite sign and took back 32 to 54\% of it. Inputs from the other origin are longer in the norm of $G$, which gives most weight to directions in which the training inputs vary little.",
       r"The norm term had the opposite sign and took back 32 to 54\% of it. Inputs from the other origin have a larger norm, because the norm of $G$ gives most weight to directions in which the training inputs vary little.")
    sw(r"removed the distance term and left a size term of", r"removed the distance term and left a norm term of")
    sw(r"Trained at & Distance & Size & Sum & Measured & Distance & Size & Sum & Measured\\", r"Trained at & Distance & Norm & Sum & Measured & Distance & Norm & Sum & Measured\\")

    # ------------------------------------------------------------------ B.4, B.5
    sw("because the inputs differ, and the size term cancels it exactly.", "because the inputs differ, and the norm term cancels it exactly.")
    sw(r"and $10^{-4}$ for the models trained from scratch. The first column shifts inputs and outputs with the origin, as usual.",
       r"and $10^{-4}$ for the models trained from scratch. The linear model and the PatchTST variant are those of Appendix~\ref{app:crossmodels}. The two-layer network maps the same 352 standardised inputs through 256 hidden units with GELU activation to nine deciles for 64 leads. The first column shifts inputs and outputs with the origin, as usual.")
    sw(r"Its share rose from 45\% at 12 readings to 59\% at 16 in SENSE and from 44\% to 51\% in Portugal.",
       r"Its share rose from 45\% at 12 readings to 59\% at 16 in SENSE and from 44\% to 51\% in Portugal. Across the eight curves of the two networks in Figure~\ref{fig:transfer}, the share left falls to between 38 and 47\% and then rises again toward the far end of the evening. The one exception is Chronos-Bolt Tiny in Portugal after training at 16:30, whose share is lowest at midnight.")

    # ----------------------------------------------------------------------- C.1
    sw("so fine-tuning shrinks the benefit of updating whenever it helps the early forecast more than the update, even if both improve.",
       r"so fine-tuning shrinks the absolute benefit of updating whenever it helps the early forecast more than the update, even if both improve. The percentage benefit shrinks only if the loss of the early forecast also falls by the larger fraction. For Chronos-2 in SENSE it rose from 7.3 to 7.6\% (Table~\ref{tab:policy}), although the absolute benefit fell slightly.")
    between(r"Write $e$ and $m$ for the mean losses at 16:30 and at midnight,", r"\begin{equation}" + "\n" + r" \underbrace{100(1-m^\star/e)}",
            r"""Let $L(s)$ and $L(t)$ be the mean losses at 16:30 and at midnight, and let $L^\star(t)$ be the loss at midnight of a model fine-tuned at midnight on the same dates. The reduction from the early forecast to this retrained forecast has two parts,
""")
    sw(r" \underbrace{100(1-m^\star/e)}_{\text{total reduction}}=", r" \underbrace{100\,[1-L^\star(t)/L(s)]}_{\text{total reduction}}=")
    sw(r" \underbrace{100(1-m/e)}_{\text{update}}+", r" \underbrace{100\,[1-L(t)/L(s)]}_{\text{update}}+")
    sw(r" \underbrace{100(m-m^\star)/e}_{\text{retraining}} .", r" \underbrace{100\,[L(t)-L^\star(t)]/L(s)}_{\text{retraining}} .")
    sw(r"The first difference is a real loss in the benefit of updating (Equation~\ref{eq:fine}).", r"The first difference is the loss in the absolute benefit of updating (Equation~\ref{eq:fine}).")

    # ----------------------------------------------------------------------- D.4
    sw(r"plots optimism against this sum for the settings of Appendix~\ref{app:crossmodels} and the experiments of this appendix.",
       r"plots optimism against this sum for the settings of Appendix~\ref{app:crossmodels} and the experiments of this appendix, without the rate of $10^{-3}$.")

    # ------------------------------------------------------------------------- E
    sw(r"\caption{\textbf{On new data and with a new model, the bias again followed the training origin and grew with every pass.}",
       r"\caption{\textbf{With a further model on two further datasets, the bias again followed the training origin and grew with every pass.}")
    sw("Both the model and the data were new here, so we exchanged them.", "Neither the model nor the two datasets had been used there, so we exchanged them.")

    # ----------------------------------------------------------------------- F.2
    between(r"Proposition~\ref{prop:terms} predicts a straight line for the bias over all dates when a share of them", "We tested this with the schedules above that assign",
            r"""Proposition~\ref{prop:terms} gives a straight line for the bias over all dates if each group of dates keeps the same mean bias toward its own origin at every share, as it would for a fixed $G$ (Appendix~\ref{app:proof}). Fitted models need not meet this condition, so whether the line describes them is an empirical question. """)
    sw("because a separate choice for each share would bend the curve. An early draft of this paper had already found the rule approximately right on the same fits,",
       "because a separate choice for each share would bend the curve. An early draft of this paper had already found the line approximately right on the same fits,")
    between(r"With 70\% of the dates at 16:30, the line leaves a median of 51\%", r"\begin{figure}[htbp]" + "\n" + r"\centering" + "\n" + r"\fig{shares}",
            r"""With 70\% of the dates at 16:30, the line leaves a median of 51\% of the bias of 16:30 alone, and the pretrained configurations kept 54\% (range 32 to 74). If training at midnight had biased the backtest as strongly as training at 16:30, the line would leave 40\%. It biased it less in all 14 cases, so that the mean of the two single-origin values lies 0.6 to 3.2 points on the side of the early forecast (Table~\ref{tab:shares}).

The line describes the average of two groups that never agree. For the dates trained at each origin we compared the in-sample losses with the held-out losses of the same dates. Over all configurations, datasets, rate schedules and shares, the bias was positive for the dates trained at 16:30 in all 140 combinations and negative for the dates trained at midnight in all 140. The interval excluded zero in 138 and 129 of them. With equal shares and a constant rate, the medians over the ten pretrained combinations were 5.8 and $-4.3$\%, and 1.3\% over all dates.

The bias of a group is not constant, however. It grows as the group shrinks. For the pretrained configurations with a constant rate, the median bias of the dates trained at 16:30 rose from 5.3\% when they were 90\% of all dates to 8.1\% when they were 10\%, and that of the dates trained at midnight from $-3.4$ to $-6.8$\%. Over all dates the two changes nearly cancel. Compared with groups of constant bias, the dates at 16:30 add 0.1 to 0.4 points to the bias and the dates at midnight take away 0.1 to 0.6 (medians by share). In the two models trained from random weights, a group of 10\% has about twice the bias of one of 90\%. The two contributions then reach 1.3 and $-2.8$ points, and the curve sags below the line.

The ridge regressions behave in the same way. At every share, each group loses 94 to 97\% of its optimism at the other origin according to the proposition with $\lambda=1$ (90 to 98\% measured). Its bias grows as it shrinks, to 1.2 to 1.5 times its value at a single origin for a group of 10\%, because inputs from a rarer origin have more leverage. The predicted bias over all dates still stays within 6.4\% of the bias at 16:30 from the straight line. With 70\% of the dates at 16:30 it is 35\% of that bias in SENSE and 36\% in Portugal, against 42 and 31\% measured (Figure~\ref{fig:shares}h).

""")
    sw("Grey lines join the two single origins, as the proposition predicts for fixed fitted weights. The five pretrained configurations stay close to them,",
       "Grey lines join the two single origins. The five pretrained configurations stay close to them,")
    sw(r"and Size is the mean of the two outer values, an estimate of the size term, both in percentage points.", r"and Mean is the mean of the two outer values, which would be zero if both origins had an equally strong effect, both in percentage points.")
    assert t.count(r"& Off & Size\\") == 1, t[t.index("label{tab:shares}"):][:700]
    t = t.replace(r"& Off & Size\\", r"& Off & Mean\\")

    # ----------------------------------------------------------------------- F.3
    sw(r"Drawing a new origin for each date reduces the bias further than a fixed division. With 70\% of the dates assigned to 16:30, a new origin at every pass within each group reduced the median absolute bias from 3.3 to 2.0\% relative to fixed origins.",
       r"Drawing a new origin for each date reduces the bias further than a fixed division. With 70\% of the dates assigned to 16:30, a new origin at every pass within each group reduced the median absolute bias from 3.3 to 2.0\% relative to fixed origins."
       + r"""

\subsection{Both factors across comparisons}
\label{app:factors}

Table~\ref{tab:factors} lists the comparisons of Figure~\ref{fig:passes}b. They cover every experiment in which validation, a library or a plan had fixed the training budget, always for models trained at the earlier origin. Because the bias is the product of the two factors, its logarithm is the sum of theirs, and the variance of this sum splits into its covariances with the two parts. The optimism acquired accounts for 81\% of the variance of the logarithm of the bias and the share lost for 19\%. The comparisons have models and data in common, so these numbers describe our experiments only.

\begin{table}[htbp]
\centering\footnotesize
\caption{\textbf{The optimism acquired varies more between comparisons than the share that is lost.} Optimism at the training origin in per cent of the held-out loss (Acquired), the share of it that is missing at the later origin (Lost, \%) and their product, the bias (\%), after training at the earlier origin. For the eight datasets, validation chose the number of passes. The lower block gives the comparisons of the main experiment, of the default budgets, of the confirmation after eight passes, of the trees and of the library example.}
\label{tab:factors}
\setlength{\tabcolsep}{4pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrrr@{}}
\toprule
& \multicolumn{3}{c}{Chronos-Bolt Tiny} & \multicolumn{3}{c}{TimesFM 3.0} & \multicolumn{3}{c}{T0 gamma}\\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}
Eight datasets & Acquired & Lost & Bias & Acquired & Lost & Bias & Acquired & Lost & Bias\\
\midrule
""" + factors[0] + r"""
\bottomrule
\end{tabular*}

\vspace{6pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lllrrr@{}}
\toprule
Other experiments & Dataset & Model & Acquired & Lost & Bias\\
\midrule
""" + factors[1] + r"""
\bottomrule
\end{tabular*}
\end{table}""")

    # ----------------------------------------------------------------------- G.3
    sw("It came mainly from dates trained at 17:00, which lies much closer to 16:30 than to midnight.",
       r"It came mainly from dates trained at 17:00, which lies much closer to 16:30 than to midnight. For dates trained at 20:00 it was 3.8\% in SENSE and 1.7\% in Portugal, with intervals that include zero.")

    # ----------------------------------------------------------------------- H.5
    sw(r"After training at the earlier origin, which 330 of them did, the interval for the held-out benefit lay above zero in 170. The in-sample benefit was negative in 40 of these.",
       r"The 19 come from eight pairs of model and dataset, all with electricity data. In 382 of the 872 the model had been trained at the earlier origin only, whatever the loss window, the positions of the readings and the length of the history. The interval for the held-out benefit lay above zero in 197 of these and below zero in 40. The in-sample benefit was negative in 47 of the 197.")

    # ----------------------------------------------------------------------- J.2
    sw(r"\paragraph{The size term.}", r"\paragraph{The norm term.}")
    sw("so the estimated bias is the size term alone.", "so the estimated bias is the norm term alone.")
    assert "size term" not in t, t[max(0, t.index("size term") - 200):][:400]

    # ----------------------------------------------------------------------- G.1, decisions
    sw(r"and the in-sample backtest overstated the loss of accuracy." + "\n",
       r"and the in-sample backtest overstated the loss of accuracy. After training at the earlier origin, the two estimates of the benefit had opposite signs in 13 of the 24 cases, and the in-sample one always favoured the early forecast. After alternating, the signs agreed in all 24. With exactly 16 passes in place of the validated number, they differed in 15 cases and in one. In that one, the held-out benefit was $-0.3$\% and could not be distinguished from zero." + "\n")

    # =============================== second reader (23 December, 14:00 UTC): the line belongs to the difference in optimism
    # ----------------------------------------------------------------------- B.1
    sw(r"so the expected bias over all dates is a straight line in $\alpha$.", r"so the expected difference in optimism over all dates is a straight line in $\alpha$.")

    # ----------------------------------------------------------------------- C.6, random origins on temperature
    sw(r"Here validation chose a median of 150 steps with batches of 32, about 20 passes over 245 training targets.",
       r"Here validation chose a median of 150 steps with batches of 32, about 20 passes over 245 training targets. Training at random origins still left a bias of 6.0\% (2.1 to 10.7) and training on sampled windows one of 0.7\% ($-0.3$ to 1.6).")

    # ----------------------------------------------------------------------- E.3
    sw(r"Held-out CRPS at 16:00 was lowest after four passes for traffic and after one for load, where the bias was 16.3\% (12.4 to 20.4) and 15.3\% (10.2 to 21.3).",
       r"Among one to eight passes, the mean held-out CRPS over both origins was lowest after the first in both datasets, where the bias was 7.6\% (5.3 to 10.3) for traffic and 15.3\% (10.2 to 21.3) for load. At 16:00 alone, it was lowest after four passes for traffic, with a bias of 16.3\% (12.4 to 20.4), and after one for load. We read these numbers of passes off the held-out days themselves, and they were not part of the plan.")

    # ----------------------------------------------------------------------- F.2
    between(r"Proposition~\ref{prop:terms} gives a straight line for the bias over all dates if each group", r"\begin{figure}[htbp]" + "\n" + r"\centering" + "\n" + r"\fig{shares}",
            r"""Proposition~\ref{prop:terms} makes the difference in optimism over all dates a straight line in the share of dates at each origin if each group of dates keeps the same mean difference toward its own origin at every share, as it would for a fixed $G$ (Appendix~\ref{app:proof}). Fitted models need not meet this condition, so whether the line describes them is an empirical question. The bias needs a second condition. Equation~\eqref{eq:bias} divides the difference by the held-out loss at 16:30, and this loss rises when few dates are trained there. We therefore tested the line on the difference in optimism with one divisor for all shares, the held-out loss at 16:30 after training there only, and report the bias beside it.

We used the schedules above that assign 10, 30, 50, 70 and 90\% of the dates to 16:30 and the two single origins. Each date kept its origin in every pass, and every date entered the loss once per pass. In each fold we chose one learning rate and one number of passes for all seven shares, by the validation loss at both origins averaged over the shares, because a separate choice for each share would bend the curve. An early draft of this paper had already found the line approximately right on the same fits, so this is not a blind test.

With one divisor, the line was a good description for all seven configurations (Figure~\ref{fig:shares}). For each configuration, dataset and rate schedule, the difference in optimism at the five inner shares deviated from the line by 2 to 11\% of the distance between the two single origins on average. The interval for the deviation excluded zero in 8 of the 140 comparisons, about as many as chance alone would produce.

For the five pretrained configurations, the bias itself lies as close to the line (Table~\ref{tab:shares}). With a constant learning rate, it stayed within 1.3 points of the line and deviated from it by 0.5 on average. With a falling rate the two numbers were 2.1 and 0.6. The interval for the deviation excluded zero in 3 of these 100 comparisons. For the two models trained from random weights, the bias lies below the line at every inner share, by up to 3.5 points and by 1.5 on average. The divisor is the reason. Without any date at 16:30, their held-out loss there was 61 to 87\% higher than with all dates, against at most 8\% for the four Chronos configurations.

With 70\% of the dates at 16:30, the line leaves a median of 51\% of the bias of 16:30 alone, and the pretrained configurations kept 54\% (range 32 to 74). If training at midnight had biased the backtest as strongly as training at 16:30, the line would leave 40\%. In the pretrained configurations it had a weaker effect. With one divisor and a constant rate, the mean of the two single-origin values lay 0.6 to 2.3 points on the side of the early forecast. In the two models trained from random weights it lay between $-0.2$ and 0.6, so both origins were about equally strong.

The line describes the average of two groups that never agree. For the dates trained at each origin we compared the in-sample losses with the held-out losses of the same dates. Over all configurations, datasets, rate schedules and shares, the bias was positive for the dates trained at 16:30 in all 140 combinations and negative for the dates trained at midnight in all 140. The interval excluded zero in 138 and 129 of them. With equal shares and a constant rate, the medians over the ten pretrained combinations were 5.8 and $-4.3$\%, and 1.3\% over all dates.

Neither group keeps a constant difference, however. It grows as the group shrinks. With one divisor and a constant rate, the median over the pretrained combinations rose from 5.3\% for the dates trained at 16:30 when they were 90\% of all dates to 9.2\% when they were 10\%, and from $-3.5$ to $-7.2$\% for the dates trained at midnight. Over all dates the two changes nearly cancel. Compared with groups of constant difference, the dates at 16:30 add at most 0.5 points and the dates at midnight take away at most 0.5 (medians by share). In the two models trained from random weights, the two contributions reach 1.5 and $-1.3$ points and again offset each other.

The ridge regressions behave in the same way. At every share, each group loses 94 to 97\% of its optimism at the other origin according to the proposition with $\lambda=1$ (90 to 98\% measured). The difference of a group grows as the group shrinks, to 1.2 to 1.5 times its value at a single origin for a group of 10\% (1.3 to 2.7 times measured), because inputs from a rarer origin have more leverage. Over all dates, the predicted difference still lies within 6.4\% of its value at 16:30 from the straight line, and the measured one within 7.2\% in SENSE and 19.8\% in Portugal (Figure~\ref{fig:shares}h). With 70\% of the dates at 16:30, the proposition leaves 35\% of the difference in SENSE and 36\% in Portugal, against 42 and 31\% measured. The bias itself follows no line here, because without dates at 16:30 the held-out error there is four to seven times as high.

""")
    between(r"\caption{\textbf{The bias changes almost in a straight line with the share of dates trained at each origin.}", r"\label{fig:shares}",
            r"""\caption{\textbf{The difference in optimism changes almost in a straight line with the share of dates trained at each origin.} \textbf{a--g,} Difference in optimism between 16:30 and midnight over all dates against the share trained at 16:30, with the other dates trained at midnight, for seven configurations with a constant learning rate and one budget for all shares. It is given in per cent of one loss for all shares, the held-out loss at 16:30 after training there only. Grey lines join the two single origins. The last two configurations (\textbf{f} and \textbf{g}) started from random weights. \textbf{h,} The same difference for the ridge regression with $\lambda=1$, relative to its value when every date is trained at 16:30, predicted by the proposition and measured by cross-fitting (circles). Bars give 95\% intervals.}
""")
    between(r"\caption{\textbf{Between the two single origins, the bias of pretrained models stays close to a straight line.}", r"\label{tab:shares}",
            r"""\caption{\textbf{The bias of pretrained models stays close to a straight line between the two single origins. In models trained from random weights it sags, because its divisor changes.} Bias in per cent over all dates by the share of dates trained at 16:30, with a constant learning rate. Off is the mean absolute deviation of the five inner shares from the line through the two outer ones, in percentage points. The columns under One divisor give the same deviation for the difference in optimism divided at every share by one loss, the held-out loss at 16:30 after training there only, and the mean of its two outer values, which is zero if both origins have an equally strong effect. Loss is the held-out loss at 16:30 without any date trained there, as a multiple of that divisor. The last two configurations started from random weights. LoRA denotes low-rank adaptation.}
""")
    i = t.index(r"\label{tab:shares}")
    j = t.index(r"\midrule", i)
    t = t[:i] + r"""\label{tab:shares}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrrrrr@{}}
\toprule
& & \multicolumn{8}{c}{Bias by share of dates at 16:30 (\%)} & \multicolumn{2}{c}{One divisor} & \\
\cmidrule(lr){3-10}\cmidrule(lr){11-12}
Model & Dataset & 0 & 10 & 30 & 50 & 70 & 90 & 100 & Off & Off & Mean & Loss\\
""" + t[j:]

    # ----------------------------------------------------------------------- F.3
    sw("They cover every experiment in which validation, a library or a plan had fixed the training budget, always for models trained at the earlier origin.",
       r"They cover the main experiments in which validation, a library or a plan had fixed the training budget, always for models trained at the earlier origin. The 28 validated fits of Table~\ref{tab:crossmodels} are not among them. With these added, the shares of the variance given below would be 82 and 18\%.")

    # ----------------------------------------------------------------------- H.5
    sw(r"The in-sample benefit was negative in 47 of the 197.",
       r"The in-sample benefit was negative in 47 of the 197. The opposite error, an update that helps in-sample and does harm on held-out dates, could hardly occur in these comparisons. It needs a negative bias and a harmful update, and only one of the 169 comparisons with a negative bias had a held-out interval below zero.")

    # ----------------------------------------------------------------------- I, histories of different length
    sw("After 16 the bias reached 5.1\\% in both datasets with the full history",
       "After 16 the bias reached 5.1\\% in both datasets with the full history", 1)
    sw(r"while after one or two passes three of the four intervals of the second still included zero.",
       r"while after one or two passes three of the four intervals of the second still included zero. A linear model with a fixed scale would show no bias after training on the last 96 readings, because the older readings would meet coefficients that training left at zero (Appendix~\ref{app:layout}). The network scales each history by its own mean and standard deviation, so older readings change its whole input.")

    # ----------------------------------------------------------------------- J.2
    sw("The estimated bias was positive in all 24 cases and after every number of passes, as the measured one was, but its size depended on the model. It was",
       "The estimated bias was positive in all 24 cases and after every number of passes, as the measured one was. This is a weak test, because all of these fits had been trained at the earlier origin. The size of the estimate depended on the model. It was")

    # ----------------------------------------------------------------------- J.2, study L
    sw(r"For T0~gamma they lay between 0.19 and 0.64 and for Chronos-Bolt Tiny between $-0.33$ and 0.14.",
       r"For T0~gamma they lay between 0.19 and 0.64 and for Chronos-Bolt Tiny between $-0.33$ and 0.14. For the two fits of TimesFM~2.5 trained at 16:00 in the planned test (Appendix~\ref{app:confirm}), the estimate was 0.7 to 1.0 times the measured bias for load and 1.8 to 2.3 times for traffic.")
    sw(r"In these fits the distance term cancels, so the estimated bias is the norm term alone. Measured values come from cross-fitting, with 95\% intervals in brackets.}",
       r"After alternating, the distance term cancels and the estimated bias is the norm term alone. With random origins it cancels only approximately. Measured values come from cross-fitting. Brackets give 95\% intervals, for the estimates from a bootstrap over the 64 targets.}")
    sw("[[SIZELEAD]]", "After training at both origins, gradients accounted for the remaining bias in the three cases where it was largest and were too imprecise to judge the others.")
    sw("[[SIZECAP]]", "The norm term estimated from gradients accounts for the remaining bias where this is largest. Elsewhere the estimates are too imprecise to tell.")
    sw("[[SIZETEXT]]", r"""Training every target at both origins cancels the distance term, so the bias that is left should come from the norm term. For a network, this is about half the difference between the squared lengths of the two gradients, as the optimiser scales them. We replayed one alternating fit per model and dataset and the two fits of TimesFM~2.5 with random origins, again with 64 training targets each. Our plan, written before the replays, named three cases with a clear remaining bias, which are COVID-19 cases for T0~gamma and for TimesFM~3.0 and load for TimesFM~2.5. The explanation counted as supported if each of them had a larger estimated share of optimism lost than the median case and if the estimated and the measured share were positively rank-correlated over all 26 cases.

Both conditions were met (Table~\ref{tab:sizeterm}). The estimated share lost was 58, 71 and 30\% in the three named cases, against 62, 72 and 29\% measured and an estimated median of 26\% over all cases. Their estimated bias was 13.7, 9.1 and 13.3\%, against 14.2, 12.0 and 13.2\% measured. These three kept the largest bias of all 26 cases.

The other 23 cases add little support. The rank correlation of the shares was 0.33 over all cases and 0.20 without the three. By model it was 0.90 for T0~gamma, 0.43 for TimesFM~3.0 and 0.02 for Chronos-Bolt Tiny. The bias left in these 23 cases was at most 6.1\% in absolute value, whereas the interval of its estimate is 18 points wide in the median. A few targets with large gradients cause this imprecision. For Chronos-Bolt Tiny, three of the 64 targets supply 38 to 94\% of the estimated optimism at the earlier origin. The intervals of the estimated and the measured share overlap in all 26 cases, so no case contradicts the norm term, but a test of the smaller biases would need more targets.

The remaining bias also follows the level of error, which we noticed only after seeing the measured shares. After 16 alternating passes, less optimism was left at the update where updating lowered the held-out loss more. The rank correlation between the share left and the ratio of the two held-out losses was 0.72 over the 24 cases, and 0.63 (0.41 to 0.85) when the two quantities came from separate halves of the dates. A forecast with a larger error leaves more to be learnt from an outcome and has larger gradients. Proposition~\ref{prop:terms} rules this out by giving an outcome the same noise at both origins, so the norm term of a network can reflect the level of error as well as the input. We have not tested this reading further.""")
    return t
