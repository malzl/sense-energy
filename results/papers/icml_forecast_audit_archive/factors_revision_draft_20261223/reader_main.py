"""Corrections to the main text after the cold read, applied to the text that new_main.py has assembled."""


def edit(t):
    def sw(a, b):
        nonlocal t
        assert t.count(a) == 1, (t.count(a), a[:110])
        t = t.replace(a, b)

    def between(a, b, new):
        """Replace the text from the start of a up to the start of b."""
        nonlocal t
        assert t.count(a) == 1 and t.count(b) == 1, (t.count(a), t.count(b), a[:70], b[:70])
        i, j = t.index(a), t.index(b)
        assert i < j, a[:70]
        t = t[:i] + new + t[j:]

    # ---------------------------------------------------------------- abstract
    between("For ridge regression with fixed inputs and independent noise of equal variance, the expected bias in squared error", r"\end{abstract}",
            r"""For ridge regression with fixed inputs and independent noise of equal variance, the expected bias in squared error toward the training input is proportional to its squared distance from the other input plus its squared norm minus that of the other, all as the model weights them. In fine-tuned networks, the bias points toward the forecast origin used in training and grows with the learning rate summed over all passes. When three foundation models were trained at the earlier of two origins, in-sample backtests undervalued the later forecast on all eight datasets, by a median of 9\% of the held-out error. In a test planned in advance on two further datasets, the bias was 26 and 60\% after eight passes, and 16 and 15\% after the number that validation would have chosen. With the default training steps of two libraries, still at a single origin, it was 1.4 to 2.1\%. For hourly load, the default model search of a public library chose training windows that cause the bias in all ten runs. Holding out the target for every compared forecast avoids the bias, and training each target alike at every compared origin removes most of it.
""")

    # ------------------------------------------------------------ introduction
    sw("It does not cancel, because a model learns an outcome through the input from which it was trained to predict it. That input depends on the forecast origin, the time at which the forecast is made.",
       "The advantage does not reach both equally. What a model learns about a day is tied to the input it was trained on, and this input depends on the forecast origin, the time at which the forecast is made.")
    sw("The backtest missed by almost twice the benefit it was meant to measure.",
       r"The backtest missed by almost twice the benefit it was meant to measure, and the miss is better established than the benefit (Section~\ref{sec:transfer}).")
    sw(r"On hourly load in eight zones, the automatic search of NeuralForecast for one of its networks chose training windows spaced a day apart in all ten runs, so that every training forecast started at midnight \citep{neuralforecast}. In-sample forecasts from the library then suggested that an update at noon raises the error from 6.1 to 12.0\% of the mean load,",
       r"We forecast the load of eight zones between noon and midnight, first at the preceding midnight and again at noon. The automatic search of NeuralForecast for one of its networks chose training windows spaced a day apart in all ten runs, so that every training forecast started at midnight \citep{neuralforecast}. In-sample forecasts from the library then suggested that the noon update raises the error from 6.1 to 12.0\% of the mean load,")
    sw("None of the 30 recent studies and 16 tutorials that we read compares forecast origins for the same target",
       "None of 30 recent studies and 16 tutorials, coded once by an AI agent, compares forecast origins for the same target")
    sw("is a difference in distance from the mean training input plus a difference in size (Proposition", "is a difference in distance from the mean training input plus a difference in norm (Proposition")
    sw("The product was positive in all 24 combinations of three foundation models and eight datasets and in a test fixed in advance on new data",
       "After training at the earlier origin, the product was positive in all 24 combinations of three foundation models and eight datasets and in a test fixed in advance on two further datasets")
    sw("The bias changes in a straight line with the share of dates trained at each origin, so dividing the dates only offsets two opposite biases. Training each target at both origins removes most of it",
       "Dividing the dates between two origins only offsets two opposite biases. Training each target at both origins removes most of the bias")

    # --------------------------------------------------------------------- 3.1
    sw("The plain difference between the two percentage benefits is slightly larger and has no upper limit,", "The plain difference between the two percentage benefits has no upper limit,")

    # --------------------------------------------------------------------- 3.2
    between(r"The first part is the covariance penalty of \citet{efron2004}, and the second follows", r"\subsection{Fine-tuned networks}",
            r"""The first part is the covariance penalty of \citet{efron2004}, and the second follows by expanding the squares (Appendix~\ref{app:proof}). Here optimism compares the outcome of a date with a fresh draw. Equation~\eqref{eq:offdiag} compares fits with and without the date. The two agree to first order in a well-specified regression (Appendix~\ref{app:deletion}).

We call the first line of Equation~\eqref{eq:terms} the distance term and the second the norm term. If every date is trained at $s$, the distance term is $\|x_i(s)-x_i(t)\|_G^2$, which is zero only if the two inputs coincide. The backtest then favours the training origin, unless the squared norm of the other input is larger by more than this distance. If every date is trained at both origins with equal weight, $m_i$ lies halfway between the inputs, the distances cancel exactly and only the norm term is left.

If instead a share $\alpha$ of the dates is trained at $s$ and the rest at $t$, each group still favours its own origin. With a mean bias of $a$ toward $s$ in the first group and of $b$ toward $t$ in the second, the bias over all dates is $\alpha a-(1-\alpha)b$. It is a straight line in $\alpha$ if $a$ and $b$ do not depend on the share, as for a fixed $G$. The proposition also covers a change in the length of the history.

A single new reading can set two inputs far apart. When inputs count back from the forecast origin, as in the models we study, each new reading moves all earlier ones by one position. In ridge regressions with $\lambda=1$ trained at 16:30 on the two electricity datasets of Section~\ref{sec:experiments}, SENSE and Portugal, about a third of the optimism is left after half an hour and less than a tenth at midnight (Figure~\ref{fig:transfer}). The proposition puts the share lost at midnight at 95 and 94\%, against 93 and 96\% measured. The norm term takes back about two fifths of the distance term, because inputs that the fit has not seen have a larger norm. After training at both origins the predicted bias is below 1\% of the optimism at 16:30 (at most 3\% measured, Appendix~\ref{app:ridgedata}). When the dates are divided, each group still loses 94 to 97\% of its optimism at the other origin, and the predicted bias over all dates stays close to a straight line (Appendix~\ref{app:matched}).

""")

    # --------------------------------------------------------------------- 3.3
    sw("so a distance and a size term separate two origins here as well.", "so a distance and a norm term separate two origins here as well.")
    sw("change in a straight line with the share of dates trained at each origin and arise for any other change of input. Training every target at both origins should shrink it, though not always to zero, because the size term remains.",
       "change about linearly with the share of dates trained at each origin and arise for any other change of input. Training every target at both origins should shrink it, though not always to zero, because the norm term remains.")

    # ----------------------------------------------------------------------- 4
    sw("To observe every date both in-sample and held out, we split the dates into five groups. Each fit trains on three groups, validates on one and holds out the fifth, and rotating these roles gives each date three in-sample losses and one held-out loss.",
       "To observe every target both in-sample and held out, we split the targets into five groups. Each fit trains on three groups, validates on one and holds out the fifth, and rotating these roles gives each target three in-sample losses and one held-out loss.")
    sw("In these three recipes the training loss covers the target day only.", "In these three cases the training loss covers the target day only.")
    sw(r"on the two electricity datasets and on hourly air temperature, traffic speed, cloud workload, retail transactions and aggregate counts of COVID-19 cases and hospital admissions \citep{noaa,fevdata}.",
       r"on the two electricity datasets, hourly air temperatures, traffic speeds and cloud workloads every five minutes, and daily totals of retail transactions, COVID-19 cases and hospital admissions \citep{noaa,fevdata}.")
    sw("The plan is in the replication package, dated by us and not registered publicly.",
       r"The plan is in the replication package, dated by us and not registered publicly. Our plans measured the bias as the plain difference between the percentage benefits, which changes one outcome, on archive size (Appendix~\ref{app:passes}).")
    sw(r"We scored forecasts with the CRPS of the nine predicted deciles", r"We scored forecasts with the continuous ranked probability score (CRPS) of the nine predicted deciles")

    # --------------------------------------------------------------------- 5.1
    sw(r"\caption{\textbf{Optimism peaks at the forecast origin used in training and fades as the origin moves away.}", r"\caption{\textbf{Optimism peaks at the forecast origin used in training.}")
    sw(r"The two networks still have 40 to 83\% of their optimism at the far end of the evening, the ridge regression ($\lambda=1$) less than a tenth. For the ridge, the removal formula",
       r"At the far end of the evening, the two networks (CRPS) still have 40 to 83\% of it and the ridge regression (squared error, $\lambda=1$) less than a tenth. For the ridge, the removal formula")
    sw("It peaks at the origin used in training, whether that is 16:30 or midnight, and fades as the origin moves away.",
       r"It peaks at the origin used in training, whether that is 16:30 or midnight. Away from it, optimism falls to between 38 and 47\% of the peak.")
    sw(r"but appeared to raise it by 2.3\% in-sample (Appendix Figure~\ref{fig:decision}).", r"but appeared to raise it by 2.3\% in-sample ($-0.5$ to 5.4, Appendix Figure~\ref{fig:decision}).")
    sw("Such a backtest can mislead a choice. When each SENSE site", "When each SENSE site")

    # --------------------------------------------------------------------- 5.2
    sw(r"Each model follows its own curve under constant, falling and default rates. Open symbols show Chronos-2 with low-rank adapters.",
       r"Lines join the passes at one initial rate from $10^{-6}$ to $10^{-4}$, constant or falling, with batches of 128. Large symbols are the defaults of two libraries (batches of 32 and 256), one per dataset, and stars Chronos-2 with low-rank adapters. The rate of $10^{-3}$, which damaged full training, is left out.")
    sw(r"\textbf{b,} Both factors for 40 comparisons after training at the earlier origin.", r"\textbf{b,} Both factors for the 40 comparisons of Table~\ref{tab:factors}, after training at the earlier origin. NHITS belongs to the library example.")
    sw(r"\textbf{c,} Bias with 95\% intervals for four training recipes on all days of a year.", r"\textbf{c,} Bias with 95\% intervals after training on all days of a year.")
    sw(r"Circles mark training at 16:30 only, squares random origins (Chronos-Bolt Tiny) or rows from both origins (LightGBM).", r"Circles mark training at 16:30 only, squares random origins (Chronos-Bolt Tiny) or both origins (LightGBM).")
    between("The first factor grows with every pass over a target. For three models on eight datasets,", "Default budgets are small by this measure.",
            r"""The first factor grows with every pass over a target. For three models on eight datasets, the median optimism at the training origin rose from 1.3\% of the held-out loss after one pass to 14.9\% after 16, and the median bias from 1.0 to 12.3\%. For Chronos-Bolt Tiny trained on every day of a year, the bias grew from about 1 to about 7\%, and with a sixteenth of the days it ended equally high (Appendix~\ref{app:passes}). A longer archive helps only because a fixed budget then covers each target fewer times.

What counts is mainly the learning rate summed over all passes (Figure~\ref{fig:passes}a). At the same sum, a falling rate gave 0.94 to 1.13 times the optimism of a constant one, but a rate of $10^{-4}$ mostly gave less than one of $10^{-5}$, down to a fifth for Chronos-2 (Appendix~\ref{app:size}). Models differ widely. At the same sum, Chronos-2 acquired three to five times the optimism of Chronos-Bolt Tiny with all weights trained, but less than a sixth of it with low-rank adapters (LoRA), the default for this model in AutoGluon \citep{agcode}.

""")
    sw(r"The bias was then 1.4\% in both SENSE (0.6 to 2.6) and Portugal (0.8 to 2.2), of the same order as the effect it distorts. Held out, the update lowered CRPS by 1.8\% in SENSE and raised it by 2.3\% in Portugal. The bias changed sign after training at midnight and stayed within 0.3\% of zero with random origins or sampled windows (Appendix~\ref{app:default}).",
       r"After training at 16:30 only, the bias was then 1.4\% in both SENSE (0.6 to 2.6) and Portugal (0.8 to 2.2). It changed no decision. In-sample and held out, the update lowered CRPS in SENSE, by 0.4 and 1.8\%, and raised it in Portugal, by 3.7 and 2.3\%. The bias changed sign after training at midnight and stayed within 0.3\% of zero with random origins or with the sampled windows that AutoGluon uses (Appendix~\ref{app:default}).")
    sw(r"though at a tenth of the learning rate, and had a similar bias of 2.1\% in SENSE (0.9 to 4.1) and 1.7\% in Portugal (0.5 to 4.1).",
       r"though at a tenth of the learning rate. Its bias was 2.1\% in SENSE (0.9 to 4.1) and 1.7\% in Portugal (0.5 to 4.1), about a quarter and a half of the held-out benefit.")
    sw("Validation at the training origin does not limit the bias. The held-out error of Chronos-Bolt Tiny at 16:30 kept falling through all 16 passes, whereas its mean over both origins was lowest after two to eight,",
       "Validation at the training origin would not have limited the bias of Chronos-Bolt Tiny. Its held-out error at 16:30 kept falling through all 16 passes, whereas its mean over both origins was lowest after two to eight,")
    sw(r"with 205 million weights, had about the same bias (Appendix~\ref{app:size}).", r"with 205 million weights, had about the same bias as Chronos-Bolt Tiny (Appendix~\ref{app:size}).")

    # --------------------------------------------------------------------- 5.3
    sw("The layout of the input decides how far a shift moves it. If every reading and target keeps its position at all origins,",
       "The layout of the input decides how far a shift moves it. Usually every reading moves with the origin. If every reading and target keeps its position instead,")
    between(r"Models differ less in this factor than in the first. Across the 40 comparisons", r"\subsection{The bias appears for every model and dataset}",
            r"""The share lost varies less than the optimism acquired. Across the 40 comparisons of Figure~\ref{fig:passes}b, it ranged from 23\% to almost all of the optimism, whereas the optimism ranged from 1 to 68\% of the held-out loss. On a logarithmic scale, the optimism acquired accounts for about four fifths of the variance of the bias (Appendix~\ref{app:factors}).

""")

    # --------------------------------------------------------------------- 5.4
    sw(r"This paper compares the two origins 330 times for models trained at the earlier one. In 170 of these comparisons the interval for the held-out benefit lay above zero. The in-sample backtest favoured the early forecast in 40 of them, and in 19 its interval excluded zero as well (Table~\ref{tab:reversals}). We found no case of the opposite error.",
       r"This paper makes 382 comparisons of two origins for models trained at the earlier one. In 197 of them the interval for the held-out benefit lay above zero. The in-sample backtest favoured the early forecast in 47 of these, and in 19 its interval excluded zero as well (Table~\ref{tab:reversals}). The 19 cases come from eight pairs of model and dataset, all with electricity data. We found no case of the opposite error.")
    sw(r"A test planned in advance confirmed the pattern on new data (Appendix~\ref{app:confirm}).", r"A test planned in advance confirmed the pattern on two further datasets (Appendix~\ref{app:confirm}).")
    sw(r"Without four zones that share almost the same load curve, a split we had not planned, it was 54\%.", r"Leaving out four zones with almost the same load curve, which we had not planned, gave 54\% for load after eight passes.")
    sw(r"After one pass, the optimism of TimesFM~2.5 at the training origin was 5 to 19\% of the held-out loss, against 1 to 4\% for Chronos-Bolt Tiny on the same data. It also kept only 10 to 23\% of it at midnight after eight passes (Appendix~\ref{app:crossed}).",
       r"After one pass, TimesFM~2.5 had acquired an optimism of 13\% for traffic and 19\% for load, against 4 and 3\% for Chronos-Bolt Tiny (Appendix~\ref{app:crossed}).")
    sw(r"The held-out estimate was the better guide to later dates (Table~\ref{tab:domainlater}).", r"The held-out estimate was the better guide to later dates (Tables~\ref{tab:domainbenefits} and~\ref{tab:domainlater}).")

    # --------------------------------------------------------------------- 5.5
    sw(r"but the dates trained at each origin keep their own bias. Thin lines show five pretrained configurations on two electricity datasets, thick lines their medians. \textbf{b,} Every target alternates between the origins, which shrinks both biases. Points are datasets.",
       r"but the dates trained at each origin keep a bias of their own. Thin lines show five pretrained configurations on two electricity datasets, thick lines their medians. All shares use one training budget, so the outer points differ from the medians in Section~\ref{sec:transfer}. \textbf{b,} Every target alternates between the origins, which shrinks both biases. Colours show which origin a target met first, and points are datasets.")
    between(r"Dividing the dates between two origins is not enough. Figure~\ref{fig:exposure}a tests", "Training every target at both origins removes most of the bias,",
            r"""Dividing the dates between two origins is not enough. We trained five pretrained configurations on the two electricity datasets with different shares of the dates at 16:30 and the same number of passes (Figure~\ref{fig:exposure}a). The bias over all dates stayed within 1.3 points of the straight line between the two single origins and within 0.5 on average (2.1 and 0.6 with a falling rate). With 70\% of the dates at 16:30, about half of the bias was left. At equal shares, the median bias over all dates was only 1.3\%, because two groups offset each other. Dates trained at 16:30 had a median bias of 5.8\% and dates trained at midnight one of $-4.3$\%, so any selection with more dates from one origin would be biased again. For two small models trained from random weights, the bias sagged up to 3.5 points below the line (Appendix~\ref{app:matched}).

""")
    sw(r"A fair comparison does not make the scores right. After 16 passes, in-sample errors were too low by about a tenth of the held-out loss under either schedule",
       r"The in-sample errors themselves stay too low. After 16 passes, they fell short by about a tenth of the held-out loss under either schedule")

    # --------------------------------------------------------------------- 5.6
    between("Fine-tuning at one origin changes the forecasts as well as the backtest. Before fine-tuning,", r"\section{Discussion}",
            r"""Fine-tuning at one origin also changes the forecasts. Before it, updating Chronos-Bolt Tiny at midnight reduced CRPS on later dates by almost 8\% in both datasets. Fine-tuning at 16:30 improved both forecasts, but the early one more, and left a benefit of 3.2\% in SENSE and 1.2\% in Portugal (Table~\ref{tab:policy}). Chronos-2 lost nothing in SENSE and about a third in Portugal. Across the eight datasets, the benefit shrank in 17 of 24 cases (Table~\ref{tab:domainlater}). A held-out backtest of such a model is free of the bias, but it measures only how well this model uses the new readings. For Chronos-Bolt Tiny, retraining at midnight more than doubled the benefit.

A model trained at both origins can serve both forecasts. Across the eight datasets, alternating the origin lowered the CRPS of the update in 22 of 24 cases, by a median of 2.7\% (Appendix Figure~\ref{fig:laterdomains}). The early forecast can suffer, however. With the default budget, random origins raised its CRPS for Chronos-Bolt Tiny by 1.8 and 2.6\%.

""")

    # -------------------------------------------------- discussion, conclusion
    sw(r"A single origin in between is not enough. After 16 passes at ten times the usual learning rate, targets trained only at 17:00 still favoured the 16:30 forecast over the one at midnight by 18\% (Appendix~\ref{app:neither}).",
       r"A single origin in between does not guarantee this. After prolonged training, targets trained only at 17:00 still favoured the 16:30 forecast over the one at midnight by 18\%, whereas for training at 20:00 the intervals include zero (Appendix~\ref{app:neither}).")
    sw(r"The in-sample error dips at the training origin, but so does the held-out error to a lesser degree, and in the planned test models trained at random origins dipped at the edge of their range. An estimate from the gradients of one fit had the right sign in all 24 cases. Its size was 0.6 to 6.2 times the measured bias for two models and typically 8 to 43 times for the third.",
       r"Across forecast origins, the in-sample error has a local minimum where the model was trained. The held-out error has a smaller one there too, and models trained at random origins can have one at the edge of their range. An estimate from the gradients of one fit had the right sign in all 24 cases. Its size was 0.6 to 6.2 times the measured bias for TimesFM~3.0 and T0~gamma and typically 8 to 43 times for Chronos-Bolt Tiny.")
    sw(r"In our example, the search validates each configuration at its own training origins and so judged daily windows at midnight alone. Scored at every hour of the same month, hourly windows had the lower error in all ten runs (Appendix~\ref{app:example}).",
       r"In the NeuralForecast example, the search validates each configuration at its own training origins and so judged daily windows at midnight alone. Scored at every hour of the same month, hourly windows had the lower error in all ten runs, but scored at midnight alone in only one (Appendix~\ref{app:example}).")
    sw("A model remembers an outcome best from the input with which it learned it. A backtest on training dates therefore favours the forecast that the model was trained to make,",
       "Optimism is largest for the input that a model was trained on. A backtest on training dates therefore favours the forecast that the model was trained to make,")

    # ------------------------------------------------------------ cuts for space
    sw(r" The guide of another library shows how to score a model on its training dates in order to detect overfitting \citep{skforecast}.", "")
    sw(r" Rolling-origin studies, such as demand forecasts renewed every 15 minutes \citep{kozak}, score each forecast on data after its training window.", "")
    sw(r"For a model trained at $s$, the first factor is the optimism acquired at the training origin and the second the share of it that is lost at the other origin.",
       r"For a model trained at $s$, the two factors are the optimism acquired there and the share of it that is lost at the other origin.")
    sw("The non-overlapping dates are few, so each was used many times. To see how the bias scales, we also trained", "To see how the bias scales, we also trained")
    sw(r"Leads 1 to 15, which a model trained at 16:30 uses at midnight without having trained them, do not explain it. Adding them to the loss changed the bias of Chronos-Bolt Tiny by at most 0.2 points (Table~\ref{tab:full}).",
       r"Training leads 1 to 15 at 16:30 as well, which only the update needs, changed the bias of Chronos-Bolt Tiny by at most 0.2 points (Table~\ref{tab:full}).")
    sw(r"In Figure~\ref{fig:transfer}, one new reading removes 14 to 20\% of the optimism of the two networks, and between 17 and 60\% is lost at the other end of the evening. Chronos-2 reads patches of 16 readings, and part of its optimism returns as the shift nears a whole patch, which groups the same readings as in training (Appendix~\ref{app:patches}).",
       r"In Figure~\ref{fig:transfer}, one new reading removes 14 to 20\% of the optimism of the two networks. In seven of the eight cases, part of it returns toward the far end of the evening, where the shift nears the 16 readings of a patch, the unit in which both networks read their input (Appendix~\ref{app:patches}).")
    sw(r"LightGBM trained on rows of features built at 16:30, and updated by recomputing the features at midnight, had a bias of about 2\% at the library default and of 15.0 and 16.3\% with larger trees. Adding rows built at midnight cut the latter to 4.3 and 2.1\%. A forecaster who plans to update would add them, so the trees show the mechanism and say little about practice (Appendix~\ref{app:trees}).",
       r"LightGBM trained on features built at 16:30, and updated by recomputing them at midnight, had a bias of about 2\% at the library default and of 15.0 and 16.3\% with larger trees. Adding rows built at midnight cut the latter to 4.3 and 2.1\%. A forecaster who plans to update would add them, so the trees show the mechanism and say little about practice (Appendix~\ref{app:trees}).")
    between("The same reasoning applies to other inputs that differ between two forecasts.", r"\subsection{The real benefit of updating shrinks as well}",
            r"""The same reasoning applies to other inputs that differ between two forecasts. After four passes of Chronos-Bolt Tiny with the full history of 336 readings, an in-sample comparison with the last 96 alone was biased toward the full history by 2.2\% in both datasets. Training on the last 96 readings turned the bias around, to 1.4 and 1.2\% in their favour (Table~\ref{tab:context}). Random origins do not help here, because they always provide at least 335 readings (Appendix~\ref{app:context}).

""")
    sw(" Another series can still train on a day that is held out, which would make us understate the bias. The calendar blocks below exclude this.", "")
    sw(" In these three cases the training loss covers the target day only.", "")
    sw(r"The approximation ignores how the steps on different dates interact. We use it for the direction of the bias and its dependence on training and do not claim that it gives the size (Appendix~\ref{app:gradients}).",
       r"The approximation ignores how the steps on different dates interact, so we use it for the direction of the bias and its dependence on training and not for its size (Appendix~\ref{app:gradients}).")
    sw(r"When each SENSE site kept or updated its forecast according to its in-sample losses, CRPS on later dates fell by 1.8\% relative to never updating, against 3.2\% when held-out losses decided or every site updated.",
       r"When each SENSE site decided by its in-sample losses whether to update, CRPS on later dates fell by 1.8\% relative to never updating, against 3.2\% when held-out losses decided or every site updated.")
    sw("A bias of this size distorts how much an update is worth even where both backtests favour it. For hourly temperature,", "The bias distorts the value of an update even where both backtests favour it. For hourly temperature,")
    sw(r" For traffic speeds, it missed a benefit of 7 to 10\%, because held-out dates still belong to the earlier period.", r" It cannot show changes over time, however, because held-out dates belong to the earlier period (Appendix~\ref{app:laterdomains}).")
    sw(r"train each target rarely." + "\n\n" + "The in-sample errors themselves stay too low.", r"train each target rarely. The in-sample errors themselves stay too low.")
    sw(" The audit was coded once, by an AI agent.", "")

    # ------------------------------------------------------ decisions after alternating
    sw(r"Alternating the origin from one pass to the next reduced the median absolute bias across the 24 cases from 9.3 to 1.2\% (Figure~\ref{fig:domains}), and from 12.3 to 1.2\% when both schedules ran for exactly 16 passes. Nine intervals still exclude zero, all on the side of the early forecast.",
       r"Alternating the origin from one pass to the next reduced the median absolute bias across the 24 cases from 9.3 to 1.2\% (Figure~\ref{fig:domains}). The two backtests then preferred the same forecast in all 24 cases, whereas they had disagreed in 13 after training at the earlier origin. Nine intervals still exclude zero, all on the side of the early forecast.")

    # =============================== second reader (23 December, 14:00 UTC)
    # -------------------------------------------------- abstract, contributions
    sw("the bias points toward the forecast origin used in training and grows with the learning rate summed over all passes.",
       "the bias points toward the forecast origin used in training and generally grows with the learning rate summed over all passes.")
    sw(r"In a test planned in advance on two further datasets, the bias was 26 and 60\% after eight passes, and 16 and 15\% after the number that validation would have chosen. With the default training steps of two libraries, still at a single origin, it was 1.4 to 2.1\%.",
       r"In a test planned in advance, a fourth model had a bias of 26 and 60\% on two further datasets after eight passes, and of 8 and 15\% after one, where its held-out error was lowest. With the default training steps of two libraries on a year of about 80 series, still at a single origin, it was 1.4 to 2.1\%.")
    sw(r"and training each target alike at every compared origin removes most of it." + "\n", r"and training each target alike at every compared origin usually removes most of it." + "\n")
    sw("which grows with the learning rate summed over all passes and differs widely between models.", "which generally grows with the learning rate summed over all passes and differs widely between models.")
    sw("and in a test fixed in advance on two further datasets", "and in a test fixed in advance with a fourth model on two further datasets")
    sw(r"Training each target at both origins removes most of the bias (Section~\ref{sec:origins}).", r"Training each target at both origins removed more than half of the bias in 22 of the 24 cases (Section~\ref{sec:origins}).")

    # -------------------------------------------------- 3.2, 3.3
    sw("The backtest then favours the training origin, unless the squared norm of the other input is larger by more than this distance.",
       r"The backtest then favours the training origin, unless the squared norm of the other input is larger by at least this distance, as when that input only adds readings that training never used (Appendix~\ref{app:layout}).")
    sw(r"With a mean bias of $a$ toward $s$ in the first group and of $b$ toward $t$ in the second, the bias over all dates is $\alpha a-(1-\alpha)b$. It is a straight line in $\alpha$ if $a$ and $b$ do not depend on the share, as for a fixed $G$. The proposition also covers a change in the length of the history.",
       r"With a mean difference in optimism of $a$ toward $s$ in the first group and of $b$ toward $t$ in the second, the difference over all dates is $\alpha a-(1-\alpha)b$. It is a straight line in $\alpha$ if $a$ and $b$ do not depend on the share, as for a fixed $G$. The bias $B$ follows a line as well only if the held-out loss by which it divides does not depend on the share either.")
    sw(r"and the predicted bias over all dates stays close to a straight line (Appendix~\ref{app:matched}).", r"and the predicted difference over all dates stays close to a straight line (Appendix~\ref{app:matched}).")
    sw(r"At the training origin the sum grows with the learning rate summed over the passes, which drives the first factor of Equation~\eqref{eq:bias}.",
       r"For a given batch size, the sum at the training origin grows with the learning rate summed over the passes, which drives the first factor of Equation~\eqref{eq:bias}.")
    sw("change about linearly with the share of dates trained at each origin and arise for any other change of input.", "change about linearly with the share of dates trained at each origin and arise for other changes of input as well.")

    # -------------------------------------------------- 4
    sw(r"Our plans measured the bias as the plain difference between the percentage benefits, which changes one outcome, on archive size (Appendix~\ref{app:passes}).",
       r"Our plans measured the bias as the plain difference between the percentage benefits. By that measure one prediction failed, that 16 times as many dates change the bias by less than a factor of two, and by Equation~\eqref{eq:bias} it holds narrowly (Appendix~\ref{app:passes}).")

    # -------------------------------------------------- 5.2
    sw(r"What counts is mainly the learning rate summed over all passes (Figure~\ref{fig:passes}a). At the same sum, a falling rate gave 0.94 to 1.13 times the optimism of a constant one, but a rate of $10^{-4}$ mostly gave less than one of $10^{-5}$, down to a fifth for Chronos-2 (Appendix~\ref{app:size}). Models differ widely. At the same sum, Chronos-2 acquired three to five times the optimism of Chronos-Bolt Tiny with all weights trained, but less than a sixth of it with low-rank adapters (LoRA), the default for this model in AutoGluon \citep{agcode}.",
       r"For a given batch size, what counts is mainly the learning rate summed over all passes (Figure~\ref{fig:passes}a). At the same sum, a falling rate gave 0.94 to 1.13 times the optimism of a constant one. A rate of $10^{-4}$ mostly gave less than one of $10^{-5}$, down to a fifth for Chronos-2, and one of $10^{-3}$ damaged the models and broke the pattern (Appendix~\ref{app:size}). Models differ widely. At the same sum, the optimism of Chronos-2 was three to five times that of Chronos-Bolt Tiny with all weights trained and less than a sixth of it with low-rank adapters (LoRA), the default in AutoGluon \citep{agcode}. Adapters need higher rates, however, and with the rate and passes that validation chose their bias was 2.8 to 4.2\% (Table~\ref{tab:crossmodels}).")

    # -------------------------------------------------- 5.4
    sw(r"This paper makes 382 comparisons of two origins for models trained at the earlier one. In 197 of them the interval for the held-out benefit lay above zero.",
       r"This paper makes 382 comparisons of two origins for models trained at the earlier one, many of them for the same fits after different numbers of passes. In 197 of them the interval for the held-out benefit lay above zero.")
    sw(" We found no case of the opposite error.", "")
    sw(r"Validation at 16:00 would have stopped after four passes and one, with a bias of 16 and 15\%.",
       r"Validation at both origins, as in our other experiments, would have stopped after one pass, with a bias of 8 and 15\%. Validation at 16:00 alone would have stopped after four passes and one (16 and 15\%).")

    # -------------------------------------------------- 5.5
    sw(r"At equal shares, the median bias over all dates was only 1.3\%, because two groups offset each other. Dates trained at 16:30 had a median bias of 5.8\% and dates trained at midnight one of $-4.3$\%, so any selection with more dates from one origin would be biased again. For two small models trained from random weights, the bias sagged up to 3.5 points below the line (Appendix~\ref{app:matched}).",
       r"At equal shares, two opposite biases offset each other. The median over the ten combinations was 5.8\% for dates trained at 16:30, $-4.3$\% for dates trained at midnight and 1.3\% for all dates, so any selection with more dates from one origin would be biased again. For two small models trained from random weights, the bias sagged up to 3.5 points below the line, because their held-out loss at 16:30, by which we divide, rose when few dates were trained there (Appendix~\ref{app:matched}).")
    sw(r"On the electricity datasets, random origins left 1.0 to 2.2\%. Sampled windows left 0.4 to 0.8\%, because they are spread over the whole record and train each target rarely.",
       r"In the main experiment, random origins left 1.0 to 2.2\% on the electricity datasets and 6.0 of 17.1\% on hourly temperature (Appendix~\ref{app:weather}). Sampled windows left 0.4 to 0.8\%, because they are spread over the whole record and train each target rarely.")
    sw("The same reasoning applies to other inputs that differ between two forecasts.", "The same can happen with other inputs that differ between two forecasts.")

    # -------------------------------------------------- discussion, conclusion
    sw("each target should have been trained equally often with every input in the comparison.", "each target should have been trained equally often with every input in the comparison. Up to 13\\% was left even then in our experiments, because only the distance term cancels.")
    sw("An estimate from the gradients of one fit had the right sign in all 24 cases. Its size was 0.6 to 6.2 times the measured bias", "An estimate from the gradients of one fit was 0.6 to 6.2 times the measured bias")
    sw("Most software avoids the bias between forecast origins by default.", "Most software limits the bias between forecast origins by default.")
    sw("It extends to other changes of input and disappears when the target is held out for every forecast that is compared.",
       "It also appeared when only the length of the history changed, and it disappears when the target is held out for every forecast that is compared.")

    # -------------------------------------------------- cuts to make room (all of it is in the appendix)
    sw(r" Forecasting libraries nevertheless support historical evaluation with fixed parameters \citep{darts}.", "")
    sw(r"The bias $B$ follows a line as well only if the held-out loss by which it divides does not depend on the share either.",
       r"So is the bias $B$ if the held-out loss by which it divides does not depend on the share either.")
    sw(r"By that measure one prediction failed, that 16 times as many dates change the bias by less than a factor of two, and by Equation~\eqref{eq:bias} it holds narrowly (Appendix~\ref{app:passes}).",
       r"One prediction, that 16 times as many dates change the bias by less than a factor of two, failed by that measure and holds narrowly by Equation~\eqref{eq:bias} (Appendix~\ref{app:passes}).")
    sw(r"Validation at the training origin would not have limited the bias of Chronos-Bolt Tiny. Its held-out error at 16:30 kept falling through all 16 passes, whereas its mean over both origins was lowest after two to eight, where the bias was 1.6 to 4.4\%. Larger networks acquire more optimism per pass but need fewer passes, and at its lowest error Chronos-Bolt Base, with 205 million weights, had about the same bias as Chronos-Bolt Tiny (Appendix~\ref{app:size}).",
       r"For Chronos-Bolt Tiny, validation limits the bias only if it scores both origins. The held-out error at 16:30 kept falling through all 16 passes, whereas the mean over both origins was lowest after two to eight, with a bias of 1.6 to 4.4\%. Larger networks acquire more optimism per pass but need fewer passes, and at its lowest error Chronos-Bolt Base had about the same bias (Appendix~\ref{app:size}).")
    sw(r" Validation at 16:00 alone would have stopped after four passes and one (16 and 15\%). Leaving out four zones with almost the same load curve, which we had not planned, gave 54\% for load after eight passes.", "")
    sw(r"It cannot show changes over time, however, because held-out dates belong to the earlier period (Appendix~\ref{app:laterdomains}).", r"Neither can show changes over time (Appendix~\ref{app:laterdomains}).")
    sw(r"The in-sample errors themselves stay too low. After 16 passes, they fell short by about a tenth of the held-out loss under either schedule (Appendix~\ref{app:domaingaps}).",
       r"The in-sample errors themselves stay too low, after 16 passes by about a tenth of the held-out loss under either schedule (Appendix~\ref{app:domaingaps}).")
    sw(r" Chronos-2 lost nothing in SENSE and about a third in Portugal.", "")
    sw(r"Across forecast origins, the in-sample error has a local minimum where the model was trained. The held-out error has a smaller one there too, and models trained at random origins can have one at the edge of their range.",
       r"The in-sample error has a local minimum at the training origin, but the held-out error can have one there too, and so can models trained at random origins at the edge of their range.")
    sw(r"In the NeuralForecast example, the search validates each configuration at its own training origins and so judged daily windows at midnight alone. Scored at every hour of the same month, hourly windows had the lower error in all ten runs, but scored at midnight alone in only one (Appendix~\ref{app:example}).",
       r"In the NeuralForecast example, the search judged daily windows at midnight alone, because it validates each configuration at its own training origins. Hourly windows had the lower error in all ten runs when scored at every hour, but in only one when scored at midnight (Appendix~\ref{app:example}).")
    sw(r"Such leakage is usually studied for its effect on a single score \citep{kapoor2023}. Here it reaches both forecasts and still biases the comparison between them.",
       r"Leakage is usually studied for its effect on a single score \citep{kapoor2023}. Here it biases a comparison.")
    sw(r"Training leads 1 to 15 at 16:30 as well, which only the update needs, changed the bias of Chronos-Bolt Tiny by at most 0.2 points (Table~\ref{tab:full}).",
       r"Training leads 1 to 15 as well, which only the update needs, changed the bias by at most 0.2 points (Table~\ref{tab:full}).")
    sw(r"It changed no decision. In-sample and held out, the update lowered CRPS in SENSE, by 0.4 and 1.8\%, and raised it in Portugal, by 3.7 and 2.3\%.",
       r"It changed no decision, because both backtests favoured the update in SENSE and the early forecast in Portugal.")
    sw(r"Neither gradient descent nor pretraining is needed for the bias. LightGBM trained on features built at 16:30, and updated by recomputing them at midnight, had a bias of about 2\% at the library default and of 15.0 and 16.3\% with larger trees. Adding rows built at midnight cut the latter to 4.3 and 2.1\%. A forecaster who plans to update would add them, so the trees show the mechanism and say little about practice (Appendix~\ref{app:trees}).",
       r"Neither gradient descent nor pretraining is needed for the bias. LightGBM trained on features built at 16:30 had a bias of about 2\% at the library default and of 15.0 and 16.3\% with larger trees. Adding rows built at midnight cut the latter to 4.3 and 2.1\%. A forecaster who plans to update would add them, so the trees show only the mechanism (Appendix~\ref{app:trees}).")
    sw("\n\n" + r"The bias is so large here mainly because of the model. After one pass, TimesFM~2.5 had acquired an optimism of 13\% for traffic and 19\% for load, against 4 and 3\% for Chronos-Bolt Tiny (Appendix~\ref{app:crossed}).",
       r" The bias is so large here mainly because of the model, which acquired an optimism of 13 and 19\% in one pass, against 4 and 3\% for Chronos-Bolt Tiny (Appendix~\ref{app:crossed}).")
    sw(r"Random origins do not help here, because they always provide at least 335 readings (Appendix~\ref{app:context}).", r"Random origins, which always provide at least 335 readings, do not help here (Appendix~\ref{app:context}).")
    sw("Our medians describe our settings, because the size of the bias depends on the model, the data and the training.", "The size of the bias depends on the model, the data and the training, so our medians describe our settings.")
    sw(r" The rate of $10^{-3}$, which damaged full training, is left out.", "")
    # short last lines
    sw("so the advantage of having seen that outcome should reach both and cancel.", "so the advantage of having seen it should reach both and cancel.")
    sw("every reading to be predicted lies closer, and part of what it learned about that day is lost.", "every reading to be predicted lies closer, and part of what it learned is lost.")
    sw("and in a test fixed in advance with a fourth model on two further datasets", "and in a planned test with a fourth model on two further datasets")
    sw(r"So is the bias $B$ if the held-out loss by which it divides does not depend on the share either.", r"So is the bias $B$ if its divisor does not depend on the share either.")
    sw("For electricity we divided the scores of each series by its historical mean and multiplied by 100.", "Electricity scores were divided by the historical mean of the series and multiplied by 100.")
    sw("They describe variation over these dates, splits and seeds and are not adjusted for multiple comparisons", "They reflect these dates, splits and seeds and are not adjusted for multiple comparisons")
    # unclear references
    sw(r"and one of $10^{-3}$ damaged the models and broke the pattern", r"and one of $10^{-3}$ damaged fully trained models and broke the pattern")
    sw("The bias is so large here mainly because of the model, which acquired", "After training at 16:00 it is so large mainly because of the model, which acquired")
    sw(r"Up to 13\% was left even then in our experiments, because only the distance term cancels. A single origin in between does not guarantee this. After prolonged training,",
       r"A single origin in between is no safe substitute. After prolonged training,")
    sw(r"whereas for training at 20:00 the intervals include zero (Appendix~\ref{app:neither}).",
       r"whereas for training at 20:00 the intervals include zero (Appendix~\ref{app:neither}). Even equal training left up to 13\% in our experiments, because only the distance term cancels.")

    # study L: the norm term from gradients
    sw("[[SIZEMAIN]] ", r"Estimates of the norm term from gradients come within three points of the largest remainders but are too imprecise for the smaller ones (Appendix~\ref{app:gradients}). ")
    sw(r"so we use it for the direction of the bias and its dependence on training and not for its size (Appendix~\ref{app:gradients}).",
       r"so we rely on it for the direction of the bias and its dependence on training, not for its size (Appendix~\ref{app:gradients}).")
    # room for the sentence above
    sw("and it disappears when the target is held out for every forecast that is compared.", "and it disappears when the target is held out for every compared forecast.")
    sw("A forecaster who plans to update would add them, so the trees show only the mechanism", "Anyone planning to update would add them, so the trees show only the mechanism")

    # a short abstract (the ICML template asks for roughly 4 to 6 sentences)
    i, j = t.index("\\begin{abstract}\n") + len("\\begin{abstract}\n"), t.index("\n\\end{abstract}")
    t = t[:i] + r"""Forecasters replay past dates to decide whether a later, better-informed forecast is worth waiting for. If the model was trained on those dates, the advantage of having seen them might seem to cancel, because both forecasts share the model and the outcome. It does not, because a model learns an outcome through the input it was trained on, and its in-sample error is most flattering for that input. For ridge regression, we derive this bias in closed form. When three foundation models were trained at the earlier of two forecast times, in-sample backtests undervalued the later forecast on all eight datasets, by a median of 9\% of the held-out error. The bias grows with training and was 1 to 2\% after the default number of steps in two libraries. Holding out the target for every compared forecast avoids it, and training each target equally at every compared time usually removes most of it.""" + t[j:]

    # the idea of the title in the introduction and the conclusion, and a heading on one line
    sw("The in-sample backtest therefore favours the forecast that the model was trained to make.",
       "The in-sample backtest therefore favours the forecast that the model was trained to make, and waiting looks less useful than it is.")
    sw("even though both forecasts share the model and the outcome. The bias grows",
       "even though both forecasts share the model and the outcome. If that is the earlier forecast, the value of waiting for new data is understated or hidden altogether. The bias grows")
    sw(r"\subsection{Optimism is acquired with the summed learning rate}", r"\subsection{Optimism grows with the summed learning rate}")
    sw("Adapters need higher rates, however, and with the rate and passes that validation chose their bias was", "Adapters need higher rates, however, and at the validated setting their bias was")
    return t
