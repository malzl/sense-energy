from pathlib import Path
p=Path('results/papers/icml_forecast_audit/main.tex')
s=p.read_text()
def replace(a,b,t):
    global s
    start=s.index(a);stop=s.index(b,start)
    s=s[:start]+t+s[stop:]
replace("The accuracy of a forecast update",r'\end{abstract}',r'''Comparisons of two forecasts often use the same outcomes to ensure a fair assessment. When those outcomes also entered training, the comparison can favour the forecast that the model learnt for each date. We introduce a randomised audit that varies the forecast task attached to each date while preserving all measurements and outcomes. From one model fit we derive a lower confidence bound on the mean absolute change in relative accuracy, without assuming independent forecast errors. We apply the audit to electricity demand and air temperature. At 77 clinical sites in England, we study whether the latest meter readings improve forecasts of next day electricity imports. When 90\% of examples use the earlier issue time, reusing training dates understates the benefit of updating by 18.3 percentage points of relative CRPS reduction compared with withholding the same dates. The corresponding difference across 80 Portuguese customers is 23.3 percentage points.
''')
s=s.replace('At 77 clinical sites in England, we study whether the latest meter readings improve forecasts of next day electricity imports.',r'At 77 clinical sites in England, we measure the benefit of updating electricity forecasts at midnight by the relative reduction in continuous ranked probability score (CRPS).').replace('by 18.3 percentage points of relative CRPS reduction compared with withholding the same dates','by 18.3 percentage points compared with withholding the same dates')
replace(r'In a separate chronological experiment, the result',r'\section{Related work}',r'''We compare the same clinical dates in fits that include them and fits that withhold them. When most examples use the earlier issue time, reusing dates makes the update look less accurate at 75 of the 77 sites. A separate evaluation on later dates shows how the training schedule affects the choice of issue time. With equal numbers of examples at each issue time, the update improves accuracy on subsequent dates at 74 sites.

''')
s=s.replace('We use 890 complete pairs from 76 sites for the first experiment.', 'We use 890 complete pairs from 76 sites between 1 June 2025 and 8 May 2026 for the first experiment.')
s=s.replace(r'Both forecasts use only readings available by their respective issue times.',r'We use local time and assume that each meter reading is available as soon as its half hour ends. We did not observe delivery delays.')
s=s.replace('A bound can be much smaller than the measured change because part of the change need not favour either assignment.', 'The bound can be smaller than the measured change because part of the change need not favour either assignment.')
s=s.replace('Both estimates refer to the same contrast and use the same forecasts.',r'The same random walk cutoff also permits optimisation over truncated score differences. That calculation reproduces our bound in all 18 comparisons (Appendix~\ref{app:proof}).')
s=s.replace('With a new subset and assignment, recovery at 16 passes is', 'With a new subset and assignment, recovery at 16 passes is')
s=s.replace(r'\subsection{Exposing each date to both tasks}',r'''\subsection{Comparing the same dates across fits}

The chronological comparison changes the calendar period as well as exposure to the target dates. To separate the two, we split the earlier pairs at random into five groups. We fit five models, each time withholding a different group and drawing fresh training assignments and optimisation seeds. We retain the schedule with 90\% of examples at 16:30 and train for 16 passes. Each date now has four scores per task from fits that included it and one from a fit that withheld it. We average the four scores before comparing the two tasks on exactly the same dates.

Across the clinical sites, the midnight update raises CRPS by 18.9\% when the dates enter training and by 0.6\% when they are withheld. Thus reuse understates the relative benefit of the update by 18.3 percentage points (95\% interval 13.8--24.2). The corresponding difference in Portugal is 23.3 points (15.9--35.0). The direction holds at 75 of 77 clinical sites and 75 of 80 Portuguese customers. These intervals describe variation across series and calendar periods, conditional on the fits.

On subsequent dates the midnight update improves accuracy in four of the five clinical fits and one of the five Portuguese fits (Appendix~\ref{app:later}). The consistent finding across panels concerns the size of the distortion on reused dates. Whether the update improves future forecasts depends on the fit and the panel.

\subsection{Exposing each date to both tasks}''')
s=s.replace('The share of examples at each issue time matters for both forecasts. Its association with accuracy is stronger on previously seen days.','The difference between schedules is larger on previously seen days.')
replace('The issue time used in training can reverse',r'\newpage',r'''Reusing the same outcomes for two forecasts can give a misleading estimate of the value of an update. Assigning tasks at random within pairs of dates measures how strongly the comparison depends on the training examples. For electricity forecasts, the choice of issue time during training changed the apparent benefit of waiting for new readings, even when both forecasts were scored on exactly the same dates.

''')
p.write_text(s)
p=p.parent/'supplements.tex'
s=p.read_text().replace('Each record has 399 readings.',r'For both electricity panels, a half hour is indexed by the start of the interval in local wall time. We use the English timestamps as recorded and convert the Portuguese timestamps from the end of each interval to its start. We exclude days on which the local clock changes, including when those days fall within a history. A forecast at 16:30 can use the completed interval from 16:00 to 16:30. Each record has 399 readings.')
s=s.replace(r'Twenty four of the reference assessments',r'Of these, 24 reference assessments')
s=s.replace('The second architecture is the public Granite TinyTimeMixer R2 point forecaster','The second architecture is the public Granite TinyTimeMixer R2 point forecaster').replace(r'the absolute error divided by the square root of the history variance plus $10^{-5}$ inside the square root.',r'the absolute error divided by $\sqrt{v+10^{-5}}$, where $v$ is the variance of the supplied history.')
s=s.replace('The data','The data')
replace(r'\paragraph{Data and code availability.}', 'The public data sources and checkpoint identifiers',r'''\clearpage
\subsection{Reusing and withholding the same dates}

A separate fivefold experiment addresses two limitations of the chronological comparison. Calendar conditions can change between the earlier and later dates, and a single allocation can make one model look unusually good. Within each panel we randomly partition the earlier pairs into five disjoint groups. For each group we start again from Chronos-Bolt Tiny, omit that group and use the 90\% early schedule on the other four. We redraw the assignments, the choice of pairs with a common task, the minibatch order and the optimisation randomness. All fits use 16 passes. Table~\ref{tab:crossfit} reports every fit.

\begin{table}[htbp]
\centering\small
\caption{\textbf{Value of updating within the same calendar period and on subsequent dates.} Entries are percentage reductions in CRPS at midnight. Negative values favour 16:30. The columns for reused and withheld dates contain disjoint observations within each fit. The combined comparison uses identical dates on the two sides. The later period is identical across the five fits of a panel.}
\label{tab:crossfit}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrr@{}}
\toprule
Panel & Fit & Training pairs & Withheld pairs & Reused (\%) & Withheld (\%) & Later (\%)\\
\midrule
SENSE & 1 & 794 & 199 & $-18.22$ & $-0.75$ & 2.17\\
 & 2 & 794 & 199 & $-16.25$ & 1.66 & 4.12\\
 & 3 & 794 & 199 & $-23.14$ & $-5.82$ & $-0.91$\\
 & 4 & 795 & 198 & $-19.46$ & 0.21 & 3.11\\
 & 5 & 795 & 198 & $-17.71$ & 1.61 & 1.89\\
 & Combined & & & $-18.95$ & $-0.63$ & 2.06\\
\midrule
Portugal & 1 & 960 & 240 & $-24.22$ & $-3.41$ & $-2.24$\\
 & 2 & 960 & 240 & $-22.97$ & 0.31 & 0.02\\
 & 3 & 960 & 240 & $-23.89$ & $-2.31$ & $-0.72$\\
 & 4 & 960 & 240 & $-24.56$ & $-2.60$ & $-0.34$\\
 & 5 & 960 & 240 & $-24.59$ & 4.02 & $-1.31$\\
 & Combined & & & $-24.05$ & $-0.77$ & $-0.92$\\
\bottomrule
\end{tabular*}
\end{table}

Let $E_r$ and $M_r$ be the mean scores at 16:30 and midnight for dates included in training. Let $E_w$ and $M_w$ be the corresponding scores for the same dates when withheld. The difference in the estimated value of the update in percentage points is
\[
 100\left[\left(1-\frac{M_w}{E_w}\right)-\left(1-\frac{M_r}{E_r}\right)\right].
\]
We apply common group and calendar weights to all four scores on each date. With 28-day periods the 95\% intervals are 13.6--24.2 points in England and 15.7--36.2 in Portugal. Omitting one trust at a time gives estimates of 17.0--18.9 points. In Portugal, omitting one customer at a time gives 19.0--23.5 points.

A comparison on identical dates removes the change in calendar conditions. The five training sets overlap, and each refit changes other examples as well. The comparison estimates the difference between including and withholding a group of examples under this design. It does not isolate the effect of deleting an individual record. The signs in this sensitivity analysis are fresh, and the reported intervals use reweighting rather than the randomisation bound.

\paragraph{Data and code availability.}
''')
p.write_text(s)

