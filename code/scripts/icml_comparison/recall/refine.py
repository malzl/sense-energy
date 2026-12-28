from pathlib import Path
p=Path("results/papers/icml_forecast_audit/main.tex")
s=p.read_text()
def sub(a,b):
    global s
    assert a in s,a
    s=s.replace(a,b)
def between(a,b,t):
    global s
    i=s.index(a);j=s.index(b,i)
    s=s[:i]+t+s[j:]
between('Two forecasts can share',r'\end{abstract}',r'''A forecast comparison can favour the wrong issue time even when both forecasts have exactly the same outcomes in their training data. We introduce a randomised audit that assigns two forecast tasks to paired dates without changing the observations or targets. From one model fit, we derive a finite sample lower confidence bound on how much the assignment changes relative accuracy. The bound allows dependence across dates and series. Across electricity demand and temperature experiments, forecast scores identify 60--75\% of assignments after four training passes. We then assess the benefit of updating electricity forecasts at midnight at 77 clinical sites in England. When 90\% of training examples use the earlier issue time, the update raises the continuous ranked probability score by 19.3\% on reused dates but lowers it by 4.2\% on 19,950 later site days. With equal numbers at each issue time, the update improves accuracy in both periods.
''')
sub('A forecast comparison can favour the wrong issue time even when both forecasts have exactly the same outcomes in their training data.', 'Two forecasts can be evaluated on the same outcomes and still benefit unequally from prior exposure to them.')
sub('the comparison on previously seen days favours whichever issue time the model learnt for those days. Later observations show that the update improves accuracy at 74 of the 77 clinical sites.',r'the result on previously seen days depends on the share of training examples issued at each time. With equal shares, the update improves accuracy on subsequent dates at 74 of the 77 clinical sites. With 90\% of examples issued early, the comparison across all reused dates favours the earlier forecast, whereas later observations favour the update.')
sub('A negative sign exchanges the tasks. We collect the signs in','A negative sign exchanges the tasks. We collect the signs in') if 'A negative sign exchanges the tasks. We collect the signs in' in s else None
sub('Maintain a signed count and a list of positive entries deferred when the count has reached $c$.','Start a count at zero. For each positive entry, increment the count if it is below $c$ and otherwise defer the entry on a list.')
sub('We therefore also fit reference models and compare the bound with the measured change.',r'''In particular, this bound can quantify how much the relative accuracy on individual dates must have changed, even when changes in opposite directions cancel in the panel mean (Appendix~\ref{app:proof}). We also fit reference models and compare the bound with the measured change.''')
sub('and averages predictions at each quantile level within each block of three.', 'and averages the three outputs at each nominal quantile level. We order the resulting deciles for scoring.')
sub('Averaging at equal quantile levels specifies one forecast of the mean and assumes a common rank within the block.', 'For ordered outputs this average assumes a common rank within the block.')
sub('All forecasts refer to the same calendar day and are issued at the same time.', 'Both forecasts cover the same target period and are issued at the same time.')
sub(r'We use a common threshold probability of $0.05/512$ per comparison. This allocation covers all 432 applications of the random walk bound reported here, including controls and repeated assessments during training.',r'We use a common threshold probability of $0.05/512$ per comparison. This allocation covers the comparisons in Appendix~\ref{app:data}, including controls and repeated assessments during training.')
sub('Both tasks win on the dates assigned to them in only ten.', 'Mean CRPS favours each task on its own assigned dates in ten of the 18 fits.')
sub('the preferred task changes in 16 of 18 comparisons.', 'the lower scoring task differs between assignment groups in 16 of 18 fits.')
sub('A single forecast loss can reveal which task the model saw if the easier date also happens to be the one assigned to it.', 'A rule based on a single task can confuse a date that was easy to forecast with one that the model saw for that task.')
sub('Recovery at 16 passes falls to', 'With a new subset and assignment, recovery at 16 passes is')
sub('The lower bounds are then less than 0.02 points.', 'For this model the lower bounds are less than 0.02 points.')
sub('The lower bound on the mean absolute change in contrast is 0.91 points.',r'''The lower bound on the mean absolute change in contrast is 0.91 points. Pooling all reused dates gives a reduction of 7.5\% in SENSE and 5.1\% in Portugal. With equal numbers of examples at each issue time the opposing changes partly cancel.''')
between(r'\subsection{Exposing each date',r'\section{Discussion}',r'''\subsection{Unequal exposure across issue times}

The preceding comparison splits the dates according to their assigned task. To test whether the conclusion can also reverse across \emph{all} dates, we change the proportion of examples at each issue time. We select 80\% of pairs at random and give both dates in those pairs the same issue time. The remaining pairs retain their random assignment, which lets us audit the fit. We repeat the experiment with the other issue time. The two fits use the same outcomes and the same number of updates. Table~\ref{tab:shares} compares results for each fit with the balanced allocation.

When 90\% of examples use 16:30, the midnight update raises CRPS by 19.3\% across the reused clinical dates. On later dates, the update lowers CRPS by 4.2\% (2.7--6.2\%) and improves accuracy at 60 of 77 sites. The audit identifies the assignment in 179 of the 199 pairs that retain random issue times. In Portugal, the corresponding increase on reused dates is 19.0\%. On later dates the estimated reduction is 0.5\% ($-1.9$ to 2.7\%). Thus both panels lose the apparent advantage of the earlier forecast. Only the clinical panel provides a clear advantage for the update under this training schedule.

%%SHARETABLE%%

\subsection{Exposing each date to both tasks}

Within each pair, we now reverse the original assignment after each pass. The first pass is identical to that of the balanced fit. Every date has equal exposure to each task after an even number of passes. The number of examples, target values, parameter updates and examples per task stays fixed. We retain the original date groups when we compare the scores.

After 16 passes, the midnight forecast wins in both original groups in both datasets. In SENSE the reductions are 7.0\% and 5.5\%, compared with 7.5\% on later dates. Averaged over the two issue times, CRPS on later dates falls by 2.5\% relative to the balanced fit with a fixed assignment. Alternation changes both the estimated benefit of the update and the fitted forecasts. Its main value here is that it removes the association of a particular date with just one task. Appendix~\ref{app:later} shows why a new fixed allocation alone is insufficient to draw this conclusion.

''')
sub('If each date was used for only one task, performance on that date can favour the assigned task.', 'The model can exploit the association between each date and the task used to predict it.')
sub('The scope of the inference matters.',r'''The audit and the chronological comparison answer different questions. A large bound establishes that task assignment changed the comparisons on individual dates. Opposing changes can cancel across the panel, as the balanced experiment illustrates. Conversely, a model could favour one task across all dates because it received more practice on that task. A shift common to both dates of every pair would disappear from the audit. Consequently, the bound cannot correct a benchmark score or specify the better task on future dates.

''')
sub(' The audit requires control of example construction and applies','The audit requires control of example construction and applies')
p.write_text(s)

