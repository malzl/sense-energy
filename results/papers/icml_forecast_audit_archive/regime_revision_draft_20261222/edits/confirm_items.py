import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc
B = '/tmp/claude-1018/s/533246995823/scratchpad/draft/'
m = Doc(B + 'paper/main.tex')
m.sub(r'by a median of 9.0 percentage points. \pend{C1} The bias grows',
      r'by a median of 9.0 percentage points. A test planned in advance, with a fourth model on two new datasets, confirmed the bias, at 10 and 15 points after a single pass over the data. The bias grows')
m.sub(r'''\pend{confirmation}

''', r'''A test planned in advance confirmed the pattern on new data (Appendix~\ref{app:confirm}). TimesFM~2.5, which we had not used before, was trained at 16:00 on hourly traffic in Madrid and on hourly load in 11 zones of a utility. After the eight passes fixed beforehand, the gap of its midnight update was 47 points (36 to 60) for traffic and 146 (89 to 218) for load. On the training days, waiting then seemed to more than double the error of the load forecast, whereas on the same days held out it lowered the error by 19\% (14 to 24). The gap was already 10 and 15 points after one pass. It was negative after training at midnight and fell to 1 and 8 points with random origins.

''')
m.sub(r'''With the default budget on all days the dip was only 1.0\% in SENSE. \pend{confirmation C5} The dip''',
      r'''With the default budget on all days the dip was only 1.0\% in SENSE. In the planned test it was 36 and 54\%, but random origins also left a dip of 4 to 5\% at 16:00, the first origin of their range. The dip''')
m.save()

a = Doc(B + 'app_confirm.tex')
a.sub('%TEXT:confirmresults\n', r'''The three primary hypotheses held in both datasets (Table~\ref{tab:confirm} and Figure~\ref{fig:confirm}). After eight passes at 16:00, the in-sample gap was 47.2 points for traffic and 146.2 for load. After training at midnight it was $-21.7$ and $-51.4$. With random origins it was 1.1 and 8.3 points, or 2 and 6\% of the gap after training at 16:00. A common weight for the four equal zones left the estimates for load unchanged and widened the interval of the first from 89--218 to 83--232 points.

The gaps are so wide because the in-sample error at the training origin became small. For load, eight passes at 16:00 lowered the CRPS of the early forecast on training days from 6.7 to 2.5, while the CRPS of the update stayed between 5.2 and 5.7. The in-sample backtest therefore suggested that waiting raises CRPS by 127\%. On held-out days waiting lowered it by 19\%, and on later dates by 21\%. For traffic, training at 16:00 did real harm to the update, which was 17\% worse than the early forecast both held out and on later dates. The in-sample backtest put this loss at 65\%.

Eight passes are more than validation would have chosen. Held-out CRPS at 16:00 was lowest after four passes for traffic and after one for load, where the gap was 25.8 (19.0 to 33.7) and 14.9 points (9.6 to 22.0). %TEXT:crossed

The gap grew between the first and the eighth pass by 37.3 points (28.8 to 47.1) for traffic and by 131.3 (79.2 to 197.1) for load, as predicted. The prediction for the dip held only in part. After training at 16:00, the mean in-sample CRPS one hour earlier and later was 35.5 and 54.0\% higher than at 16:00, by far the largest such difference at any origin. We had also expected no dip at 16:00 with random origins. There it was 4.6 and 4.2\%, again the largest, because 16:00 was the first of the nine training origins and the error rises outside of their range. A small dip can thus mark the edge of a range of training origins.

The last hypothesis concerned the patches. If optimism depends on how similar two inputs look to the model, it should return where the shift is a whole patch and the readings fall into the same positions. For origins 28, 32 and 36 hours before 16:00, optimism at 32 hours, exactly one patch, exceeded the mean of the other two by 0.41 (0.22 to 0.65) for traffic and 0.42 (0.25 to 0.63) for load. It was also higher after 24 hours than after 20 or 28, where the daily cycle lines up again, although we had not planned this comparison.
''')
a.sub('%CAPFIG:confirm} \\textbf{a,}', 'On new data and with a new model, the bias again followed the training origin and grew with every pass.} \\textbf{a,}')
a.sub('Optimism at each hourly forecast origin after eight passes. The target day is the same at every origin.',
      'Optimism at each hourly forecast origin after eight passes. It peaks at the origin used in training and is nearly level across the range of random origins. The target day is the same at every origin.')
a.sub('%CAP:confirm} Reduction', 'After eight passes at 16:00, the in-sample backtest put the benefit of updating 47 and 146 points too low.} Reduction')
a.save()
