import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc
m = Doc('/tmp/claude-1018/s/533246995823/scratchpad/draft/paper/main.tex')
# 3.3
m.sub('so we use it for the direction of the bias and for its decline across origins, and we test the size it predicts in Section~\\ref{sec:checks}.',
      'so we use it for the direction of the bias and its decline across origins, and test its size in Section~\\ref{sec:checks}.')
# 4
m.sub('The same design served for LightGBM \\citep{lightgbm}, whose rows we built at 16:30 and at midnight (Appendix~\\ref{app:regime}).',
      'The same design served for LightGBM \\citep{lightgbm} with rows built at 16:30 and at midnight (Appendix~\\ref{app:regime}).')
m.sub('that resample the four repetitions together with series (trusts in SENSE) and 14-day periods.', 'that resample repetitions, series (trusts in SENSE) and 14-day periods.')
# 5.1
m.sub('Training at midnight turned the bias around, and the update then looked 3.5 and 5.7 points better than it was.',
      'After training at midnight, the update looked 3.5 and 5.7 points better than it was.')
# 5.2
m.sub('A long archive helps only because a fixed budget then covers each target fewer times.', 'It helps only because a fixed budget then covers each target fewer times.')
m.sub('The larger network needs fewer passes, however, and where each reached its lowest error the two gaps were about equal (Appendix~\\ref{app:size}).',
      'The larger network needs fewer passes, however, and at the lowest error of each the two gaps were about equal (Appendix~\\ref{app:size}).')
# 5.3
m.sub('When the number of passes was chosen by the loss at the earlier origin alone, as a forecaster who trains there might do, the median gap was 10.0 points.',
      'When the loss at the earlier origin alone chose the number of passes, the median gap was 10.0 points.')
m.sub('The gap was then positive for targets trained at the earlier origin and negative for those trained at the later one, in all 24 cases (Appendix~\\ref{app:domains}).',
      'In all 24 cases, the gap was then positive for targets trained at the earlier origin and negative for the others (Appendix~\\ref{app:domains}).')
# 5.5
m.sub('On the eight datasets, the benefit on later dates shrank in 17 of 24 cases (Table~\\ref{tab:domainlater}).', 'Across the eight datasets, it shrank in 17 of 24 cases (Table~\\ref{tab:domainlater}).')
# 6
m.sub('Most software avoids the bias between forecast origins by default. Twelve of the 15 forecasting libraries that we read train on random or on all origins (Appendix~\\ref{app:libraries}). The bias threatens models that leave these defaults, such as one trained for a daily deadline or boosted trees with rows built at one origin. At least four libraries can space training windows a day apart, nine can score a fitted model on its training dates, and we found no warning that such a backtest favours the training origin.',
      'Most software avoids the bias between forecast origins by default. Twelve of the 15 forecasting libraries that we read train on random or on all origins (Appendix~\\ref{app:libraries}). The bias threatens models that leave these defaults, such as one trained for a daily deadline, boosted trees with rows built at one origin or a network whose training windows lie a day apart. Nine libraries can score a fitted model on its training dates, and we found no warning that such a backtest favours the training origin.')
m.save()
