import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc
m = Doc('/tmp/claude-1018/s/533246995823/scratchpad/draft/paper/main.tex')
m.sub(r'The dip was 36 and 54\% in the planned test and only 1.0\% in SENSE with the default budget. Against our prediction, models trained at random origins also dipped in the planned test, by 4.6 and 4.2\% at the first origin of their range.',
      r'The dip was only 1.0\% in SENSE with the default budget and 36 and 54\% in the planned test. There, against our prediction, models trained at random origins also dipped by 4.6 and 4.2\% at the first origin of their range.')
m.sub(r'Twelve of the 15 forecasting libraries that we read train on random or on all origins (Appendix~\ref{app:libraries}).',
      r'Of 15 forecasting libraries, twelve train on random or on all origins (Appendix~\ref{app:libraries}).')
m.sub('and for large boosted trees it reaches 22 to 24 points (Sections', 'and large boosted trees reached 22 to 24 points (Sections')
m.save()
