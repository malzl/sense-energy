import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc
m = Doc('/tmp/claude-1018/s/533246995823/scratchpad/draft/paper/main.tex')
m.para(r'The gradients in Equation~\eqref{eq:gradient} also yield an estimate of the bias', r'''The gradients in Equation~\eqref{eq:gradient} yield an estimate of the bias from the same fit, without any held-out date (Appendix~\ref{app:gradients}). It pointed toward the training origin in all 16 cases. Its size was useful for TimesFM~3.0, where it came within a factor of four of the measured gap, but not for Chronos-Bolt Tiny, where a few targets with very large gradients made it 9 to 47 times too large in the median.''')
m.sub(r'Scoring a model on the dates that trained it is also an ordinary step, and the guide of another library shows how to do it in order to detect overfitting \citep{skforecast}.',
      r'The guide of another library shows how to score a model on its training dates in order to detect overfitting \citep{skforecast}.')
m.sub(r'Evaluating on training data is a form of leakage \citep{kapoor2023}, which is usually studied for its effect on a single score. Here it reaches both forecasts and still biases the comparison between them.',
      r'Such leakage is usually studied for its effect on a single score \citep{kapoor2023}. Here it reaches both forecasts and still biases the comparison between them.')
m.save()
