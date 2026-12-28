"""Fourth paragraph of the introduction with the library example. Reads the numbers from the result table."""
import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
import pandas as pd
from doc import Doc
d = pd.read_csv('/home/malzn/sense-energy/results/experiments/icml_comparison/practice/tables/library.csv').set_index(['spacing', 'metric']).loc['daily'].value
m = Doc('/tmp/claude-1018/s/533246995823/scratchpad/draft/paper/main.tex')
m.para('Training at a single origin is easy to arrive at.', rf'''Default settings of a public library can be enough to produce this bias. On hourly load in eight zones, the automatic search of NeuralForecast for one of its networks chose training windows spaced a day apart in all ten runs, so that every training forecast started at midnight \citep{{neuralforecast}}. In-sample forecasts from the library then suggested that an update at noon raises the error from {d.early_in:.1f} to {d.late_in:.1f}\% of the mean load, whereas on held-out days the two forecasts were about equally accurate (Appendix~\ref{{app:example}}). Scoring a model on the dates that trained it is also an ordinary step, and the guide of another library shows how to do it in order to detect overfitting \citep{{skforecast}}. Among 30 recent studies, two train at one fixed origin although others were possible, and two more may do so (Appendix~\ref{{app:audit}}). None of these studies or of 16 tutorials compares forecast origins for the same target, so we cannot say how common the mistake is, and our results are meant as a warning. Evaluating on training data is a form of leakage \citep{{kapoor2023}}, which is usually studied for its effect on a single score. Here it reaches both forecasts and still biases the comparison between them.''')
m.save()
