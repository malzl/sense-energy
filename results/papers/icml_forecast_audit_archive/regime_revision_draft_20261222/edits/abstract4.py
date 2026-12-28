import sys
sys.path.insert(0, "/tmp/claude-1018/s/533246995823/scratchpad/rev")
from doc import Doc
m = Doc("/tmp/claude-1018/s/533246995823/scratchpad/draft/paper/main.tex")
a = m.s.index("\\begin{abstract}\n") + len("\\begin{abstract}\n"); b = m.s.index("\n\\end{abstract}")
m.s = m.s[:a] + r"""Forecasters replay past dates to decide whether a later, better-informed forecast is worth waiting for. If the model was fine-tuned on those dates, the advantage of having seen them might seem to cancel, because both forecasts use the same parameters and predict the same outcome. We show that it does not, because fine-tuning at one forecast origin, the time at which a forecast is made, lowers in-sample error most at that origin. For ridge regression, the optimism of the in-sample error at another origin follows in closed form from the similarity of the two inputs, and a first-order argument suggests the same for neural networks. After fine-tuning at the earlier origin, in-sample backtests undervalued the later forecast in all 24 combinations of three foundation models and eight datasets, by a median of 9.0 percentage points, and a test planned in advance on new data confirmed the bias. It turns around after training at the later origin, grows with every pass over a target and also affects a comparison of context lengths. Its size depends on the model and the budget, from 1.4 points for a small network at the default budget of a common library to more than 20 for large boosted trees. Holding out the target at every compared origin avoids the bias, and training every target at each of them removes most of it.""" + m.s[b:]
m.save()
s = m.s[a:m.s.index("\n\\end{abstract}")]
print(len(s.split()), "words,", s.count(". ") + 1, "sentences")
