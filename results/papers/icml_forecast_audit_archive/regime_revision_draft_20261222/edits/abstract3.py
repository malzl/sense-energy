import re, sys
sys.path.insert(0, "/tmp/claude-1018/s/533246995823/scratchpad/rev")
from doc import Doc
P = "/tmp/claude-1018/s/533246995823/scratchpad/draft/paper/main.tex"
m = Doc(P)
s = open(P).read()
old = s[s.index("\\begin{abstract}") + len("\\begin{abstract}\n"):s.index("\n\\end{abstract}")]
new = ("Forecasters replay past dates to decide whether a later, better-informed forecast is worth waiting for. "
       "If the model was fine-tuned on those dates, the advantage of having seen them might seem to cancel, because both forecasts use the same parameters and predict the same outcome. "
       "We show that it does not: fine-tuning at one forecast origin lowers in-sample error most at that origin, so the backtest favours it. "
       "For ridge regression, the optimism left at another origin has a closed form that depends on how similar the two inputs look to the model, and a first-order argument suggests the same for neural networks. "
       "Across three foundation models and eight datasets, in-sample backtests undervalued the later forecast in all 24 cases, by a median of 9.0 percentage points, and a test planned in advance on new data confirmed the bias. "
       "It grows with every pass over a target and depends on the model. "
       "With the default number of steps of a common library, spread over a year of daily targets, it was 1.4 points for a small network, whereas for boosted trees of validated size it exceeded 20. "
       "Training at the later origin reverses the bias, and comparisons of context length are biased in the same way. "
       "Holding out the target at every compared origin avoids it, and training every target at each of them removes most of it.")
m.sub(old, new)
m.sub("Its size depends on the model and on how often each target is trained. For a small network",
      "Its size depends on the model and on how often each target is trained. After a single pass it ranged from below 1 to 15 points. For a small network")
m.save()
print(len(old.split()), "->", len(new.split()), "words;", len(re.findall(r"\.\s|\.$", new)), "sentences")
