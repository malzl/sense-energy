import sys
sys.path.insert(0, "/tmp/claude-1018/s/533246995823/scratchpad/rev")
from doc import Doc
D = "/tmp/claude-1018/s/533246995823/scratchpad/draft/"
m = Doc(D + "paper/main.tex")
m.sub("How strongly each pass acts depends on the learning rate and on the number of trained weights.",
      "How strongly each pass acts depends on the learning rate, the number of trained weights and the size of the network.")
m.sub(r" \pend{model size}",
      r" Size matters too. After 16 passes over a sixteenth of the days, the gap was 7.5 and 7.8 points for Chronos-Bolt Tiny and 17.3 and 14.7 for Chronos-Bolt Base, which has 205 million weights and forecasts better. The larger network reached its lowest error after half as many passes, however, and its gap was then no larger than that of the small one (Appendix~\ref{app:size}).")
m.save()
a = Doc(D + "app_regime.tex")
a.sub("%SIZE\n\n", r"""At the same number of passes, larger networks had larger gaps. We trained the three larger Chronos-Bolt models like Chronos-Bolt Tiny on a sixteenth of the days and had made no prediction. After 16 passes the gap rose with the number of parameters, from 7.5 to 17.3 points in SENSE and from 7.8 to 14.7 in Portugal (Table~\ref{tab:size}). The gap of Chronos-Bolt Base exceeded that of Chronos-Bolt Tiny by 9.8 points (7.1 to 14.4) and 6.9 (4.0 to 10.2).

The larger networks also forecast better, so the model a forecaster would prefer is the one with the larger bias at a given number of passes. They need fewer passes, however. The mean held-out error over both origins was lowest after four passes for Chronos-Bolt Base and after eight for the three smaller models. At these points the gap was between 3.8 and 6.9 points and did not rise with size. It was 3.9 and 4.6 points for the largest model and 3.8 and 4.6 for the smallest.

""")
a.sub("%SIZECAPTION", "At the same number of passes, larger networks leave larger gaps.")
a.sub("In-sample gap in percentage points by the size of Chronos-Bolt, trained at 16:30 on a sixteenth of the days. Settings as in Table~\\ref{tab:passes}. Parameters in millions.",
      "In-sample gap in percentage points for the four sizes of Chronos-Bolt, trained at 16:30 on a sixteenth of the days with the settings of Table~\\ref{tab:passes}. The number of parameters is in millions.")
a.save()
