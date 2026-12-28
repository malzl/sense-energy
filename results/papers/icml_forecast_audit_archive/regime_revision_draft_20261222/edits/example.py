"""Write Appendix K.3 (example in an unmodified library) from the result tables. Run after library_report.py."""
import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
import pandas as pd
from doc import Doc
T = '/home/malzn/sense-energy/results/experiments/icml_comparison/practice/tables/'
d = pd.read_csv(T + 'library.csv').set_index(['spacing', 'metric'])
s = pd.read_csv(T + 'library_searches.csv')
day, hour, other = d.loc['daily'], d.loc['hourly'], d.loc['hourly_instead']


def n(q, m, k=1):
    x = q.value[m]
    return f"$-{-x:.{k}f}$" if round(x, k) < 0 else f"{x:.{k}f}"


def ci(q, m, k=1):
    return " to ".join(f"$-{-x:.{k}f}$" if round(x, k) < 0 else f"{x:.{k}f}" for x in (q.lo[m], q.hi[m]))


assert (len(s) == 10 or "draft" in sys.argv) and (s.step_size == 24).all()
text = rf'''\subsection{{An example in an unmodified library}}
\label{{app:example}}

The bias can arise through library calls alone. We used NeuralForecast 3.4.1 without changes and the hourly load of Appendix~\ref{{app:confirm}}, leaving out three of the four similar zones. One model forecasts the load between noon and midnight, first at midnight and again at noon. The plan for this example was written before its first fit.

The automatic search for the NHITS network \citep{{nhits}} draws ten configurations and keeps the one with the lowest validation loss. We ran it with a horizon of 24 hours, the last 28 days of the first year for validation and every other setting at its default, for ten seeds. Each configuration spaces its training windows either an hour or a day apart. In the second case every training forecast starts at midnight, because the series do. The search chose windows a day apart in all ten runs. It validates each configuration at its own spacing, so the losses it compares refer to midnight alone in one case and to every hour of the day in the other.

To compare in-sample and held-out errors, we fitted each chosen configuration to four fifths of the year in rotation, holding out blocks of 28 days, and repeated this with the other spacing. The in-sample forecasts come from the function \texttt{{predict\_insample}} and all others from \texttt{{cross\_validation}} applied to the fitted model.

With windows a day apart, the in-sample backtest suggested that the noon update raises the error from {n(day, "early_in")} to {n(day, "late_in")}\% of the mean load (Table~\ref{{tab:example}}). On the same days held out, the two forecasts were about equally accurate, at {n(day, "early_out")} and {n(day, "late_out")}\%. The gap was positive in every run. It ranged from {day.min_run["gap"]:.0f} points to {day.max_run["gap"]:,.0f}, for a network whose in-sample error at midnight had fallen to {day.min_run["early_in"]:.1f}\%. With windows an hour apart, the gap was {n(hour, "gap")} points, because the two backtests put the benefit of the update at {n(hour, "train")} and {n(hour, "held")}\%. Both predictions of the plan held, a positive gap with daily windows and one less than half as large with hourly windows.

Daily windows leave a single training origin, and there are 24 times fewer of them. Because the budget is a number of steps, the network passes over them {s.passes_daily.min():.0f} to {s.passes_daily.max():.0f} times instead of {s.passes_hourly.min():.0f} to {s.passes_hourly.max():.0f} times. It starts from random weights, so the bias does not need pretraining. The choice of daily windows also has a cost that no backtest of the chosen model would show. In a comparison that we had not planned, the same configurations trained on hourly windows had a held-out error that was {other.value["late_out"]:.0f}\% lower at noon ({ci(other, "late_out", 0)}) and {other.value["early_out"]:.0f}\% lower at midnight ({ci(other, "early_out")}).

\begin{{table}}[htbp]
\centering\small
\caption{{\textbf{{With the training windows chosen by the default search, in-sample forecasts from the library make the noon update look far worse than it is.}} Mean absolute error between noon and midnight, in per cent of the mean load of a zone, for the forecast issued at midnight and its update at noon. The search always chose windows a day apart, which start every training forecast at midnight. The same configurations trained on windows an hour apart have almost no in-sample gap, and their update is worth much more. Means over ten searches, five folds and eight zones. Brackets give 95\% intervals over searches, zones and 14-day periods.}}
\label{{tab:example}}
\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}llrrr@{{}}}}
\toprule
Training windows & Scored on & Midnight forecast & Noon update & Benefit (\%)\\
\midrule
%ROWS:library
\bottomrule
\end{{tabular*}}
\end{{table}}
'''
print(d.round(2).to_string()); print(s.round(2).T.to_string()); print(text)
if 'write' in sys.argv:
    p = '/tmp/claude-1018/s/533246995823/scratchpad/draft/app_audit.tex'
    a = Doc(p)
    assert 'app:example' not in a.s
    a.s = a.s.rstrip('\n') + '\n\n' + text
    a.save()
