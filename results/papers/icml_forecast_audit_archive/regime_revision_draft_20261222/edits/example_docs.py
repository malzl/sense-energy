"""The outcome of the library example for STATUS and CLAIMS, with the numbers of the result tables."""
import pandas as pd
T = '/home/malzn/sense-energy/results/experiments/icml_comparison/practice/tables/'
d = pd.read_csv(T + 'library.csv').set_index(['spacing', 'metric'])
v, w, o = d.loc['daily'], d.loc['hourly'], d.loc['hourly_instead']
assert (d.searches == 10).all()
minus = lambda x, k=1: f"{x:.{k}f}".replace('-', '−')
row = (f"All ten default searches chose training windows a day apart, so every training forecast started at midnight. With them, in-sample forecasts from the library say that an update at noon "
       f"raises the error from {v.value.early_in:.1f} to {v.value.late_in:.1f}% of the mean load, while on held-out days the two forecasts are about equal ({v.value.early_out:.1f} and {v.value.late_out:.1f}%). "
       f"The gap is positive in all ten runs ({v.value.gap:.0f} points for the mean errors, {v.min_run.gap:.0f} to {v.max_run.gap:,.0f} in single runs). With hourly windows the same configurations have a gap of {w.value.gap:.1f} points, "
       f"and the update lowers the held-out error by {w.value.held:.0f}%. Both planned predictions held. The fourth paragraph of the introduction now opens with this case. "
       "It is one library, one network and one dataset, and a forecaster still has to decide to score the model on its training dates, so it shows that the bias can arise this way and not how often it does.")
open('/tmp/claude-1018/s/533246995823/scratchpad/rev/example_row.txt', 'w').write(row + '\n')
claim = (f"| **An example in an unmodified library.** The default search of NeuralForecast 3.4.1 for its NHITS network chose training windows a day apart in ten of ten runs on hourly load. The in-sample forecasts of the library then said that a noon update raises the error from {v.value.early_in:.1f} to "
         f"{v.value.late_in:.1f}% of the mean load, while held out the two forecasts were about equal ({v.value.early_out:.1f} and {v.value.late_out:.1f}%). With hourly windows the gap was {w.value.gap:.1f} points ({minus(w.lo.gap)} to {w.hi.gap:.1f}). (*planned*, H1 and H2 held) Not planned: "
         f"hourly windows would also have lowered the held-out error at noon by {o.value.late_out:.0f}% ({o.lo.late_out:.0f} to {o.hi.late_out:.0f}). | §1, Appendix {{app:example}}, Table {{tab:example}} | [Estimates](replication/practice/tables/library.csv), [searches](replication/practice/tables/library_searches.csv), [runs](replication/practice/library_example.py), [tests](replication/practice/test_library_example.py) |")
open('/tmp/claude-1018/s/533246995823/scratchpad/rev/example_claim.txt', 'w').write(claim + '\n')
print(row); print(); print(claim)
