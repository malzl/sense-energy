import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc
B = '/tmp/claude-1018/s/533246995823/scratchpad/draft/'
c = Doc(B + 'captions.py')
c.sub(r'''It follows Chronos-Bolt Tiny closely and falls too fast for Chronos-2 in three of the four cases, as in \textbf{b}, where it leaves 28\% at midnight against a measured 59\%.''',
      r'''It is close to the measured share in \textbf{a}, \textbf{c}, \textbf{d} and \textbf{g} and falls too fast in the other panels. In \textbf{b}, for example, it leaves 28\% at 16:00 against a measured 59\%.''')
c.save()
j = Doc(B + 'app_checks.tex')
j.sub(r'''For Chronos-Bolt Tiny the two agree well, with a mean absolute error of 3 to 13 percentage points over the other 16 origins and correlations of 0.91 to 0.98.''',
      r'''For Chronos-Bolt Tiny the mean absolute error over the other 16 origins was 3 to 5 percentage points in three of the four cases and 13 after training at midnight in SENSE, with correlations of 0.91 to 0.98.''')
j.save()
t = Doc('/home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/practice/test_paper.py')
t.sub('''    says(SUPP, f"a mean absolute error of {b.error.min():.0f} to {b.error.max():.0f} percentage points over the other 16 origins "
         f"and correlations of {b['corr'].min():.2f} to {b['corr'].max():.2f}",
''', '''    order = b.error.sort_values()
    assert order.index[-1] == ("sense", "midnight")
    says(SUPP, f"over the other 16 origins was {order.iloc[0]:.0f} to {order.iloc[2]:.0f} percentage points in three of the four cases and "
         f"{order.iloc[3]:.0f} after training at midnight in SENSE, with correlations of {b['corr'].min():.2f} to {b['corr'].max():.2f}",
''')
t.sub('''    q = d.set_index(["kind", "model", "src", "arm", "at"]).loc[("scaled", "c2", "sense", "incumbent", 15)]
    says(SUPP, rf"it leaves {q.predicted:.0f}\\% at midnight against a measured {q.measured:.0f}\\%")
''', '''    q = d.set_index(["kind", "model", "src", "arm", "at"]).loc[("scaled", "bolt_tiny", "sense", "midnight", -1)]
    says(SUPP, rf"it leaves {q.predicted:.0f}\\% at 16:00 against a measured {q.measured:.0f}\\%")
    assert fit.loc["scaled"].error.sort_values().index[:4].isin([("bolt_tiny", "sense", "incumbent"), ("bolt_tiny", "uci", "incumbent"),
                                                                ("bolt_tiny", "uci", "midnight"), ("c2", "uci", "incumbent")]).all()
''')
t.save()
