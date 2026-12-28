import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc
m = Doc('/tmp/claude-1018/s/533246995823/scratchpad/draft/paper/main.tex')
m.sub(r'The proposition puts the bias between 16:30 and midnight at 94 and 95\% of the optimism at 16:30, and cross-fitting gives 96 and 93\%.',
      r'The proposition puts the bias between 16:30 and midnight at 95\% of the optimism at 16:30 in SENSE and 94\% in Portugal, and cross-fitting gives 93 and 96\%.')
m.save()
t = Doc('/home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/practice/test_paper.py')
t.sub(r'''says(MAIN, rf"at {u['sum']:.0f} and {s['sum']:.0f}\% of the optimism at 16:30, and cross-fitting gives {u.measured:.0f} and {s.measured:.0f}\%")''',
      r'''says(MAIN, rf"at {s['sum']:.0f}\% of the optimism at 16:30 in SENSE and {u['sum']:.0f}\% in Portugal, and cross-fitting gives {s.measured:.0f} and {u.measured:.0f}\%")''')
t.save()
