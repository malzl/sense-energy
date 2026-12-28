import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc
e = Doc('/tmp/claude-1018/s/533246995823/scratchpad/draft/edit_supp.py')
e.sub("    'With a single origin it grows from each checkpoint to the next. Under the alternating schedule it stays near one point or below, also when both schedules share one number of passes in each fold (10.5 against 0.7 points).')",
      "    'With a single origin it grows from each checkpoint to the next. Under the alternating schedule it stays near one point or below, also when both schedules share one number of passes in each fold (10.5 against 0.7 points). Alternation makes the optimism of the two origins more equal without lowering it. After 16 passes, it was 10.2\\\\% of the held-out loss when the origin alternated and 9.6\\\\% when it did not, averaged over the two origins and the 24 combinations.')")
e.save()
t = Doc('/home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/practice/test_paper.py')
t.sub(r'''rf"in the planned test and only {a.value:.1f}\% in SENSE with the default budget"''', r'''rf"The dip was only {a.value:.1f}\% in SENSE with the default budget"''')
t.sub(r'''rf"The dip was {dip[0].value:.0f} and {dip[1].value:.0f}\% in the planned test",''', r'''rf"with the default budget and {dip[0].value:.0f} and {dip[1].value:.0f}\% in the planned test",''')
t.sub(r'''rf"also dipped in the planned test, by {wide[0].value:.1f} and''', r'''rf"also dipped by {wide[0].value:.1f} and''')
t.sub('f"for large boosted trees it reaches {min(a.value, b.value):.0f} to', 'f"large boosted trees reached {min(a.value, b.value):.0f} to')
t.save()
