import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc
D = '/tmp/claude-1018/s/533246995823/scratchpad/draft/'
m = Doc(D + 'paper/main.tex')
m.sub(r'After 16 passes, in-sample errors were too low by 10.2\% of the held-out loss when the origin alternated and by 9.6\% when it did not, averaged over the two origins.',
      r'After 16 passes, in-sample errors were too low by about a tenth of the held-out loss under either schedule (Appendix~\ref{app:domaingaps}).')
m.save()
s = Doc(D + 'supp_stage1.tex')
s.sub('also when both schedules share one epoch in each fold (10.5 against 0.7 points).',
      'also when both schedules share one number of passes in each fold (10.5 against 0.7 points). Alternation makes the optimism of the two origins more equal without lowering it. After 16 passes, it was 10.2\\% of the held-out loss when the origin alternated and 9.6\\% when it did not, averaged over the two origins and the 24 combinations.')
s.sub('After one epoch each target had been trained', 'After one pass each target had been trained')
s.sub('After 16 epochs their signs differed', 'After 16 passes their signs differed')
s.save()
t = Doc('/home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/practice/test_paper.py')
t.sub('''    kept = alt[(alt.lo > 0) | (alt.hi < 0)].value.sort_values()
''', '''    level = [np.mean([100 * d.loc[("16", a, r)].value / d.loc[("16", a, h)].value for r, h in (("R_early", "early_hold"), ("R_mid", "late_hold"))])
             for a in ("alternate", "fixed")]
    says(SUPP, rf"it was {level[0]:.1f}\\% of the held-out loss when the origin alternated and {level[1]:.1f}\\% when it did not")
    assert all(9 < x < 11 for x in level)  # "about a tenth" in the main text
    kept = alt[(alt.lo > 0) | (alt.hi < 0)].value.sort_values()
''')
t.save()
