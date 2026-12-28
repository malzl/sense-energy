import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc
D = '/tmp/claude-1018/s/533246995823/scratchpad/draft/'
m = Doc(D + 'paper/main.tex')
m.sub('Four of the zones carry the same series, which the model therefore saw four times in every pass. In the other seven, a split we had not planned, the gap was 113 points.',
      'Four of the zones have almost the same load curve, so the model saw each of their targets about four times per pass. In the other seven, a split we had not planned, the gap was 113 points.')
m.save()
a = Doc(D + 'app_confirm.tex')
a.sub('Four of the zones carry the same series up to scale. The planned analysis keeps all 11, and we also report intervals that give these four a common weight.',
      'Three of the zones carry the same series up to scale, and a fourth follows it closely (correlation 0.9995). The planned analysis keeps all 11, and we also report intervals that give these four a common weight.')
a.sub('Giving the four equal zones a common weight', 'Giving the four similar zones a common weight')
a.sub('so the four equal zones showed it the same target four times in every pass', 'so the four similar zones showed it almost the same target four times in every pass')
a.sub('the gap of the equal zones lay', 'the gap of the similar zones lay')
a.sub('leaves out the four zones that carry the same series', 'leaves out the four zones with nearly the same series')
a.save()
c = Doc('/home/malzn/sense-energy/code/scripts/icml_comparison/practice/confirm_report.py')
c.sub('# zones 2, 3, 6 and 7 of GFC12 carry one series up to scale', '# zones 2, 3 and 7 of GFC12 carry one series up to scale, and zone 6 follows it closely')
c.sub('# sensitivity: the four equal zones share', '# sensitivity: the four similar zones share')
c.save()
t = Doc('/home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/practice/tables.py')
t.sub('and without the four equal zones', 'and without the four similar zones')
t.save()
s = Doc(D + 'docs/STATUS.md.in')
s.sub('says that the seven zones without copies were an unplanned split', 'says that the split into seven zones and four similar ones was not planned')
s.save()
