import sys
sys.path.insert(0, "/tmp/claude-1018/s/533246995823/scratchpad/rev")
from doc import Doc
m = Doc("/tmp/claude-1018/s/533246995823/scratchpad/draft/paper/main.tex")
m.para("A forecaster who has only in-sample errors can still see",
       r"A forecaster who has only in-sample errors can still see that something may be wrong. Error should fall as the origin approaches the target, because the later forecast knows more \citep{patton2012}. A backtest in which waiting hurts is therefore a first warning, though no proof, since the held-out curve in Figure~\ref{fig:design}b also starts below zero. A sharper sign is a dip in the error curve at the training origin (Appendix~\ref{app:checks}). For models trained at 16:30, the mean in-sample CRPS half an hour earlier and later was 2.3 to 3.4\% higher than at 16:30 itself, while at the 14 other origins the difference never exceeded 1.3\%. With random training origins it was within 0.2\% of zero at 16:30. The dip was 36 and 54\% in the planned test and only 1.0\% in SENSE with the default budget on all days. It shows where a model was trained but not how large the bias is, because a model is also more accurate on held-out dates at the origin it knows best.")
m.save()
t = Doc("/home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/practice/test_paper.py")
t.sub(r'''    says(MAIN, rf"With the default budget on all days it was only {a.value:.1f}\% in SENSE")''',
      r'''    says(MAIN, rf"in the planned test and only {a.value:.1f}\% in SENSE with the default budget on all days")''')
t.sub(r'''    says(MAIN, rf"In the planned test the dip was {dip[0].value:.0f} and {dip[1].value:.0f}\%, and 4 to 5\% with random origins, whose range began at 16:00")''',
      r'''    says(MAIN, rf"The dip was {dip[0].value:.0f} and {dip[1].value:.0f}\% in the planned test")''')
t.save()
