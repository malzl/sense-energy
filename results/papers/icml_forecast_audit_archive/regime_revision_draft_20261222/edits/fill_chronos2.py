"""Insert the default Chronos-2 results into the main text and Appendix D.3."""
import sys
sys.path.insert(0, "/tmp/claude-1018/s/533246995823/scratchpad/rev")
from doc import Doc
D = "/tmp/claude-1018/s/533246995823/scratchpad/draft/"
m = Doc(D + "paper/main.tex")
m.sub(r" \pend{Chronos-2 default}",
      r" Chronos-2 passes each target 12 to 20 times at the default settings of its library, though at a tenth of the learning rate, and had a similar gap of 1.7 points in SENSE (0.6 to 3.9) and 1.6 in Portugal (0.4 to 4.1).")
m.sub("Its size depends on the model and the budget, from 1.4 points for a small network at the default budget of a common library to more than 20 for large boosted trees.",
      "Its size depends on the model and the training, from about 1.5 points for two networks at the default budgets of their libraries to more than 20 for large boosted trees.")
m.save()
r = Doc(D + "app_regime.tex")
r.sub("%TEXT:chronos2",
      r"Chronos-2 had a similar gap at the default settings of its own library, which also train all weights for 1,000 steps \citep{c2fit}. The batches are eight times as large, so each target is passed 12 to 20 times, but the learning rate is a tenth. After training at 16:30 only, in one repetition of the five folds, the gap was 1.7 points in SENSE (0.6 to 3.9) and 1.6 in Portugal (0.4 to 4.1). We had planned this fit without a separate prediction. The update was worth more to this model, 8.0\% held out against 6.2\% in-sample in SENSE and 3.5\% against 1.9\% in Portugal, so the in-sample backtest still favoured it. At 16:30, the same fits overstated the benefit of the full history over the last 96 readings (Appendix~\ref{app:context}) by 2.8 points (1.3 to 5.4) and 2.6 (1.0 to 6.5).")
r.save()
c = Doc(D + "captions.py")
if "With the default budget of AutoGluon on a full year of days, the bias is about one and a half points." in c.s:
    c.sub("With the default budget of AutoGluon on a full year of days, the bias is about one and a half points.", "With default budgets on a full year of days, the bias is about one and a half points.")
    c.save(); print("caption in captions.py")
else:
    r = Doc(D + "app_regime.tex"); r.sub("With the default budget of AutoGluon on a full year of days, the bias is about one and a half points.", "With default budgets on a full year of days, the bias is about one and a half points."); r.save(); print("caption in app_regime")
t = Doc("/home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/practice/test_paper.py")
t.sub('''def test_later_dates():
''', '''def test_default_chronos2():
    d = T.studies("chronos2").xs(("c2", "early", 1.0, 1), level=("model", "arm", "share", "stage"))
    g, over, held, train = ({s: d.loc[(s, m)] for s in T.SOURCES} for m in ("gap", "gap_over_96", "held", "train"))
    fits = pd.read_csv(T.DATA / "fits_chronos2.csv")
    passes = 1000 * 256 / fits.n
    assert len(fits) == 10 and all(x.lo > 0 for x in g.values()) and all(x["reps"] == 1 for x in g.values())
    a, b = (f"{g[s].value:.1f} points in SENSE ({interval(g[s])})" if s == "sense" else f"{g[s].value:.1f} in Portugal ({interval(g[s])})" for s in T.SOURCES)
    says(MAIN, f"Chronos-2 passes each target {passes.min():.0f} to {passes.max():.0f} times at the default settings", f"a similar gap of {a} and {b}")
    says(SUPP, f"so each target is passed {passes.min():.0f} to {passes.max():.0f} times", f"the gap was {a} and {b}",
         rf"{held['sense'].value:.1f}\\% held out against {train['sense'].value:.1f}\\% in-sample in SENSE and {held['uci'].value:.1f}\\% against {train['uci'].value:.1f}\\% in Portugal",
         "by " + " and ".join(f"{-over[s].value:.1f}{' points' * (s == 'sense')} ({interval(over[s], -1)})" for s in T.SOURCES))
    small = T.studies("default").xs(("bolt_tiny", "early", 1.0, 1, "gap"), level=("model", "arm", "share", "stage", "metric")).value
    assert all(1.3 < x < 1.8 for x in (*small, *(g[s].value for s in T.SOURCES)))  # "about 1.5 points for two networks"


def test_later_dates():
''')
t.save()
