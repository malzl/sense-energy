import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc
B = '/tmp/claude-1018/s/533246995823/scratchpad/draft/'
a = Doc(B + 'app_confirm.tex')
a.sub('A common weight for the four equal zones left the estimates for load unchanged and widened the interval of the first from 89--218 to 83--232 points.',
      'Giving the four equal zones a common weight left the estimates for load unchanged and widened the interval after training at 16:00 to 83 to 232 points.')
a.sub('while the CRPS of the update stayed between 5.2 and 5.7.', 'while that of the update stayed near 5.5.')
a.save()
t = Doc('/home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/practice/test_paper.py')
t.sub('''def interval(r, sign=1):
''', '''def test_confirmation():
    d = pd.read_csv(T.DATA / "confirm.csv").set_index(["src", "arm", "passes", "metric"], verify_integrity=True).sort_index()

    def r(src, metric, arm="early", passes=8):
        return d.loc[(src, arm, passes, metric)]

    both = ("m_dense", "gfc12")
    g, one, night, free = ([r(s, "gap", *k) for s in both] for k in (("early", 8), ("early", 1), ("late", 8), ("random", 8)))
    held, train, later = ([r(s, m) for s in both] for m in ("held", "train", "later"))
    says(MAIN, f"was {g[0].value:.0f} points ({interval(g[0], d=0)}) for traffic and {g[1].value:.0f} ({interval(g[1], d=0)}) for load",
         rf"it lowered the error by {held[1].value:.0f}\\% ({interval(held[1], d=0)})",
         f"was already {one[0].value:.0f} and {one[1].value:.0f} points after one pass",
         f"fell to {free[0].value:.0f} and {free[1].value:.0f} points with random origins",
         f"at {one[0].value:.0f} and {one[1].value:.0f} points after a single pass over the data")
    assert train[1].value < -100 and train[1].hi < 0 < held[1].lo  # "more than double the error", against a held-out reduction
    assert all(x.lo > 0 for x in g + one) and all(x.hi < 0 for x in night)
    same = [r("gfc12", "gap_merged", arm) for arm in ("early", "late", "random")]
    assert all(np.isclose(x.value, y.value) for x, y in zip(same, (g[1], night[1], free[1]), strict=True))
    share = [100 * f.value / x.value for f, x in zip(free, g, strict=True)]
    says(SUPP, f"was {g[0].value:.1f} points for traffic and {g[1].value:.1f} for load",
         f"it was $-{-night[0].value:.1f}$ and $-{-night[1].value:.1f}$",
         rf"it was {free[0].value:.1f} and {free[1].value:.1f} points, or {share[0]:.0f} and {share[1]:.0f}\\% of the gap",
         f"to {interval(same[0], d=0)} points",
         rf"waiting raises CRPS by {-train[1].value:.0f}\\%. On held-out days waiting lowered it by {held[1].value:.0f}\\%, and on later dates by {later[1].value:.0f}\\%",
         rf"which was {-held[0].value:.0f}\\% worse than the early forecast both held out and on later dates. The in-sample backtest put this loss at {-train[0].value:.0f}\\%")
    assert round(-later[0].value) == round(-held[0].value)
    stop = [r("m_dense", "gap", "early", 4), r("gfc12", "gap", "early", 1)]
    grown = [r(s, "growth") for s in both]
    dip, wide, patch = ([r(s, m, a) for s in both] for m, a in (("kink_in_8", "early"), ("kink_in_8", "random"), ("patch", "early")))
    says(SUPP, f"where the gap was {stop[0].value:.1f} ({interval(stop[0])}) and {stop[1].value:.1f} points ({interval(stop[1])})",
         f"by {grown[0].value:.1f} points ({interval(grown[0])}) for traffic and by {grown[1].value:.1f} ({interval(grown[1])}) for load",
         rf"was {dip[0].value:.1f} and {dip[1].value:.1f}\\% higher than at 16:00", rf"There it was {wide[0].value:.1f} and {wide[1].value:.1f}\\%, again the largest",
         f"by {patch[0].value:.2f} ({interval(patch[0], d=2)}) for traffic and {patch[1].value:.2f} ({interval(patch[1], d=2)}) for load")
    says(MAIN, rf"In the planned test it was {dip[0].value:.0f} and {dip[1].value:.0f}\\%, but random origins also left a dip of 4 to 5\\% at 16:00")
    assert all(4 < x.value < 5 for x in wide) and all(r(s, "kink_in_excess", a).lo > 0 for s in both for a in ("early", "random"))


def interval(r, sign=1, d=1):
''')
s = t.s; i = s.index('def interval(r, sign=1, d=1):'); print(s[i:i + 420])
t.save()
