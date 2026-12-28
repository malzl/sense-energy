"""Number tests in step with the shortened main text."""
import sys
sys.path.insert(0, "/tmp/claude-1018/s/533246995823/scratchpad/rev")
from doc import Doc
t = Doc("/home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/practice/test_paper.py")
# main experiment
t.sub('''    says(MAIN, rf"in Portugal, from {free['uci']:.1f} to {one['c2'][1]:.1f}\\%")
''', '''    assert one["c2"][0] > 0.97 * free["sense"] and 0.6 < one["c2"][1] / free["uci"] < 0.72  # "lost nothing in SENSE and about a third in Portugal"
''') if '''    says(MAIN, rf"in Portugal, from {free['uci']:.1f}''' in t.s else None
a = t.s.index('    says(MAIN, rf"in Portugal, from {free') if '    says(MAIN, rf"in Portugal, from {free' in t.s else -1
print("policy line", a)
t.sub('''    cost = max(abs(r(k, "uniform", "early_cost").value) for k in T.SOURCES)
    says(MAIN, rf"changed the CRPS of Chronos-Bolt Tiny at 16:30 by at most {cost:.1f}\\% on the small archive")
''', '')
# eight datasets
t.sub('''f"by a median of {m[0]:.1f} percentage points", f"the median gap was {m[0]:.1f} points",''',
      '''f"by a median of {m[0]:.1f} percentage points", f"with intervals above zero and a median of {m[0]:.1f} points",''')
t.sub('''         f"on later dates in {(later < base).sum()} of 24 cases")''', '''         f"the benefit on later dates shrank in {(later < base).sum()} of 24 cases")''')
# layout
t.sub('''rf"{b['sense', 'aligned']}\\% in SENSE, where hiding the new readings had the same effect without fixed positions ({b['sense', 'mask']}\\%;")
''', '''rf"{b['sense', 'aligned']}\\% in SENSE, where hiding the new readings alone did as much")
    assert abs(d["sense", "bolt", "mask"] - d["sense", "bolt", "aligned"]) < 1.5
''')
# model combinations
t.sub('''    says(MAIN, f"with a median of {early.median():.1f} points", f"with a median of $-{-late.median():.1f}$")
''', '''    says(MAIN, f"with medians of {early.median():.1f} and $-{-late.median():.1f}$ points")
''')
# divided dates
t.sub('''f"fell to {both:.1f} points for the pretrained models", f"{a:.1f} points in the median",
         f"a negative one of $-{-m:.1f}$")''', '''f"fell to {both:.1f} points for the pretrained models",
         f"dates trained at 16:30 kept a median gap of {a:.1f} points and dates trained at midnight one of $-{-m:.1f}$")''')
# temperature
t.sub('''    says(MAIN, f"left Chronos-Bolt Tiny a gap of {small['mean']:.1f} points, against {large.value:.1f} after up to 16 passes in batches of 128")
''', '''    says(MAIN, f"the gap of Chronos-Bolt Tiny on hourly temperature was {small['mean']:.1f} points instead of {large.value:.1f}")
''')
# later dates
t.sub('''    says(MAIN, rf"no clear difference in SENSE and raised CRPS by {-u.value:.1f}\\% in Portugal")
''', '')
t.sub('''  # "still beat the same early forecast"
''', '''  # "still beat the same early forecast"; the benefit is gone in both, "already removed it"
''')
t.sub('''rf"but raised it by {change['sense', 'random']:.1f} and {change['uci', 'random']:.1f}\\% with the default budget on all days")''',
      '''rf"raised the CRPS of Chronos-Bolt Tiny at 16:30 by {change['sense', 'random']:.1f} and {change['uci', 'random']:.1f}\\% with the default budget on all days")''')
# dip
t.sub('''rf"in the planned test and only {a.value:.1f}\\% in SENSE with the default budget on all days")''', '''rf"in the planned test and only {a.value:.1f}\\% in SENSE with the default budget")''')
# confirmation
t.sub('''f"was {g[0].value:.0f} points ({interval(g[0], d=0)}) for traffic and {g[1].value:.0f} ({interval(g[1], d=0)}) for load",''',
      '''rf"was {g[0].value:.0f} points ({interval(g[0], d=0)}) for traffic, where the update was also {-held[0].value:.0f}\\% worse on held-out days, and {g[1].value:.0f} ({interval(g[1], d=0)}) for load",''')
t.sub('''the gap was {rest['gap'].value:.0f} points after eight passes and {begun[0].value:.1f} after one",
         rf"waiting lowered the error by {rest['held'].value:.0f}\\% in these zones and raised it by {-held[0].value:.0f}\\% for traffic")
''', '''the gap was {rest['gap'].value:.0f} points")
''')
t.sub('''rf"the first origin of their range, by {wide[0].value:.1f} and {wide[1].value:.1f}\\%",''', '''rf"also dipped in the planned test, by {wide[0].value:.1f} and {wide[1].value:.1f}\\% at the first origin of their range",''')
# crossed
t.sub('''    says(MAIN, f"They were {g[0]:.1f} and {g[1]:.1f} when we trained TimesFM~2.5 on a quarter of the days in SENSE and Portugal",
         rf"was''', '''    says(MAIN, "its gap was four to seven times as large on the same data",
         rf"was''')
# rates
t.sub('''    says(MAIN, f"eight passes gave Chronos-2 gaps of {d['sense', 'c2']:.0f} and {d['uci', 'c2']:.0f} points",
         "they stayed below half a point and reached 14 only at a rate a hundred times higher")
''', '''    says(MAIN, f"Chronos-2 had gaps of {d['sense', 'c2']:.0f} and {d['uci', 'c2']:.0f} points after eight passes", "but below half a point with low-rank adapters")
''')
# trees
t.sub('''    says(MAIN, f"had gaps of {a.value:.1f} points in SENSE and {b.value:.1f} in Portugal")
''', '''    says(MAIN, f"it was {a.value:.1f} points in SENSE and {b.value:.1f} in Portugal")
''')
t.sub('''r"raise the absolute error by about a quarter on its training dates, against about 3\\% held out"''', '''r"raise the absolute error by about a quarter on the training dates, against about 3\\% held out"''')
# sizes
t.sub('''    says(MAIN, "the gap of Chronos-Bolt Base, which has 205 million weights, was about twice that of Chronos-Bolt Tiny",
         "needed half as many passes to reach its lowest error, where the two gaps were about equal")
''', '''    says(MAIN, "that of Chronos-Bolt Base, with 205 million weights, was about twice that of Chronos-Bolt Tiny",
         "where each reached its lowest error the two gaps were about equal")
''')
# context
t.sub('''    says(MAIN, f"was biased the other way, by {-s.value:.1f} and {-u.value:.1f} points")
''', '''    says(MAIN, f"Training on the last 96 readings alone turned the bias around, to {-s.value:.1f} and {-u.value:.1f} points")
''')
t.save()
