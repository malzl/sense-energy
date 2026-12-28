"""Bring practice/test_paper.py in step with the corrected text and test the newly quoted numbers."""
import os, sys
sys.path.insert(0, "/tmp/claude-1018/s/533246995823/scratchpad/rev")
from doc import Doc
P = "/home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/practice/test_paper.py"
t = Doc(P)
# main experiment
t.sub('''    says(MAIN, f"left {min(windows):.1f} to {max(windows):.1f} points and random origins {min(random):.1f} to {max(random):.1f}")
''', '''    says(MAIN, f"random origins left {min(random):.1f} to {max(random):.1f} points. Sampled windows left {min(windows):.1f} to {max(windows):.1f}")
    left = {(k, m, e): v.loc[(m, k, "native", "gain", e)]["mean"] for k in T.SOURCES for m in ("bolt", "c2") for e in (0, 15)}
    share = max(x / v.loc[(m, k, "incumbent", "gain", e)]["mean"] for (k, m, e), x in left.items())  # optimism after sampled windows
    says(SUPP, *(f"{left[k, m, 0]:.2f} and {left[k, m, 15]:.2f}" for k in T.SOURCES for m in ("bolt", "c2")),
         rf"at most {100 * share:.0f}\\% of the values after training at 16:30 only")
''')
t.sub('''rf"fell from {free['uci']:.1f} to {one['c2'][1]:.1f}\\% in Portugal")''', '''rf"in Portugal, from {free['uci']:.1f} to {one['c2'][1]:.1f}\\%")''')
# site choice
t.sub('''    says(MAIN, rf"CRPS on later dates fell by {a.value:.1f}\\%, against {b.value:.1f}\\% when held-out losses decided, "
         f"a difference of {diff.value:.1f} points ({interval(diff)})")
''', '''    everywhere = d["sense"].loc[("held", "all")]
    assert everywhere.lo < 0 < everywhere.hi and abs(everywhere.value) < 0.1  # "did as well as the held-out choice"
    says(MAIN, rf"CRPS on later dates fell by {a.value:.1f}\\% relative to never updating, against {b.value:.1f}\\% when held-out losses decided")
''')
# eight datasets
t.sub('''f"across the 24 cases from {m[0]:.1f} to {m[1]:.1f} points", f"from {long[0]:.1f} to {long[1]:.1f} when both schedules ran for exactly 16 passes")
''', '''f"across the 24 cases from {m[0]:.1f} to {m[1]:.1f} points", f"from {long[0]:.1f} to {long[1]:.1f} when both schedules ran for exactly 16 passes")
    kept = alt[(alt.lo > 0) | (alt.hi < 0)].value.sort_values()
    assert kept.index.tolist() == [("t3", "cases"), ("t0", "cases")]
    part = kept / gap.value[kept.index]
    assert 0.3 < part.iloc[0] < 0.37 and 0.47 < part.iloc[1] < 0.55  # "a third and a half of the bias"
    says(MAIN, f"For two models {kept.iloc[0]:.1f} and {kept.iloc[1]:.1f} points remained, a third and a half of the bias")
    scale = {s: q.value.unstack("arm") for s, q in ((s, d.loc[s].reset_index().query("metric in ['R_early', 'R_mid', 'early_hold']")
             .set_index(["metric", "model", "source", "arm"])) for s in ("selected",))}["selected"].fixed
    relative = 100 * (scale["R_early"] - scale["R_mid"]) / scale["early_hold"]
    assert len(relative) == 24 and relative.min() > 0
    says(SUPP, f"with a median of {relative.median():.1f} points against {m[0]:.1f}")
''')
t.sub('''    says(MAIN, f"in {(near < far).sum()} of the 24 cases, with a median error of {near.median():.1f} points against {far.median():.1f}",
''', '''    says(MAIN, f"in {(near < far).sum()} of the 24 cases, and missed it by {near.median():.1f} points in the median against {far.median():.1f}",
''')
t.sub('''rf"For traffic speeds it missed a benefit of {speed[1].min():.0f} to {speed[1].max():.0f}\\% altogether")''',
      '''rf"For traffic speeds, however, it missed a benefit of {speed[1].min():.0f} to {speed[1].max():.0f}\\%")''')
# shares of optimism
t.sub('''    assert 75 < np.mean(one) < 85
''', '''    says(MAIN, rf"One new reading removes {100 - max(one):.0f} to {100 - min(one):.0f}\\% of it")
''')
# layout
t.sub('''    says(MAIN, rf"It also rose for Chronos-Bolt Tiny, from {b['sense', 'actual']}\\% to {b['sense', 'aligned']}\\% in SENSE and from "
         rf"{b['uci', 'actual']}\\% to {b['uci', 'aligned']}\\% in Portugal")
''', '''    says(MAIN, rf"For Chronos-Bolt Tiny it rose from {b['uci', 'actual']} to {b['uci', 'aligned']}\\% in Portugal and from {b['sense', 'actual']} to "
         rf"{b['sense', 'aligned']}\\% in SENSE, where hiding the new readings had the same effect without fixed positions ({b['sense', 'mask']}\\%;")
''')
# later dates
t.sub('''rf"and raised it by {change['sense', 'random']:.1f} and {change['uci', 'random']:.1f}\\% with the default budget on all days")''',
      '''rf"but raised it by {change['sense', 'random']:.1f} and {change['uci', 'random']:.1f}\\% with the default budget on all days")''')
# dip
t.sub('''rf"never exceeded {max(other):.1f}\\%",
         rf"within {max(free):.1f}\\% of zero")
''', '''rf"never exceeded {max(other):.1f}\\%")
    assert max(free) < 0.25
''')
# confirmation
t.sub('''         f"at most {free[1].value:.0f} points with random origins")
''', '''         f"With random origins it was {free[0].value:.1f} and {free[1].value:.1f} points, the second still above zero")
    assert free[0].lo < 0 < free[1].lo
''')
t.sub('''    says(MAIN, f"In the other seven the gap was {rest['gap'].value:.0f} points ({interval(rest['gap'], d=0)})",
         rf"held out it lowered it by {rest['held'].value:.0f}\\% ({interval(rest['held'], d=0)})")
''', '''    says(MAIN, f"In the other seven, a split we had not planned, the gap was {rest['gap'].value:.0f} points after eight passes and {begun[0].value:.1f} after one",
         rf"waiting lowered the error by {rest['held'].value:.0f}\\% in these zones and raised it by {-held[0].value:.0f}\\% for traffic")
''')
t.sub('''  # "almost to double the error"''', '')
t.sub('''    says(MAIN, rf"The dip was {dip[0].value:.0f} and {dip[1].value:.0f}\\% in the planned test")
''', '''    says(MAIN, rf"The dip was {dip[0].value:.0f} and {dip[1].value:.0f}\\% in the planned test",
         rf"the first origin of their range, by {wide[0].value:.1f} and {wide[1].value:.1f}\\%",
         f"after four passes and one, with gaps of {stop[0].value:.0f} and {stop[1].value:.0f} points")
    scale = [d.loc[(s, "early", 8, "share_early")].value * (1 - d.loc[(s, "early", 8, "kept_late")].value / 100) for s in both]
    says(SUPP, f"{scale[0]:.0f} and {scale[1]:.0f} points in place of {g[0].value:.0f} and {g[1].value:.0f} in the planned test",
         f"the two gaps would be {scale[0]:.0f} points for traffic and {scale[1]:.0f} for load")
    fall = [100 * (1 - r(s, "R_late", "random").value / r(s, "R_early", "random").value) for s in both]
    assert fall[0] < 12 and 25 < fall[1] < 33  # "nearly level for traffic and falls by about 30% from 16:00 to midnight for load"
''')
# crossed
t.sub('''    says(MAIN, f"and {g[0]:.1f} and {g[1]:.1f} when we trained TimesFM~2.5 on a quarter of the days in SENSE and Portugal",
''', '''    says(MAIN, f"They were {g[0]:.1f} and {g[1]:.1f} when we trained TimesFM~2.5 on a quarter of the days in SENSE and Portugal",
''')
t.sub('''    assert all(x < y for x, y in zip(kept, other, strict=True))
''', '''    assert all(x < y for x, y in zip(kept, other, strict=True))
    says(MAIN, rf"TimesFM~2.5 kept only {min(kept):.0f} to {max(kept):.0f}\\%")
    half = b.reset_index().query("model == 'bolt_tiny' and arm == 'early'").set_index(["src", "share", "stage"]).gap  # Figure 3b
    days = [half[s, 1.0, k] / half[s, 0.0625, k] for s in old for k in range(1, 6)]
    model = [tfm(s, k, "gap", f).value / half[s, f, stage[k]] for s in old for f in (0.25, 0.0625) for k in stage]
    assert max(days) < 2.3 and min(days) > 0.85
    assert round(min(model)) == 6 and round(max(model)) == 14  # "the choice of model by a factor of six to 14"
''')
t.sub('''*(tfm(s, 1, "gap").value for s in every), *few[:2]]''', '''*(tfm(s, 1, "gap").value for s in every if s != "gfc12"), own.loc[("gfc12", "early", 1, "gap_other")].value, *few[:2]]''')
# rates
t.sub('''    says(MAIN, f"the adapters reached {top['sense', 'c2_lora']:.1f} and {top['uci', 'c2_lora']:.1f} points")
''', '''    assert all(round(x) == 14 for x in (top["sense", "c2_lora"], top["uci", "c2_lora"])) and max(d["sense", "c2_lora"], d["uci", "c2_lora"]) < 0.5
''')
t.sub('''    says(MAIN, f"the gap of Chronos-2 was {d['sense', 'c2']:.1f} points in SENSE and {d['uci', 'c2']:.1f} in Portugal. With low-rank adapters, "
         f"which AutoGluon uses for this model by default, it was {d['sense', 'c2_lora']:.1f} and {d['uci', 'c2_lora']:.1f}")
''', '''    says(MAIN, f"eight passes gave Chronos-2 gaps of {d['sense', 'c2']:.0f} and {d['uci', 'c2']:.0f} points",
         "they stayed below half a point and reached 14 only at a rate a hundred times higher")
''')
# trees
t.sub('''"With the default of 100 trees the gap was about two points")''', '''"With the library default of 100 trees with 31 leaves the gap was about two points")''')
t.sub('''    says(MAIN, f"it was {a.value:.1f} points in SENSE and {b.value:.1f} in Portugal")
''', '''    says(MAIN, f"had gaps of {a.value:.1f} points in SENSE and {b.value:.1f} in Portugal")
''')
t.sub('''    assert min(v.held for v in both) > 5 and max(cost) < 0.25  # "worthwhile", "almost no cost"
''', '''    assert min(v.held for v in both) > 5 and max(cost) < 0.25  # "worthwhile", "almost no cost"
    scale = [100 * (v.R_early - v.R_late) / v.out_early for v in large]
    says(SUPP, f"{scale[0]:.0f} and {scale[1]:.0f} in place of {a.value:.0f} and {b.value:.0f} for the larger boosted trees")
''')
# sizes
t.sub('''    says(MAIN, f"the gap was {ends[0][0]:.1f} and {ends[0][1]:.1f} points for Chronos-Bolt Tiny and {ends[1][0]:.1f} and {ends[1][1]:.1f} for Chronos-Bolt Base")
''', '''    assert all(1.8 < y / x < 2.4 for x, y in zip(*ends, strict=True))
    says(MAIN, "the gap of Chronos-Bolt Base, which has 205 million weights, was about twice that of Chronos-Bolt Tiny",
         "needed half as many passes to reach its lowest error, where the two gaps were about equal")
''')
# context
t.sub('''    says(MAIN, f"With the default budget, {c.value:.1f} and {e.value:.1f} points were left")
''', '''    says(MAIN, f"With the default budget, the backtest still overstated the benefit by {c.value:.1f} points ({interval(c)}) and {e.value:.1f} ({interval(e)})")
''')
# similarity
t.sub('''    says(MAIN, f"was {b.error.min():.0f} to {b.error.max():.0f} percentage points for Chronos-Bolt Tiny and "
         f"{c.error.min():.0f} to {c.error.max():.0f} for Chronos-2, where the predicted decline is mostly too steep")
''', '''    near = fit.loc["scaled"].error.sort_values()
    assert near.iloc[4] > 2 * near.iloc[3]
    says(MAIN, f"reproduce the decline to within {near.iloc[0]:.0f} to {near.iloc[3]:.0f} percentage points in four of the eight cases and fall too fast in the others")
''')
t.sub('''    says(SUPP, f"over the other 16 origins was {order.iloc[0]:.0f} to {order.iloc[2]:.0f} percentage points in three of the four cases and "
         f"{order.iloc[3]:.0f} after training at midnight in SENSE, with correlations of {b['corr'].min():.2f} to {b['corr'].max():.2f}",
         f"with errors of {c.error.min():.0f} to {c.error.max():.0f} points and correlations of {c['corr'].min():.2f} to {c['corr'].max():.2f}",
''', '''    says(SUPP, f"at the other 16 origins by {order.iloc[0]:.0f} to {order.iloc[2]:.0f} percentage points on average in three of the four cases and by "
         f"{order.iloc[3]:.0f} after training at midnight in SENSE, with correlations of {b['corr'].min():.2f} to {b['corr'].max():.2f}",
         f"misses the share by {c.error.min():.0f} to {c.error.max():.0f} points on average, with correlations of {c['corr'].min():.2f} to {c['corr'].max():.2f}",
''')
# new tests
t.sub('''def test_validation_at_one_origin():
''', '''def test_alternating_targets():
    d = pd.read_csv(T.HERE.parent / "domains/tables/halves.csv", dtype={"stage": str})
    d = d[(d.metric == "gap") & (d.stage == "selected") & (d.arm == "alternate")].set_index(["half", "model", "source"]).value
    first, second = d["first_early"], d["first_update"]
    assert len(first) == len(second) == 24
    says(MAIN, f"still have the larger gap in {(first > second).sum()} of the 24 cases")


def test_temperature():
    v = pd.read_csv(T.HERE.parent / "tables/issue_values.csv").set_index(["model", "src", "arm", "metric", "extra"])
    e = pd.read_csv(T.HERE.parent / "domains/tables/estimates.csv", dtype={"stage": str}).set_index(["model", "source", "stage", "arm", "metric"])
    small, large = v.loc[("bolt", "noaa", "incumbent", "gap", 15)], e.loc[("bolt", "noaa", "selected", "fixed", "gap_pp")]
    says(MAIN, f"left Chronos-Bolt Tiny a gap of {small['mean']:.1f} points, against {large.value:.1f} after up to 16 passes in batches of 128")
    says(SUPP, rf"was {small['mean']:.1f} points too low (95\\% interval {small.lo:.1f} to {small.hi:.1f})")


def test_validation_at_one_origin():
''')
t.sub('''    says(SUPP, f"changed {(v.selected != v.early_selection).sum()} of the {len(v)} fits",
''', '''    every = pd.read_csv(T.HERE.parent / "domains/tables/validation.csv")
    says(SUPP, f"the last checkpoint for {(every.selected == 16).sum()}, {(v.selected == 16).sum()} of which had trained at the earlier origin only")
    says(SUPP, f"changed {(v.selected != v.early_selection).sum()} of the {len(v)} fits",
''')
t.save()
m = Doc("/tmp/claude-1018/s/533246995823/scratchpad/draft/paper/main.tex")
m.sub(" In 222 of the 480 fits validation chose the last checkpoint, so a longer budget might have widened the gap.", "")
m.save()
print("ok")
