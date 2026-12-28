import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc
t = Doc('/home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/practice/test_paper.py')

# ---- main experiment
t.sub('''    s, u = (r(k, "incumbent", "gap") for k in T.SOURCES)
    held, train = (r("sense", "incumbent", k).value for k in ("held", "train"))
    gap = f"{s.value:.1f} points (95\\\\% interval {interval(s)}). In Portugal the gap was {u.value:.1f} points ({interval(u)})"
    says(MAIN, rf"lowered CRPS in SENSE by {held:.1f}\\% held out but appeared to raise it by {-train:.1f}\\% in-sample, a gap of {gap}",
         rf"the midnight update lowered the error by {held:.1f}\\%. On the training dates it appeared to raise it by {-train:.1f}\\%",
         f"off by {s.value:.1f} percentage points")
    assert s.value > held and u.value > r("uci", "incumbent", "held").value  # the error exceeds the benefit
''', '''    s, u = (r(k, "incumbent", "gap") for k in T.SOURCES)
    hs, hu = (r(k, "incumbent", "held") for k in T.SOURCES)
    held, train = hs.value, r("sense", "incumbent", "train").value
    says(MAIN, rf"lowered CRPS by {held:.1f}\\% held out (95\\% interval {interval(hs)}) but appeared to raise it by {-train:.1f}\\% in-sample, "
         f"a gap of {s.value:.1f} points ({interval(s)})",
         rf"In Portugal the held-out benefit was {hu.value:.1f}\\% ({interval(hu)}) and the gap {u.value:.1f} points ({interval(u)})",
         rf"the midnight update lowered the error by {held:.1f}\\%. On the training dates it appeared to raise it by {-train:.1f}\\%",
         f"off by {s.value:.1f} percentage points")
    assert s.value > held and u.value > hu.value and s.lo > 0 and u.lo > 0 and hu.lo < 0  # larger and better established
    leads = [abs(r(k, "all_leads", "gap", "leads").value - g.value) if ("leads", k) in v.index else None for k, g in (("sense", s), ("uci", u))]
    assert leads == [None, None]  # that row comes from transfer_tables.py, see test_leads
''')
t.sub('''    says(MAIN, f"left {min(windows):.1f} to {max(windows):.1f} points on the electricity datasets")
''', '''    random = [r(k, "uniform", "gap", m).value for k in T.SOURCES for m in ("bolt", "c2")]
    says(MAIN, f"left {min(windows):.1f} to {max(windows):.1f} points and random origins {min(random):.1f} to {max(random):.1f}")
''')
t.sub('''    says(MAIN, rf"left a benefit of {one['bolt'][0]:.1f}\\% in SENSE and {one['bolt'][1]:.1f}\\% in Portugal",
         rf"it still gained {one['c2'][0]:.1f}\\% in SENSE and {one['c2'][1]:.1f}\\% in Portugal",
         rf"short of the {best[0]:.1f}\\% and {best[1]:.1f}\\% from sampled windows")
''', '''    says(MAIN, rf"left a benefit of {one['bolt'][0]:.1f}\\% in SENSE and {one['bolt'][1]:.1f}\\% in Portugal")
    assert all(2.4 < b - a < 2.8 for a, b in zip(one["c2"], best, strict=True))
    says(MAIN, "sampled windows still added about 2.5 points to its benefit")
''')
t.sub('''    says(MAIN, rf"changed the CRPS of Chronos-Bolt Tiny at 16:30 by at most {cost:.1f}\\%")
    d = pd.read_csv(T.HERE.parent / "tables/intermediate.csv").astype({"assigned": str}).query("mode == 'issue_lead' and assigned == '1'")
    assert len(d) == 2 and d.gap.min() > 20  # "by more than 20 points under prolonged training"
''', '''    says(MAIN, rf"changed the CRPS of Chronos-Bolt Tiny at 16:30 by at most {cost:.1f}\\% on the small archive")
    d = pd.read_csv(T.HERE.parent / "tables/intermediate.csv").astype({"assigned": str}).query("mode == 'issue_lead'").set_index("assigned")
    assert len(d.loc["1"]) == 2 and d.loc["1"].gap.min() > 20 and d.loc["2"].gap_lo.max() < 0  # trained at 17:00 and at 20:00
    c = pd.read_csv(T.HERE.parent / "tables/issue_checks.csv").query("arm == 'incumbent'").set_index(["model", "src"])["median"]
    size = {"sense": 1190, "uci": 1440}  # training targets per fit
    n = {m: [c[m, k] * batch / size[k] for k in T.SOURCES] for m, batch in (("bolt", 32), ("c2", 256))}
    says(MAIN, f"had passed over them {min(n['bolt']):.0f} to {max(n['bolt']):.0f} times for Chronos-Bolt Tiny and "
         f"{min(n['c2']):.0f} to {max(n['c2']):.0f} times for Chronos-2")


def test_leads_and_site_choice():
    row = re.findall(r"16:30, all 63 leads.*?\\$(-?[\\d.]+)\\$ \\[", SUPP)
    only = re.findall(r" & 16:30 only & \\$-?[\\d.]+\\$ & \\$-?[\\d.]+\\$ & \\$-?[\\d.]+\\$ & \\$(-?[\\d.]+)\\$ \\[", SUPP)[-2:]
    change = max(abs(float(a) - float(b)) for a, b in zip(row, only, strict=True))
    says(MAIN, f"changed the gap of Chronos-Bolt Tiny by at most {change:.1f} points")
    d = {s: pd.read_csv(T.DATA / f"site_rules_{s}.csv").set_index(["rule", "minus"]) for s in T.SOURCES}
    a, b = (d["sense"].loc[(k, np.nan)].iloc[0] if isinstance(d["sense"].loc[(k, np.nan)], pd.DataFrame) else d["sense"].loc[(k, np.nan)]
            for k in ("in", "held"))
    diff = d["sense"].loc[("held", "in")]
    assert diff.lo > 0 and all(d["uci"].loc[k].lo < 0 < d["uci"].loc[k].hi for k in (("held", "in"), ("held", "all"), ("in", "all")))
    says(MAIN, rf"CRPS on later dates fell by {a.value:.1f}\\%, against {b.value:.1f}\\% when held-out losses decided, "
         f"a difference of {diff.value:.1f} points ({interval(diff)})")
''')
# ---- eight datasets
t.sub('''f"from {long[0]:.1f} to {long[1]:.1f} when both schedules ran for exactly 16 epochs")''', '''f"from {long[0]:.1f} to {long[1]:.1f} when both schedules ran for exactly 16 passes")''')
# ---- ridge
t.sub('''def test_ridge_formula():
''', '''def test_ridge_agreement():
    worst = []
    for s in T.SOURCES:
        d = pd.read_csv(T.DATA / f"ridge_{s}.csv")
        for trained, own in (("16:30", 0), ("00:00", 15)):
            q = d[(~d.fixed) & (d.share == 1) & (d.lam == 1) & (d.trained == trained)].set_index("extra").loc[-1:15]
            assert len(q) == 17
            a, b = q.predicted - q.inside, q.held - q.inside
            worst.append((100 * (a / a[own] - b / b[own])).abs().max())
    assert max(worst) < 5
    says(MAIN, "agrees to within five percentage points at every origin", "to within five percentage points. Shading")
    says(SUPP, f"was within {max(worst):.1f} percentage points of the cross-fitted share")


def test_ridge_formula():
''')
t.sub('''    says(MAIN, "it kept less than half of its optimism eight readings earlier but about four fifths 16 readings earlier")
''', '''    says(MAIN, rf"at the other end of the evening {min(far):.0f} to {max(far):.0f}\\% is left",
         rf"still have {min(far):.0f} to {max(far):.0f}\\% of their optimism at the far end of the evening")
''')
t.sub('''        for arm, near, end in (("incumbent", 1, 15), ("midnight", 14, 0)):''', '''        for arm, near, end in (("incumbent", 1, 15), ("midnight", 14, -1)):''')
t.sub('''    assert 75 < np.mean(one) < 85 and 40 < np.mean(far) < 65''', '''    assert 75 < np.mean(one) < 85''')
# ---- layout
t.sub('''    b = {(s, v): f"{d[s, 'bolt', v]:.0f}" for s in T.SOURCES for v in ("actual", "aligned")}
''', '''    b = {(s, v): f"{d[s, 'bolt', v]:.0f}" for s in T.SOURCES for v in ("actual", "aligned", "mask")}
    says(SUPP, rf"it rose from {b['sense', 'actual']} to {b['sense', 'mask']}\\% in SENSE and from {b['uci', 'actual']} to {b['uci', 'mask']}\\% in Portugal",
         rf"kept {b['sense', 'aligned']}\\% in SENSE and {b['uci', 'aligned']}\\% in Portugal",
         rf"in SENSE it raises the share from {b['sense', 'actual']} to {b['sense', 'mask']}\\%")
    assert max(abs(d[s, m, "mask"] - d[s, m, "actual"]) for s in T.SOURCES for m in small) < 3.5  # "hardly changed"
''')
# ---- default budget
t.sub('''    says(MAIN, rf"In SENSE the update lowered CRPS by {held['sense', 'early']:.1f}\\% held out but by only {train['sense', 'early']:.1f}\\% in-sample")
''', '''    says(MAIN, rf"Held out, the update lowered CRPS by {held['sense', 'early']:.1f}\\% in SENSE, against {train['sense', 'early']:.1f}\\% in-sample, "
         rf"and raised it by {-held['uci', 'early']:.1f}\\% in Portugal", f"This makes {1000 * 32 / 365:.0f} passes over one year of daily targets")
''')
t.sub('''    assert all(6.5 <= same["sense", a] < 7.5 and 4.5 <= same["uci", a] < 5.5 for a in ("random", "windows"))
    says(MAIN, rf"no clear difference in SENSE and raised CRPS by {-u.value:.1f}\\% in Portugal",
         r"trained at random origins or on sampled windows gained about 7\\% and 5\\% from it")
''', '''    assert same.loc[(slice(None), ["random", "windows"])].min() > 4
    assert min(d.loc[(k, a, "total")].lo for k in T.SOURCES for a in ("random", "windows")) > 0  # "still beat the same early forecast"
    says(MAIN, rf"no clear difference in SENSE and raised CRPS by {-u.value:.1f}\\% in Portugal")
''')
t.sub('''    says(MAIN, rf"they raised it by {change['sense', 'random']:.1f}\\% in SENSE and {change['uci', 'random']:.1f}\\% in Portugal")
''', '''    says(MAIN, rf"and raised it by {change['sense', 'random']:.1f} and {change['uci', 'random']:.1f}\\% with the default budget on all days")
''')
# ---- dip
t.sub('''    says(MAIN, rf"lay {min(at):.1f} to {max(at):.1f}\\% below", rf"never exceeded {max(other):.1f}\\%",
         rf"within {max(free):.1f}\\% of zero")
''', '''    says(MAIN, rf"was {min(at):.1f} to {max(at):.1f}\\% higher than at 16:30 itself", rf"never exceeded {max(other):.1f}\\%",
         rf"within {max(free):.1f}\\% of zero")
    says(SUPP, rf"the dip there was {min(at):.1f} to {max(at):.1f}\\%", rf"Elsewhere it was at most {max(other):.1f}\\% in absolute value")
''')
t.sub('''    says(SUPP, rf"was then {a.value:.1f}\\% in SENSE''', '''    says(MAIN, rf"With the default budget on all days the dip was only {a.value:.1f}\\% in SENSE")
    says(SUPP, rf"was then {a.value:.1f}\\% in SENSE''')
# ---- rates
t.sub('''def test_rates():
    d = pd.read_csv(T.DATA / "rates.csv")
    d = d[np.isclose(d.rate, 1e-5)].set_index(["src", "model"]).value
''', '''def test_rates():
    d = pd.read_csv(T.DATA / "rates.csv")
    top = d[np.isclose(d.rate, 1e-3)].set_index(["src", "model"]).value
    d = d[np.isclose(d.rate, 1e-5)].set_index(["src", "model"]).value
    says(MAIN, f"the adapters reached {top['sense', 'c2_lora']:.1f} and {top['uci', 'c2_lora']:.1f} points")
    says(SUPP, f"at $10^{{-3}}$ it left {top['sense', 'c2_lora']:.1f} and {top['uci', 'c2_lora']:.1f}")
''')
t.sub('''         f"at the same rate left {d['sense', 'c2_lora']:.1f} and {d['uci', 'c2_lora']:.1f}")''', '''         f"of rank eight at the same rate left {d['sense', 'c2_lora']:.1f} and {d['uci', 'c2_lora']:.1f}")''')
# ---- trees
t.sub('''    says(MAIN, r"raise the absolute error by about a quarter, whereas held out it raised it by about 3\\%")
''', '''    says(MAIN, r"raise the absolute error by about a quarter on its training dates, against about 3\\% held out",
         f"for boosted trees it reaches {min(a.value, b.value):.0f} to {max(a.value, b.value):.0f} points")
''')
# ---- passes
t.sub('''    for s in T.SOURCES:  # the first prediction, factor of two for up to four passes
''', '''    late = d.loc["out_late"].value
    mean, rise, best = (e + late) / 2, {}, []
    for s in T.SOURCES:  # stopping at the lowest mean held-out error over both origins
        for f in (1.0, 0.25, 0.0625):
            k = mean[s, f].loc[1:].idxmin()
            best.append((s, f, 2 ** (k - 1), g[s, f, k]))
        rise[s] = 100 * (late[s, 1.0, 5] / late[s, 1.0, 1] - 1)
    assert {(f, n) for _, f, n, _ in best} == {(1.0, 2), (0.25, 4), (0.25, 8), (0.0625, 8)}
    left = [x[3] for x in best]
    says(MAIN, f"was lowest after two to eight, with gaps of {min(left):.1f} to {max(left):.1f} points",
         rf"updating made the forecast {min(-h[s, 1.0, 5] for s in T.SOURCES):.0f} to {max(-h[s, 1.0, 5] for s in T.SOURCES):.0f}\\% worse even on held-out dates")
    says(SUPP, rf"by {rise['sense']:.1f}\\% in SENSE and {rise['uci']:.1f}\\% in Portugal over the same range",
         f"the gap was then between {min(left):.1f} and {max(left):.1f} points")
    assert min(h[s, 1.0, 1] for s in T.SOURCES) > 0
    for s in T.SOURCES:  # the first prediction, factor of two for up to four passes
''')
t.sub('''         f"with {g['sense', 1.0, 1]:.1f} against {g['sense', 0.0625, 1]:.1f} points in SENSE and {g['uci', 1.0, 1]:.1f} against "
         f"{g['uci', 0.0625, 1]:.1f} in Portugal, and after two passes in SENSE, with {g['sense', 1.0, 2]:.1f} against {g['sense', 0.0625, 2]:.1f}",
''', '''         f"with {g['sense', 1.0, 1]:.1f} against {g['sense', 0.0625, 1]:.1f} points in SENSE and {g['uci', 1.0, 1]:.1f} against "
         f"{g['uci', 0.0625, 1]:.1f} in Portugal, and in SENSE also after two, with {g['sense', 1.0, 2]:.1f} against {g['sense', 0.0625, 2]:.1f}",
''')
# ---- context
t.sub('''    says(MAIN, f"overstated what the longer history is worth by {s.value:.1f} points in SENSE and {u.value:.1f} in Portugal")
''', '''    says(MAIN, f"overstated this benefit by {s.value:.1f} and {u.value:.1f} points")
''')
t.sub('''    says(MAIN, f"it understated the same benefit by {-s.value:.1f} and {-u.value:.1f} points")
''', '''    says(MAIN, f"was biased the other way, by {-s.value:.1f} and {-u.value:.1f} points")
''')
t.sub('''    says(SUPP, rf"by {held['sense', 'early']:.1f}\\% in SENSE and {held['uci', 'early']:.1f}\\% in Portugal after training on it, "''',
      '''    says(MAIN, rf"by {held['sense', 'early']:.1f}\\% in SENSE and {held['uci', 'early']:.1f}\\% in Portugal compared with the last 96 alone")
    says(SUPP, rf"by {held['sense', 'early']:.1f}\\% in SENSE and {held['uci', 'early']:.1f}\\% in Portugal after training on it, "''')
t.sub('''         f"and by {c.value:.1f} ({interval(c)}) and {e.value:.1f} ({interval(e)}) after training on sampled windows")
''', '''         f"and by {c.value:.1f} ({interval(c)}) and {e.value:.1f} ({interval(e)}) after training on sampled windows")
    says(MAIN, f"With the default budget, {c.value:.1f} and {e.value:.1f} points were left")
''')
# ---- similarity
t.sub('''         f"{c.error.min():.0f} to {c.error.max():.0f} for Chronos-2")
''', '''         f"{c.error.min():.0f} to {c.error.max():.0f} for Chronos-2, for which they mostly predict too steep a decline")
    panel = d[(d.kind == "scaled") & (d.model == "c2") & (d.src == "sense") & (d.arm == "incumbent") & (d["at"] == 15)].iloc[0]
''')
t.save()
