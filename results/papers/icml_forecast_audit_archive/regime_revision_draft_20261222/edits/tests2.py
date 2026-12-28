import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc
t = Doc('/home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/practice/test_paper.py')
t.sub('''    leads = [abs(r(k, "all_leads", "gap", "leads").value - g.value) if ("leads", k) in v.index else None for k, g in (("sense", s), ("uci", u))]
    assert leads == [None, None]  # that row comes from transfer_tables.py, see test_leads
''', '')
t.sub('''def test_leads_and_site_choice():
    row = re.findall(r"16:30, all 63 leads.*?\\$(-?[\\d.]+)\\$ \\[", SUPP)
    only = re.findall(r" & 16:30 only & \\$-?[\\d.]+\\$ & \\$-?[\\d.]+\\$ & \\$-?[\\d.]+\\$ & \\$(-?[\\d.]+)\\$ \\[", SUPP)[-2:]
    change = max(abs(float(a) - float(b)) for a, b in zip(row, only, strict=True))
    says(MAIN, f"changed the gap of Chronos-Bolt Tiny by at most {change:.1f} points")
    d = {s: pd.read_csv(T.DATA / f"site_rules_{s}.csv").set_index(["rule", "minus"]) for s in T.SOURCES}
    a, b = (d["sense"].loc[(k, np.nan)].iloc[0] if isinstance(d["sense"].loc[(k, np.nan)], pd.DataFrame) else d["sense"].loc[(k, np.nan)]
            for k in ("in", "held"))
    diff = d["sense"].loc[("held", "in")]
''', '''def test_leads():
    d = pd.read_csv(T.HERE.parent / "tables/transfer_gaps.csv").set_index(["src", "arm"]).sort_index()
    change = max(abs(d.loc[(k, "all_leads"), "gap"] - d.loc[(k, "incumbent"), "gap"]) for k in T.SOURCES)
    says(MAIN, f"changed the gap of Chronos-Bolt Tiny by at most {change:.1f} points")


def test_site_choice():
    d = {s: pd.read_csv(T.DATA / f"site_rules_{s}.csv").fillna({"minus": ""}).set_index(["rule", "minus"]) for s in T.SOURCES}
    a, b, diff = (d["sense"].loc[k] for k in (("in", ""), ("held", ""), ("held", "in")))
''')
t.sub('''    panel = d[(d.kind == "scaled") & (d.model == "c2") & (d.src == "sense") & (d.arm == "incumbent") & (d["at"] == 15)].iloc[0]
''', '''    q = d.set_index(["kind", "model", "src", "arm", "at"]).loc[("scaled", "c2", "sense", "incumbent", 15)]
    says(SUPP, rf"it leaves {q.predicted:.0f}\\% at midnight against a measured {q.measured:.0f}\\%")
''')
t.save()
