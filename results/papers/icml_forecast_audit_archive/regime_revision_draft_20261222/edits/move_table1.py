import sys
sys.path.insert(0, "/tmp/claude-1018/s/533246995823/scratchpad/rev")
from doc import Doc
D = "/tmp/claude-1018/s/533246995823/scratchpad/draft/"
R = "/home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/"
m = Doc(D + "paper/main.tex")
a = m.s.index(r"\begin{table*}[!t]"); b = m.s.index(r"\end{table*}") + len(r"\end{table*}")
table = m.s[a:b]; assert m.s.count("table*") == 2 and "tab:policy" in table
m.s = m.s[:a].rstrip("\n") + "\n\n" + m.s[b:].lstrip("\n")
m.para("Fine-tuning at one origin changes the forecasts as well as the backtest.",
       r"Fine-tuning at one origin changes the forecasts as well as the backtest. Before fine-tuning, updating Chronos-Bolt Tiny at midnight reduced CRPS on later dates by almost 8\% in both datasets. Fine-tuning at 16:30 improved both forecasts, but the early one more, and left a benefit of 3.2\% in SENSE and 1.2\% in Portugal (Table~\ref{tab:policy}). Few passes are enough for this. With the default budget on all days, the update made no clear difference in SENSE and raised CRPS by 2.4\% in Portugal (Appendix~\ref{app:default}). Not every model loses as much. The benefit for Chronos-2 stayed above 7\% in SENSE and fell from 9.4 to 6.1\% in Portugal. On the eight datasets, fine-tuning at the earlier origin reduced the benefit of updating on later dates in 17 of 24 cases (Table~\ref{tab:domainlater}).")
m.save()
t = table.replace(r"\begin{table*}[!t]", r"\begin{table}[htbp]").replace(r"\end{table*}", r"\end{table}")
t = t.replace(r"\textbf{Fine-tuning Chronos-Bolt Tiny (Bolt Tiny) at 16:30 only gives up much of what the update is worth.} Reduction in CRPS at midnight on later dates (\%).",
              r"\textbf{Fine-tuning Chronos-Bolt Tiny (Bolt Tiny) at 16:30 only gives up much of what the update is worth.} Reduction in CRPS on later dates from waiting until midnight (\%).")
assert "from waiting until midnight" in t
open(D + "tab_policy.tex", "w").write(t + "\n")
e = Doc(D + "edit_supp.py")
line = "Table~\\ref{tab:policy} gives the total for each training method, and its column for training at 16:30 only gives the update alone.\n"
e.sub(line, line + "\n''' + part('tab_policy.tex') + r'''")
e.save()
i = Doc(R + "issue_tables.py")
i.sub('''    m = (DIR.parent / "main.tex").read_text()
    a = (DIR.parent / "supplements.tex").read_text()
    for key, body in make().items():
        assert body in (m if key == "policy" else a), key''', '''    text = (DIR.parent / "supplements.tex").read_text()
    for key, body in make().items():
        assert body in text, key''')
i.save()
p = Doc(R + "practice/test_paper.py")
p.sub('''  # "Chronos-2 lost less by training at 16:30"''', '''
    free = {k: r(k, "initial", "later", "c2").value for k in T.SOURCES}
    assert min(free["sense"], one["c2"][0]) > 7  # "stayed above 7%"
    says(MAIN, rf"fell from {free['uci']:.1f} to {one['c2'][1]:.1f}\\% in Portugal")''')
p.save()
