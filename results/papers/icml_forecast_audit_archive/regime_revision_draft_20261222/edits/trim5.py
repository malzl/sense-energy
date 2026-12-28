import sys
sys.path.insert(0, "/tmp/claude-1018/s/533246995823/scratchpad/rev")
from doc import Doc
m = Doc("/tmp/claude-1018/s/533246995823/scratchpad/draft/paper/main.tex")
m.sub(r"Smaller batches take more steps per pass, and with them the gap of Chronos-Bolt Tiny on hourly temperature was 16.4 points instead of 3.0 (Appendix~\ref{app:weather}).",
      r"Smaller batches take more steps per pass. On hourly temperature, the gap of Chronos-Bolt Tiny was 16.4 points after about 20 passes in batches of 32 and 3.0 after up to 16 in batches of 128 (Appendix~\ref{app:weather}).")
m.sub(r"Only the study of passes and the confirmation were planned before we had analysed any of the data in this way.", r"Most comparisons were chosen after earlier analyses of some of the data.")
m.save()
t = Doc("/home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/practice/test_paper.py")
t.sub('''f"the gap of Chronos-Bolt Tiny on hourly temperature was {small['mean']:.1f} points instead of {large.value:.1f}")''',
      '''f"the gap of Chronos-Bolt Tiny was {small['mean']:.1f} points after about 20 passes in batches of 32 and {large.value:.1f} after up to 16 in batches of 128")''')
t.sub('''    g = [tfm(s, 1, "gap").value for s in old]
''', '')
t.save()
r = Doc("/tmp/claude-1018/s/533246995823/scratchpad/draft/app_regime.tex")
i = r.s.index("With random origins and with sampled windows it stayed within 0.2 point"); j = r.s.index("\n", i)
print("D.3:", r.s[i:j])
