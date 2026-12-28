"""Enter the study with random weights (G) in Appendix I, the limitations, the documents and the number checks."""
import sys
sys.path.insert(0, "/tmp/claude-1018/s/533246995823/scratchpad/rev")
from doc import Doc
D = "/tmp/claude-1018/s/533246995823/scratchpad/draft/"

a = Doc(D + "app_context.tex")
a.sub("%TEXT:pretraining", r"""Series seen in pretraining might bias such comparisons as well. As a small test, we trained the architecture of Chronos-Bolt Tiny from random weights for 16 passes over sampled windows from all days, with two repetitions of the five folds and batches of 128. The learning rate rose to $10^{-3}$ over the first 100 steps and then fell linearly to zero. One version always received the full history, the other the last 48, 96, 192 or 336 readings, with the length drawn anew for each window. We had predicted that the first version would overstate the benefit of the full history in both datasets and that mixed lengths would cut this bias by more than half.

Neither prediction held, and the test is inconclusive. After training on the full history, the in-sample backtest overstated its benefit by 2.8 points in SENSE ($-2.1$ to 6.9) and 0.5 in Portugal ($-1.2$ to 2.2), and mixed lengths still left 1.9 and 0.3 points. The intervals are 2 to 6 times as wide as those of the pretrained network trained on sampled windows, so a bias of several points cannot be ruled out in SENSE. These models also had little optimism to lose. At 16:30 it came to 3\% of the held-out loss in SENSE and 1\% in Portugal, and that loss was still falling, by 22 and 10\% over the last eight passes. As predicted, the gap between 16:30 and midnight stayed below one point in both versions, though with similarly wide intervals.""")
a.sub("%CAP:context", "The in-sample backtest favours the context length used in training.")
a.sub("The last two rows of each block start from random weights.", "The last two rows of each block show models trained from random weights, for which every interval in the last column includes zero.")
a.save()

m = Doc(D + "paper/main.tex")
m.sub(r" \pend{G: pretraining from random weights}", "")
m.sub(r"We studied contamination in pretraining only with a small model trained from random weights (Appendix~\ref{app:context}).",
      r"Whether series seen in pretraining bias such comparisons remains open, because our one test, a small model trained from random weights, was inconclusive (Appendix~\ref{app:context}).")
m.save()

s = Doc(D + "docs/STATUS.md.in")
s.sub("[[CONTEXT]]", "After four passes with the full history, the in-sample backtest overstated the benefit of that history by 2.4 and 2.5 points, and training on the last 96 readings turned the bias around (planned, D1 held). Sampled windows still left 0.8 and 0.7 points. The pretraining test was inconclusive: a small model trained from random weights overstated the benefit by 2.8 points in SENSE (−2.1 to 6.9) and 0.5 in Portugal (−1.2 to 2.2). Two of its three planned predictions failed (G2, an interval above zero, and G3, less than half as much bias with mixed lengths), and the paper says so in the limitations and in Appendix {app:context}.")
s.save()

c = Doc(D + "docs/CLAIMS.md.in")
c.sub("[[CONTEXT]] (*planned*, D1 and G1 to G3) | §{sec:origins}, Table {tab:context} | [Estimates](replication/practice/tables/studies_passes.csv) |",
      "**A second kind of input.** After four passes with the full history, the in-sample backtest overstated the benefit of that history over the last 96 readings by 2.4 and 2.5 points. Training on the last 96 readings turned this around (−1.2 and −0.9), and sampled windows left 0.8 and 0.7. (*planned*, D1 held) | §{sec:origins}, Table {tab:context} | [Estimates](replication/practice/tables/studies_passes.csv) |\n"
      "| **Pretraining: open.** A small model trained from random weights on sampled windows overstated that benefit by 2.8 (−2.1 to 6.9) and 0.5 points (−1.2 to 2.2), and with mixed lengths by 1.9 and 0.3. (*planned*: G2 and G3 failed; G1, a gap between origins below one point, held with intervals of −4 to 6) | §6, Appendix {app:context} | [Estimates](replication/practice/tables/studies_scratch.csv), [fits](replication/practice/fits.py) |")
c.save()

t = Doc("/home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/practice/test_paper.py")
t.sub('''def test_similarity():
''', '''def test_random_weights():
    d = T.studies("scratch").xs(("bolt_scratch", 1.0), level=("model", "share"))
    end = {(s, a): d.loc[(s, a, 5)] for s in T.SOURCES for a in ("windows", "windows_mixed")}
    full, mixed = ([overstated(end[s, a]) for s in T.SOURCES] for a in ("windows", "windows_mixed"))
    assert all(x.lo < 0 < x.hi for x in full + mixed)  # G2 failed, last sentence of the caption
    assert all(m.value > 0.5 * f.value for f, m in zip(full, mixed, strict=True))  # G3 failed
    gap = [r.loc["gap"] for r in end.values()]
    assert max(abs(g.value) for g in gap) < 1  # G1 held
    says(SUPP, f"overstated its benefit by {full[0].value:.1f} points in SENSE ({interval(full[0])}) and {full[1].value:.1f} in Portugal ({interval(full[1])}), "
         f"and mixed lengths still left {mixed[0].value:.1f} and {mixed[1].value:.1f} points")
    fine = T.studies("default").xs(("bolt_tiny", "windows", 1.0, 1, "gap_over_96"), level=("model", "arm", "share", "stage", "metric"))
    wide = [(f.hi - f.lo) / (fine.hi - fine.lo)[s] for f, s in zip(full, T.SOURCES, strict=True)]
    says(SUPP, f"intervals are {min(wide):.0f} to {max(wide):.0f} times as wide as those of the pretrained network")
    assert max(g.hi - g.lo for g in gap) < 1.2 * max(f.hi - f.lo for f in full)  # "similarly wide intervals"
    loss = {s: [d.loc[(s, "windows", k, "out_early")].value for k in (4, 5)] for s in T.SOURCES}
    left = [100 * end[s, "windows"].loc["R_early"].value / loss[s][1] for s in T.SOURCES]
    fall = [100 * (1 - b / a) for a, b in loss.values()]
    says(SUPP, rf"it came to {left[0]:.0f}\\% of the held-out loss in SENSE and {left[1]:.0f}\\% in Portugal, and that loss was still falling, by {fall[0]:.0f} and {fall[1]:.0f}\\% over the last eight passes")
    says(MAIN, "a small model trained from random weights, was inconclusive")


def test_similarity():
''')
t.save()
