"""Interim text on the size of the gap estimated from gradients, from the 11 cases finished by 08:00 UTC."""
import sys
sys.path.insert(0, "/tmp/claude-1018/s/533246995823/scratchpad/rev")
from doc import Doc
D = "/tmp/claude-1018/s/533246995823/scratchpad/draft/"
P = "/home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/practice/"

m = Doc(D + "paper/main.tex")
m.para("The size of the bias can be estimated from the same fit with the gradients",
       r"""The gradients in Equation~\eqref{eq:gradient} also yield an estimate of the bias from the same fit, without any held-out date (Appendix~\ref{app:gradients}). It pointed toward the training origin in all 11 cases, but its size was not reliable. For TimesFM~3.0 it was 1.2 to 2.6 times the measured gap, for Chronos-Bolt Tiny 9 to 47 times in the median, because a few targets with very large gradients dominate the sum. The estimate itself does not reveal which case applies, so it cannot replace held-out dates.""")
m.sub("\\newcommand{\\pend}[1]{\\textbf{[#1]}}\n", "")
m.save()

a = Doc(D + "app_checks.tex")
a.sub("%GAPRESULTS", r"""The estimated gap was positive in all 11 cases and after every number of passes, as the measured gap was, but its size depended on the model. For TimesFM~3.0, on three datasets, it was 1.2 to 2.6 times the measured gap. For Chronos-Bolt Tiny, on all eight, the median ratio was 40 after one pass and 9 after 16, and single cases ranged from 2 to 231. The estimate did not rank the datasets by their gap either. For Chronos-Bolt Tiny, the rank correlation of estimated and measured gaps lay between $-0.55$ and 0.26.""")
a.save()

s = Doc(D + "docs/STATUS.md.in")
s.sub("[[GRADIENTS]]", "The in-sample error dips at the training origin by 2.3 to 3.4%, which reveals where a model was trained but not how large the bias is. The gap estimated from gradients points the right way in all 11 cases finished so far. For TimesFM 3.0 (three datasets) it is 1.2 to 2.6 times the measured gap, for Chronos-Bolt Tiny (all eight) 9 to 47 times in the median, so it does not work as a measure of size. **Still running on GPU 0: the other 13 of the 24 planned cases, five for TimesFM 3.0 and eight for T0 gamma, due around 11:00 UTC on 23 December. Figure {fig:gradients}, Appendix {app:gradients} and the last paragraph of Section {sec:checks} will be updated with them.**")
s.sub("[[MAINPAGES]]", "eight"); s.sub("[[PAGES]]", "39")
s.save()
c = Doc(D + "docs/CLAIMS.md.in")
c.sub("[[GRADIENTS]]", "**Gradients give the direction, not the size.** Estimated from the gradients of one fit, the gap was positive in all 11 cases finished so far (of 24). It was 1.2 to 2.6 times the measured gap for TimesFM 3.0 on three datasets and 9 to 47 times in the median for Chronos-Bolt Tiny on eight. (no pass criterion)")
c.save()

f = Doc(P + "figures.py")
f.sub('''            q = v[v.model == m]
            ax.plot(q.measured_gap, q.gap, marker, ms=4.4''', '''            q = v[v.model == m]
            if len(q):
                ax.plot(q.measured_gap, q.gap, marker, ms=4.4''')
f.save()

t = Doc(P + "test_paper.py")
t.sub('''def test_single_steps():
''', '''def test_gradient_estimates():
    d = pd.read_csv(T.DATA / "gradients.csv").query("kind == 'mean'")
    d = d.assign(ratio=d.gap / d.measured_gap)
    assert (d.gap > 0).all() and (d.measured_gap > 0).all()
    cases, one = d.groupby(["model", "src"]).ngroups, d[d.model == "bolt"]
    mid = one.groupby("passes").ratio.median()
    near = d[d.model == "t3"].ratio
    says(MAIN, f"in all {cases} cases", f"For TimesFM~3.0 it was {near.min():.1f} to {near.max():.1f} times the measured gap, "
         f"for Chronos-Bolt Tiny {mid.min():.0f} to {mid.max():.0f} times in the median")
    rank = one.groupby("passes")[["gap", "measured_gap"]].apply(lambda q: q.corr("spearman").iloc[0, 1])
    says(SUPP, f"positive in all {cases} cases", f"it was {near.min():.1f} to {near.max():.1f} times the measured gap",
         f"the median ratio was {mid[1]:.0f} after one pass and {mid[16]:.0f} after 16, and single cases ranged from {one.ratio.min():.0f} to {one.ratio.max():.0f}",
         f"lay between ${rank.min():.2f}$ and {rank.max():.2f}")


def test_single_steps():
''')
t.save()
