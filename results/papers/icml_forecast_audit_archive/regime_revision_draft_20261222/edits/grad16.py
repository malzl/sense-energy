"""Gradient estimates with the 16 finished cases (Chronos-Bolt Tiny and TimesFM 3.0 on eight datasets each)."""
import sys, shutil
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
import pandas as pd
from doc import Doc
D = '/tmp/claude-1018/s/533246995823/scratchpad/draft/'
R = '/home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/practice/'
E = '/home/malzn/sense-energy/results/experiments/icml_comparison/practice/tables/'
for f in ('gradients.csv', 'gradient_steps.csv'):
    shutil.copy(E + f, R + 'tables/' + f)
d = pd.read_csv(E + 'gradients.csv').query("kind == 'mean'")
d = d.assign(ratio=d.gap / d.measured_gap)
g = {m: q for m, q in d.groupby('model')}
mid = {m: q.groupby('passes').ratio.median() for m, q in g.items()}
rank = {m: q.groupby('passes')[['gap', 'measured_gap']].apply(lambda v: v.corr('spearman').iloc[0, 1]) for m, q in g.items()}
print({m: (len(q) / 5, q.ratio.min().round(2), q.ratio.max().round(2), mid[m].round(2).tolist(), rank[m].round(2).tolist()) for m, q in g.items()})
a = Doc(D + 'app_checks.tex')
t3, b = g['t3'], g['bolt']
a.para('The estimated gap was positive in all 11 cases', rf'''The estimated gap was positive in all {d.groupby(['model', 'src']).ngroups} cases and after every number of passes, as the measured gap was, but its size depended on the model. For TimesFM~3.0 it was {t3.ratio.min():.1f} to {t3.ratio.max():.1f} times the measured gap, with a median ratio between {mid['t3'].min():.1f} and {mid['t3'].max():.1f} at every number of passes, and from four passes on it ranked the eight datasets much as cross-fitting did (rank correlation {rank['t3'][[4, 8, 16]].min():.2f} to {rank['t3'][[4, 8, 16]].max():.2f}). For Chronos-Bolt Tiny the median ratio was {mid['bolt'][1]:.0f} after one pass and {mid['bolt'][16]:.0f} after 16, single cases ranged from {b.ratio.min():.0f} to {b.ratio.max():.0f}, and the rank correlation lay between ${rank['bolt'].min():.2f}$ and {rank['bolt'].max():.2f}.''')
a.sub('and it predicts how large optimism is. It proved more useful for the first than for the second.', 'and it predicts how large optimism is. The first held for most models and origins, the second for one model only.')
a.sub(r'\caption{\textbf{Gradients overestimate the gap, for Chronos-Bolt Tiny by far.} In-sample gap estimated', r'\caption{\textbf{Gradients give the size of the gap for TimesFM~3.0 but overestimate it by far for Chronos-Bolt Tiny.} In-sample gap estimated')
a.save()
t = Doc(R + 'test_paper.py')
i, j = t.s.index('def test_gradient_estimates'), t.s.index('def test_single_steps')
t.s = t.s[:i] + '''def test_gradient_estimates():
    d = pd.read_csv(T.DATA / "gradients.csv").query("kind == 'mean'")
    d = d.assign(ratio=d.gap / d.measured_gap)
    assert (d.gap > 0).all() and (d.measured_gap > 0).all()
    cases = d.groupby(["model", "src"]).ngroups
    near, far = (d[d.model == m] for m in ("t3", "bolt"))
    mid, wide = (q.groupby("passes").ratio.median() for q in (near, far))
    assert near.ratio.max() < 4 and near.ratio.min() > 0.25  # "within a factor of four"
    says(MAIN, f"in all {cases} cases", f"made it {wide.min():.0f} to {wide.max():.0f} times too large in the median")
    rank, off = (q.groupby("passes")[["gap", "measured_gap"]].apply(lambda v: v.corr("spearman").iloc[0, 1]) for q in (near, far))
    says(SUPP, f"positive in all {cases} cases", f"it was {near.ratio.min():.1f} to {near.ratio.max():.1f} times the measured gap",
         f"with a median ratio between {mid.min():.1f} and {mid.max():.1f}",
         f"(rank correlation {rank[[4, 8, 16]].min():.2f} to {rank[[4, 8, 16]].max():.2f})",
         f"the median ratio was {wide[1]:.0f} after one pass and {wide[16]:.0f} after 16, single cases ranged from {far.ratio.min():.0f} to {far.ratio.max():.0f}",
         f"lay between ${off.min():.2f}$ and {off.max():.2f}")


''' + t.s[j:]
t.save()
