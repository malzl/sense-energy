"""Gradient estimates with all 24 cases: main text, Appendix J.2, caption, test and guides."""
import sys, shutil
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
import pandas as pd
from doc import Doc
D = '/tmp/claude-1018/s/533246995823/scratchpad/draft/'
R = '/home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/practice/'
E = '/home/malzn/sense-energy/results/experiments/icml_comparison/practice/tables/'
d = pd.read_csv(E + 'gradients.csv').query("kind == 'mean'")
d = d.assign(ratio=d.gap / d.measured_gap)
g = {m: q for m, q in d.groupby('model')}
assert {m: len(q) for m, q in g.items()} == dict(bolt=40, t0=40, t3=40) and (d.gap > 0).all()
mid = {m: q.groupby('passes').ratio.median() for m, q in g.items()}
rank = {m: q.groupby('passes')[['gap', 'measured_gap']].apply(lambda v: v.corr('spearman').iloc[0, 1]) for m, q in g.items()}
for m in g:
    print(m, g[m].ratio.min().round(2), g[m].ratio.max().round(2), mid[m].round(2).tolist(), rank[m].round(2).tolist())
near = pd.concat([g['t3'], g['t0']])
print('two models: ratios', near.ratio.min().round(2), near.ratio.max().round(2), 'medians', min(mid['t3'].min(), mid['t0'].min()).round(2), max(mid['t3'].max(), mid['t0'].max()).round(2))
if 'write' not in sys.argv:
    sys.exit()
high_rank = pd.concat([rank['t3'][[4, 8, 16]], rank['t0'][[16]]]); low_rank = pd.concat([rank['t3'][[1, 2]], rank['t0'][[1, 2, 4, 8]], rank['bolt']])
assert near.ratio.max() < 10 and near.ratio.min() > 0.1 and high_rank.min() > 0.7 > 0.4 > low_rank.max()
low, high = min(mid['t3'].min(), mid['t0'].min()), max(mid['t3'].max(), mid['t0'].max())
for f in ('gradients.csv', 'gradient_steps.csv'):
    shutil.copy(E + f, R + 'tables/' + f)
m = Doc(D + 'paper/main.tex')
m.para(r'The gradients in Equation~\eqref{eq:gradient} yield an estimate of the bias', rf'''The gradients in Equation~\eqref{{eq:gradient}} yield an estimate of the bias from the same fit, without any held-out date (Appendix~\ref{{app:gradients}}). It pointed toward the training origin in all 24 cases. Its size was of the right order for TimesFM~3.0 and T0~gamma, at {near.ratio.min():.1f} to {near.ratio.max():.1f} times the measured gap. For Chronos-Bolt Tiny, a few targets with very large gradients made it {mid['bolt'].min():.0f} to {mid['bolt'].max():.0f} times too large in the median.''')
m.save()
a = Doc(D + 'app_checks.tex')
t3, t0, b = g['t3'], g['t0'], g['bolt']
s = lambda x, k=2: f"$-{-x:.{k}f}$" if x < 0 else f"{x:.{k}f}"
a.para('The estimated gap was positive in all 16 cases', rf'''The estimated gap was positive in all 24 cases and after every number of passes, as the measured gap was, but its size depended on the model. It was {t3.ratio.min():.1f} to {t3.ratio.max():.1f} times the measured gap for TimesFM~3.0 and {t0.ratio.min():.1f} to {t0.ratio.max():.1f} times for T0~gamma. The median ratio lay between {mid['t3'].min():.1f} and {mid['t3'].max():.1f} for the first and between {mid['t0'].min():.1f} and {mid['t0'].max():.1f} for the second. For Chronos-Bolt Tiny it was {mid['bolt'][1]:.0f} after one pass and {mid['bolt'][16]:.0f} after 16, and single cases ranged from {b.ratio.min():.0f} to {b.ratio.max():.0f}. The estimate ranked the eight datasets much as cross-fitting did for TimesFM~3.0 from four passes on and for T0~gamma after 16, with rank correlations of {high_rank.min():.2f} to {high_rank.max():.2f}. Otherwise they lay between {s(low_rank.min())} and {s(low_rank.max())}.''')
a.sub('and the size for one of two models.', 'and the size was of the right order for two of three models.')
a.sub(r'\textbf{Gradients give the size of the gap for TimesFM~3.0 but overestimate it by far for Chronos-Bolt Tiny.}', r'\textbf{Gradients give a gap of the right order for TimesFM~3.0 and T0~gamma but far too large a gap for Chronos-Bolt Tiny.}')
a.save()
t = Doc(R + 'test_paper.py')
i, j = t.s.index('def test_gradient_estimates'), t.s.index('def test_single_steps')
t.s = t.s[:i] + '''def test_gradient_estimates():
    d = pd.read_csv(T.DATA / "gradients.csv").query("kind == 'mean'")
    d = d.assign(ratio=d.gap / d.measured_gap)
    assert (d.gap > 0).all() and (d.measured_gap > 0).all()
    assert (d.groupby(["model", "src"]).size() == 5).all() and len(d) == 24 * 5
    t3, t0, bolt = (d[d.model == m] for m in ("t3", "t0", "bolt"))
    mid = {k: q.groupby("passes").ratio.median() for k, q in (("t3", t3), ("t0", t0), ("bolt", bolt))}
    both = pd.concat([t3, t0]).ratio
    assert 0.1 < both.min() < both.max() < 10  # "of the right order"
    says(MAIN, "It pointed toward the training origin in all 24 cases", f"at {both.min():.1f} to {both.max():.1f} times the measured gap",
         f"made it {mid['bolt'].min():.0f} to {mid['bolt'].max():.0f} times too large in the median")
    rank = {k: q.groupby("passes")[["gap", "measured_gap"]].apply(lambda v: v.corr("spearman").iloc[0, 1]) for k, q in (("t3", t3), ("t0", t0), ("bolt", bolt))}
    late = pd.concat([rank["t3"][[4, 8, 16]], rank["t0"][[16]]])
    rest = pd.concat([rank["t3"][[1, 2]], rank["t0"][[1, 2, 4, 8]], rank["bolt"]])
    says(SUPP, "positive in all 24 cases", f"It was {t3.ratio.min():.1f} to {t3.ratio.max():.1f} times the measured gap for TimesFM~3.0 and {t0.ratio.min():.1f} to {t0.ratio.max():.1f} times for T0~gamma",
         f"lay between {mid['t3'].min():.1f} and {mid['t3'].max():.1f} for the first and between {mid['t0'].min():.1f} and {mid['t0'].max():.1f} for the second",
         f"it was {mid['bolt'][1]:.0f} after one pass and {mid['bolt'][16]:.0f} after 16, and single cases ranged from {bolt.ratio.min():.0f} to {bolt.ratio.max():.0f}",
         f"with rank correlations of {late.min():.2f} to {late.max():.2f}", f"they lay between ${rest.min():.2f}$ and {rest.max():.2f}")


''' + t.s[j:]
t.save()
s_ = Doc(D + 'docs/STATUS.md.in')
i = s_.s.index('The gap estimated from gradients points the right way in all 16 cases finished so far.'); j = s_.s.index(' |\n', i)
s_.s = s_.s[:i] + (f"The gap estimated from gradients points the right way in all 24 cases. For TimesFM 3.0 it is {t3.ratio.min():.1f} to {t3.ratio.max():.1f} times the measured gap and for T0 gamma {t0.ratio.min():.1f} to {t0.ratio.max():.1f} times "
                   f"(medians {low:.1f} to {high:.1f}). For Chronos-Bolt Tiny it is {mid['bolt'].min():.0f} to {mid['bolt'].max():.0f} times too large in the median, so its size cannot be trusted without a check.") + s_.s[j:]
s_.save()
c = Doc(D + 'docs/CLAIMS.md.in')
i = c.s.index('**Gradients give the direction, and the size for one model.**'); j = c.s.index(' (no pass criterion)', i)
c.s = c.s[:i] + (f"**Gradients give the direction, and the order of magnitude for two of three models.** Estimated from the gradients of one fit, the gap was positive in all 24 cases. It was {t3.ratio.min():.1f} to {t3.ratio.max():.1f} times the measured gap for TimesFM 3.0, "
                 f"{t0.ratio.min():.1f} to {t0.ratio.max():.1f} times for T0 gamma, and {mid['bolt'].min():.0f} to {mid['bolt'].max():.0f} times in the median for Chronos-Bolt Tiny, on eight datasets each.") + c.s[j:]
c.save()
print('written')
