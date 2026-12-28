import sys
sys.path.insert(0, "/tmp/claude-1018/s/533246995823/scratchpad/rev")
from doc import Doc
m = Doc("/tmp/claude-1018/s/533246995823/scratchpad/draft/paper/main.tex")
m.sub(r"""A test planned in advance, with a fourth model on two new datasets, confirmed the bias, which reached about 10 points after a single pass over the data. The bias grows with every pass over a target. On a year of daily targets from about 80 series it was 1.4 points at the default number of steps of a common library, about 9 after 16 passes and more than 20 for boosted trees. Training at the later origin reverses it, and comparisons of context length are biased in the same way. Holding out the target at every compared origin avoids the bias, and training every target at each of them removes most of it.""",
r"""A test planned in advance, with a fourth model on two new datasets, confirmed the bias. It grows with every pass over a target and depends on the model: after a single pass it ranged from below 1 to 15 points. With the default number of steps of a common library, spread over a year of daily targets from about 80 series, it was 1.4 points for a small network, and for boosted trees of validated size it exceeded 20. Training at the later origin reverses the bias, and comparisons of context length are biased in the same way. Holding out the target at every compared origin avoids it, and training every target at each of them removes most of it.""")
m.sub(r"""It appears in all 24 combinations of three foundation models and eight datasets and in a test fixed in advance on new data. With the default number of steps of a common library, spread over a large archive, it is 1.4 points. After many passes over a small archive it exceeds the benefit being measured, and for boosted trees it reaches 22 to 24 points""",
r"""It appears in all 24 combinations of three foundation models and eight datasets and in a test fixed in advance on new data. Its size depends on the model and on how often each target is trained. For a small network at the default number of steps of a common library, spread over a large archive, it is 1.4 points. After many passes over a small archive it exceeds the benefit being measured, and for boosted trees it reaches 22 to 24 points""")
m.sub("Size matters too. After 16 passes over a sixteenth of the days,", "Within one family of models, size matters too. After 16 passes over a sixteenth of the days,")
m.save()
t = Doc("/home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/practice/test_paper.py")
t.sub('''    big = est[(est.metric == "gap_pp") & (est.arm == "fixed") & est.model.isin(["t0", "t3"])''',
'''    first = [*est[(est.metric == "gap_pp") & (est.arm == "fixed") & (est.stage == "1")].value, *(tiny(s, 1, "gap") for s in every),
             *(tfm(s, 1, "gap").value for s in every), *few[:2]]
    assert min(first) < 1
    says(MAIN, f"after a single pass it ranged from below 1 to {max(first):.0f} points")
    big = est[(est.metric == "gap_pp") & (est.arm == "fixed") & est.model.isin(["t0", "t3"])''')
t.save()
