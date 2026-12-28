"""Order of two table references, wording and test of the check on single steps."""
import sys
sys.path.insert(0, "/tmp/claude-1018/s/533246995823/scratchpad/rev")
from doc import Doc
D = "/tmp/claude-1018/s/533246995823/scratchpad/draft/"
s = Doc(D + "supp_stage1.tex")
s.sub(r"Tables~\ref{tab:full} and~\ref{tab:c2gaps} compare the two origins", r"Tables~\ref{tab:c2gaps} and~\ref{tab:full} compare the two origins")
s.save()
a = Doc(D + "app_checks.tex")
a.sub("For a typical target the first-order effect right after the step was about twice the measured one.",
      "For a typical target the first-order effect right after the step was two to three times the measured one.")
a.save()
t = Doc("/home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/practice/test_paper.py")
t.sub('''def test_similarity():
''', '''def test_single_steps():
    d = pd.read_csv(T.DATA / "gradient_steps.csv").set_index(["src", "later_updates"])
    first = 1 / d.xs(0, level="later_updates").median_share
    assert (d.targets == 24).all() and 1.75 < first.min() < first.max() < 3.25
    big = d.loc[("uci", 0)]
    kept = d.xs(20, level="later_updates").median_share
    assert f"{kept.min():.2f}" in ("0.14", "0.15") and f"{kept.max():.2f}" == "0.15"
    says(SUPP, "right after the step was two to three times the measured one",
         f"its first-order effect was {round(big.largest_first_order / big.largest_measured, -1):.0f} times the measured one",
         r"After 20 further steps, a typical target kept about 15\\% of its first-order contribution")


def test_similarity():
''')
t.save()
