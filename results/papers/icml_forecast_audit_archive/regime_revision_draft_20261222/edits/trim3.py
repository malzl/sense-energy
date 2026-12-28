"""Third round: figure heights and a few more sentences."""
import sys
sys.path.insert(0, "/tmp/claude-1018/s/533246995823/scratchpad/rev")
from doc import Doc
R = "/home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/"
d = Doc(R + "domains/draw.py")
d.sub('fig = fs.plt.figure(figsize=(fs.TEXT_WIDTH, 2.5), layout="constrained")', 'fig = fs.plt.figure(figsize=(fs.TEXT_WIDTH, 2.15), layout="constrained")')
d.save()
o = Doc(R + "origin_split.py")
o.sub("fig = fs.figure(fs.TEXT_WIDTH, 1.95)", "fig = fs.figure(fs.TEXT_WIDTH, 1.85)")
o.save()
p = Doc(R + "practice/figures.py")
p.sub("fig = fs.figure(fs.TEXT_WIDTH, 2.0)", "fig = fs.figure(fs.TEXT_WIDTH, 1.9)")
p.save()
m = Doc("/tmp/claude-1018/s/533246995823/scratchpad/draft/paper/main.tex")
m.para("A biased backtest can lead to worse choices.",
  r"Such a backtest can mislead a choice. When each SENSE site kept or updated its forecast according to its in-sample losses, CRPS on later dates fell by 1.8\% relative to never updating, against 3.2\% when held-out losses decided. Updating everywhere did as well as the held-out choice, and in Portugal no rule was clearly best (Appendix~\ref{app:choicesites}).")
m.sub(r"Untrained leads do not explain it either. A model trained at 16:30 does not train its outputs for leads 1 to 15, which it uses at midnight, but adding them to the loss changed the gap of Chronos-Bolt Tiny by at most 0.2 points (Table~\ref{tab:full}).",
      r"Leads 1 to 15, which a model trained at 16:30 uses at midnight without having trained them, do not explain it. Adding them to the loss changed the gap of Chronos-Bolt Tiny by at most 0.2 points (Table~\ref{tab:full}).")
m.sub(r"\textbf{a,} Gap after 1 to 16 passes over the non-overlapping targets of eight datasets. Thin lines show the 24 combinations of model and dataset, thick lines their medians. \textbf{b,} Gap after training at 16:30 on all days of a year, a quarter of them or a sixteenth, on a logarithmic scale. Sixteen times as many days change it by a factor of about two at most, the choice of model by a factor of six to 14. TimesFM~2.5 saw the two smaller archives only. \textbf{c,} Gap for four training recipes on all days, with 95\% intervals. Circles mark training at 16:30 only, squares random origins (Chronos-Bolt Tiny) or rows from both origins (LightGBM).",
      r"\textbf{a,} Gap after 1 to 16 passes over the non-overlapping targets of eight datasets. Thin lines show the 24 combinations of model and dataset, thick lines their medians. \textbf{b,} Gap after training at 16:30 on all days of a year, a quarter of them or a sixteenth (log scale). Sixteen times as many days change it by a factor of about two at most, the choice of model by a factor of six to 14. TimesFM~2.5 saw the two smaller archives only. \textbf{c,} Gap with 95\% intervals for four training recipes on all days. Circles mark training at 16:30 only, squares random origins (Chronos-Bolt Tiny) or rows from both origins (LightGBM).")
m.sub(r"On the eight datasets, fine-tuning at the earlier origin reduced the benefit of updating on later dates in 17 of 24 cases (Table~\ref{tab:domainlater}).",
      r"On the eight datasets, the benefit on later dates shrank in 17 of 24 cases (Table~\ref{tab:domainlater}).")
m.sub(r"The early forecast can suffer. Random origins raised the CRPS of Chronos-Bolt Tiny at 16:30 by 1.8 and 2.6\% with the default budget on all days, though by at most 0.5\% on the small archive (Table~\ref{tab:detail}).",
      r"The early forecast can suffer, however. Random origins raised the CRPS of Chronos-Bolt Tiny at 16:30 by 1.8 and 2.6\% with the default budget on all days.")
m.sub(r"A model remembers an outcome best from the input with which it learned it. A backtest on training dates therefore favours the forecast origin used in fine-tuning, even though both forecasts share the model and the outcome. The bias grows with every pass over a target and extends to a comparison of context lengths. It disappears when the target is held out for every forecast that is compared.",
      r"A model remembers an outcome best from the input with which it learned it. A backtest on training dates therefore favours the forecast origin used in fine-tuning, even though both forecasts share the model and the outcome. The bias grows with every pass over a target, extends to other changes of input and disappears when the target is held out for every forecast that is compared.")
m.sub(r"Cross-fitting does this while every date still trains some of the fits. Purging the evaluation period from the training data, or replaying forecasts archived when they were issued, is equally safe.",
      r"Cross-fitting does this while every date still trains some of the fits. Purging the evaluation period from the training data or replaying archived forecasts is equally safe.")
m.save()
