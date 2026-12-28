import sys
sys.path.insert(0, "/tmp/claude-1018/s/533246995823/scratchpad/rev")
from doc import Doc
D = "/tmp/claude-1018/s/533246995823/scratchpad/draft/"
m = Doc(D + "paper/main.tex")
m.para("A test planned in advance confirmed the pattern on new data", r"""A test planned in advance confirmed the pattern on new data (Appendix~\ref{app:confirm}). TimesFM~2.5, which we had not used before, was trained at 16:00 on hourly traffic in Madrid and on hourly load in 11 zones of a utility. After the eight passes fixed beforehand, the gap of its midnight update was 47 points (36 to 60) for traffic and 146 (89 to 218) for load. Four of the zones carry the same series, so every pass showed the model their targets four times. In the other seven the gap was 113 points (66 to 165). On their training days waiting seemed almost to double the error, whereas on the same days held out it lowered it by 18\% (12 to 23). The gap turned negative after training at midnight and was at most 8 points with random origins.

These gaps are so wide mainly because of the model. After a single pass they were already about 10 points for traffic and for the seven zones, and 3.8 and 4.7 when we trained TimesFM~2.5 on a quarter of the days in SENSE and Portugal. On the same data, those of Chronos-Bolt Tiny were a quarter to a seventh as large (Appendix~\ref{app:crossed}). TimesFM~2.5 learns more from each pass. After the first, its error at the training origin was 5 to 19\% lower on training days than on held-out ones, against 1 to 4\% for Chronos-Bolt Tiny. The training origin thus sets the direction of the bias, and the model largely sets its size.""")
m.save()
a = Doc(D + "app_confirm.tex")
a.sub("%TEXT:crossed\n", r"""These gaps are several times as wide as those in the main text after as many passes. Across the three models and eight datasets of Section~\ref{sec:domains}, the median was 0.9 points after one pass and 5.9 after eight. Both the model and the data were new here, so we exchanged them. Chronos-Bolt Tiny was trained at 16:00 on the two new datasets, with the same folds, seeds and order of targets. TimesFM~2.5 was trained at 16:30 on SENSE and Portugal, on a quarter and on a sixteenth of the days as in Appendix~\ref{app:passes}, in one repetition. We decided on this comparison after the results above and predicted no direction.

Model and data both mattered, and the model mattered more (Table~\ref{tab:crossed}). On the same data, the gap of TimesFM~2.5 was four to seven times that of Chronos-Bolt Tiny after one pass and five to 14 times after eight. Between datasets, the gap after one pass was two to four times as large for traffic and load as for SENSE and Portugal, with either model.

The two models differ most in how much they learn from a pass. After the first, the optimism of TimesFM~2.5 at the training origin was 13\% of the held-out loss for traffic, 19\% for load, 5\% in SENSE and 6\% in Portugal. For Chronos-Bolt Tiny it was 4, 3, 1 and 2\%. After eight passes, TimesFM~2.5 also carried a smaller share of its optimism over to midnight, 10 to 23\% against 22 to 41\%. Both differences widen its gap.

For TimesFM~2.5, too, a longer archive offered no protection. With a sixteenth of the days its gap was 3.8 points in SENSE and 5.4 in Portugal after one pass and 42.1 and 42.6 after eight, against 3.8, 4.7, 59.9 and 51.8 with a quarter. Nor did a sensible number of passes remove it. With a quarter of the days, the mean held-out loss over the two origins was lowest after two passes, where the gap was 8.2 points in SENSE (5.8 to 11.8) and 10.1 in Portugal (5.8 to 18.4).
""")
a.sub("%CAP:crossed", "On the same data, TimesFM~2.5 had a much larger gap than Chronos-Bolt Tiny.")
a.save()
