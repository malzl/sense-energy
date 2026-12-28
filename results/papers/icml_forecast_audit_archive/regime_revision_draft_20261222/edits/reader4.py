"""Corrections after the outside read, part 4: appendix sources."""
import sys
sys.path.insert(0, "/tmp/claude-1018/s/533246995823/scratchpad/rev")
from doc import Doc
D = "/tmp/claude-1018/s/533246995823/scratchpad/draft/"
r = Doc(D + "app_regime.tex")
r.para("Two predictions had been planned.",
  r"We had predicted that 16 times as many dates would change the gap by less than a factor of two for up to four passes. After one pass, the larger archive instead had about twice the gap, with 0.9 against 0.4 points in SENSE and 1.3 against 0.6 in Portugal, and in SENSE also after two, with 1.6 against 0.7. The intervals for the differences included zero. At the same number of passes, more dates also mean more steps, and with them the model specialises more in the 16:30 forecast. As predicted, the gap fell with the number of dates when the number of steps was fixed. Between 100 and 180 steps make one pass over all days, four over a quarter and 16 over a sixteenth, and the gap was then 0.9, 2.3 and 7.5 points in SENSE and 1.3, 2.3 and 7.8 in Portugal.")
r.sub("The planned hypotheses held in both datasets. After training at 16:30, the gap was 1.4 points",
      "We had predicted a positive gap after training at 16:30, a negative one after training at midnight, both with intervals that exclude zero, and less than one point with random origins or sampled windows. This held in both datasets. After training at 16:30, the gap was 1.4 points")
r.sub(r"The planned hypothesis held in both datasets (Table~\ref{tab:trees}). With the number of trees chosen by validation, the gap after training at 16:30 was 22.4 points in SENSE and 23.9 in Portugal,",
      r"We had predicted a positive gap for the larger model, with an interval above zero, and found it in both datasets (Table~\ref{tab:trees}). After training at 16:30 it was 22.4 points in SENSE and 23.9 in Portugal,")
r.sub("Boosted trees of validated size favour the origin they were trained at by 12 to 24 points.", "Larger boosted trees favour the origin they were trained at by 12 to 24 points.")
r.save()
c = Doc(D + "app_confirm.tex")
c.sub("The plan with its time stamp and all later notes is in the replication package.",
      "The plan with its time stamp and all later notes is in the replication package.\n\n"
      "The three primary hypotheses concern the gap after eight passes in both datasets. It should be positive after training at 16:00 and negative after training at midnight, both with intervals that exclude zero, and with random origins less than half as large as after training at 16:00. The secondary hypotheses were that the gap grows between the first and the eighth pass, that the in-sample error dips most at 16:00 after training there but not with random origins, and that optimism is higher one whole patch before the training origin than four hours to either side of that point.")
c.sub("The in-sample backtest therefore suggested that waiting raises CRPS by 127\\%.", "The in-sample backtest therefore suggested that waiting raises CRPS by 127\\%.")
c.sub("training at 16:00 did real harm to the update, which was 17\\% worse", "training at 16:00 harmed the update, which was 17\\% worse")
c.sub("The in-sample backtest put this loss at 65\\%.", r"The in-sample backtest put this loss at 65\%. Relative to the held-out loss at 16:00, which does not shrink with training, the two gaps would be 26 points for traffic and 60 for load (Appendix~\ref{app:gap}).")
c.sub("It peaks at the origin used in training and is nearly level across the range of random origins.",
      "It peaks at the origin used in training. With random origins it is nearly level for traffic and falls by about 30\\% from 16:00 to midnight for load.")
c.save()
g = Doc(D + "app_ridge.tex")
a = g.s.index("Chronos-Bolt Tiny also reads patches of 16 values without overlap but showed no clear recovery"); b = g.s.index("\n", a)
g.s = g.s[:a] + r"Chronos-Bolt Tiny also reads patches of 16 values without overlap and recovered less. Its share rose from 45\% at 12 readings to 59\% at 16 in SENSE and from 44\% to 51\% in Portugal." + g.s[b:]
g.save()
k = Doc(D + "app_checks.tex")
k.sub("For Chronos-Bolt Tiny the mean absolute error over the other 16 origins was 3 to 5 percentage points in three of the four cases and 13 after training at midnight in SENSE, with correlations of",
      "For Chronos-Bolt Tiny it missed the share at the other 16 origins by 3 to 5 percentage points on average in three of the four cases and by 13 after training at midnight in SENSE, with correlations of")
k.sub("For Chronos-2 the prediction falls too fast in three of the four cases, with errors of 5 to 22 points and correlations of",
      "For Chronos-2 it falls too fast in three of the four cases and misses the share by 5 to 22 points on average, with correlations of")
k.save()
u = Doc(D + "app_audit.tex")
u.sub("It shows that the comparison is rarely reported. ", "")
a = u.s.index("These readings show what the libraries allow."); b = u.s.index("\n", a)
print("AUDIT TAIL:", u.s[a:b][:400])
u.sub("These readings show what the libraries allow. They do not show how often forecasters do it.", "How often forecasters use these options is unknown.")
u.save()
p = Doc(D + "captions.py")
p.sub("Alternating between origins improved the update and left the early forecast almost unchanged.}", "Alternating between origins improved the update and hardly changed the early forecast.}")
p.save()
e = Doc(D + "edit_supp.py")
e.sub("Which forecast a backtest favours depends only on the sign of its difference of losses.",
      "Which forecast a backtest favours depends only on the sign of its difference of losses.\n\n"
      "The gap also widens when the in-sample loss in the denominator becomes small. Dividing the difference in optimism by the held-out loss, $100\\,[R(16{:}30)-R(00{:}00)]/e_{\\mathrm{out}}$, avoids this. On the eight datasets of Section~\\ref{sec:domains} it is positive in all 24 cases as well, with a median of 9.3 points against 9.0. The most extreme gaps would be smaller on this scale, 26 and 60 points in place of 47 and 146 in the planned test and 15 and 16 in place of 22 and 24 for the larger boosted trees.")
e.save()
print("applied")
