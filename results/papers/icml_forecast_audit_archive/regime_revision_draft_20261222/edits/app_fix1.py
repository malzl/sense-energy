import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc
B = '/tmp/claude-1018/s/533246995823/scratchpad/draft/'
d = Doc(B + 'app_regime.tex')
d.sub(r'''A sampled window ended between 16:30 on the previous day and 62 readings before the end of the target, so its history held between 289 and 336 readings.''',
      r'''The origin of a sampled window was one of the 48 half hours up to 16:30 on the previous day. Its history therefore held between 289 and 336 readings, and its loss covered the next 63.''')
d.sub(r'''left 0.3 and 0.4, and at $10^{-3}$, where its held-out losses did not suffer, 13.7 and 14.4.''', r'''left 0.3 and 0.4, and at $10^{-3}$ it left 13.7 and 14.4.''')
d.save()
k = Doc(B + 'app_audit.tex')
k.sub(r'''Fifteen studies and one tutorial compare lead times, but each lead time then has its own set of targets.''',
      r'''Fifteen studies and one tutorial compare errors across lead times, but none compares forecasts of the same target from different origins.''')
k.save()

# ------------------------------------------------------------ captions
c = Doc(B + 'captions.py')
c.sub(r'''Hiding the new readings changes little, so the loss comes from the shift and not from the new information.''',
      r'''Hiding the new readings changes little for the models trained from scratch, so there the loss comes from the shift. For Chronos-Bolt Tiny in SENSE it raises the share from 46 to 59\%.''')
c.sub(r'''$F$ is the reduction in mean scaled CRPS on later dates relative to the pretrained model, and $R$ is the optimism on training dates.''',
      r'''$D$ is the reduction in mean scaled CRPS on later dates relative to the pretrained model, and $R$ is the optimism on training dates.''')
c.sub(r'''The last column gives the median number of updates selected across 20 fits.''', r'''The last column gives the median number of steps selected across 20 fits.''')
c.sub(r'''after 16 epochs. When positions shift''', r'''after 16 passes. When positions shift''')
c.sub(r'''Each estimate averages three repetitions after 16 epochs, with a quarter''', r'''Each estimate averages three repetitions after 16 passes, with a quarter''')
c.sub(r'''These fits use a constant learning rate and up to 16 epochs, and those in Appendix~\ref{app:half} a declining rate over 1,000 updates.''',
      r'''These fits use a constant learning rate and up to 16 passes, and those in Appendix~\ref{app:half} a declining rate over 1,000 steps.''')
c.sub(r'''No fine-tuned model enters the prediction, which follows Chronos-Bolt Tiny closely and falls too fast for Chronos-2.",''',
      r'''No fine-tuned model enters the prediction. It follows Chronos-Bolt Tiny closely and falls too fast for Chronos-2 in three of the four cases, as in \textbf{b}, where it leaves 28\% at midnight against a measured 59\%.",''')
c.sub("'tab:domainbenefits':", r"""'tab:windows': r"\textbf{The eight datasets span updates between 75 minutes and one week after the early forecast.} The target period starts at the later origin. The first five datasets provide 336 observations for the early forecast and another 15 for the update, and the target contains 48. For daily data we added seven days to a history of 56 and forecast the same Monday to Sunday. The earlier targets form the five groups used for training, validation and held-out evaluation. No fit uses the later targets for training or validation.",
'tab:epochs': r"\textbf{The gap grows with training at one origin and stays small when each target alternates.} Medians over 24 combinations of model and dataset, in percentage points, of the in-sample gap after training at the earlier origin only and of the absolute gap under the alternating schedule. The alternating schedule is shown for all targets and for the halves first trained at the earlier and at the later origin. Opposite counts combinations in which the halves had gaps of opposite sign, and Differ those in which the 95\% interval for their difference excluded zero. Validation is the number of passes chosen for each schedule and fold.",
'tab:domainbenefits':""")
c.save()

# ------------------------------------------------------------ assembled supplement
e = Doc(B + 'edit_supp.py')
e.sub("m\\_in", "m\\_in", 0)
e.sub("Alternating the origin makes optimism equal at the two origins but does not reduce it. After 16 epochs,", "Alternating the origin brings optimism at the two origins close together but does not reduce it. After 16 passes,")
e.sub("The epoch was chosen by the mean validation loss at both origins. A forecaster who trains at one origin may validate only there. Choosing the epoch by the loss at the earlier origin changed 103",
      "The number of passes was chosen by the mean validation loss at both origins. A forecaster who trains at one origin may validate only there. Choosing it by the loss at the earlier origin changed 103")
e.sub('We chose retrospectively to focus on the results after 16 epochs. Table', 'We chose retrospectively to focus on the results after 16 passes. Table')
e.sub("""sys.path.insert(0, B)
import captions
""", r'''
# ------------------------------------------------------------- one word per thing, one symbol per quantity
sub('with the losses defined in Section~\\ref{sec:method}. For positive early losses,',
    'and write $e=L(16{:}30)$ and $m=L(00{:}00)$ for the mean losses at 16:30 and midnight, in-sample and held out. For positive early losses,')
sub('let $F(t)=L_0(t)-L_f(t)$ be the reduction from fine-tuning.', 'let $D(t)=L_0(t)-L_f(t)$ be the reduction from fine-tuning.')
sub('L_f(s)-L_f(t)=L_0(s)-L_0(t)-[F(s)-F(t)],', 'L_f(s)-L_f(t)=L_0(s)-L_0(t)-[D(s)-D(t)],')
sub('$F(s)$ & $F(t)$ & $F(s)-F(t)$', '$D(s)$ & $D(t)$ & $D(s)-D(t)$')
sub('let $h$ denote a trust or a customer', 'let $g$ denote a trust or a customer')
sub('weights $u_h$ and $v_b$ and applied the product $u_hv_b$', 'weights $u_g$ and $v_b$ and applied the product $u_gv_b$')
sub('The learning rate fell linearly from $10^{-5}$ to zero over 1,000 updates.', 'The learning rate fell linearly from $10^{-5}$ to zero over 1,000 steps.')
sub('so the number of updates it selected differed across methods. For Chronos-Bolt Tiny the selected checkpoints ranged from 100 to 1,000 updates. The median after training at 16:30 only was 300 updates in SENSE and 200 in Portugal, and after training at random origins it was 800 in both.',
    'so the number of steps it selected differed across methods. For Chronos-Bolt Tiny the selected checkpoints ranged from 100 to 1,000 steps, or 2 to 27 passes over the training targets. The median after training at 16:30 only was 300 steps in SENSE and 200 in Portugal, and after training at random origins it was 800 in both. The batches of Chronos-2 are eight times as large. Its medians of 100 and 200 steps after training at 16:30 make 22 and 36 passes (Table~\\ref{tab:c2gaps}).')
sub('linear reduction of the learning rate from $10^{-6}$ to zero over 1,000 updates.', 'linear reduction of the learning rate from $10^{-6}$ to zero over 1,000 steps.')
sub('Gap (points) & Updates\\\\', 'Gap (points) & Steps\\\\')
sub('We applied the 1,000-update procedure from Section', 'We applied the 1,000-step procedure from Section')
sub('It was still positive, at 3.3\\%, but the held-out benefit was six times as large.',
    'It was still positive, at 3.3\\%, but the held-out benefit was six times as large. The gap is much wider than the 3.0 points of the same model on the same series in Table~\\ref{tab:domainbenefits}, because these fits made more passes over fewer targets. Validation chose a median of 150 steps, about 20 passes over some 245 training targets.')
sub('the order of dates within each epoch. The data', 'the order of dates within each pass. The data')
sub('We trained each model for up to 16 epochs with batches of 128.', 'We trained each model for up to 16 passes with batches of 128.')
sub('but drew a new origin at every epoch, from 16:30 to 20:00', 'but drew a new origin at every pass, from 16:30 to 20:00')
sub('reduced it linearly toward zero over 16 epochs. Within each fold and rate profile, we chose the rate and epoch with the lowest mean validation CRPS over the two origins after 1, 2, 4, 8 or 16 epochs.',
    'reduced it linearly toward zero over 16 passes. Within each fold and rate profile, we chose the rate and the number of passes with the lowest mean validation CRPS over the two origins, from 1, 2, 4, 8 or 16 passes.')
sub('assigned at random and fixed across epochs. Each date entered the loss once per epoch under both. In each fold we chose one rate and one of the five positive epoch counts for both schedules, by the mean validation loss over the two schedules and the two origins, so both trained for the same number of updates.',
    'assigned at random and fixed across passes. Each date entered the loss once per pass under both. In each fold we chose one rate and one of the five numbers of passes for both schedules, by the mean validation loss over the two schedules and the two origins, so both trained for the same number of steps.')
sub('drawing a new origin within each group at every epoch reduced', 'drawing a new origin within each group at every pass reduced')
sub('It uses prolonged training: 16 epochs of Chronos-Bolt Tiny', 'It uses prolonged training: 16 passes of Chronos-Bolt Tiny')
sub('Each date entered training once per epoch. We scored the discrete distribution in Appendix~\\ref{app:score} after one, four and 16 epochs. We evaluated the later dates after 16 epochs.',
    'Each date entered training once per pass. We scored the discrete distribution in Appendix~\\ref{app:score} after one, four and 16 passes. We evaluated the later dates after 16 passes.')
sub('The reduction also appeared earlier in training. After four epochs, the excess fell', 'The reduction also appeared earlier in training. After four passes, the excess fell')
sub('Changing only one set of positions reduced the excess after 16 epochs but', 'Changing only one set of positions reduced the excess after 16 passes but')
sub('switched every target to the other origin at the next epoch. After any even number of epochs, each target', 'switched every target to the other origin at the next pass. After any even number of passes, each target')
sub('We selected the initial weights or the checkpoint at epoch 1, 2, 4, 8 or 16 with the lowest mean validation CRPS over both origins. Validation selected the initial weights for 33 of the 960 fits and the final epoch for 584.',
    'We selected the initial weights or the checkpoint after 1, 2, 4, 8 or 16 passes with the lowest mean validation CRPS over both origins. Validation selected the initial weights for 33 of the 960 fits and the last checkpoint for 584.')
sub('With a single origin it grows at every step. Under the alternating schedule it stays near one point or below, also when both schedules share one epoch in each fold (10.5 against 0.7 points).',
    'With a single origin it grows from each checkpoint to the next. Under the alternating schedule it stays near one point or below, also when both schedules share one number of passes in each fold (10.5 against 0.7 points).')
sub('After one epoch each target had been trained at one origin, and the halves had gaps of opposite sign in all 24 comparisons, as in Figure~\\ref{fig:exposure}a. After 16 epochs their signs differed in five,',
    'After one pass each target had been trained at one origin. Targets trained at the earlier origin then had a positive gap and those trained at the later origin a negative one in all 24 comparisons, as in Figure~\\ref{fig:exposure}a. After 16 passes the signs of the halves differed in five,')
sub('Epochs & Earlier only & All', 'Passes & Earlier only & All')

sys.path.insert(0, B)
import captions
''')
e.save()
