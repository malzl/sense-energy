"""Build the revised supplement from the installed one plus the new sections."""
import os, sys
B = '/tmp/claude-1018/s/533246995823/scratchpad/draft/'
P = '/home/malzn/sense-energy/results/papers/icml_forecast_audit_archive/before_regime_revision_20261222/'
s = open(P + 'supplements.tex').read()


def sub(old, new, n=1):
    global s
    assert s.count(old) == n, (s.count(old), old[:100])
    s = s.replace(old, new)


def part(name):
    p = B + name
    return open(p).read().rstrip() + '\n' if os.path.exists(p) else f'%MISSING {name}\n'


# ------------------------------------------------------------- main experiment
sub(r'''\section{Optimism and forecast origin}
\label{app:half}

Equation~\ref{eq:offdiag} gives the absolute difference between the in-sample and held-out benefits.''',
part('app_ridge.tex') + r'''
\section{The main experiment on electricity}
\label{app:half}

\subsection{The gap in percentage points and the benefit of retraining}
\label{app:gap}

Equation~\eqref{eq:offdiag} gives the absolute difference between the in-sample and held-out benefits.''')
sub(r'''Table~\ref{tab:gains} gives both differences for each model and dataset.

\subsection{Training methods and validation}''', r'''Table~\ref{tab:gains} gives both differences for each model and dataset.

A backtest of the existing model leaves out what a model trained for midnight would gain. Let $m^\star$ be the loss at midnight of a model fine-tuned at midnight on the same dates. The reduction from the early forecast to this retrained forecast has two parts,
\begin{equation}
 \underbrace{100(1-m^\star/e)}_{\text{total reduction}}=
 \underbrace{100(1-m/e)}_{\text{update}}+
 \underbrace{100(m-m^\star)/e}_{\text{retraining}} .
 \label{eq:retrain}
\end{equation}
Table~\ref{tab:policy} gives the total for each training method, and its column for training at 16:30 only gives the update alone.

''' + part('tab_policy.tex') + r'''
\subsection{Training methods and validation}''')
sub(r'''The effect was larger under prolonged training (Appendix~\ref{app:four}).''',
r'''In the percentages of Table~\ref{tab:full}, fixed positions reduced the gap from 4.8 to 3.9 points in SENSE and from 6.5 to 2.8 in Portugal. Table~\ref{tab:layout} gives the corresponding shares for longer training at the same learning rate, and Appendix~\ref{app:four} for a rate ten times higher.''')

# ------------------------------------------------------------- site choice
a = s.index(r'In SENSE, in-sample losses led us to choose midnight at 21 sites')
b = s.index(r'\subsection{Hourly temperature forecasts}')
s = s[:a].rstrip() + r''' The intervals below keep these choices fixed and resample organisations and 14-day periods of the later dates.

In SENSE, in-sample losses led us to choose midnight at 21 sites, of which 16 improved, and held-out losses at 45 sites, of which 34 improved. Relative to keeping the 16:30 forecast everywhere, the two rules reduced CRPS on later dates by 1.8\% (0.9 to 3.5) and 3.2\% (1.8 to 5.3). The difference of 1.4 points excluded zero (0.2 to 2.9). Updating at every site also reduced CRPS by 3.2\% (1.7 to 4.9), so choosing sites by held-out losses was no better than updating everywhere (difference 0.0 points, $-0.8$ to 0.9).

In Portugal, in-sample losses led us to choose midnight for 14 customers, of whom 12 improved, and held-out losses for 30 customers, of whom 21 improved. The reductions were 1.4\% (0.4 to 3.3) and 1.8\% (0.6 to 3.6), compared with 1.2\% ($-0.3$ to 3.2) when every customer received the update. The intervals for all three differences included zero, so these data do not show which rule is best.

''' + s[b:]

# the floats of the previous section no longer need a page of their own
sub('\\clearpage\n\\section{Forecast updates across eight datasets}', '\\section{Forecast updates across eight datasets}')

# ------------------------------------------------------------- cross-model comparison
a = s.index(r'The bias follows the training origin for every configuration. After training at 16:30 only, all 28')
b = s.index(r'Optimism and accuracy do not carry over to midnight together.')
s = s[:a] + r'''The two learning-rate schedules of a model share its data, folds and weights, so we average them and count each combination of model and dataset once. For the five pretrained configurations this gives ten combinations. After training at 16:30 only, the gap was positive in all ten, between 1.7 and 7.1 points with a median of 4.3. After training at midnight only, it was negative in all ten, between $-5.3$ and $-1.3$ with a median of $-3.2$. With sampled windows it lay between $-0.2$ and 0.8. For both single origins, the conditional interval excluded zero in every row of Table~\ref{tab:crossmodels}, without adjustment for multiple comparisons. The in-sample and held-out backtests favoured different forecasts for both Chronos-Bolt sizes on both datasets and for full fine-tuning of Chronos-2 in Portugal.

The models trained from scratch are a separate case. Their gaps were larger, 12.7 and 14.0 points for the linear model and 21.8 and 27.7 for the PatchTST variant, but the update from these models is no realistic option. Training at 16:30 with the loss on the target day gives no supervision for the first 15 leads, which the update needs, and updating raised their CRPS by 70 to 130\%.

''' + s[b:]
sub(r'''For TinyTimeMixer and the two models trained from scratch, the update was less accurate than the 16:30 forecast on later dates. Training at 16:30 with the loss on the target day gives no supervision for the first 15 leads, which the update needs. Adding those leads''',
r'''For TinyTimeMixer, too, the update was less accurate than the 16:30 forecast on later dates. Adding the first 15 leads''')
sub(r'''and none of the 28 intervals for their difference excluded zero.
''', r'''and none of the 28 intervals for their difference excluded zero. Over the ten combinations of pretrained model and dataset, the median gap was 5.2 points for dates trained at 16:30, $-3.8$ for dates trained at midnight and 0.6 for all dates.
''')

# ------------------------------------------------------------- positions under prolonged training
sub(r'''We chose retrospectively to focus on the results after 16 epochs.
''', r'''We chose retrospectively to focus on the results after 16 passes. Table~\ref{tab:layout} gives a comparable experiment at the main learning rate.
''')
sub(r'''In SENSE, optimism at the training origin fell by 0.201 units while optimism at the other origins rose by 1.283.''',
r'''Fixed positions did this by raising optimism elsewhere, as expected if they make the inputs at other origins more like the one used in training. In SENSE, optimism at the training origin fell by 0.201 units while optimism at the other origins rose by 1.283.''')

# ------------------------------------------------------------- eight datasets
sub(r'''\paragraph{Training duration and order of origins.}
''', r'''\paragraph{Validation at the training origin only.}
The number of passes was chosen by the mean validation loss at both origins. A forecaster who trains at one origin may validate only there. Choosing it by the loss at the earlier origin changed 103 of the 480 fits trained there. All 24 gaps stayed positive with intervals above zero, between 1.1 and 20.4 points, and the median rose from 9.0 to 10.0. The alternating schedule kept a median absolute gap of 0.9.

\paragraph{Level of in-sample errors.}
Alternating the origin brings optimism at the two origins close together but does not reduce it. After 16 passes, mean optimism over the two origins was 9.6\% of the held-out loss after training at the earlier origin only and 10.2\% when the origin alternated (medians over 24 combinations).

\paragraph{Training duration and order of origins.}
''')
sub(r'''The in-sample benefit had the wrong sign in 14 comparisons and the held-out benefit in seven.''',
r'''The in-sample benefit had the wrong sign in 14 comparisons and the held-out benefit in seven. The median hides some large errors. For traffic speeds, the held-out backtests suggested that updating raises CRPS by 0.6 to 2.1\%, although it later reduced it by 6.9 to 10.3\%, and for COVID-19 cases they were 10 to 12 points too low. Dates held out of the fit still belong to the earlier period, so they cannot show changes over time.''')

sub(r"""We used AdamW with no weight decay. Chronos-Bolt Tiny used its masked quantile loss.""",
r"""We trained all weights with AdamW, batches of 128 targets, a constant learning rate of $10^{-5}$ and no weight decay. Chronos-Bolt Tiny used its masked quantile loss.""")
# ------------------------------------------------------------- new sections
sub(r'''\section{Comparison across models}
\label{app:crossmodels}
''', part('app_regime.tex') + '\n' + part('app_confirm.tex') + r'''
\section{Comparison across models}
\label{app:crossmodels}
''')
s = s.rstrip() + '\n\n' + part('app_context.tex') + '\n' + part('app_checks.tex') + '\n' + part('app_audit.tex')

# ------------------------------------------------------------- table rows from the aggregates
sys.path.insert(0, '/home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/practice')
import re
import tables as T
s = s.replace('%POSITIONS', '%ROWS:positions').replace('%KINKS', '%ROWS:kinks')
for name in re.findall(r'%ROWS:(\w+)', s):
    try:
        s = s.replace(f'%ROWS:{name}\n', T.TABLES[name]() + '\n')
    except (FileNotFoundError, KeyError) as e:
        print('no rows yet for', name, type(e).__name__, str(e)[:80])

# ------------------------------------------------------------- one word per thing, one symbol per quantity
sub('with the losses defined in Section~\\ref{sec:method}. For positive early losses,',
    'and write $e=L(16{:}30)$ and $m=L(00{:}00)$ for the mean losses at 16:30 and midnight, in-sample and held out. For positive early losses,')
sub('Equation~\\eqref{eq:offdiag} gives the absolute difference between the in-sample and held-out benefits. The percentage benefits also have different denominators.',
    'Equation~\\eqref{eq:offdiag} compares absolute benefits, in units of the loss. Percentage benefits also have different denominators.')
sub('Each training date contributed the mean of three in-sample losses', 'Figure~\\ref{fig:decision} compares the backtests at every half-hourly update for both models and datasets, and Table~\\ref{tab:distance} shows how optimism falls with the distance from the training origin. Each training date contributed the mean of three in-sample losses')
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
    'It was still positive, at 3.3\\%, but the held-out benefit was six times as large. The gap is much wider than the 3.0 points of the same model on the same targets in Table~\\ref{tab:domainbenefits}. There, batches of 128 allowed at most 32 steps in 16 passes. Here validation chose a median of 150 steps with batches of 32, about 20 passes over 245 training targets.')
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
    'With a single origin it grows from each checkpoint to the next. Under the alternating schedule it stays near one point or below, also when both schedules share one number of passes in each fold (10.5 against 0.7 points). Alternation makes the optimism of the two origins more equal without lowering it. After 16 passes, it was 10.2\\% of the held-out loss when the origin alternated and 9.6\\% when it did not, averaged over the two origins and the 24 combinations.')
sub('After one epoch each target had been trained at one origin, and the halves had gaps of opposite sign in all 24 comparisons, as in Figure~\\ref{fig:exposure}a. After 16 epochs their signs differed in five,',
    'After one pass each target had been trained at one origin. Targets trained at the earlier origin then had a positive gap and those trained at the later origin a negative one in all 24 comparisons, as in Figure~\\ref{fig:exposure}a. After 16 passes the signs of the halves differed in five,')
sub('Epochs & Earlier only & All', 'Passes & Earlier only & All')

# corrections after the outside read of 23 December
sub('Which forecast a backtest favours depends only on the sign of its difference of losses.',
    'Which forecast a backtest favours depends only on the sign of its difference of losses.\n\nThe gap also widens when the in-sample loss in the denominator becomes small. Dividing the difference in optimism by the held-out loss, $100\\,[R(16{:}30)-R(00{:}00)]/e_{\\mathrm{out}}$, avoids this. On the eight datasets of Section~\\ref{sec:domains} it is positive in all 24 cases as well, with a median of 9.3 points against 9.0. The most extreme gaps would be smaller on this scale, 26 and 60 points in place of 47 and 146 in the planned test and 15 and 16 in place of 22 and 24 for the larger boosted trees.')
sub('The same calendar date may occur in different series.',
    'The same calendar date may occur in different series, so in the main experiment another series can train on a day that is held out. The experiments in Appendices~\\ref{app:regime} and~\\ref{app:confirm} exclude this.')
sub('so this method changes the origin, the history and the exposure to the target together.',
    'so this method changes the origin, the history and the exposure to the target together. The latest origin that leaves 63 readings is 16:30 on the day before the target, so no sampled window predicts a target day from a later origin. In a record without gaps, as in Appendix~\\ref{app:default}, sampled windows start at every half hour. Here they are spread over the whole record, and each target is trained rarely. Optimism at 16:30 and midnight was 0.07 and 0.02 units for Chronos-Bolt Tiny in SENSE and 0.08 and 0.02 in Portugal, and 0.10 and 0.05 and 0.14 and 0.08 for Chronos-2. This is at most 14\\% of the values after training at 16:30 only (Table~\\ref{tab:gains}).')
sub('0.100 points in SENSE', '0.100 units in SENSE')
sub('Its median absolute error was 1.8 percentage points against 9.8, and it was closer in 20 of 24 comparisons.',
    'It missed it by 1.8 percentage points in the median, against 9.8, and was closer in 20 of 24 comparisons.')
sub('\\subsection{In-sample gaps}', '\\subsection{In-sample gaps}\n\\label{app:domaingaps}')
sub('and the last checkpoint for 584.', 'and the last checkpoint for 584, 222 of which had trained at the earlier origin only.')

sys.path.insert(0, B)
import captions
s = captions.apply(s)
open(B + 'paper/supplements.tex', 'w').write(s)
print('written', len(s), [l for l in s.splitlines() if l.startswith('%MISSING')])
