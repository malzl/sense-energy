import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc
D = '/tmp/claude-1018/s/533246995823/scratchpad/draft/docs/'
c = Doc(D + 'CLAIMS.md.in')
c.sub('One reading removes about a fifth, and roughly half is left 15 readings away.', 'One reading removes about a fifth, and 40 to 83% is left at the other end of the evening.')
c.sub('with fixed positions, models trained from scratch kept more than 90% at midnight, and Chronos-Bolt Tiny 60% and 76%.', 'with fixed positions, models trained from scratch (which never used the new readings) kept more than 90% at midnight, and Chronos-Bolt Tiny 60% and 76%.')
c.sub('and archive size made no clear difference at any number of passes. At a fixed number of updates it fell with more dates (B2 held).', 'and the intervals for the difference between archive sizes included zero at every number of passes. At a fixed number of optimiser steps it fell with more dates (B2 held).')
c.sub('In-sample errors dip at the training origin by 2.0 to 2.9%, and by at most 1.1% at any other origin.', 'In-sample errors dip at the training origin by 2.3 to 3.4% of the in-sample loss, and by at most 1.3% at any other origin. About a third of the dip is skill and remains on held-out dates.')
c.sub('after 1, 2, 4, 8 and 16 epochs. | §{sec:passes}', 'after 1, 2, 4, 8 and 16 passes. | §{sec:passes}')
c.sub('It equalises optimism and does not lower it.', 'It brings optimism at the two origins close together and does not lower it (9.6% of the held-out loss with one origin, 10.2% when alternating).')
c.sub('None of 30 studies and 16 tutorials compares forecast origins on training dates.', 'None of 30 studies and 16 tutorials compares forecast origins for the same target, on training dates or on later ones, so the sample cannot show how common the mistake is.')
c.save()
s = Doc(D + 'STATUS.md.in')
s.sub('**Cut.** The figure on growth and later dates', '''**An outside read.** A separate AI agent that had not worked on the draft read it as a first-time reader and listed 30 points. All were checked against the data or the code and worked in. The ones that changed a statement:
- Equation {eq:gradient} is now called an approximation. It gives the direction of the bias and mostly its decline across origins, not its size.
- Training at both origins shrinks the bias but need not remove it, because the two forecasts still differ in their own gradient terms. "Makes the comparison fair" became "nearly fair".
- Window sampling does not remove the bias in comparisons of context length: 0.8 and 0.7 points were left at the default budget.
- The share of optimism left at the far end of the evening is 40 to 83%, not "about half".
- The held-out benefits in Section {sec:transfer} now carry their intervals. In Portugal the interval includes zero, so the gap is better established than the benefit.
- Validation at both origins would have stopped the passes after two to eight, with 1.6 to 4.5 points of bias left. Validation at 16:30 would not have stopped them.
- The audit found no study that compares forecast origins at all, so it cannot show how common the mistake is. Two search strings were added after the first titles had been seen, and the text now says so.
- The dip is measured against the in-sample loss, which a forecaster has, and not against the held-out loss. It is 2.3 to 3.4% instead of 2.0 to 2.9%.
- Passes over a target are called passes and optimiser steps are called steps throughout, and each symbol has one meaning.

**Cut.** The figure on growth and later dates''')
s.sub('No published case. Four libraries can space', 'No published case, and no study that compares forecast origins for the same target at all. Four libraries can space')
s.save()
