"""CLAIMS for the third review: the proposition and the audit. The library example is added by example.py."""
import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc
D = '/tmp/claude-1018/s/533246995823/scratchpad/draft/docs/'
c = Doc(D + 'CLAIMS.md.in')
c.sub('| **Closed form.** For ridge regression,', '''| **Proposition 1.** For ridge regression, the expected bias between two origins is a distance term plus a size term. Training at one origin leaves the squared distance between the two inputs, training at both cancels it exactly, and dividing the dates leaves it in each group. After training at one origin the distance term was 1.3 to 2.1 times the optimism at the training origin, the size term took back 32 to 54% of it, and their sum (80 to 98%) agreed with cross-fitting (76 to 100%). With every date trained at both origins the predicted bias was −0.1 to 1.4% and the measured one −5.4 to 3.1%. | §{sec:ridge}, Appendices {app:proof} and {app:ridgedata}, Table {tab:terms} | [Calculation](replication/practice/ridge_terms.py), [results](replication/practice/tables/ridge_terms_uci.csv), [tests](replication/practice/test_ridge_terms.py) |
| **One fit is enough for a ridge regression.** For ridge regression,''')
c.sub('None of 30 studies and 16 tutorials compares forecast origins', 'None of 30 studies and 16 tutorials (coded once by an AI agent, not yet checked by a person) compares forecast origins')
c.save()
