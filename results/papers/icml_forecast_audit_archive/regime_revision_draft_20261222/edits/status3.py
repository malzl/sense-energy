"""STATUS and CLAIMS for the third review. ROW holds the outcome of the library example, written once the runs are in."""
import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc
D = '/tmp/claude-1018/s/533246995823/scratchpad/draft/docs/'
ROW = open('/tmp/claude-1018/s/533246995823/scratchpad/rev/example_row.txt').read().strip()
s = Doc(D + 'STATUS.md.in')
s.sub('## Revision of 23 December, after the second review\n', '''## Revision of 23 December, after the third review

The third review saw no need for further experiments on the central claim and named three improvements, the last one optional.

| Request | What was done | What it shows |
| --- | --- | --- |
| State the ridge result as a proposition | Proposition 1 (Section {sec:ridge}), proof in Appendix {app:proof}, both terms for every ridge fit in Table {tab:terms}, code in `replication/practice/ridge_terms.py` | The identity in the review is right for training at one origin and at both. The paper states it for any mix of training origins, so one line also covers dates divided between two origins, where each date keeps its own distance term. One expectation of the review does not hold in these fits: the size term does not vanish for a shifted window. It takes back 32 to 54% of the distance term, because the daily cycle moves against the window and inputs that the model was not fitted to are longer in its own norm. The sum of the two terms still agrees with cross-fitting (80 to 98% of the optimism at 16:30 predicted, 76 to 100% measured). |
| Have a person verify the audit | [Check sheet](audit_check/audit_check.pdf) of 11 pages with 50 claims, each beside its link and source lines. Answers can also be typed into [a table](audit_check/audit_check.csv). | **Open, because it needs a person.** A second AI agent that did not know the codes read the four studies again. Two train on one row per day. The other two (Aliullah, Marchesi et al.) give a spacing without saying that it holds for the training windows. The introduction now speaks of two studies and possibly two more. The 15 library rows and the count of 30 of 36 models were compared with the stored sources once more and hold. |
| Optional: one worked example in an unmodified library | NeuralForecast 3.4.1 on hourly load in eight zones, default search of its NHITS network with ten seeds (Appendix {app:example}, Table {tab:example}), planned in `replication/practice/PROTOCOL.md`, part H | ''' + ROW + ''' |

**Corrected on the way.** Of the four load zones that the last version called the same series, only three are equal up to scale. The fourth follows them closely (correlation 0.9995). The wording is corrected and no estimate changes, because the split sets all four aside.

## Revision of 23 December, after the second review
''')
s.save()
