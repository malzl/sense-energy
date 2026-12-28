"""Guides for the version with the further default searches. Every replacement has to match exactly once."""
from pathlib import Path
S=Path("/tmp/claude-1018/s/533246995823/scratchpad"); D=S/"draft4"; B=S/"draft4.before_n"
def edit(path,*pairs):
    s=(B/path).read_text()
    for a,b in pairs:
        assert s.count(a)==1,(path,s.count(a),a[:90]); s=s.replace(a,b)
    (D/path).write_text(s)
edit("docs/STATUS.md.in",
("## ICML 2027 review draft of 23 December 2026","## ICML 2027 review draft of 25 December 2026"),
("The version before this revision (installed at 18:14 UTC on 23 December) is in `../icml_forecast_audit_archive/before_pivot_20261223/`.","The version before this revision (installed at 19:31 UTC on 23 December) is in `../icml_forecast_audit_archive/before_searches_20261225/`."),
("## Revision of 23 December, evening: models specialise to their training origin\n","""## Revision of 25 December: default searches with more networks and a second dataset

The library example rested on one network and one dataset. The user approved further searches on the processor. They ran from 23 December, 20:26 UTC, to 24 December, 21:23 UTC, with DLinear, NHITS and PatchTST on hourly load and on hourly traffic in Madrid (500 tasks, none failed). The predictions and a rule for the paper were written down before the first run (`replication/practice/PROTOCOL.md`, study N).

| Prediction, for each of the five new combinations | Outcome |
| --- | --- |
| Daily windows are chosen in at least eight of ten runs | Held in four of five. NHITS on traffic had seven. |
| At every hour of the same days, hourly windows have the lower loss for at least eight of ten choices | Held in all five, for all 50 choices |
| Hourly windows lower the held-out error at noon | Held on traffic (by 44 to 71%). Failed for DLinear and PatchTST on load. |
| The bias is positive with daily windows and less than half as large with hourly ones | Held for DLinear and PatchTST on load and for NHITS on traffic. Failed for DLinear and PatchTST on traffic, where the intervals include zero. |

**What follows for the paper.** The rule asked for the first, third and fourth prediction to hold in at least four of the five combinations. The third and fourth held in three. The paper therefore does not call the behaviour a pattern of the library. It says that the default search usually picks one training origin per day (56 of 60 runs), that its validation cannot show what this costs, and that the cost depends on the network and the data.

**A result against the earlier wording.** For NHITS on load, hourly windows were better at midnight too. In all five new combinations daily windows are better there, by a clear margin. A model that is used at midnight only is therefore well served by them. The paper says so in Section {sec:search} and Appendix {app:example}.

**Changed places.** Abstract, introduction, first contribution, Section {sec:search} (last paragraph), Section {sec:lost}, discussion, limitations, Appendix {app:example} with the new Table {tab:librarygrid} and Figure {fig:librarygrid}, and Tables {tab:plans} and {tab:unplanned} (now 32 predictions: 22 held, six held in part, four failed). To stay within eight pages, a few short sentences elsewhere in the main text were cut. All of them repeated other passages, except for the comparison of window spacing with a learning rate.

## Revision of 23 December, evening: models specialise to their training origin
"""),
("A default search chose one training origin per day in all ten runs, because it scores every configuration only where it was trained. Trained at every hour, the same configurations had an error at noon that was 38% lower.","A default search chose one training origin per day in 56 of 60 runs, because it scores every configuration only where it was trained. In four of six combinations of network and dataset, training at every hour lowered the error at noon by 38 to 71%."),
("| Call the library example an existence proof | In Section {sec:search} and in the limitations.","| Call the library example an existence proof | Done on 23 December, replaced on 25 December by the results of the further searches."),
("Of 28 predictions, 21 held, three held in part and four failed.","Of 28 predictions, 21 held, three held in part and four failed (32 since 25 December)."),
("- **More default searches.** The library example has one network and one dataset. Searches with other networks and other hourly data would show whether it is a pattern. This needs processor time, which the user has paused.\n","- **Longer training with hourly windows.** With the number of steps from the search, a network passes over hourly windows about 24 times less often than over daily ones. Whether longer training would close the difference at midnight has not been tested.\n"))
c=(B/"docs/CLAIMS.md.in").read_text().split("\n"); i=next(k for k,x in enumerate(c) if x.startswith("| **What this choice costs.**"))
c.insert(i+1,"| **Other networks and data.** With DLinear and PatchTST on load and all three networks on Madrid traffic, the default search chose daily windows in 46 of 50 further runs (56 of 60 in all). At every hour of the validation days, hourly windows were better for all 50 choices, at midnight alone daily ones for all 50. Hourly windows lowered the held-out error at noon by 44 to 71% on traffic and not clearly for DLinear and PatchTST on load. The bias with daily windows was clear in three of the five. At midnight, daily windows had the lower held-out error in all five. (*planned*: daily windows in at least eight of ten runs, held in four of five. Hourly windows win at every hour, held. Lower error at noon, held in three. Bias, held in three. By the rule fixed in advance, this is not called a pattern. No prediction for midnight.) | §{sec:search}, §{sec:lost}, Appendix {app:example}, Table {tab:librarygrid}, Figure {fig:librarygrid} | [Estimates](replication/practice/tables/library_grid.csv), [outcomes](replication/practice/tables/library_grid_predictions.csv), [one search left out](replication/practice/tables/library_grid_omitted.csv), [queue](replication/practice/library_queue.py), [report](replication/practice/library_report.py) |")
s="\n".join(c)
for a,b in (("Terms follow the paper of 23 December 2026.","Terms follow the paper of 25 December 2026."),(" How often the search would pick daily windows was left open.) An existence proof with one network and one dataset."," How often the search would pick daily windows was left open.) Other networks and data are covered two rows below."),
            ("Read from the source code, and run only for NHITS.","Read from the source code, and run for three networks.")):
    assert s.count(a)==1,a; s=s.replace(a,b)
(D/"docs/CLAIMS.md.in").write_text(s)
edit("docs/README.md.in",
("- the default search of a forecasting library, which chose a single training origin per day, and the cost of that choice,","- the default search of a forecasting library for three networks on two datasets, which chose a single training origin per day in 56 of 60 runs, and what that choice costs,"),
("| Figure {fig:library}, Table {tab:example} | Default search of an unmodified library,","| Figures {fig:library} and {fig:librarygrid}, Tables {tab:example} and {tab:librarygrid} | Default search of an unmodified library,"))
edit("docs/practice_README.md.in",
("figures {fig:library}, {fig:specialise}","figures {fig:library}, {fig:librarygrid}, {fig:specialise}"),
("| `library.csv`, `library_searches.csv`, `library_validation.csv` |\n","| `library.csv`, `library_searches.csv`, `library_validation.csv` |\n| Figure {fig:librarygrid}, Table {tab:librarygrid} | `library_example.py` with `--network` and `--data`, `library_queue.py`, `library_report.py` | `library_grid.csv`, `library_grid_searches.csv`, `library_grid_validation.csv`, `library_grid_predictions.csv`, `library_grid_omitted.csv` |\n"),
("The example reads the load file of the confirmation.","The example reads the load and traffic files of the confirmation."),
("nice python -B library_report.py\n","export OMP_NUM_THREADS=1\nnice nf/bin/python -B library_queue.py quick --workers 4     # DLinear on both datasets and NHITS on traffic, 3.5 hours\nnice nf/bin/python -B library_queue.py slow --workers 4      # PatchTST on both datasets, 21.5 hours\nnice python -B library_report.py\n"))
p=S/"nf/grid/edit_paper.py"; x=p.read_text(); k='''(r"""    says(MAIN, rf"its bias was {x.value'''
if "the loss of benefit was clear in ten" not in x:
    assert x.count(k)==1
    p.write_text(x.replace(k,'''(', "the loss of benefit was clear in ten of 24 cases, not in all",',','),\n'''+k))
