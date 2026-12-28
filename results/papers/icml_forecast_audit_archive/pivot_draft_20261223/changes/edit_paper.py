"""Carry the results of study N into the draft. Every replacement has to match exactly once."""
from pathlib import Path
import shutil
S=Path("/tmp/claude-1018/s/533246995823/scratchpad"); D=S/"draft4"; B=S/"draft4.before_n"; R=Path("/home/malzn/sense-energy")
def edit(path,*pairs):
    s=(B/path).read_text()
    for a,b in pairs:
        assert s.count(a)==1,(path,s.count(a),a[:90]); s=s.replace(a,b)
    (D/path).write_text(s)
p=R/"code/scripts/icml_comparison/practice/PROTOCOL.md"; s=p.read_text(); a="without search 2, 1 or another\n    single search of PatchTST on traffic the interval of the bias would lie above zero."
if a in s: p.write_text(s.replace(a,"without search 3 of\n    PatchTST on traffic the interval of the bias would lie above zero (15.2%, 4.7 to 27.3)."))
for f in ("library_grid","library_grid_searches","library_grid_validation","library_grid_predictions","library_grid_omitted"):
    shutil.copy(R/f"results/experiments/icml_comparison/practice/tables/{f}.csv",D/"replication/practice/tables")

edit("paper/main.tex",
(r"The default search of one library chose a single origin per day in all ten runs, because it validates each configuration only where it was trained. The chosen models gained nothing from waiting until noon, although training at every hour lowered the held-out error at noon by 38\%.",
 r"The default search of one library chose a single origin per day in 56 of 60 runs, because it validates each configuration only where it was trained. In four of six combinations of network and dataset, training at every hour instead lowered the held-out error at noon by 38 to 71\%."),
("for the ten configurations that the search chose (bars are medians).","for the ten configurations that the search chose for the NHITS network on hourly load (bars are medians)."),
(r"At every hour of the same validation days, they were 26 to 48\% better (Figure~\ref{fig:library}b).",
 r"At every hour of the same validation days, they were 26 to 48\% better (Figure~\ref{fig:library}b). With two more networks and a second dataset, the search again chose daily windows in 46 of 50 runs, though not always at a cost (Section~\ref{sec:search})."),
(r"The example is one case of a general pattern. Forecasters \emph{specialise}",r"The effect is not limited to this library. Forecasters \emph{specialise}"),
(r"It validates every configuration only where it was trained (Section~\ref{sec:search}).",r"It validates every configuration only where it was trained. Its usual choice cost accuracy at noon in four of six cases (Section~\ref{sec:search})."),
(" The search thus finds a configuration that is good at midnight and gives no sign that no other hour was examined.",""),
("The example proves that default settings can produce a specialised model without any warning. It rests on one dataset and one architecture, and we have not measured how often the search chooses daily windows elsewhere.",
 r"""Other networks and data led to the same choice, but not always to the same cost (Appendix Table~\ref{tab:librarygrid}). We repeated all steps with a linear model, DLinear \citep{dlinear}, with a transformer, PatchTST \citep{patchtst}, and with hourly traffic in Madrid. In these five cases the search chose daily windows in 46 of 50 runs, and at every hour hourly windows again had the lower loss for every choice. They lowered the held-out error at noon by 44 to 71\% on traffic, but not clearly for DLinear and PatchTST on load. At midnight, daily windows had the lower error in all five, which suits a model that is used only then. Default settings can thus produce a specialised model without any warning. Whether this does harm depends on the network, the data and the hours of use."""),
(r"The network in Section~\ref{sec:search} started from random weights, and its bias was 47.9\% with daily windows against 3.0\% with hourly ones.",
 r"The networks in Section~\ref{sec:search} started from random weights. Their bias with daily windows ranged from 2.5 to 47.9\% and was clear in four of the six combinations, but not for DLinear and PatchTST on traffic. With hourly windows it lay between $-2.4$ and 3.0\%."),
("but the default search of one of them undoes this protection","but the default search of one of them undid this protection in 56 of 60 runs"),
("The search example is an existence proof on one dataset with one architecture.","The default searches cover one library, three networks and two datasets, and daily windows did not cost accuracy at noon in all of them."),
(r"The median absolute bias fell from 9.3 to 1.2\% (Figure~\ref{fig:updates}, bottom).",r"The median absolute bias fell from 9.3 to 1.2\% (Figure~\ref{fig:updates})."),
("A model that is used at a single origin can be trained there, provided that nobody later judges other origins by it.","A model that is used at a single origin can be trained there, if nobody later judges other origins by it."),
("The size of both effects depends on the model, the data and the training budget, and the loss of benefit was clear in ten of 24 cases, not in all.","The size of both effects depends on the model, the data and the training budget."),
("Studies should report the spacing of their training windows and the time of day at which they start, as they report a learning rate.","Studies should report the spacing of their training windows and the time of day at which they start."),
("{C. A default search on hourly load}","{C. Default searches on hourly data}"))

m=D/"paper/main.tex"; x=m.read_text()  # Figure 3 goes to the top of the page after Section 4
i=x.index("\\begin{figure*}[t]\n\\centering\n\\fig{updates}"); j=x.index("\\end{figure*}\n",i)+len("\\end{figure*}\n"); fig=x[i:j]; x=x[:i]+x[j:].lstrip("\n")
k="The reason lies in the validation."; assert x.count(k)==1
m.write_text(x.replace(k,fig+"\n"+k))
grid=r"""
\paragraph{Other networks and data.}
To see how far this example carries, we repeated the searches, the validation and the cross-fits with a linear model, DLinear \citep{dlinear}, and a transformer, PatchTST \citep{patchtst}, and with the hourly traffic of Appendix~\ref{app:confirm}. This gives five further combinations of network and dataset, with ten searches each and the same settings. PatchTST was cross-fitted for the first five searches only, because a single fit can take hours. We had fixed four predictions for each combination (Table~\ref{tab:plans}). We had also decided to call the behaviour a pattern of this library only if the choice of daily windows, the lower error at noon with hourly ones and the bias each held in at least four of the five. The first did, but the other two held in three. Each of the five combinations misses one of the three (Table~\ref{tab:librarygrid} and Figure~\ref{fig:librarygrid}).

The choice was the most regular part. Daily windows were chosen in nine or ten of ten runs in four combinations and in seven for NHITS on traffic, one short of the eight that we had predicted. A random pick among the ten configurations would reach eight with a probability of 4 to 7\%. When the chosen configurations were fitted with both spacings and scored at every hour of the validation days, hourly windows had the lower loss for all 50, by 9 to 84\%. Scored at midnight alone, daily windows had the lower loss for all 50.

The cost at noon depended on the data. On traffic, hourly windows lowered the held-out error at noon by 44 to 71\%. With daily windows, the noon update had 2.0 to 3.2 times the error of the midnight forecast. On load, the intervals for DLinear and PatchTST include zero. DLinear was about as accurate at noon with daily windows (9.3\% of the mean load) as with hourly ones (10.0\%). The average for PatchTST is dominated by one choice that trained badly with hourly windows, with a held-out error at noon of 46\% against 11\% with daily ones. We kept it, as planned. Without it, hourly windows changed the error at noon by little on average ($-2$\% saved, $-39$ to 30).

With daily windows, the estimated bias against the noon update was positive in all five combinations, but the intervals for DLinear and PatchTST on traffic include zero. With hourly windows it lay between $-2.4$ and 2.9\%. We also left out one search at a time. This changed no outcome for the error at noon and one for the bias, which would be clear for PatchTST on traffic without one of its five searches.

We had made no prediction for the midnight forecast. There, daily windows had the lower held-out error in all five combinations, unlike for NHITS on load, and hourly windows raised it by 8 to 66\%. A model that is used only at midnight is thus better trained there, at least with the numbers of steps from the search. With hourly windows, the network passes over each window about 24 times less often, and we have not tested whether longer training would close the difference.

\begin{table}[htbp]
\centering\footnotesize
\caption{\textbf{The default search usually picks daily windows, but what they cost differs by network and dataset.} Of ten searches, how often daily windows were chosen, and for how many of the choices hourly windows had the lower validation loss when both spacings were scored at every hour or at midnight alone. Then the held-out error saved by hourly instead of daily windows, which is negative where daily windows were better, and the bias of the in-sample backtest against the noon update. All are in per cent, with 95\% intervals. NHITS on load is the example of Figure~\ref{fig:library}. PatchTST was cross-fitted for five searches.}
\label{tab:librarygrid}
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llccccccc@{}}
\toprule
& & Daily & \multicolumn{2}{c}{Hourly lower at} & \multicolumn{2}{c}{Error saved by hourly windows} & \multicolumn{2}{c}{Bias}\\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}
Data & Network & chosen & every hour & midnight & Noon & Midnight & Daily windows & Hourly windows\\
\midrule
@ROWS@
\bottomrule
\end{tabular*}
\end{table}

\begin{figure}[htbp]
\centering
\fig{library_grid}
\caption{\textbf{Daily windows cost accuracy at noon for all three networks on traffic, but only for NHITS on load.} Mean absolute error between noon and midnight, in per cent of the mean of a series in the first year, for the forecast made at midnight and its update at noon, as in Figure~\ref{fig:library}c. A line that rises marks an update that is worse than the forecast it replaces. On held-out days, the lines rise with daily windows on traffic and slightly for NHITS on load, and never with hourly windows. For PatchTST on load, one of five choices trained badly with hourly windows and raises their average.}
\label{fig:librarygrid}
\end{figure}
"""
edit("paper/supplements.tex",
("The predictions about the bias refer to the difference between the two percentage benefits (Appendix~\\ref{app:gap}).","The predictions about the bias refer to the difference between the two percentage benefits (Appendix~\\ref{app:gap}), except for those on the further searches in Appendix~\\ref{app:example}."),
("Of 28 written predictions, 21 held, three held in part and four failed.","Of 32 written predictions, 22 held, six held in part and four failed."),
(r"""& Held at every hour, failed at midnight alone\\
\addlinespace[2pt]
""",r"""& Held at every hour, failed at midnight alone\\
\addlinespace[2pt]
Five further cases of network and dataset (App.~\ref{app:example}), 23~Dec. & The search chooses daily windows in at least eight of ten runs & Held in four of five\\
 & At every hour, hourly windows have the lower loss for at least eight of ten choices & Held\\
 & Hourly windows lower the held-out error at noon & Held in three of five\\
 & The bias is positive with daily windows and less than half as large with hourly ones & Held in three of five (four by the difference of the benefits)\\
\addlinespace[2pt]
"""),
("how often the default search picks daily windows (App.~\\ref{app:example})","how often the default search picks daily windows for NHITS on load, and the midnight forecasts of the further searches (App.~\\ref{app:example})"),
("hourly against daily windows in cross-fitting (App.~\\ref{app:example}),","hourly against daily windows in cross-fitting for NHITS on load and all estimates with one search left out (App.~\\ref{app:example}),"),
("\\section{A default search on hourly load}","\\section{Default searches on hourly data}"),
("We read this from the code and ran only the search for NHITS.","We read this from the code and ran the searches of three networks."),
("\\bottomrule\n\\end{tabular*}\n\\end{table}\n\n\\section{Optimism at a second input}","\\bottomrule\n\\end{tabular*}\n\\end{table}\n"+grid+"\n\\section{Optimism at a second input}"),
("The 28 validated fits of Table~\\ref{tab:crossmodels} are not among them.","The 28 validated fits of Table~\\ref{tab:crossmodels} and the five further combinations of Table~\\ref{tab:librarygrid} are not among them."),
("The subset of seven load zones in Table~\\ref{tab:confirm} is left out, because it repeats the fits for all 11.","The subset of seven load zones in Table~\\ref{tab:confirm} is left out, because it repeats the fits for all 11. The five further combinations of Table~\\ref{tab:librarygrid} came later and are not counted. None of their ten comparisons qualifies."),
("Appendix~\\ref{app:example} shows what followed in one case.","Appendix~\\ref{app:example} shows what followed for three networks on two datasets."))
b=(B/"paper/references.bib").read_text(); assert "{dlinear" not in b
(D/"paper/references.bib").write_text(b.replace("@inproceedings{patchtst,","""@article{dlinear,
 author = {Zeng, Ailing and Chen, Muxi and Zhang, Lei and Xu, Qiang},
 title = {Are transformers effective for time series forecasting?},
 journal = {Proceedings of the AAAI Conference on Artificial Intelligence},
 volume = {37}, number = {9}, pages = {11121--11128}, year = {2023}, doi = {10.1609/aaai.v37i9.26317}
}

@inproceedings{patchtst,"""))
edit("replication/practice/tables.py",
('''                         *(cell(q.loc[k]) for k in (("hourly_instead", "late_out"), ("hourly_instead", "early_out"), ("daily", "relative"), ("hourly", "relative")))])''',
 '''                         *(cell(q.loc["hourly_instead", k], 0) for k in ("late_out", "early_out")), *(cell(q.loc[k, "relative"]) for k in ("daily", "hourly"))])'''),
("reversals, size_terms, audit, library)}","reversals, size_terms, audit, library, library_grid)}"))
edit("replication/practice/figures.py",('sys.argv[1:] or ["library", "specialise",','sys.argv[1:] or ["library", "library_grid", "specialise",'))
edit("replication/practice/test_paper.py",
('says(MAIN, "chose a single origin per day in all ten runs", "In all ten runs,','says(MAIN, "In all ten runs,'),
(r"""brought no more than these {night.value:.0f}\%", rf"training at every hour lowered the held-out error at noon by {noon.value:.0f}\%")""",r"""brought no more than these {night.value:.0f}\%")"""),
(', "the loss of benefit was clear in ten of 24 cases, not in all",',','),
(r"""    says(MAIN, rf"its bias was {x.value:.1f}\% with daily windows against {y.value:.1f}\% with hourly ones")
""",""),
("""def test_predictions():
""",r"""def test_library_grid():
    #DOC
    d = pd.read_csv(T.DATA / "library_grid.csv").set_index(["data", "network", "spacing", "metric"], verify_integrity=True)
    p = pd.read_csv(T.DATA / "library_grid_predictions.csv").set_index(["data", "network"], verify_integrity=True)
    s = pd.read_csv(T.DATA / "library_grid_searches.csv").set_index(["data", "network", "seed"], verify_integrity=True)
    first, load, traffic = ("load", "NHITS"), [("load", "DLinear"), ("load", "PatchTST")], [("traffic", n) for n in ("DLinear", "NHITS", "PatchTST")]
    new = [*load, *traffic]
    old = pd.read_csv(T.DATA / "library.csv").set_index(["spacing", "metric"])
    assert len(p) == 6 and d.loc[first].value.loc[old.index].equals(old.value)  # the example is one of the six
    daily = (s.step_size == 24).groupby(level=[0, 1]).sum()
    assert daily.eq(p.daily_chosen).all() and p.searches.eq(10).all() and p.loc[new].fitted.tolist() == [10, 5, 10, 10, 5]
    says(MAIN, f"chose a single origin per day in {daily.sum()} of {p.searches.sum()} runs", f"again chose daily windows in {daily[new].sum()} of {p.searches[new].sum()} runs",
         f"In these five cases the search chose daily windows in {daily[new].sum()} of {p.searches[new].sum()} runs",
         f"undid this protection in {daily.sum()} of {p.searches.sum()} runs")
    assert sorted(daily[new]) == [7, 9, 10, 10, 10] and daily["traffic", "NHITS"] == 7
    at = lambda spacing, metric, column="value": d.xs((spacing, metric), level=[2, 3])[column]  # noqa: E731
    chance = []
    for k in new:
        q = np.array([1.0])
        for share in s.daily_tried[k] / 10:
            q = np.convolve(q, [1 - share, share])
        chance.append(100 * q[8:].sum())
    says(SUPP, rf"would reach eight with a probability of {min(chance):.0f} to {max(chance):.0f}\%")
    noon, night, bias, small = (at(*k) for k in (("hourly_instead", "late_out"), ("hourly_instead", "early_out"), ("daily", "relative"), ("hourly", "relative")))
    lower = {k: at(*k, "lo") for k in (("hourly_instead", "late_out"), ("daily", "relative"))}
    clear = [k for k in p.index if lower["hourly_instead", "late_out"][k] > 0]
    assert sorted(clear) == sorted([first, *traffic]) and all(at("hourly_instead", "late_out", "hi")[k] > 0 > noon[k] for k in load)
    says(MAIN, rf"In four of six combinations of network and dataset, training at every hour instead lowered the held-out error at noon by {noon[clear].min():.0f} to {noon[clear].max():.0f}\%",
         rf"They lowered the held-out error at noon by {noon[traffic].min():.0f} to {noon[traffic].max():.0f}\% on traffic, but not clearly for DLinear and PatchTST on load",
         rf"Their bias with daily windows ranged from {bias.min():.1f} to {bias.max():.1f}\% and was clear in four of the six combinations, but not for DLinear and PatchTST on traffic. With hourly windows it lay between ${small.min():.1f}$ and {small.max():.1f}\%")
    assert sorted(k for k in p.index if lower["daily", "relative"][k] > 0) == sorted([first, *load, ("traffic", "NHITS")]) and bias.gt(0).all()
    level = {(w, t): at(w, f"{t}_out") for w in ("daily", "hourly") for t in ("early", "late")}
    ratio = (level["daily", "late"] / level["daily", "early"])[traffic]
    v = pd.read_csv(T.DATA / "library_grid_validation.csv").set_index(["data", "network", "seed", "scored", "spacing"], verify_integrity=True).loss.unstack("spacing")
    change = 100 * (1 - v.hourly / v.daily).unstack("scored").loc[lambda q: [k[:2] in new for k in q.index]]
    assert len(change) == 50 and (change.every_hour > 0).all() and (change.midnight < 0).all() and night[new].lt(0).all() and at("hourly_instead", "early_out", "hi")[new].lt(0).all()
    says(SUPP, rf"hourly windows had the lower loss for all 50, by {change.every_hour.min():.0f} to {change.every_hour.max():.0f}\%. Scored at midnight alone, daily windows had the lower loss for all 50",
         rf"On traffic, hourly windows lowered the held-out error at noon by {noon[traffic].min():.0f} to {noon[traffic].max():.0f}\%. With daily windows, the noon update had {ratio.min():.1f} to {ratio.max():.1f} times",
         rf"with daily windows ({level['daily', 'late']['load', 'DLinear']:.1f}\% of the mean load) as with hourly ones ({level['hourly', 'late']['load', 'DLinear']:.1f}\%)",
         rf"With hourly windows it lay between ${small[new].min():.1f}$ and {small[new].max():.1f}\%", rf"hourly windows raised it by {-night[new].max():.0f} to {-night[new].min():.0f}\%")
    q = s.loc["load", "PatchTST"]
    bad = q.late_out_hourly.idxmax()
    o = pd.read_csv(T.DATA / "library_grid_omitted.csv").set_index(["data", "network", "left_out", "spacing", "metric"], verify_integrity=True)
    r = o.loc["load", "PatchTST", bad, "hourly_instead", "late_out"]
    says(SUPP, rf"with a held-out error at noon of {q.late_out_hourly[bad]:.0f}\% against {q.late_out_daily[bad]:.0f}\% with daily ones", rf"(${r.value:.0f}$\% saved, ${r.lo:.0f}$ to {r.hi:.0f})")
    left = o.lo.unstack(["spacing", "metric"])
    assert all((left["hourly_instead", "late_out"].loc[k] > 0).eq(k in clear).all() for k in p.index)  # no search decides N3 alone
    turned = {k: int((left["daily", "relative"].loc[k] > 0).ne(lower["daily", "relative"][k] > 0).sum()) for k in p.index}
    assert {k: n for k, n in turned.items() if n} == {("traffic", "PatchTST"): 1}
    held = {k: (p[k][new].sum(), set(p.index[~p[k]]) & set(new)) for k in ("N1", "N2", "N3", "N4")}
    assert held == {"N1": (4, {("traffic", "NHITS")}), "N2": (5, set()), "N3": (3, set(load)), "N4": (3, {("traffic", "DLinear"), ("traffic", "PatchTST")})}
    assert (~p.loc[new, ["N1", "N3", "N4"]]).sum(axis=1).eq(1).all()  # each combination misses one of the three
    gap = at("daily", "gap", "lo")[new] > 0
    assert gap.sum() == 4 and (at("hourly", "gap").abs() < at("daily", "gap").abs() / 2)[new].all()  # "in four by the difference between the benefits"
    a, b = (d.xs(m, level=3).loc[lambda q: q.index.get_level_values(2) != "hourly_instead"] for m in ("train", "held"))
    opposite = (a.value * b.value < 0) & (a.lo * a.hi > 0) & (b.lo * b.hi > 0)
    assert len(opposite) == 12 and not opposite.any()  # none qualifies for the table of reversals


def test_predictions():
"""))
t=D/"replication/practice/test_paper.py"; x=t.read_text(); assert x.count("    #DOC\n")==1; t.write_text(x.replace("    #DOC\n",'    """The default searches of three networks on two datasets."""\n'))
import subprocess
rows=subprocess.run([str(R/".venv/bin/python"),"-B","-c","import tables; print(tables.library_grid())"],cwd=D/"replication/practice",env={"PYTHONPATH":f"{R}/results/papers/icml_forecast_audit/replication:{D}/replication","HOME":"/home/malzn"},capture_output=True,text=True)
assert rows.returncode==0,rows.stderr[-800:]
q=D/"paper/supplements.tex"; t=q.read_text(); assert t.count("@ROWS@")==1; q.write_text(t.replace("@ROWS@",rows.stdout.strip())); print(rows.stdout)
