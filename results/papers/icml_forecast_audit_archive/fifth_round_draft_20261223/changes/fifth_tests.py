"""Adapt the text tests to the wording of the fifth round and add checks for its new numbers. Runs once on draft3."""
from pathlib import Path

p = Path("/tmp/claude-1018/s/533246995823/scratchpad/draft3/replication/practice/test_paper.py")
s = p.read_text()


def sw(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:120])
    s = s.replace(a, b)


def between(a, b, new):
    global s
    assert s.count(a) == 1, (s.count(a), a[:100])
    i = s.index(a)
    j = s.index(b, i)
    s = s[:i] + new + s[j:]


# main experiment: the threshold in the introduction
sw('''         rf"the midnight update lowered the error by {hs.value:.1f}\\%. On the training dates it appeared to raise it by {-train:.1f}\\%")
''', '''         rf"the midnight update lowered the error by {hs.value:.1f}\\%. On the training dates it appeared to raise it by {-train:.1f}\\%. "
         rf"This backtest would have favoured the update only if it had lowered the held-out error by more than {s.value:.1f}\\%, almost twice what it did")
''')
sw('''    assert 1.75 < s.value / hs.value < 2 and 1.75 < (hs.value - train) / hs.value < 2  # "almost twice the benefit it was meant to measure"
''', '''    assert 1.75 < s.value / hs.value < 2  # "almost twice what it did"
''')

# eight datasets
sw('''rf"with intervals above zero and a median of {m[0]:.1f}\\%", rf"on all eight datasets, by a median of {m[0]:.0f}\\% of the held-out error", rf"across''',
   '''rf"with intervals above zero and a median of {m[0]:.1f}\\%, the benefit that an update had to exceed to be favoured",
         rf"an in-sample backtest favoured the later forecast only if it was more than {np.floor(m[0]):.0f}\\% better on held-out dates (median)", rf"across''')
sw('''f"the benefit shrank in {(later < base).sum()} of 24 cases")
''', '''f"the benefit shrank in {(later < base).sum()} of 24 cases",
         f"Such training also reduced the real benefit of waiting in {(later < base).sum()} of 24 cases", f"it was smaller than before fine-tuning in {(later < base).sum()} of the 24 cases")
''')

# reversed decisions: every comparison once
between("def test_reversed_decisions():", "    context = B.ALL[B.ALL.axis != \"origin\"]", '''def test_reversed_decisions():
    every, d = B.pick(B.ALL), T.distinct()
    zones = every.setting == "seven zones"
    assert len(every) == len(d) + zones.sum() + 35 and set(every.study[zones]) == {"confirm"}
    kept = every[~zones].drop(index=d.index)  # the repeats come from selection rules that chose the same number of passes in every fold
    assert len(kept) == 35 and set(kept.study) == {"domains"} and not kept.setting.str.isdigit().any()
    early = d[d.trained.str.startswith("early")]  # whatever the loss window, the positions and the length of the history
    helps = early[early.held_lo > 0]
    found = T.reversed_decisions()
    assert len(found) == 16 and (found.held > 0).all() and (found.trained == "early").all() and (found.axis == "origin").all()
    says(MAIN, f"This paper makes {len(early)} comparisons of two origins for models trained at the earlier one, many of them for the same fits after different numbers of passes. In {len(helps)} of them the interval for the held-out benefit lay above zero. "
         f"The in-sample backtest favoured the early forecast in {(helps.train < 0).sum()} of these, and in {len(found)} its interval excluded zero as well", "The 16 cases come from eight pairs of model and dataset, all with electricity data")
    assert found.groupby(["model", "src"]).ngroups == 8 and set(found.src) == {"sense", "uci", "gfc12"}
    against = d[d.bias < 0]
    assert (against.held_hi < 0).sum() == 1 and not ((d.held_hi < 0) & (d.train > 0)).any()  # the opposite error and why it could hardly occur
    says(SUPP, f"only one of the {len(against)} comparisons with a negative bias had a held-out interval below zero")
''')
sw('''"Nineteen qualify"''', '''"Sixteen comparisons qualify", "In 16 comparisons, the in-sample backtest clearly rejected"''')

# shares of dates
between("def test_shares_of_dates():", "    g = B.pick(B.ALL, study=\"grid\")\n    one, new", '''def test_shares_of_dates():
    """Section 5.5 and Appendix F.2: the bias of the dates trained at each origin, and of all dates, by the share trained at 16:30."""
    d = B.shares().query("setting == 'common'").set_index(["dates", "decay", "metric", "model", "src"]).sort_index()
    at = (10, 30, 50, 70, 90)
    large = lambda v: v[v.index.isin(MODELS, level="model")]  # noqa: E731
    small = lambda v: v[~v.index.isin(MODELS, level="model")]  # noqa: E731
    # the two groups
    groups = [pd.concat([d.loc[(k, z, f"bias_{s}")] for z in ("flat", "linear") for s in at]) for k in ("at_1630", "at_midnight")]
    assert [len(v) for v in groups] == [140, 140] and groups[0].value.min() > 0 and groups[1].value.max() < 0
    says(SUPP, "positive for the dates trained at 16:30 in all 140 combinations and negative for the dates trained at midnight in all 140",
         f"The interval excluded zero in {(groups[0].lo > 0).sum()} and {(groups[1].hi < 0).sum()} of them")
    half = [large(d.loc[(k, "flat", "bias_50")]).value.median() for k in ("at_1630", "at_midnight", "all")]
    says(MAIN, rf"the median bias of five pretrained configurations on the two electricity datasets was {half[0]:.1f}\\% for the first group and {signed(half[1])}\\% for the second",
         rf"offset each other and left {half[2]:.1f}\\%")
    says(SUPP, rf"the medians over the ten pretrained combinations were {half[0]:.1f} and {signed(half[1])}\\%, and {half[2]:.1f}\\% over all dates")
    a, b = ({x: large(d.loc[(k, "flat", f"bias_{x}")]).value.median() for x in at} for k in ("at_1630", "at_midnight"))
    says(SUPP, rf"was {a[90]:.1f}\\% for the dates trained at 16:30 when they were 90\\% of all dates and {a[10]:.1f}\\% when they were 10\\%",
         rf"For the dates trained at midnight it was {signed(b[10])}\\% when they were 90\\% and {signed(b[90])}\\% when they were 10\\%")
    # all dates
    q = d.loc["all"]
    off = {k: pd.concat([q.loc[(k, f"off_{s}")] for s in at]) for k in ("flat", "linear")}
    pre, scratch = {k: large(v).value.abs().max() for k, v in off.items()}, pd.concat([small(v) for v in off.values()]).value
    assert len(scratch) == 40 and scratch.max() < 0
    loss = pd.concat([q.loc[(k, "loss_0")].value for k in ("flat", "linear")]) - 100
    more = small(loss)
    assert len(more) == 8
    says(SUPP, f"it stayed within {pre['flat']:.1f} points of this line with a constant rate and within {pre['linear']:.1f} with a falling one",
         f"it fell up to {-scratch.min():.1f} points below the line",
         rf"was {more.min():.0f} to {more.max():.0f}\\% higher without any date trained there than with all dates")
    left = large(q.loc[("flat", "left_70")].value)
    says(SUPP, rf"the pretrained configurations kept a median of {left.median():.0f}\\% of the bias of 16:30 alone (range {left.min():.0f} to {left.max():.0f})")
    assert 45 < left.median() < 56  # "about half of the bias was left"
    # the ridge regressions
    r = pd.concat(pd.read_csv(T.DATA / f"ridge_shares_{s}.csv") for s in T.SOURCES).query("lam == 1").groupby(["src", "dates", "share"]).mean(numeric_only=True)
    r = r.assign(gap=r.distance + r["size"], found=r.measured_early - r.measured_late).assign(late=lambda q: q.expected_early - q.gap)
    first, second = r.xs("at_1630", level="dates"), r.xs("at_midnight", level="dates")
    lost = pd.concat([first.gap / first.expected_early, -second.gap / second.late]) * 100, pd.concat([first.found / first.measured_early, -second.found / second.measured_late]) * 100
    assert len(lost[0]) == 20
    says(SUPP, rf"each group loses {lost[0].min():.0f} to {lost[0].max():.0f}\\% of its optimism at the other origin according to the proposition with $\\lambda=1$ ({lost[1].min():.0f} to {lost[1].max():.0f}\\% measured)")
    says(MAIN, rf"each group still loses {lost[0].min():.0f} to {lost[0].max():.0f}\\% of its optimism at the other one")
    grown = {}
    for k in ("gap", "found"):
        whole = r.xs("all", level="dates")[k].unstack()
        grown[k] = pd.concat([first[k].unstack()[10] / whole[100], second[k].unstack()[90] / whole[0]])
    says(SUPP, f"to {grown['gap'].min():.1f} to {grown['gap'].max():.1f} times its value at a single origin for a group of 10\\\\% ({grown['found'].min():.1f} to {grown['found'].max():.1f} times measured)")
''')

# default budget
sw('''    says(MAIN, rf"was {min(small):.0f} to {max(small):.0f}\\% after the default number of steps in two libraries")
''', '''    says(MAIN, rf"With the default number of steps in two libraries, the threshold was {min(small):.0f} to {max(small):.0f}\\% if training used a single forecast time")
''')

# passes: the prediction that failed
sw('''         rf"with {g['sense', 1.0, 1]:.1f}\\% against {g['sense', 0.0625, 1]:.1f}\\% in SENSE and {g['uci', 1.0, 1]:.1f}\\% against {g['uci', 0.0625, 1]:.1f}\\% in Portugal after one pass",
''', "")
sw(''' and np.max(ratio["bias"]) < 2  # the first prediction
''', ''' and np.max(ratio["bias"]) < 2  # the first prediction
    a, b = np.array(ratio["gap"]), np.array(ratio["bias"])  # datasets by one, two and four passes
    assert (np.sort(a[a > 2]) == np.sort([a[0, 0], a[1, 0], a[0, 1]])).all() and (np.sort(b.ravel())[-3:] == np.sort([b[0, 0], b[1, 0], b[0, 1]])).all()
    says(SUPP, f"This prediction failed. After one pass the factor was {a[0, 0]:.2f} in SENSE and {a[1, 0]:.2f} in Portugal, and after two passes it was {a[0, 1]:.2f} in SENSE",
         f"the same factors were {b[0, 0]:.2f}, {b[1, 0]:.2f} and {b[0, 1]:.2f}")
    says(MAIN, "failed by the planned measure and is borderline by the new one")
''')

# summed rate: Chronos-2 at the higher rate
sw('''    assert c2.max() < fast.drop("c2").min() + 0.1 and 0.2 < c2.median() < 0.3 and (fast < 1).mean() > 0.8 and round(1 / fast.min()) == 5
''', '''    assert c2.max() < fast.drop("c2").min() + 0.1 and len(c2) == 2 and (fast < 1).mean() > 0.8 and c2.min() == fast.min()
    c2 = c2.droplevel(1)
    says(MAIN, f"for Chronos-2 only {c2['sense']:.2f} and {c2['uci']:.2f} times as much")
    says(SUPP, f"Chronos-2, which had {c2['sense']:.2f} times the optimism in SENSE and {c2['uci']:.2f} times in Portugal")
''')

# library: both results at midnight
sw('''    says(MAIN, "Hourly windows had the lower error in all ten runs when scored at every hour, but in only one when scored at midnight")
''', '''    says(MAIN, "On the same days, hourly windows had the lower error in all ten runs when scored at every hour, but in only one when scored at midnight")
''')
sw('''         "daily windows won for nine of the ten")
''', '''         "daily windows won for nine of the ten")
    q = pd.read_csv(T.DATA / "library.csv").query("spacing == 'hourly_instead'").set_index("metric").value  # the same comparison by cross-fitting
    says(SUPP, rf"{q.early_out:.0f}\\% lower at midnight", "On the 28 validation days alone",
         rf"hourly windows lowered the held-out error at midnight by only {q.early_out_validation_days:.0f}\\%, against {q.early_out_other_days:.0f}\\% on all other days")
''')

# norm term
sw('"come within three points of the largest remainders but are too imprecise for the smaller ones"', '"come within three points of the three largest remainders but are too imprecise for the others"')
p.write_text(s)
