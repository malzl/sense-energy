import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc
B = '/tmp/claude-1018/s/533246995823/scratchpad/draft/'
R = '/home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/practice/'
m = Doc(B + 'paper/main.tex')
m.sub('confirmed the bias, at 10 and 15 points after a single pass over the data.', 'confirmed the bias, which reached about 10 points after a single pass over the data.')
m.para('A test planned in advance confirmed the pattern on new data', r'A test planned in advance confirmed the pattern on new data (Appendix~\ref{app:confirm}). TimesFM~2.5, which we had not used before, was trained at 16:00 on hourly traffic in Madrid and on hourly load in 11 zones of a utility. After the eight passes fixed beforehand, the gap of its midnight update was 47 points (36 to 60) for traffic and 146 (89 to 218) for load. Four of the zones carry the same series, so every pass showed the model their targets four times. In the other seven the gap was 113 points (66 to 165). On their training days waiting seemed almost to double the error, whereas on the same days held out it lowered it by 18\% (12 to 23). After a single pass the gap was already about 10 points for traffic and for these zones. It turned negative after training at midnight and was at most 8 points with random origins.')
m.save()
a = Doc(B + 'app_confirm.tex')
a.sub(r'''Eight passes are more than validation would have chosen.''', r'''Copies of a target act like further passes. The model normalises each history, so the four equal zones showed it the same target four times in every pass. We had noticed these zones before the first fit but had not planned to analyse them separately. Their gap was 32.1 points after one pass and 331.6 after eight. In the other seven zones it was 9.5 (6.1 to 13.2) and 112.6 (65.7 to 165.2), and the three primary hypotheses held there as well (last rows of Table~\ref{tab:confirm}). After one pass, with four views of each target, the gap of the equal zones lay between those of the others after two passes (21.4) and four (49.0).

Eight passes are more than validation would have chosen.''')
a.save()
t = Doc(R + 'tables.py')
t.sub('''        if src == "m_dense":
            rows.append(None)
    return lines(rows)
''', '''        rows.append(None)
    for arm, name in (("early", "16:00"), ("late", "Midnight"), ("random", "Random origins")):  # without the four equal zones
        rows.append(["Seven of the zones" if arm == "early" else "", name, cell(d.loc[("gfc12", arm, 1, "gap_other")]),
                     *(cell(d.loc[("gfc12", arm, 8, f"{m}_other")]) for m in ("train", "held", "gap", "later"))])
    return lines(rows)
''')
t.save()
p = Doc(R + 'test_paper.py')
p.sub('''         rf"it lowered the error by {held[1].value:.0f}\\% ({interval(held[1], d=0)})",
         f"was already {one[0].value:.0f} and {one[1].value:.0f} points after one pass",
         f"fell to {free[0].value:.0f} and {free[1].value:.0f} points with random origins",
         f"at {one[0].value:.0f} and {one[1].value:.0f} points after a single pass over the data")
''', '''         f"at most {free[1].value:.0f} points with random origins")
    rest = {k: r("gfc12", f"{k}_other") for k in ("gap", "held", "train")}  # zones without copies
    begun = [r("gfc12", f"gap_{k}", passes=n) for k, n in (("other", 1), ("other", 2), ("other", 4), ("equal", 1), ("equal", 8))]
    says(MAIN, f"In the other seven the gap was {rest['gap'].value:.0f} points ({interval(rest['gap'], d=0)})",
         rf"held out it lowered it by {rest['held'].value:.0f}\\% ({interval(rest['held'], d=0)})")
    assert -100 < rest["train"].value < -90 and rest["train"].hi < 0 and 0 < free[0].value < free[1].value  # "almost to double the error"
    assert all(round(x.value / 10) == 1 for x in (one[0], begun[0]))  # "about 10 points" after one pass
    assert r("gfc12", "gap_other", "late").hi < 0 and r("gfc12", "gap_other", "random").value < rest["gap"].value / 2
    says(SUPP, f"was {begun[3].value:.1f} points after one pass and {begun[4].value:.1f} after eight",
         f"it was {begun[0].value:.1f} ({interval(begun[0])}) and {rest['gap'].value:.1f} ({interval(rest['gap'])})",
         f"after two passes ({begun[1].value:.1f}) and four ({begun[2].value:.1f})")
    assert begun[1].value < begun[3].value < begun[2].value
''')
p.save()
