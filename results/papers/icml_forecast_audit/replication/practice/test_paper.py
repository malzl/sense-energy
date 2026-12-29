"""The numbers that the text quotes from the stored aggregates.

Each test builds the wording from the tables and looks for it in main.tex and supplements.tex.
"""

import re

import bias as B
import numpy as np
import pandas as pd
import tables as T

ROOT = T.HERE.parents[1]
MAIN = (ROOT / "main.tex").read_text()
SUPP = (ROOT / "supplements.tex").read_text()
PAPER = MAIN + " " + SUPP  # for sentences that moved from the main text to an appendix
CURVES = {(s, m): pd.read_csv(T.DATA / f"saved_curves_{s}_{m}.csv").set_index(["arm", "metric", "at"]).sort_index()
          for s in T.SOURCES for m in ("bolt", "c2")}
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
MODELS = ("bolt_tiny", "bolt_mini", "c2", "c2_lora", "ttm")  # pretrained configurations of the comparison across models


def says(text, *phrases):
    flat = re.sub(r"\s+", " ", text)
    for p in phrases:
        assert p in flat, p


def signed(x, d=1):
    """A number as the text writes it: a minus sign needs math mode."""
    s = f"{x:.{d}f}"
    return s.lstrip("-") if float(s) == 0 or x > 0 else f"${s}$"


def interval(r, sign=1, d=1):
    """The interval as the text writes it, optionally with the sign turned."""
    lo, hi = sorted((sign * r.lo, sign * r.hi))
    return " to ".join(signed(x, d) for x in (lo, hi))


def both(metric, sources=tuple(T.SOURCES), **keys):
    """The same comparison in two datasets."""
    return [B.one(metric, src=s, **keys) for s in sources]


def clear(d, m):
    """Rows whose interval excludes zero."""
    return (d[f"{m}_lo"] > 0) | (d[f"{m}_hi"] < 0)


def test_tables():
    T.check()


def test_definition():
    """The bias is the product of its two factors and turns the held-out into the in-sample benefit (appendix on the gap)."""
    d = B.ALL
    known = d.kept.notna()  # the share is undefined where the optimism at the training origin is not positive
    assert known.mean() > 0.95
    np.testing.assert_allclose(d.bias[known], (d.acquired * (1 - d.kept / 100))[known], atol=0.02)
    rho = d.acquired / 100
    np.testing.assert_allclose(d.train, (d.held - d.bias) / (1 - rho), atol=0.6)
    np.testing.assert_allclose(d.gap, (d.bias - rho * d.held) / (1 - rho), atol=0.6)
    assert ((d.train > 0) == (d.held > d.bias))[(d.held - d.bias).abs() > 0.02].all() and d.acquired.max() < 100


def test_main_experiment():
    keys = dict(study="main", model="bolt_tiny", trained="early")
    s, u = both("bias", **keys)
    hs, hu = both("held", **keys)
    inside = B.one("train", src="sense", **keys)
    train = inside.value
    assert inside.lo < 0 < inside.hi and hs.lo > -0.05  # the in-sample benefit alone is not clearly negative
    share = B.one("acquired", src="sense", **keys).value, 100 - B.one("kept", src="sense", **keys).value
    says(MAIN, rf"acquired an optimism of {share[0]:.1f}\% of the held-out loss at 16:30 and lost {share[1]:.0f}\% of it by midnight. "
         rf"The product is a bias of {s.value:.1f}\% ({interval(s)}), almost twice the held-out benefit of {hs.value:.1f}\%",
         rf"In Portugal the bias was {u.value:.1f}\% ({interval(u)}) and the benefit {hu.value:.1f}\%",
         rf"On held-out dates the midnight update lowered its error by {hs.value:.1f}\% over the next day.", rf"On the same dates in-sample, the update appeared to raise the error over the day by {-train:.1f}\%. "
         rf"Each estimate is uncertain, and the interval of the in-sample one includes zero ({interval(inside)}).",
         rf"The in-sample backtest would have favoured the update only if it had lowered the held-out error by more than {s.value:.1f}\% ({interval(s)})")
    assert 1.75 < s.value / hs.value < 2  # "almost twice"
    late = both("bias", study="main", model="bolt_tiny", trained="late")
    assert all(x.hi < 0 for x in late)
    says(MAIN, rf"the bias changed sign, to {signed(late[0].value)} and {signed(late[1].value)}\%")
    v = pd.read_csv(T.HERE.parent / "tables/issue_values.csv").set_index(["model", "src", "arm", "metric", "extra"]).sort_index()
    curves = {k: v.loc[("bolt", "sense", "incumbent", k)]["mean"].loc[1:15] for k in ("train", "held", "later")}
    assert curves["train"].max() < 0 and all(curves[k].loc[8:].min() > 0 for k in ("held", "later"))  # caption of the figure on successive origins
    windows, random = ([B.one("bias", study="main", src=k, model=m, trained=arm).value for k in T.SOURCES for m in ("bolt_tiny", "c2")] for arm in ("windows", "random"))
    warm = {a: B.one("bias", study="main", src="noaa", model="bolt_tiny", trained=a) for a in ("random", "windows")}
    says(MAIN, rf"random origins left a bias of {min(random):.1f} to {max(random):.1f}\% on the electricity datasets and sampled windows {min(windows):.1f} to {max(windows):.1f}\%")
    says(SUPP, rf"Training at random origins still left a bias of {warm['random'].value:.1f}\% ({interval(warm['random'])}) and training on sampled windows one of "
         rf"{warm['windows'].value:.1f}\% ({interval(warm['windows'])})")
    left = {(k, m, e): v.loc[(m, k, "native", "gain", e)]["mean"] for k in T.SOURCES for m in ("bolt", "c2") for e in (0, 15)}
    share = max(x / v.loc[(m, k, "incumbent", "gain", e)]["mean"] for (k, m, e), x in left.items())  # optimism after sampled windows
    says(SUPP, *(f"{left[k, m, 0]:.2f} and {left[k, m, 15]:.2f}" for k in T.SOURCES for m in ("bolt", "c2")),
         rf"at most {100 * share:.0f}\% of the values after training at 16:30 only")
    # accuracy on later dates
    r = lambda src, arm, metric, model="bolt": v.loc[(model, src, arm, metric, 15)]["mean"]  # noqa: E731
    assert all(7.5 < r(k, "initial", "later") < 8 for k in T.SOURCES)  # "almost 8%"
    one = {m: [r(k, "incumbent", "policy", m) for k in T.SOURCES] for m in ("bolt", "c2")}
    says(PAPER, rf"left a benefit of {one['bolt'][0]:.1f}\% in SENSE and {one['bolt'][1]:.1f}\% in Portugal")
    free = {k: r(k, "initial", "later", "c2") for k in T.SOURCES}
    loss = {a: v.loc[("c2", "sense", a, "later_loss")]["mean"] for a in ("initial", "incumbent")}
    assert 0 < (loss["initial"][0] - loss["initial"][15]) - (loss["incumbent"][0] - loss["incumbent"][15]) < 0.2  # "the absolute benefit fell slightly"
    says(SUPP, rf"For Chronos-2 in SENSE it rose from {free['sense']:.1f} to {one['c2'][0]:.1f}\%")
    d = pd.read_csv(T.DATA / "bias_intermediate.csv").query("mode == 'issue_lead'").set_index(["assigned", "data"])
    assert d.loc[1].lo.min() > 0 and d.loc[1].value.min() > d.loc[2].value.max()  # "mainly from dates trained at 17:00"
    away = d.loc[2]
    assert away.lo.max() < 0 < away.hi.min()
    says(SUPP, rf"For dates trained at 20:00 it was {away.value['sense']:.1f}\% in SENSE and {away.value['uci']:.1f}\% in Portugal, with intervals that include zero")


def test_accuracy_by_origin():
    """Figure 2, Section 5 and the appendix on accuracy across forecast origins."""
    d = pd.concat(pd.read_csv(T.DATA / f"skill_curves_{s}_{m}.csv") for s in T.SOURCES for m in ("bolt", "c2"))
    d = d.set_index(["model", "src", "arm", "metric", "at"], verify_integrity=True).sort_index()
    ends = {"incumbent": (0, 15), "midnight": (15, 0)}  # the training origin and the other end of the evening
    cases = [(m, s, a) for m in ("bolt", "c2") for s in T.SOURCES for a in ends]
    own, far, rise = {}, {}, {}
    for c in cases:
        curve = d.loc[(*c, "excess_later")]
        assert len(curve) == 17
        own[c], far[c], rise[c] = curve.loc[ends[c[2]][0]], curve.loc[ends[c[2]][1]], d.loc[(*c, "far", -99)]
    x = {(s, a): far["bolt", s, a].value for s in T.SOURCES for a in ends}
    says(MAIN, rf"had a CRPS at midnight that was {x['sense', 'incumbent']:.1f}\% higher than the reference in SENSE and {x['uci', 'incumbent']:.1f}\% higher in Portugal. "
         rf"Trained at midnight, it was {x['sense', 'midnight']:.1f} and {x['uci', 'midnight']:.1f}\% worse at 16:30")
    two = [c for c in cases if c[0] == "c2"]
    top = {c: d.loc[(*c, "excess_later")].value for c in cases}
    worst = [top[c].max() for c in two]
    says(PAPER, rf"Chronos-2 fell behind by {min(worst):.1f} to {max(worst):.1f}\% in the middle of the evening")
    assert all(1 - far[c].value / top[c].max() > 0.5 for c in two)  # "made up half or more of this toward the far end"
    better, behind = [c for c in cases if own[c].hi < 0], [c for c in cases if own[c].lo > 0]
    assert (len(better), len(behind)) == (1, 1) and all(r.value > 0 for r in rise.values()) and sum(r.lo > 0 for r in rise.values()) == 7
    says(MAIN, "Only one of the eight was clearly more accurate there than the reference")
    says(SUPP, "were clearly better than the reference in one of eight cases and clearly worse in one", "rose in all eight, with an interval above zero in seven")
    clock = {c: 16.5 + 0.5 * top[c].idxmax() for c in cases}
    assert all(abs(clock[c] - {"incumbent": 24, "midnight": 16.5}[c[2]]) <= 2 for c in cases if c[0] == "bolt")
    late = [f"{int(clock[c])}:{'30' if clock[c] % 1 else '00'}" for c in two]
    says(SUPP, f"within two hours of the other end for Chronos-Bolt Tiny, and between {min(late)} and {max(late)} for Chronos-2")
    loss = pd.read_csv(T.HERE.parent / "tables/issue_values.csv").query("metric == 'later_loss'").set_index(["model", "src", "arm", "extra"])["mean"]
    for m, s, a in cases:  # the same curves from the losses behind the other tables
        again = 100 * (loss.loc[(m, s, a)] / loss.loc[(m, s, "uniform")] - 1)
        np.testing.assert_allclose(again.loc[-1:15], top[m, s, a].loc[-1:15], atol=1e-4)
    link = [d.loc[(*c, "link", -99)].value for c in cases]
    says(MAIN, f"have a correlation between ${max(link):.2f}$ and ${min(link):.2f}$ in the eight cases")
    says(SUPP, f"had a correlation between ${max(link):.2f}$ and ${min(link):.2f}$")
    gain = d.xs("gain_later", level="metric")
    assert len(gain) == 8 * 17 and gain.lo.min() > 0  # "at every origin"
    says(SUPP, rf"fine-tuning lowered CRPS by {gain.value.min():.1f} to {gain.value.max():.1f}\% relative to the initial weights")


def test_leads():
    assert all(B.one("bias", study="main", src=s, model="bolt_tiny", trained="early, all leads").lo > 0 for s in T.SOURCES)  # table of predictions


def test_random_origins():
    d = pd.read_csv(T.DATA / "bias_resampled.csv").set_index(["src", "metric"])
    a, b = (d.loc[(s, "bias_narrowing")] for s in T.SOURCES)
    says(SUPP, f"reduced the bias by {a.estimate:.1f} points in SENSE ({a.joint_lo:.1f} to {a.joint_hi:.1f}) and {b.estimate:.1f} in Portugal ({b.joint_lo:.1f} to {b.joint_hi:.1f})")
    left = d.xs("bias_random", level="metric")
    assert left.joint_lo["sense"] > 0 > left.joint_lo["uci"]  # "included zero in Portugal but not in SENSE"
    fixed = [[B.one("bias", study="main", src=s, model="bolt_tiny", trained=t).value for t in ("early", "early, fixed positions")] for s in T.SOURCES]
    says(SUPP, rf"fixed positions reduced the bias from {fixed[0][0]:.1f} to {fixed[0][1]:.1f}\% in SENSE and from {fixed[1][0]:.1f} to {fixed[1][1]:.1f}\% in Portugal")


def test_unbounded_gap():
    """The difference between the two percentages has no limit, the bias has one."""
    g, b = (both(m, ("m_dense", "gfc12"), study="confirm", trained="early", setting="all", passes=8) for m in ("gap", "bias"))
    lib = pd.read_csv(T.DATA / "library.csv").set_index(["spacing", "metric"]).loc["daily"].max_run
    s = pd.read_csv(T.DATA / "library_searches.csv")
    seeds = pd.read_csv(T.DATA / "library_searches.csv").set_index("seed")
    assert s.gap_daily.max() == lib.gap and seeds.in_daily.idxmin() == seeds.gap_daily.idxmax()
    says(SUPP, f"was {g[0].value:.0f} percentage points for traffic and {g[1].value:.0f} for load, where the bias was {b[0].value:.0f} and {b[1].value:.0f}\\%",
         rf"it was {lib.gap:,.0f} points, where the bias was {lib.relative:.0f}\%")
    d = B.pick(B.ALL, study="domains", trained="early", setting="selected")
    assert len(d) == 24 and d.bias_lo.min() > 0 and d.gap_lo.min() > 0
    says(SUPP, rf"The median was {d.bias.median():.1f}\% for the bias and {d.gap.median():.1f} points for the gap, and both were positive in all 24 cases")


def test_site_choice():
    d = {s: pd.read_csv(T.DATA / f"site_rules_{s}.csv").fillna({"minus": ""}).set_index(["rule", "minus"]) for s in T.SOURCES}
    a, b, diff = (d["sense"].loc[k] for k in (("in", ""), ("held", ""), ("held", "in")))
    assert diff.lo > 0 and all(d["uci"].loc[k].lo < 0 < d["uci"].loc[k].hi for k in (("held", "in"), ("held", "all"), ("in", "all")))
    everywhere = d["sense"].loc[("held", "all")]
    assert everywhere.lo < 0 < everywhere.hi and abs(everywhere.value) < 0.05
    says(SUPP, rf"the two rules reduced CRPS on later dates by {a.value:.1f}\% ({interval(a)}) and {b.value:.1f}\% ({interval(b)}). "
         f"The difference of {diff.value:.1f} points excluded zero ({interval(diff)})")
    whole = d["sense"].loc[("all", "")]
    n = int(a.sites), int(b.sites)
    says(MAIN, f"In-sample losses chose the update at {n[0]} of the 77 sites and held-out losses at {n[1]}",
         rf"the two choices lowered the CRPS by {a.value:.1f} and {b.value:.1f}\% relative to the early forecast everywhere, a difference of {diff.value:.1f} points ({interval(diff)})",
         rf"updating at every site, which also saved {whole.value:.1f}\%",
         rf"in-sample errors favoured it at {n[0]} sites and held-out errors at {n[1]}")
    a, b = (d["uci"].loc[k] for k in (("in", ""), ("held", "")))
    says(SUPP, rf"The reductions were {a.value:.1f}\% ({interval(a)}) and {b.value:.1f}\% ({interval(b)})")


def test_three_scores():
    """The bias of the earlier paired experiment under the CRPS, twice the mean pinball loss and the absolute error of the median."""
    r = pd.read_csv(T.HERE.parent / "tables/reversal_checks.csv")
    assert len(r) == 24 and (r.reused < 0).all() and (r.withheld > 0).all()
    bias = lambda q: 100 * ((q.held1 - q.train1) - (q.held2 - q.train2)) / q.held1  # noqa: E731
    each = bias(r)
    mean = bias(r.groupby(["data", "score"])[["train1", "train2", "held1", "held2"]].mean())
    s, u = ([mean[d, k] for k in ("cr", "pin", "ma")] for d in ("sense", "uci"))
    says(SUPP, rf"was {s[0]:.1f}\% under the CRPS, {s[1]:.1f}\% under the pinball loss and {s[2]:.1f}\% under the absolute error in SENSE, and {u[0]:.1f}, {u[1]:.1f} and {u[2]:.1f}\% in Portugal",
         rf"It was positive in each repetition under every score ({each.min():.1f} to {each.max():.1f}\%)")
    assert max(max(s) - min(s), max(u) - min(u)) < 0.8


def test_scores_of_repeated_fits():
    """Study O: the fits repeated with every forecast kept, and the bias under three scores (keep/three_scores.py)."""
    rep = pd.read_csv(T.DATA / "scores_reproduction.csv")
    gpu, cpu = rep[rep.device == "gpu"], rep[rep.device == "cpu"]
    fits, new = gpu[~gpu.pretrained], cpu[~cpu.pretrained]
    assert len(gpu) + len(cpu) == len(rep) and gpu.identical.all() and gpu.same_checkpoint.all() and (gpu.largest_difference == 0).all()
    assert (fits.study == "main").sum() == 320 and (fits.study == "domains").sum() == 760
    says(SUPP, f"All {len(fits):,} fits repeated on graphics cards returned the stored scores to the last digit and chose the same checkpoint")
    # Chronos-Bolt Tiny on five datasets: new fits on a processor, compared with the first fits by the mean CRPS of the chosen checkpoint
    far = new.mean_difference_pct.abs()
    assert len(new) == 200 and set(new.model) == {"bolt"} and (new.groupby("src").size() == 40).all() and new.src.nunique() == 5 and not cpu.identical.any()
    assert cpu[cpu.pretrained].mean_difference_pct.abs().max() < 0.1 and not new.same_checkpoint[far.idxmax()]
    says(SUPP, f"the {len(new)} fits ran on a processor", rf"Of the {len(new)}, {new.same_checkpoint.sum()} chose the same checkpoint as the first fit and {(far < 1).sum()} had a mean CRPS within 1\% of it",
         rf"The median distance was {far.median():.1f}\%, and the largest was {far.max():.1f}\%, in a fit that chose another checkpoint",
         rf"at least 180 have a mean CRPS within 1\% of the first fit and at least 150 choose the same checkpoint & Held in part: {(far < 1).sum()} and {new.same_checkpoint.sum()}")
    assert (far < 1).sum() < 180 and new.same_checkpoint.sum() >= 150  # the first part of the prediction failed, the second held
    d, own = T.score_cases(), T.score_cases("score")
    cases = d.loc["crps", "early"].index
    done, again = len(cases), pd.MultiIndex.from_frame(new[["src", "model"]].drop_duplicates())
    assert done == 24 and len(again) == 5 and not d.duplicated().any()
    says(SUPP, f"They cover the main experiment and {done - len(again)} of the {done} cases on eight datasets", f"In all {done} cases it was positive under each score",
         f"Left, the {done} cases of three models on eight datasets", f"Eight datasets, {done} cases")
    says(MAIN, f"In the comparison of three scores, {WORDS[len(again)]} of the {done} cases on eight datasets come from new fits on other hardware",
         "the bias was about the same under the pinball loss and under the absolute error of the median")
    ref = B.pick(B.ALL, study="domains", setting="selected").set_index(["trained", "src", "model"])  # the published CRPS bias of the same cases
    for arm in ("early", "both"):
        got, pub = d.loc["crps", arm], ref.loc[arm].loc[d.loc["crps", arm].index]
        same = ~got.index.isin(again)
        np.testing.assert_allclose(got.value[same], pub.bias[same], rtol=2e-5, atol=2e-5)  # repeated fits: the published bias
        assert ((got.value >= pub.bias_lo) & (got.value <= pub.bias_hi))[~same].all() and (~same).sum() == 5  # new fits: inside its interval
    says(SUPP, "In each of the five cases the bias under the CRPS lay inside the interval of the first fits",
         rf"With the first fits of all 24 cases, the median under the CRPS is {ref.loc['early'].bias.median():.1f}\%")
    med = {}
    for k in T.SCORES:
        e, a = d.loc[k, "early"], d.loc[k, "both"]
        assert (e.value > 0).all() and (e.lo > 0).all() and (a.value.abs() < e.value.abs()).all() and len(e) == len(a) == done
        med[k] = e.value.median()
    assert abs(med["pinball"] - med["crps"]) < 1 and abs(med["median"] - med["crps"]) < 3  # as predicted
    says(SUPP, rf"Its median was {med['crps']:.1f}\% under the CRPS, {med['pinball']:.1f}\% under the pinball loss and {med['median']:.1f}\% under the absolute error",
         "it was positive under each score after training at the earlier origin, with every interval above zero, and alternation reduced it in every case",
         rf"the median bias was {own.loc['pinball', 'early'].value.median():.1f}\% under the pinball loss and {own.loc['median', 'early'].value.median():.1f}\% under the absolute error")
    m = pd.read_csv(T.DATA / "scores_main.csv").query("metric == 'bias'").set_index(["src", "trained", "score"], verify_integrity=True)
    for src in T.SOURCES:
        for k in T.SCORES:
            assert m.lo[src, "early", k] > 0 and m.hi[src, "late", k] < 0
        np.testing.assert_allclose(m.value[src, "early", "crps"], B.one("bias", study="main", src=src, model="bolt_tiny", trained="early", setting="validated").value, rtol=2e-5)
    v = [[T.num(m.value[src, "early", k]) for k in T.SCORES] for src in T.SOURCES]
    says(SUPP, rf"the bias after training at 16:30 was {v[0][0]}, {v[0][1]} and {v[0][2]}\% in SENSE and {v[1][0]}, {v[1][1]} and {v[1][2]}\% in Portugal, and after training at midnight it was negative under each score")


def test_matched_search():
    """Study P: the ten configurations of every stored search, fitted again and selected by one objective (library_matched_report.py)."""
    d = pd.read_csv(T.DATA / "library_matched.csv")
    s = pd.read_csv(T.DATA / "library_matched_summary.csv").set_index(["data", "network"], verify_integrity=True)
    assert len(d) == 60 and d.groupby(["data", "network"]).size().eq(10).all() and d.hourly_candidates.between(1, 9).all()
    same, daily = int((d.library == d.stored).sum()), int((d.library_spacing == 24).sum())
    every, both = int((d.every_hour_spacing == 1).sum()), int((d.midnight_noon_spacing == 1).sum())
    assert same >= 50 and daily >= 50 and every >= 50 and (s.every_hour_hourly >= 8).sum() >= 5 and both >= 40  # the first three predictions
    assert (s.every_hour_noon_lo > 0).sum() >= 4 and (s.every_hour_midnight_hi < 0).sum() >= 3  # the fourth
    by_data = d[d.midnight_noon_spacing == 1].groupby("data").size()
    noon, night = s.every_hour_noon, s.every_hour_midnight
    worse = s.every_hour_midnight_hi < 0
    assert (s.every_hour_noon_lo > 0).all() and sorted(worse[worse].index.get_level_values("data").unique()) == ["traffic"] and worse.sum() == 3
    assert ((s.every_hour_midnight_lo < 0) & (s.every_hour_midnight_hi > 0))[~worse].all()
    hourly = int(d.hourly_candidates.sum())
    c = pd.read_csv(T.DATA / "library_matched_candidates.csv")
    gap = (c.own / c.searched - 1).abs()
    first = (c.network == "NHITS") & (c.data == "load")  # the searches of the first example had run on two threads for each fit
    assert len(c) == 600 and (c.spacing == 1).sum() == hourly and gap[~first].max() < 2e-7 and first.sum() == 100
    says(SUPP, f"all {(~first).sum()} new fits returned the validation loss that the search had stored, to seven digits",
         rf"and {(gap[first] > 1e-6).sum()} of their 100 losses differ, {(gap[first] > 1e-3).sum()} of them by more than 0.1\%", "The selected configuration is nevertheless the same in all ten of these searches")
    assert (d[(d.network == "NHITS") & (d.data == "load")].library == d[(d.network == "NHITS") & (d.data == "load")].stored).all()
    says(SUPP, f"the new fits select the configuration that the search had kept in all {same} runs, with daily windows in {daily}",
         f"Scored at every hour, the selected configuration has hourly windows in {every} of the 60 runs. Scored at midnight and noon, it has them in {both}, in all {by_data['traffic']} runs on traffic and in {by_data['load']} of the 30 on load",
         rf"in all six combinations, by {noon.min():.0f} to {noon.max():.0f}\%. At midnight its error was {-night[worse].max():.0f} to {-night[worse].min():.0f}\% higher on traffic and not clearly different on load",
         f"Every search had drawn both spacings, and {hourly} of the 600 configurations have hourly windows", "The search thus prefers daily windows because of how it validates")
    says(MAIN, "The search prefers them because of how it validates",
         f"Scored at every hour, the selection had hourly windows in {every} of the 60 runs, and scored at midnight and noon in {both}, as we had predicted",
         rf"the selection at every hour had a {noon.min():.0f} to {noon.max():.0f}\% lower error at noon than the selection of the library in all six combinations, and a {-night[worse].max():.0f} to {-night[worse].min():.0f}\% higher error at midnight on traffic",
         f"the search chose it in {daily} of 60 runs")
    assert every == 59  # hourly windows once every configuration was validated at every hour


def test_direction_is_open():
    """The example after the proposition: one feature, trained at s with x(s) = 1 and x(t) = 2."""
    xs, xt, m, g = 1.0, 2.0, 1.0, 0.37
    direct = 2 * g * (xs * m - xt * m)
    terms = g * ((xt - m) ** 2 - (xs - m) ** 2 + xs**2 - xt**2)
    np.testing.assert_allclose([direct, terms], -2 * g)
    says(PAPER, r"training at $s$ gives $\Omega_i(s)-\Omega_i(t)=-2\sigma^2G$")


def test_eight_datasets():
    d = B.pick(B.ALL, study="domains").set_index(["setting", "trained", "model", "src"]).sort_index()
    one, alt = (d.loc[("selected", a)] for a in ("early", "both"))
    left = alt[clear(alt, "bias")]
    assert len(one) == len(alt) == 24 and one.bias_lo.min() > 0 and len(left) == 9 and left.bias.min() > 0
    m = one.bias.median(), alt.bias.abs().median()
    says(MAIN, rf"biased against the update in all 24 cases on eight datasets, by a median of {np.floor(m[0]):.0f}\% of the held-out error after validated training",
         rf"The median was {np.floor(m[0]):.0f}\% after validated training on few targets", "it was positive in all 24 cases", "biased against the update in all 24 cases",
         rf"reduced the median absolute bias from {m[0]:.1f} to {m[1]:.1f}\%",
         rf"its median over the 24 cases was {m[0]:.1f}\%", rf"The median absolute bias fell from {m[0]:.1f} to {m[1]:.1f}\%",
         "Nine of the 24 intervals still exclude zero after alternating, all on the side of the early forecast", "After training at the earlier origin, every interval lies above zero")
    alike = B.pick(B.ALL)[lambda q: q.trained.isin(["both", "random", "varied"])]  # every number of passes in every study
    assert {"domains", "main", "confirm", "default"} <= set(alike.study)
    apart = {(k, a): d.loc[(k, a)][lambda q: q.train * q.held < 0] for k in ("selected", "16") for a in ("early", "both")}
    assert all((apart[k, "early"].train < 0).all() for k in ("selected", "16"))  # the in-sample estimate favours the early forecast
    odd = apart["16", "both"].iloc[0]
    assert odd.held_lo < 0 < odd.held_hi
    says(SUPP, rf"the held-out benefit was ${odd.held:.1f}$\% and could not be distinguished from zero")
    n = {k: len(q) for k, q in apart.items()}
    assert n["selected", "both"] == 0 and n["16", "early"] == 15 and n["16", "both"] == 1, n
    says(SUPP, f"had opposite signs in {n['selected', 'early']} of the 24 cases", "After alternating, the signs agreed in all 24", "they differed in 15 cases and in one")
    cases = alt.xs("cases", level="src").bias
    assert cases.min() > alt.drop("cases", level="src").bias.abs().max()
    # the gap between the two percentage benefits after alternating (appendix on the two measures)
    clear_bias, clear_gap = alt[(alt.bias_lo > 0) | (alt.bias_hi < 0)], alt[(alt.gap_lo > 0) | (alt.gap_hi < 0)]
    assert len(alt) == 24 and len(clear_bias) == 9 and len(clear_gap) == 2 and set(clear_gap.index.get_level_values("src")) == {"cases"}
    g = clear_gap.droplevel("src").loc[["t0", "t3"]]
    says(MAIN, rf"fell from a median of {one.gap.median():.1f} points to {alt.gap.median():.1f}", rf"only for COVID-19 cases with two of the three models ({g.gap.t0:.1f} and {g.gap.t3:.1f} points)")
    says(SUPP, rf"both for COVID-19 cases ({g.gap.t0:.1f} points, {g.gap_lo.t0:.1f} to {g.gap_hi.t0:.1f}, with T0~gamma and {g.gap.t3:.1f} points, {g.gap_lo.t3:.1f} to {g.gap_hi.t3:.1f}, with TimesFM~3.0)",
         rf"The median gap fell from {one.gap.median():.1f} points after training at the earlier origin to {alt.gap.median():.1f} after alternating")
    part = (clear_bias.acquired * clear_bias.held / 100) / clear_bias.bias
    says(SUPP, rf"this product made up {100 * part.min():.0f} to {100 * part.max():.0f}\% of the bias (median {100 * part.median():.0f}\%)")
    good, first = alt[alt.held_lo > 0], one[one.held_lo > 0]
    share, before = 100 * good.train / good.held, 100 * first.train / first.held
    assert len(good) == 19 and len(first) == 11
    says(SUPP, rf"the in-sample benefit was a median of {share.median():.0f}\% of the held-out one ({share.min():.0f} to {share.max():.0f}\%), against {before.median():.0f}\% in the eleven such cases")
    mean = lambda q: ((q.acquired + q.acquired_late) / 2).median()  # noqa: E731  # optimism over both origins, each relative to its own loss
    level = [mean(d.loc[("16", a)]) for a in ("early", "both")]
    says(SUPP, rf"mean optimism over the two origins was {level[0]:.1f}\% of the held-out loss after training at the earlier origin only and {level[1]:.1f}\% when the origin alternated")
    t0 = one.loc[("t0", "noaa")]
    says(MAIN, rf"updating reduced the CRPS of T0~gamma by {t0.train:.1f}\% in-sample and by {t0.held:.1f}\% held out")
    electric = one.index.get_level_values("src").isin(list(T.SOURCES))
    says(SUPP, rf"the median absolute bias fell from {one[~electric].bias.median():.1f} to {alt[~electric].bias.abs().median():.1f}\%")
    w = pd.read_csv(T.DATA / "bias_weighting.csv").set_index(["weights", "metric", "model", "source"]).sort_index()
    cut = w.loc[("series_and_dates", "reduction")]
    assert len(cut) == 24 and cut.value.min() > 0 and w.loc[("dates_only", "fixed")].lo.min() > 0
    says(SUPP, f"reduced the absolute bias in all 24 comparisons, and the paired intervals for the reduction excluded zero in {(cut.lo > 0).sum()}")
    same = d.loc[("shared", "early")].bias.median(), d.loc[("shared", "both")].bias.abs().median()
    says(SUPP, rf"share one number of passes in each fold ({same[0]:.1f} against {same[1]:.1f}\%)")


def test_eight_datasets_later():
    """What training at the earlier origin costs an update on later dates."""
    e = pd.read_csv(T.HERE.parent / "domains/tables/estimates.csv", dtype={"stage": str}).set_index(["stage", "arm", "metric", "model", "source"]).sort_index()
    train, held = (e.loc[("selected", "fixed", k)].value for k in ("train", "held"))
    later, base = (e.loc[("later", a, "benefit")].value for a in ("fixed", "base"))
    near, far = (abs(x - later) for x in (held, train))
    says(MAIN, f"the held-out benefit still missed the benefit on later dates by a median of {near.median():.1f} percentage points")
    says(SUPP, f"It missed it by {near.median():.1f} percentage points in the median, against {far.median():.1f}, and was closer in {(near < far).sum()} of 24 comparisons",
         f"had the wrong sign in {(train * later < 0).sum()} comparisons and the held-out benefit in seven")
    assert (held * later < 0).sum() == 7
    change = e.loc[("later", "fixed", "change_in_benefit")]
    np.testing.assert_allclose(change.value, later - base, atol=1e-6)
    assert len(change) == 24 and (change.hi < 0).sum() == 10 and not (change.lo > 0).any()
    says(MAIN, "clearly reduced the benefit of updating in ten of the 24 cases and clearly raised it in none")
    says(SUPP, "Ten of the 24 intervals for its change lie below zero and none above", "reduced the benefit of updating in ten of 24 cases and raised it in none")
    loss = {(a, k): e.loc[("later", a, m)].value for a in ("base", "fixed", "alternate") for k, m in (("early", "early"), ("late", "midnight"))}
    better = {(a, k): 100 * (1 - loss[a, k] / loss["base", k]) for a in ("fixed", "alternate") for k in ("early", "late")}
    shop = {k: v["bolt", "favorita"] for k, v in better.items()}
    says(MAIN, rf"fine-tuning at the earlier origin had improved the early forecast by {shop['fixed', 'early']:.1f}\% and the update by only {shop['fixed', 'late']:.1f}\%",
         rf"the two improved by {shop['alternate', 'early']:.1f} and {shop['alternate', 'late']:.1f}\%")
    says(SUPP, rf"the early forecast improved by {shop['fixed', 'early']:.1f}\% and the update by {shop['fixed', 'late']:.1f}\%")
    up = better["fixed", "early"], better["fixed", "late"]
    says(SUPP, rf"It reduced the CRPS of the early forecast in {(up[0] > 0).sum()} comparisons and of the update in {(up[1] > 0).sum()}, by medians of {up[0].median():.1f}\% and {up[1].median():.1f}\%")
    speed = held.xs("seattle", level="source"), later.xs("seattle", level="source")
    assert speed[0].max() < 0
    says(SUPP, rf"suggested that updating raises CRPS by {-speed[0].max():.1f} to {-speed[0].min():.1f}\%, although it later reduced it by {speed[1].min():.1f} to {speed[1].max():.1f}\%")
    gain = 100 * (1 - loss["alternate", "late"] / loss["fixed", "late"])
    np.testing.assert_allclose(gain, e.loc[("later", "contrast", "midnight")].value, atol=1e-6)
    early = 100 * (loss["alternate", "early"] / loss["fixed", "early"] - 1)
    odd = early.abs().idxmax()
    assert odd == ("t3", "cases") and early[odd] < 0
    says(MAIN, rf"lowered the CRPS of the update in {(gain > 0).sum()} of the 24 cases compared with training at the earlier origin only, by a median of {gain.median():.1f}\% and by up to {gain.max():.1f}\%",
         rf"changed by at most {early.drop(odd).abs().max():.1f}\% in all but one case, in which it fell by {-early[odd]:.1f}\%", f"improved the update in {(gain > 0).sum()} of 24 cases",
         f"improved the update in {(gain > 0).sum()} of the 24 cases, at almost no cost to the early forecast")
    says(SUPP, rf"Alternating reduced the CRPS of the update in {(gain > 0).sum()} of 24 comparisons, by a median of {gain.median():.1f}\%. The early forecast changed by at most {early.drop(odd).abs().max():.1f}\% in all but one")
    both_better = (better["fixed", "early"] > 0) & (better["fixed", "late"] > 0)
    assert both_better[change.hi < 0].sum() == 10
    says(MAIN, "and in all ten both forecasts had improved")


def test_reversed_decisions():
    every, d = B.pick(B.ALL), T.distinct()
    zones = every.setting == "seven zones"
    assert len(every) == len(d) + zones.sum() + 35 and set(every.study[zones]) == {"confirm"}
    kept = every[~zones].drop(index=d.index)  # the repeats come from selection rules that chose the same number of passes in every fold
    assert len(kept) == 35 and set(kept.study) == {"domains"} and not kept.setting.str.isdigit().any()
    early = d[d.trained.str.startswith("early")]  # whatever the loss window, the positions and the length of the history
    helps = early[early.held_lo > 0]
    found = T.reversed_decisions()
    assert len(found) == 16 and (found.held > 0).all() and (found.trained == "early").all() and (found.axis == "origin").all()
    assert found.groupby(["model", "src"]).ngroups == 8 and set(found.src) == {"sense", "uci", "gfc12"}
    says(SUPP, "The 16 come from eight pairs of model and dataset, all with electricity data")
    against = d[d.bias < 0]
    assert (against.held_hi < 0).sum() == 1 and not ((d.held_hi < 0) & (d.train > 0)).any()  # the opposite error and why it could hardly occur
    says(SUPP, f"only one of the {len(against)} comparisons with a negative bias had a held-out interval below zero")
    context = B.ALL[B.ALL.axis != "origin"]
    says(SUPP, f"We searched {len(d)} comparisons", "Sixteen comparisons qualify", "In 16 comparisons, the in-sample backtest clearly rejected", f"In {len(early)} of the {len(d)} the model had been trained at the earlier origin only",
         f"lay above zero in {len(helps)} of these and below zero in {(early.held_hi < 0).sum()}. The in-sample benefit was negative in {(helps.train < 0).sum()} of the {len(helps)}", f"None of the {len(context)} comparisons of context lengths")
    assert not (clear(context, "train") & clear(context, "held") & (context.train * context.held < 0)).any()
    single = B.fixed()
    single = single[~single.model.str.startswith("rank")]
    more = single[clear(single, "train") & clear(single, "held") & (single.train * single.held < 0)]
    assert len(single) == 5600 and (more.held > 0).all()
    says(SUPP, f"The table leaves out the {len(single):,} single settings", f"Another {len(more)} of these would qualify")
    assert (found[["train_lo", "train_hi", "held_lo", "held_hi"]].abs() < 0.05).any(axis=1).any()  # "Limits shown as 0.0 lie just beyond zero"


def test_two_factors():
    f = B.compared()
    lost = 100 * f.bias / f.acquired
    assert len(f) == 40 and lost.max() > 97 and round(f.acquired.min()) == 1
    says(SUPP, "of Equation~\\eqref{eq:bias} for 40 comparisons",
         rf"The optimism acquired ranged from {f.acquired.min():.0f} to {f.acquired.max():.0f}\% of the held-out loss and the share lost at the other origin from {lost.min():.0f}\% to almost all of it")
    assert np.log(f.acquired).std() > 2 * np.log(lost).std()  # "differ more in the optimism acquired than in the share of it that is lost"
    assert len(B.pick(B.ALL, study="grid", trained="early")) == 28


def test_ridge_shares():
    near = [T.ridge_share(s, False, extra=1) for s in T.SOURCES]
    end = [T.ridge_share(s, False) for s in T.SOURCES]
    assert all(30 <= x <= 40 for x in near) and max(end) < 10
    says(MAIN, "about a third of the optimism is left after half an hour and less than a tenth at midnight")
    says(SUPP, rf"which uses the observed outcomes, leaves {end[0]:.0f} and {end[1]:.0f}\% for the same regressions")
    a, b, c, e = (T.ridge_share(s, False, lam=v) for v in (10.0, 0.1) for s in T.SOURCES)
    says(SUPP, rf"with $\lambda=10$, {a:.0f}\% was left at midnight in SENSE and {b:.0f}\% in Portugal",
         rf"with $\lambda=0.1$, {c:.0f}\% and {e:.0f}\%")


def test_ridge_terms():
    d = pd.concat({s: T.ridge_terms(s) for s in T.SOURCES}, names=["src"])
    one = d.xs("all", level="dates").loc[(slice(None), slice(None), ["early", "late"]), :]
    assert len(one) == 12 and (one.distance * one["size"] < 0).all() and (one.distance * one["sum"] > 0).all()
    back = 100 * (one["size"] / one.distance).abs()
    says(SUPP, f"the distance term was {one.distance.abs().min() / 100:.1f} to {one.distance.abs().max() / 100:.1f} times this optimism",
         rf"took back {back.min():.0f} to {back.max():.0f}\% of it",
         rf"The sum of the two terms, {one['sum'].abs().min():.0f} to {one['sum'].abs().max():.0f}\%, was close to the "
         rf"{one.measured.abs().min():.0f} to {one.measured.abs().max():.0f}\% measured by cross-fitting")
    u, s = (d.loc[(k, 1.0, "early", "all")] for k in ("uci", "sense"))
    says(MAIN, rf"puts the share lost at midnight at {s['sum']:.0f}\% in SENSE and {u['sum']:.0f}\% in Portugal, against {s.measured:.0f} and {u.measured:.0f}\% measured")
    says(SUPP, rf"For $\lambda=1$ it leaves {100 - s['sum']:.0f}\% of the optimism at midnight in SENSE and {100 - u['sum']:.0f}\% in Portugal")
    assert all(0.35 < -k["size"] / k.distance < 0.45 for k in (u, s))  # "about two fifths"
    each = d.xs(("both", "all"), level=("design", "dates"))
    assert each.distance.abs().max() < 1e-6
    says(SUPP, rf"left a norm term of ${T.num(each['size'].min())}$ to {each['size'].max():.1f}\%",
         rf"Cross-fitting gave ${each.measured.min():.1f}$ to {each.measured.max():.1f}\%")
    at_one = each.xs(1.0, level="lam")
    assert at_one["sum"].abs().max() < 1 and 2 < at_one.measured.abs().max() < 3
    half = pd.concat([d.xs(("divided", k), level=("design", "dates")) * v for k, v in (("early", 1), ("late", -1))])
    says(SUPP, rf"a difference of {half['sum'].min():.0f} to {half['sum'].max():.0f}\% toward their own origin "
         rf"({half.measured.min():.0f} to {half.measured.max():.0f}\% measured)")
    every = d.xs(("all", "all"), level=("design", "dates"))["sum"]
    says(SUPP, rf"the predicted difference was {every.min():.1f} to {every.max():.1f}\%")
    q = pd.concat([pd.read_csv(T.DATA / f"ridge_terms_{s}.csv") for s in T.SOURCES]).query("fixed and design == 'early'")
    np.testing.assert_allclose(q.distance, -q["size"], rtol=1e-6)  # one column per reading: both terms cancel
    assert q.distance.min() > 0


def test_ridge_agreement():
    worst = []
    for s in T.SOURCES:
        d = pd.read_csv(T.DATA / f"ridge_{s}.csv")
        for trained, own in (("16:30", 0), ("00:00", 15)):
            q = d[(~d.fixed) & (d.share == 1) & (d.lam == 1) & (d.trained == trained)].set_index("extra").loc[-1:15]
            assert len(q) == 17
            a, b = q.predicted - q.inside, q.held - q.inside
            worst.append((100 * (a / a[own] - b / b[own])).abs().max())
    assert max(worst) < 5
    says(SUPP, "agrees with cross-fitting (open circles) to within five percentage points. Shading", f"was within {max(worst):.1f} percentage points of the cross-fitted share")


def test_ridge_formula():
    d = pd.concat([pd.read_csv(T.DATA / f"ridge_{s}.csv").assign(src=s) for s in T.SOURCES])
    error = 100 * (d.predicted / d.held - 1).abs()
    says(SUPP, rf"by {error.median():.2f}\% in the median over all settings and origins and by at most {error.max():.1f}\%")


def test_shares_of_optimism():
    far, low, back = [], [], []
    for key, c in CURVES.items():
        for arm, end in (("incumbent", 15), ("midnight", -1)):
            far.append(c.loc[(arm, "share", end)].value)
            low.append(c.loc[(arm, "share")].value.min())
            back += [(*key, arm)] if far[-1] > low[-1] else []
    v = {s: CURVES[s, "c2"].loc[("midnight", "share")].value for s in T.SOURCES}
    assert round(v["sense"][7]) == round(v["uci"][7]) and all(v[s][7] < 50 and 78 < v[s][-1] < 85 for s in v)
    says(PAPER, rf"falls to between {min(low):.0f} and {max(low):.0f}\% of the peak elsewhere")
    says(SUPP, rf"At the far end of the evening, the two networks (CRPS) still have {min(far):.0f} to {max(far):.0f}\% of it")
    assert len(low) == 8 and len(back) == 7 and ("uci", "bolt", "incumbent") not in back
    says(SUPP, rf"the share left falls to between {min(low):.0f} and {max(low):.0f}\% and then rises again", "The one exception is Chronos-Bolt Tiny in Portugal after training at 16:30")
    says(SUPP, rf"it was {v['sense'][0]:.0f}\% and {v['uci'][0]:.0f}\%", rf"{v['sense'][7]:.0f}\% in both",
         rf"was {v['sense'][-1]:.0f}\% in SENSE", rf"and {v['uci'][-1]:.0f}\% in Portugal")


def test_layout():
    d = pd.read_csv(T.DATA / "positions.csv")
    d = d[(d.metric == "retained_pct") & (d.extra == 15)].set_index(["source", "model", "view"]).value
    small = [m for m in d.index.levels[1] if m != "bolt"]
    assert max(d[s, m, "actual"] for s in T.SOURCES for m in small) < 10.5
    assert min(d[s, m, "aligned"] for s in T.SOURCES for m in small) > 90
    b = {(s, v): f"{d[s, 'bolt', v]:.0f}" for s in T.SOURCES for v in ("actual", "aligned", "mask")}
    says(SUPP, rf"it rose from {b['sense', 'actual']} to {b['sense', 'mask']}\% in SENSE and from {b['uci', 'actual']} to {b['uci', 'mask']}\% in Portugal",
         rf"kept {b['sense', 'aligned']}\% in SENSE and {b['uci', 'aligned']}\% in Portugal",
         rf"in SENSE it raises the share from {b['sense', 'actual']} to {b['sense', 'mask']}\%")
    assert max(abs(d[s, m, "mask"] - d[s, m, "actual"]) for s in T.SOURCES for m in small) < 3.5  # "hardly changed"


def test_model_combinations():
    d = B.pick(B.ALL, study="grid")
    assert d.groupby(["trained", "model", "src"]).size().eq(2).all()
    g = d.groupby(["trained", "model", "src"]).bias.mean()  # both learning-rate schedules of a model share its data and folds
    pre = g[g.index.isin(MODELS, level="model")]
    early, late, windows = (pre[k] for k in ("early", "late", "windows"))
    assert len(early) == len(late) == 10 and early.min() > 0 and late.max() < 0
    says(MAIN, "the bias was positive in all ten combinations after training at 16:30 and negative in all ten after training at midnight")
    line, patch = (sorted(g["early", m]) for m in ("linear", "patch"))
    assert f"{line[0]:.1f}" == f"{line[1]:.1f}"
    says(SUPP, rf"{line[0]:.1f}\% in both datasets for the linear model and {patch[0]:.1f} and {patch[1]:.1f}\% for the PatchTST variant",
         rf"between {early.min():.1f} and {early.max():.1f}\% with a median of {early.median():.1f}\%",
         rf"between {signed(late.min())} and {signed(late.max())}\% with a median of {signed(late.median())}\%",
         rf"between {signed(windows.min())} and {windows.max():.1f}\%",
         f"excluded zero in all 28 rows of Table~\\ref{{tab:crossmodels}} after training at 16:30 and in {clear(d[d.trained == 'late'], 'bias').sum()} of 28 after training at midnight")
    assert (d[d.trained == "early"].bias_lo > 0).all()


def test_shares_of_dates():
    """The bias of the dates trained at each origin, and of all dates, by the share trained at 16:30."""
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
    says(MAIN, rf"the median bias of five pretrained configurations on the two electricity datasets was {half[0]:.1f}\% for the first group and {signed(half[1])}\% for the second",
         rf"the two offset each other and left {half[2]:.1f}\%")
    says(SUPP, rf"the medians over the ten pretrained combinations were {half[0]:.1f} and {signed(half[1])}\%, and {half[2]:.1f}\% over all dates")
    a, b = ({x: large(d.loc[(k, "flat", f"bias_{x}")]).value.median() for x in at} for k in ("at_1630", "at_midnight"))
    says(SUPP, rf"was {a[90]:.1f}\% for the dates trained at 16:30 when they were 90\% of all dates and {a[10]:.1f}\% when they were 10\%",
         rf"For the dates trained at midnight it was {signed(b[10])}\% when they were 90\% and {signed(b[90])}\% when they were 10\%")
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
         rf"was {more.min():.0f} to {more.max():.0f}\% higher without any date trained there than with all dates")
    left = large(q.loc[("flat", "left_70")].value)
    says(SUPP, rf"the pretrained configurations kept a median of {left.median():.0f}\% of the bias of 16:30 alone (range {left.min():.0f} to {left.max():.0f})")
    assert 45 < left.median() < 56  # "about half of the bias was left"
    # the ridge regressions
    r = pd.concat(pd.read_csv(T.DATA / f"ridge_shares_{s}.csv") for s in T.SOURCES).query("lam == 1").groupby(["src", "dates", "share"]).mean(numeric_only=True)
    r = r.assign(gap=r.distance + r["size"], found=r.measured_early - r.measured_late).assign(late=lambda q: q.expected_early - q.gap)
    first, second = r.xs("at_1630", level="dates"), r.xs("at_midnight", level="dates")
    lost = pd.concat([first.gap / first.expected_early, -second.gap / second.late]) * 100, pd.concat([first.found / first.measured_early, -second.found / second.measured_late]) * 100
    assert len(lost[0]) == 20
    says(SUPP, rf"each group loses {lost[0].min():.0f} to {lost[0].max():.0f}\% of its optimism at the other origin according to the proposition with $\lambda=1$ ({lost[1].min():.0f} to {lost[1].max():.0f}\% measured)")
    grown = {}
    for k in ("gap", "found"):
        whole = r.xs("all", level="dates")[k].unstack()
        grown[k] = pd.concat([first[k].unstack()[10] / whole[100], second[k].unstack()[90] / whole[0]])
    says(SUPP, f"to {grown['gap'].min():.1f} to {grown['gap'].max():.1f} times its value at a single origin for a group of 10\\% ({grown['found'].min():.1f} to {grown['found'].max():.1f} times measured)")
    g = B.pick(B.ALL, study="grid")
    one, new = (g[g.trained == k].bias.abs().median() for k in ("70% early", "varied"))
    says(SUPP, rf"reduced the median absolute bias from {one:.1f} to {new:.1f}\% relative to fixed origins")


def test_alternating_targets():
    d = pd.read_csv(T.DATA / "bias_targets.csv", dtype={"stage": str}).query("arm == 'alternate'").set_index(["stage", "half", "model", "source"]).sort_index()
    first, second = (d.loc[("1", h)].value for h in ("first_early", "first_update"))
    assert len(first) == 24 and (first > 0).all()
    says(SUPP, f"had a positive bias in all 24 comparisons and those trained at the later origin a negative one in {(second < 0).sum()}")
    a, b, diff = (d.loc[("16", h)] for h in ("first_early", "first_update", "contrast"))
    flipped, apart = (a.value * b.value < 0).sum(), ((diff.lo > 0) | (diff.hi < 0)).sum()
    assert (flipped, apart) == (6, 1)
    says(SUPP, "After 16 passes the signs of the halves differed in six, and one of the 24 intervals for the difference excluded zero")


def test_temperature():
    small = B.one("bias", study="main", src="noaa", model="bolt_tiny", trained="early")
    large = B.one("bias", study="domains", src="noaa", model="bolt", trained="early", setting="selected")
    train, held = (B.one(m, study="main", src="noaa", model="bolt_tiny", trained="early").value for m in ("train", "held"))
    assert 5.5 < held / train < 6.5  # "six times as large"
    says(SUPP, rf"the bias against the update was {small.value:.1f}\% (95\% interval {interval(small)}). The in-sample benefit was still positive, at {train:.1f}\%",
         rf"The bias is much larger than the {large.value:.1f}\% of the same model on the same targets")


def test_validation_at_one_origin():
    d = B.pick(B.ALL, study="domains", setting="early_selection").set_index("trained")
    one, alt = d.loc["early"], d.loc["both"]
    usual = B.pick(B.ALL, study="domains", setting="selected", trained="early").bias.median()
    every = pd.read_csv(T.HERE.parent / "domains/tables/validation.csv")
    v = every.query("arm == 'fixed'")
    assert len(one) == 24 and one.bias_lo.min() > 0
    says(SUPP, f"the last checkpoint for {(every.selected == 16).sum()}, {(v.selected == 16).sum()} of which had trained at the earlier origin only",
         f"changed {(v.selected != v.early_selection).sum()} of the {len(v)} fits",
         rf"between {one.bias.min():.1f} and {one.bias.max():.1f}\%, and its median hardly moved, from {usual:.1f} to {one.bias.median():.1f}\%",
         rf"The alternating schedule kept a median absolute bias of {alt.bias.abs().median():.1f}\%")


def test_default_budget():
    keys = dict(study="default", model="bolt_tiny")
    s, u = both("bias", trained="early", **keys)
    assert f"{s.value:.1f}" == f"{u.value:.1f}" and min(s.lo, u.lo) > 0
    says(MAIN, rf"After training at 16:30 only, the bias was then {s.value:.1f}\% in both datasets")
    d = B.pick(B.ALL, **keys)
    assert d[d.trained == "early"].bias_min.min() > 0  # "positive in each of the four repetitions"
    late = both("bias", trained="late", **keys)
    rest = d[d.trained.isin(["random", "windows"])].bias.abs().max()
    assert all(x.hi < 0 for x in late)
    held, train = ([x.value for x in both(m, trained="early", **keys)] for m in ("held", "train"))
    assert min(train[0], held[0]) > 0 > max(train[1], held[1])
    fits = pd.read_csv(T.DATA / "fits_default.csv").query("model == 'bolt_tiny' and arm == 'early'")
    passes = 1000 * 32 / fits.n
    assert 1.5 < passes.min() < passes.max() < 2.5  # "about two passes over a year of days"
    says(MAIN, rf"or with random origins, the bias stayed within {np.ceil(10 * rest) / 10:.1f}\% of zero")
    small = [x.value for k, m in (("default", "bolt_tiny"), ("chronos2", "c2")) for x in both("bias", study=k, model=m, trained="early")]
    says(MAIN, rf"With default budgets the bias was {min(small):.0f} to {max(small):.0f}\%, and random origins largely avoided it",
         rf"and {min(small):.0f} to {max(small):.0f}\% with default budgets, and the bias was close to zero when training drew its origins at random",
         rf"The {min(small):.0f} to {max(small):.0f}\% thus belong to a default budget combined with a single training origin")
    says(SUPP, rf"the bias was {s.value:.1f}\% in SENSE ({interval(s)}) and in Portugal ({interval(u)})",
         rf"After training at midnight it was {signed(late[0].value)} and {signed(late[1].value)}\%", rf"it stayed within {np.ceil(10 * rest) / 10:.1f}\% of zero",
         rf"the update lowered CRPS by {held[0]:.1f}\% in SENSE and raised it by {-held[1]:.1f}\% in Portugal")
    assert train[0] < held[0] and train[1] < held[1]


def test_default_chronos2():
    keys = dict(study="chronos2", model="c2", trained="early")
    g, over, held, train = (both(m, **(keys | k)) for m, k in (("bias", {}), ("bias", {"axis": "context 96"}), ("held", {}), ("train", {})))
    fits = pd.read_csv(T.DATA / "fits_chronos2.csv")
    passes = 1000 * 256 / fits.n
    assert len(fits) == 10 and all(x.lo > 0 for x in g)
    text = rf"{g[0].value:.1f}\% in SENSE ({interval(g[0])}) and {g[1].value:.1f}\% in Portugal ({interval(g[1])})"
    says(MAIN, f"Chronos-2 passes each target {passes.min():.0f} to {passes.max():.0f} times at the default settings of its library, at a tenth of the learning rate, "
         rf"and its bias was {g[0].value:.1f} and {g[1].value:.1f}\%. This is about a quarter of the held-out benefit in SENSE and half of it in Portugal")
    assert 0.2 < g[0].value / held[0].value < 0.3 and 0.45 < g[1].value / held[1].value < 0.55 and min(x.value for x in train) > 0
    says(SUPP, f"so each target is passed {passes.min():.0f} to {passes.max():.0f} times", f"the bias was {text}",
         rf"{held[0].value:.1f}\% held out against {train[0].value:.1f}\% in-sample in SENSE and {held[1].value:.1f}\% against {train[1].value:.1f}\% in Portugal",
         rf"over the last 96 readings by {-over[0].value:.1f}\% ({interval(over[0], -1)}) and {-over[1].value:.1f}\% ({interval(over[1], -1)})")


def test_later_dates():
    d = pd.read_csv(T.DATA / "later_default.csv").set_index(["src", "arm", "metric"]).sort_index()
    s, u = (d.loc[(k, "early", "total")] for k in T.SOURCES)
    assert s.lo < 0 < s.hi and u.hi < 0
    same = d.xs("same", level="metric").value
    assert same.loc[(slice(None), ["random", "windows"])].min() > 4
    assert min(d.loc[(k, a, "total")].lo for k in T.SOURCES for a in ("random", "windows")) > 0  # "still beat its early forecast"
    total = d.xs("total", level="metric").value
    rest = total[total.index.get_level_values("arm") != "early"]
    says(SUPP, rf"no clear difference in SENSE ({s.value:.1f}\%, {interval(s)}) and raised CRPS by {-u.value:.1f}\% in Portugal ({interval(u, -1)})",
         rf"still beat its early forecast, by {rest.min():.1f} to {rest.max():.1f}\%")
    change = d.xs("early_change", level="metric").value
    says(MAIN, rf"random origins raised the CRPS of Chronos-Bolt Tiny at 16:30 by {change['sense', 'random']:.1f} and {change['uci', 'random']:.1f}\%")
    says(SUPP, rf"was {change['sense', 'random']:.1f}\% higher in SENSE and {change['uci', 'random']:.1f}\% higher in Portugal than after training at 16:30 only")


def test_dip():
    at, other, free = [], [], []
    for c in CURVES.values():
        k = c.loc[("incumbent", "kink_in")]
        at.append(k.value[0])
        other.append(k.value.drop(0).abs().max())
        free.append(abs(c.loc[("uniform", "kink_in", 0)].value))
        assert k.lo[0] > 0
    assert max(free) < 0.25
    says(SUPP, rf"the dip there was {min(at):.1f} to {max(at):.1f}\%", rf"Elsewhere it was at most {max(other):.1f}\% in absolute value")
    d = T.studies("default").xs(("bolt_tiny", "early", 1.0, 1), level=("model", "arm", "share", "stage"))
    a, b, c, e = (d.loc[(s, k)] for k in ("kink_in", "kink_out") for s in T.SOURCES)
    says(SUPP, rf"was then {a.value:.1f}\% in SENSE ({a.lo:.1f} to {a.hi:.1f}) and {b.value:.1f}\% in Portugal ({b.lo:.1f} to {b.hi:.1f}) in-sample",
         rf"{c.value:.1f}\% ($-{-c.lo:.1f}$ to {c.hi:.1f}) and {e.value:.1f}\% ({e.lo:.1f} to {e.hi:.1f}) held out")


def test_confirmation():
    d = pd.read_csv(T.DATA / "confirm.csv").set_index(["src", "arm", "passes", "metric"], verify_integrity=True).sort_index()
    c = pd.read_csv(T.DATA / "bias_contrasts.csv").query("model == 'tfm25'").set_index(["check", "src", "passes"], verify_integrity=True).sort_index()
    sets = ("m_dense", "gfc12")
    keys = dict(study="confirm", model="tfm25")
    r = lambda metric, trained="early", passes=8, setting="all": both(metric, sets, trained=trained, passes=passes, setting=setting, **keys)  # noqa: E731
    g, night, free, held, train = r("bias"), r("bias", "late"), r("bias", "random"), r("held"), r("train")
    later = [d.loc[(s, "early", 8, "later")].value for s in sets]
    rest = {(t, n): B.one("bias", src="gfc12", trained=t, passes=n, setting="seven zones", **keys) for t in ("early", "late", "random") for n in (1, 2, 4, 8)}
    says(MAIN, rf"training at 16:00 left a bias against the midnight update of {g[0].value:.0f}\% ({interval(g[0], d=0)}) for traffic and {g[1].value:.0f}\% ({interval(g[1], d=0)}) for load",
         rf"The bias turned negative after training at midnight and shrank to {free[0].value:.1f} and {free[1].value:.1f}\% with random origins")
    assert free[0].lo < 0 < free[1].lo and all(x.lo > 0 for x in g) and all(x.hi < 0 for x in night)
    assert rest["early", 8].lo > 0 > rest["late", 8].hi and rest["random", 8].value < rest["early", 8].value / 2  # the hypotheses hold in the other zones
    share = [100 * f.value / x.value for f, x in zip(free, g, strict=True)]
    assert max(share) < 50
    same = [c.loc[(f"one weight for similar zones, {t}", "gfc12", 8)] for t in ("early", "late", "random")]
    assert all(np.isclose(x.value, y.value) for x, y in zip(same, (g[1], night[1], free[1]), strict=True))
    alike = {n: c.loc[("similar zones alone, early", "gfc12", n)].value for n in (1, 8)}
    assert rest["early", 2].value < alike[1] < rest["early", 4].value
    says(SUPP, rf"the bias was {g[0].value:.1f}\% for traffic and {g[1].value:.1f}\% for load",
         rf"it was {signed(night[0].value)} and {signed(night[1].value)}\%",
         rf"it was {free[0].value:.1f} and {free[1].value:.1f}\%, or {share[0]:.0f} and {share[1]:.0f}\% of the bias",
         rf"to {interval(same[0], d=0)}\%",
         rf"Their bias was {alike[1]:.1f}\% after one pass and {alike[8]:.1f}\% after eight",
         rf"it was {rest['early', 1].value:.1f}\% ({interval(rest['early', 1])}) and {rest['early', 8].value:.1f}\% ({interval(rest['early', 8])})",
         rf"after two passes ({rest['early', 2].value:.1f}\%) and four ({rest['early', 4].value:.1f}\%)",
         rf"waiting raises CRPS by {-train[1].value:.0f}\%. On held-out days waiting lowered it by {held[1].value:.0f}\%, and on later dates by {later[1]:.0f}\%",
         rf"which was {-held[0].value:.0f}\% worse than the early forecast both held out and on later dates. The in-sample backtest put this loss at {-train[0].value:.0f}\%")
    assert round(-later[0]) == round(-held[0].value)
    first = {(s, n): 100 * d.loc[(s, "early", n, "R_early")].value / d.loc[(s, "early", n, "share_early")].value for s in sets for n in (1, 2, 4, 8)}
    mean = {k: v * (1 - d.loc[(k[0], "early", k[1], "held")].value / 200) for k, v in first.items()}  # held-out loss over both origins
    lowest = [[min((1, 2, 4, 8), key=lambda n: v[s, n]) for s in sets] for v in (mean, first)]  # noqa: B023
    assert lowest == [[1, 1], [4, 1]], lowest
    stop, alone = r("bias", passes=1), r("bias", passes=4)[0]
    grown = [c.loc[("eight passes minus one", s, 8)] for s in sets]
    dip, wide, patch = ([d.loc[(s, a, 8, m)] for s in sets] for m, a in (("kink_in_8", "early"), ("kink_in_8", "random"), ("patch", "early")))
    says(MAIN, rf"would have stopped after one, with a bias of {stop[0].value:.0f} and {stop[1].value:.0f}\%")
    says(SUPP, rf"where the bias was {stop[0].value:.1f}\% ({interval(stop[0])}) for traffic and {stop[1].value:.1f}\% ({interval(stop[1])}) for load",
         rf"it was lowest after four passes for traffic, with a bias of {alone.value:.1f}\% ({interval(alone)}), and after one for load",
         f"by {grown[0].value:.1f} points ({interval(grown[0])}) for traffic and by {grown[1].value:.1f} ({interval(grown[1])}) for load",
         rf"was {dip[0].value:.1f} and {dip[1].value:.1f}\% higher than at 16:00", rf"There it was {wide[0].value:.1f} and {wide[1].value:.1f}\%, again the largest",
         f"by {patch[0].value:.2f} ({interval(patch[0], d=2)}) for traffic and {patch[1].value:.2f} ({interval(patch[1], d=2)}) for load")
    fall = [100 * (1 - d.loc[(s, "random", 8, "R_late")].value / d.loc[(s, "random", 8, "R_early")].value) for s in sets]
    assert fall[0] < 12 and 25 < fall[1] < 33  # "nearly level for traffic and falls by about 30% from 16:00 to midnight for load"
    assert all(d.loc[(s, a, 8, "kink_in_excess")].lo > 0 for s in sets for a in ("early", "random"))


def test_crossed():
    new, old = ("m_dense", "gfc12"), tuple(T.SOURCES)
    every = new + old

    def tiny(m, src, passes):
        if src in new:
            return B.one(m, study="crossed", src=src, model="bolt_tiny", trained="early", passes=passes).value
        return B.one(m, study="passes", src=src, model="bolt_tiny", trained="early", setting="0.25 of the days", passes=passes).value

    def tfm(m, src, passes, share="0.25"):
        keys = dict(study="confirm", setting="all") if src in new else dict(study="crossed", setting=f"{share} of the days")
        return B.one(m, src=src, model="tfm25", trained="early", passes=passes, **keys)

    one, eight = ([tfm("bias", s, k).value / tiny("bias", s, k) for s in every] for k in (1, 8))
    assert min(one) > 3.5 and max(one) < 6.5 and min(eight) > 3.5 and max(eight) < 9.5  # "four to six times", "four to nine times"
    assert all(tfm("bias", s, k).lo > 0 for s in every for k in (1, 2, 4, 8))
    data = [f(s) / f(q) for f in (lambda s: tiny("bias", s, 1), lambda s: tfm("bias", s, 1).value) for s in new for q in old]
    assert min(data) > 1.5 and max(data) < 4.5  # "two to four times as large for traffic and load"
    learnt, small = ([f(s) for s in every] for f in (lambda s: tfm("acquired", s, 1).value, lambda s: tiny("acquired", s, 1)))
    kept, other = ([f(s) for s in every] for f in (lambda s: tfm("kept", s, 8).value, lambda s: tiny("kept", s, 8)))
    assert all(x < y for x, y in zip(kept, other, strict=True))
    says(SUPP, rf"was {learnt[0]:.0f}\% of the held-out loss for traffic, {learnt[1]:.0f}\% for load, {learnt[2]:.0f}\% in SENSE and {learnt[3]:.0f}\% in Portugal",
         rf"it was {small[0]:.0f}, {small[1]:.0f}, {small[2]:.0f} and {small[3]:.0f}\%", rf"{min(kept):.0f} to {max(kept):.0f}\% against {min(other):.0f} to {max(other):.0f}\%")
    few = [tfm("bias", s, k, "0.0625").value for k in (1, 8) for s in old]
    many = [tfm("bias", s, k).value for k in (1, 8) for s in old]
    says(SUPP, rf"its bias was {few[0]:.1f}\% in SENSE and {few[1]:.1f}\% in Portugal after one pass and {few[2]:.1f} and {few[3]:.1f}\% after eight, "
         rf"against {many[0]:.1f}, {many[1]:.1f}, {many[2]:.1f} and {many[3]:.1f}\% with a quarter")
    c = pd.read_csv(T.DATA / "crossed.csv").set_index(["model", "src", "share", "passes", "metric"], verify_integrity=True).sort_index()
    for s in old:
        mean = {k: sum(c.loc[("tfm25", s, 0.25, k, m)].value for m in ("out_early", "out_late")) for k in (1, 2, 4, 8)}
        assert min(mean, key=mean.get) == 2
    two = [tfm("bias", s, 2) for s in old]
    says(SUPP, rf"the bias was {two[0].value:.1f}\% in SENSE ({interval(two[0])}) and {two[1].value:.1f}\% in Portugal ({interval(two[1])})")
    q = B.pick(B.ALL, study="domains", trained="early")
    m = q.groupby("setting").bias.median()
    says(SUPP, rf"the median was {m['1']:.1f}\% after one pass and {m['8']:.1f}\% after eight")
    big = q[q.model.isin(["t0", "t3"]) & q.src.isin(old)].groupby("setting").bias
    says(SUPP, rf"their bias was {big.min()['1']:.1f} to {big.max()['1']:.1f}\% after one pass and {big.min()['8']:.1f} to {big.max()['8']:.1f}\% after eight")


def test_rates():
    d = B.fixed().query("trained == 'early, all leads' and passes == 8")
    low, high = (d[d.setting == f"{k:g} flat"].set_index(["src", "model"]).bias for k in (1e-5, 1e-3))
    says(SUPP, rf"left a bias of {low['sense', 'c2']:.1f}\% in SENSE and {low['uci', 'c2']:.1f}\% in Portugal",
         rf"of rank eight at the same rate left {low['sense', 'c2_lora']:.1f} and {low['uci', 'c2_lora']:.1f}\%, and at $10^{{-3}}$ it left "
         rf"{high['sense', 'c2_lora']:.1f} and {high['uci', 'c2_lora']:.1f}\%")


def test_summed_rate():
    """Optimism at equal summed learning rates, interpolated between the passes at a constant rate of 1e-5."""
    f = B.fixed()
    f = f[(f.trained == "early") & (f.acquired > 0)]
    curve = {k: q.sort_values("dose") for k, q in f[f.setting == "1e-05 flat"].groupby(["model", "src"])}

    def ratio(model, src, dose, acquired):
        q = curve[model, src]
        if not q.dose.min() * 0.999 <= dose <= q.dose.max() * 1.001:
            return np.nan
        return acquired / np.exp(np.interp(np.log(dose), np.log(q.dose), np.log(q.acquired)))

    names = f.model.unique()
    names = [m for m in names if not m.startswith("rank")]
    assert len(names) == 7
    out = {}
    for setting in ("1e-05 linear", "1e-06 flat", "0.0001 flat"):
        q = f[(f.setting == setting) & f.model.isin(names)]
        v = pd.Series({(r.model, r.src, r.passes): ratio(r.model, r.src, r.dose, r.acquired) for r in q.itertuples()}).dropna()
        out[setting] = v
    fall, slow, fast = (out[k] for k in ("1e-05 linear", "1e-06 flat", "0.0001 flat"))
    says(SUPP, f"had {fall.min():.2f} to {fall.max():.2f} times the optimism of the constant rate",
         f"it was {slow.min():.2f} to {slow.max():.2f} times and with $10^{{-4}}$ {fast.min():.2f} to {fast.max():.2f} times as large")
    c2 = fast["c2"]
    assert c2.max() < fast.drop("c2").min() + 0.1 and len(c2) == 2 and (fast < 1).mean() > 0.8 and c2.min() == fast.min()
    c2 = c2.droplevel(1)
    says(SUPP, f"Chronos-2, which had {c2['sense']:.2f} times the optimism in SENSE and {c2['uci']:.2f} times in Portugal")
    pair = {}
    for m in ("c2", "c2_lora"):
        pair[m] = [ratio("bolt_tiny", r.src, r.dose, r.acquired) for r in f[(f.setting == "1e-05 flat") & (f.model == m)].itertuples()]
    says(SUPP, f"Chronos-2 had {min(pair['c2']):.1f} to {max(pair['c2']):.1f} times the optimism of Chronos-Bolt Tiny with all weights trained and "
         f"{min(pair['c2_lora']):.2f} to {max(pair['c2_lora']):.2f} times with adapters of rank eight")
    assert min(pair["c2"]) > 2.6 and max(pair["c2"]) < 5.5 and max(pair["c2_lora"]) < 1 / 6  # "three to five times", "less than a sixth"
    batch = [B.one("acquired", study="default", src=s, model="bolt_tiny", trained="early").value
             / B.one("acquired", study="passes", src=s, model="bolt_tiny", trained="early", setting="1 of the days", passes=1).value for s in T.SOURCES]
    says(SUPP, f"had {batch[0]:.1f} times the optimism of one pass over the same days with batches of 128 in SENSE and {batch[1]:.1f} times in Portugal")


def test_trees():
    keys = dict(study="trees", model="lightgbm")
    a, b = both("bias", setting="default", **keys)
    assert min(a.lo, b.lo) > 0 and all(round(x.value) == 2 for x in (a, b))
    says(SUPP, rf"The library default had a bias of {a.value:.1f} and {b.value:.1f}\%")
    a, b = both("bias", setting="large", **keys)
    several = both("bias", setting="large_both", **keys)
    late = both("bias", setting="large_midnight", **keys)
    assert min(a.lo, b.lo) > 0 and max(x.hi for x in late) < 0
    says(MAIN, rf"trained on features built at 16:30 had a bias of about 2\% at the library default and of {a.value:.1f} and {b.value:.1f}\% with larger trees")
    d = T.studies("trees").droplevel(["model", "share", "stage"]).value
    one, two, night = ([d.loc[(s, k)] for s in T.SOURCES] for k in ("large", "large_both", "large_midnight"))
    cost, gain = ([100 * (y[k] / x[k] - 1) for x, y in zip(one, two, strict=True)] for k in ("out_early", "out_late"))
    runs = [B.pick(B.ALL, setting="large", src=s, **keys).iloc[0] for s in T.SOURCES]
    assert all(r.runs == 4 for r in runs)
    says(SUPP, rf"After training at 16:30 it was {a.value:.1f}\% in SENSE and {b.value:.1f}\% in Portugal",
         rf"({runs[0].bias_min:.1f} to {runs[0].bias_max:.1f}\% and {runs[1].bias_min:.1f} to {runs[1].bias_max:.1f}\%)",
         rf"to {100 * one[0].R_early / one[0].out_early:.0f}\% of the held-out error in SENSE and {100 * one[1].R_early / one[1].out_early:.0f}\% in Portugal, "
         rf"against {100 * one[0].R_late / one[0].out_late:.0f}\% and {100 * one[1].R_late / one[1].out_late:.0f}\% at midnight",
         rf"to {signed(late[0].value)} and {signed(late[1].value)}\%",
         rf"lowered the held-out error by {night[0].held:.0f}\% in SENSE and {night[1].held:.0f}\% in Portugal",
         rf"the bias fell to {several[0].value:.1f} and {several[1].value:.1f}\%",
         rf"then rose by {cost[0]:.1f}\% and {cost[1]:.1f}\% at 16:30 and fell by {-gain[0]:.1f}\% and {-gain[1]:.1f}\% at midnight")
    ends = sorted(abs(x.value) for x in (a, b, *late))
    says(SUPP, rf"favour the origin they were trained at by {ends[0]:.0f} to {ends[-1]:.0f}\%")


def test_passes():
    d = B.pick(B.ALL, study="passes", trained="early").assign(share=lambda q: q.setting.str.split().str[0].astype(float))
    g, a, gap = (d.set_index(["src", "share", "passes"])[m].sort_index() for m in ("bias", "acquired", "gap"))
    m = B.pick(B.ALL, study="domains", trained="early").groupby("setting")[["acquired", "bias"]].median()
    says(MAIN, rf"the median optimism at the training origin rose from {m.acquired['1']:.1f}\% of the held-out loss after one pass to {m.acquired['16']:.1f}\% after 16, "
         rf"and the median bias from {m.bias['1']:.1f} to {m.bias['16']:.1f}\%")
    ends = {(v, e): (x.xs(e, level="passes").min(), x.xs(e, level="passes").max()) for v, x in (("a", a), ("g", g)) for e in (1, 16)}
    says(SUPP, rf"It lay between {ends['a', 1][0]:.1f} and {ends['a', 1][1]:.1f}\% of the held-out loss after one pass and between {ends['a', 16][0]:.1f} and {ends['a', 16][1]:.1f}\% after 16",
         rf"from between {ends['g', 1][0]:.1f} and {ends['g', 1][1]:.1f}\% to between {ends['g', 16][0]:.1f} and {ends['g', 16][1]:.1f}\%",
         *(f"{g[s, 1.0, 1]:.1f}, {g[s, 0.25, 4]:.1f} and {g[s, 0.0625, 16]:.1f}" for s in T.SOURCES))
    a, b = (np.array([[v[s, 1.0, e] / v[s, 0.0625, e] for e in (1, 2, 4)] for s in T.SOURCES]) for v in (gap, g))  # datasets by one, two and four passes
    assert a.max() == a[0, 0] > 2 > b.max() == b[0, 0]  # failed by the planned measure, borderline by the bias
    says(SUPP, f"16 times as many dates changed the bias by up to a factor of {b[0, 0]:.2f}, reached in SENSE after one pass, and the difference between the two percentage benefits by up to {a[0, 0]:.2f}",
         f"Failed by the planned measure ({a[0, 0]:.2f}), borderline by the bias ({b[0, 0]:.2f})")
    says(MAIN, "including the failed predictions and a measure of the bias that we adopted after the results")
    diff = pd.read_csv(T.DATA / "bias_contrasts.csv").query("check == 'all days minus a sixteenth'")
    assert len(diff) == 10 and diff.lo.lt(0).all() and diff.hi.gt(0).all()  # "include zero after every number of passes"
    fits = pd.read_csv(T.DATA / "fits_passes.csv").query("arm == 'early'")
    updates = fits.updates.str.split("/", expand=True).astype(int)
    same = pd.concat([updates[1][fits.share == 1], updates[3][fits.share == 0.25], updates[5][fits.share == 0.0625]])
    assert same.min() >= 100 and same.max() <= 180
    s = T.studies("passes").xs(("bolt_tiny", "early"), level=("model", "arm")).reorder_levels(["metric", "src", "share", "stage"]).value.sort_index()
    e, late, h = (s.loc[k] for k in ("out_early", "out_late", "held"))
    fall = 100 * (1 - e.xs(5, level="stage") / e.xs(1, level="stage"))
    assert all((e[k, f].loc[1:].diff().dropna() < 0).all() for k in T.SOURCES for f in (1.0, 0.25, 0.0625))  # "kept falling through all 16 passes"
    says(SUPP, rf"by {fall.min():.0f} to {fall.max():.0f}\% from the first pass to the last",
         rf"fell from {h['sense', 1.0, 1]:.1f}\% after one pass over all days to {signed(h['sense', 1.0, 5])}\% after 16 in SENSE, "
         rf"and from {h['uci', 1.0, 1]:.1f}\% to {signed(h['uci', 1.0, 5])}\% in Portugal")
    mean, rise, best = (e + late) / 2, {}, []
    for k in T.SOURCES:  # stopping at the lowest mean held-out error over both origins
        for f in (1.0, 0.25, 0.0625):
            n = 2 ** (mean[k, f].loc[1:].idxmin() - 1)
            best.append((f, n, g[k, f, n]))
        rise[k] = 100 * (late[k, 1.0, 5] / late[k, 1.0, 1] - 1)
    assert {(f, n) for f, n, _ in best} == {(1.0, 2), (0.25, 4), (0.25, 8), (0.0625, 8)}
    whole = {k: fall[k, 1.0] for k in T.SOURCES}
    says(MAIN, rf"the error at 16:30 fell by {whole['sense']:.0f}\% in SENSE and {whole['uci']:.0f}\% in Portugal, while the error at midnight rose by {rise['sense']:.1f} and {rise['uci']:.1f}\%")
    says(SUPP, "The mean held-out error over the two was lowest after two passes over all days")
    left = [x[2] for x in best]
    says(SUPP, rf"by {rise['sense']:.1f}\% in SENSE and {rise['uci']:.1f}\% in Portugal over the same range", rf"the bias was then between {min(left):.1f} and {max(left):.1f}\%")


def test_sizes():
    names = ["bolt_tiny", "bolt_mini", "bolt_small", "bolt_base"]
    d = B.pick(B.ALL[B.ALL.study.isin(["passes", "sizes"])], trained="early", setting="0.0625 of the days")
    g = d.set_index(["src", "model", "passes"]).bias.sort_index()
    ends = [[g[s, m, 16] for s in T.SOURCES] for m in (names[0], names[3])]
    says(SUPP, rf"from {ends[0][0]:.1f} to {ends[1][0]:.1f}\% in SENSE and from {ends[0][1]:.1f} to {ends[1][1]:.1f}\% in Portugal")
    assert all(np.all(np.diff([g[s, m, 16] for m in names]) > 0) for s in T.SOURCES)  # "rose with the number of parameters"
    c = pd.read_csv(T.DATA / "bias_contrasts.csv").set_index(["check", "src", "model", "passes"]).sort_index()
    a, b = (c.loc[("larger minus smallest", s, "bolt_base", 16)] for s in T.SOURCES)
    assert min(a.lo, b.lo) > 0
    says(SUPP, f"exceeded that of Chronos-Bolt Tiny by {a.value:.1f} points ({interval(a)}) and {b.value:.1f} ({interval(b)})")
    t = pd.concat([T.studies("passes"), T.studies("sizes")]).xs(("early", 0.0625), level=("arm", "share")).value.sort_index()
    early, late = (t.xs(k, level="metric") for k in ("out_early", "out_late"))
    best = {}
    for s in T.SOURCES:
        low = [early[s, m].loc[1:].min() for m in names]
        assert low == sorted(low, reverse=True)  # "the larger networks also forecast better"
        for m in names:
            n = 2 ** (((early[s, m] + late[s, m]) / 2).loc[1:].idxmin() - 1)
            assert n == (4 if m == "bolt_base" else 8)
            best[s, m] = g[s, m, n]
    v = best.values()
    says(SUPP, rf"the bias was between {min(v):.1f} and {max(v):.1f}\% and did not rise with size. It was {best['sense', names[3]]:.1f} and {best['uci', names[3]]:.1f}\% "
         rf"for the largest model and {best['sense', names[0]]:.1f} and {best['uci', names[0]]:.1f}\% for the smallest")


def test_context():
    """The bias of a comparison of context lengths, positive when it favours the full history."""
    keys = dict(axis="context 96", model="bolt_tiny")
    full, short = ([both("bias", study="passes", trained=t, setting="0.25 of the days", passes=k, **keys) for k in T.PASSES] for t in ("early", "early96"))
    s, u = full[2]
    assert max(s.hi, u.hi) < 0 and f"{-s.value:.1f}" == f"{-u.value:.1f}"
    says(MAIN, rf"was biased toward the full history by {-s.value:.1f}\% in both datasets")
    says(SUPP, rf"the bias toward it was {-s.value:.1f}\% in SENSE ({interval(s, -1)}) and {-u.value:.1f}\% in Portugal ({interval(u, -1)})")
    s, u = short[2]
    assert min(s.lo, u.lo) > 0
    says(MAIN, rf"turned the bias around, to {s.value:.1f} and {u.value:.1f}\% in their favour")
    says(SUPP, rf"the bias was {s.value:.1f}\% ({interval(s)}) and {u.value:.1f}\% ({interval(u)}) in favour of these")
    for v in (full, short):  # "Both grew with the number of passes"
        assert all(abs(v[4][k].value) > abs(v[3][k].value) > abs(v[2][k].value) > max(abs(v[j][k].value) for j in (0, 1)) for k in (0, 1))
    assert f"{full[4][0].value:.1f}" == f"{full[4][1].value:.1f}"
    says(SUPP, rf"the bias reached {-full[4][0].value:.1f}\% in both datasets with the full history and {short[4][0].value:.1f} and {short[4][1].value:.1f}\% with the short one")
    assert sum(short[j][k].lo < 0 for j in (0, 1) for k in (0, 1)) == 3  # "three of the four intervals of the second still included zero"
    held = {t: [x.value for x in both("held", study="passes", trained=t, setting="0.25 of the days", passes=4, **keys)] for t in ("early", "early96")}
    held = {t: [100 * (1 - 1 / (1 - x / 100)) for x in v] if min(v) < 0 else v for t, v in held.items()}
    says(SUPP, rf"by {held['early'][0]:.1f}\% in SENSE and {held['early'][1]:.1f}\% in Portugal after training on it, "
         rf"but by only {held['early96'][0]:.1f}\% and {held['early96'][1]:.1f}\%")
    (a, b), (c, e) = (both("bias", study="default", trained=t, **keys) for t in ("random", "windows"))
    assert max(a.hi, b.hi) < 0 < min(c.hi, e.hi)
    says(SUPP, rf"was {-a.value:.1f}\% in SENSE ({interval(a, -1)}) and {-b.value:.1f}\% in Portugal ({interval(b, -1)}) after training at random origins",
         rf"it was {-c.value:.1f}\% ({interval(c, -1)}) and {-e.value:.1f}\% ({interval(e, -1)})")


def test_random_weights():
    keys = dict(study="scratch", model="bolt_scratch", passes=16)
    full, mixed = (both("bias", axis="context 96", trained=t, **keys) for t in ("windows", "windows_mixed"))
    assert all(x.lo < 0 < x.hi for x in full + mixed)  # the second prediction failed; last sentence of the caption
    assert all(m.value < 0.5 * f.value for f, m in zip(full, mixed, strict=True))  # the third failed (both negative)
    shift = [x for t in ("windows", "windows_mixed") for x in both("bias", trained=t, **keys)]
    assert max(abs(x.value) for x in shift) < 1  # the first held
    says(SUPP, rf"the bias toward it was {-full[0].value:.1f}\% in SENSE ({interval(full[0], -1)}) and {-full[1].value:.1f}\% in Portugal ({interval(full[1], -1)}), "
         rf"and mixed lengths still left {-mixed[0].value:.1f} and {-mixed[1].value:.1f}\%", "The test is inconclusive, and our two predictions about the history failed")
    fine = both("bias", study="default", model="bolt_tiny", trained="windows", axis="context 96")
    wide = [(f.hi - f.lo) / (x.hi - x.lo) for f, x in zip(full, fine, strict=True)]
    assert round(wide[0]) == 8 and 2 < wide[1] < 3  # "eight times as wide in SENSE and more than twice as wide in Portugal"
    assert max(x.hi - x.lo for x in shift) < 1.2 * max(f.hi - f.lo for f in full)  # "similarly wide intervals"
    d = T.studies("scratch").xs(("bolt_scratch", 1.0), level=("model", "share")).value
    loss = {s: [d.loc[(s, "windows", k, "out_early")] for k in (4, 5)] for s in T.SOURCES}
    left = [100 * d.loc[(s, "windows", 5, "R_early")] / loss[s][1] for s in T.SOURCES]
    fall = [100 * (1 - b / a) for a, b in loss.values()]
    says(SUPP, rf"it came to {left[0]:.0f}\% of the held-out loss in SENSE and {left[1]:.0f}\% in Portugal, and that loss was still falling, by {fall[0]:.0f} and {fall[1]:.0f}\% over the last eight passes")
    says(MAIN, "a small model trained from random weights, was inconclusive")


def test_gradient_estimates():
    every = pd.read_csv(T.DATA / "gradients.csv")
    d = every[every.kind == "mean"].assign(ratio=lambda q: q.bias / q.measured_bias)
    assert (d.bias > 0).all() and (d.measured_bias > 0).all() and (d.groupby(["model", "src"]).size() == 5).all() and len(d) == 24 * 5
    t3, t0, bolt = (d[d.model == m] for m in ("t3", "t0", "bolt"))
    mid = {k: q.groupby("passes").ratio.median() for k, q in (("t3", t3), ("t0", t0), ("bolt", bolt))}
    says(MAIN, "but it gives no reliable size")
    rank = {k: q.groupby("passes")[["bias", "measured_bias"]].apply(lambda v: v.corr("spearman").iloc[0, 1]) for k, q in (("t3", t3), ("t0", t0), ("bolt", bolt))}
    late = rank["t3"][[4, 8, 16]]
    assert rank["t3"][[1, 2]].max() < 0.3
    says(SUPP, "The estimated bias was positive in all 24 cases",
         f"It was {t3.ratio.min():.1f} to {t3.ratio.max():.1f} times the measured bias for TimesFM~3.0 and {t0.ratio.min():.1f} to {t0.ratio.max():.1f} times for T0~gamma",
         f"lay between {mid['t3'].min():.1f} and {mid['t3'].max():.1f} for the first and between {mid['t0'].min():.1f} and {mid['t0'].max():.1f} for the second",
         f"it was {mid['bolt'][1]:.0f} after one pass, {mid['bolt'][2]:.0f} after two, {mid['bolt'][4]:.0f} after four, {mid['bolt'][8]:.0f} after eight and {mid['bolt'][16]:.0f} after 16, "
         f"and single cases ranged from {bolt.ratio.min():.0f} to {bolt.ratio.max():.0f}", f"with rank correlations of {late.min():.2f} to {late.max():.2f}",
         f"For T0~gamma they lay between {rank['t0'].min():.2f} and {rank['t0'].max():.2f} and for Chronos-Bolt Tiny between ${rank['bolt'].min():.2f}$ and {rank['bolt'].max():.2f}")
    q = every[every.model == "bolt"].pivot(index=["src", "passes"], columns="kind", values="bias")
    says(SUPP, rf"changed by {(100 * (q.own / q['mean'] - 1)).abs().median():.1f}\% in the median")


def test_single_steps():
    d = pd.read_csv(T.DATA / "gradient_steps.csv").set_index(["src", "later_updates"])
    first = 1 / d.xs(0, level="later_updates").median_share
    assert (d.targets == 24).all() and 1.75 < first.min() < first.max() < 3.25
    big = d.loc[("uci", 0)]
    kept = d.xs(20, level="later_updates").median_share
    assert f"{kept.min():.2f}" in ("0.14", "0.15") and f"{kept.max():.2f}" == "0.15"
    says(SUPP, "right after the step was two to three times the measured one",
         f"its first-order effect was {round(big.largest_first_order / big.largest_measured, -1):.0f} times the measured one",
         r"After 20 further steps, a typical target kept about 15\% of its first-order contribution")


def test_similarity():
    d = pd.read_csv(T.DATA / "similarity.csv")
    own = np.where(d.arm == "incumbent", 0, 15)
    g = d[d["at"] != own].groupby(["kind", "model", "src", "arm"])
    fit = pd.DataFrame({"error": g.apply(lambda q: (q.predicted - q.measured).abs().mean(), include_groups=False),
                        "corr": g.apply(lambda q: q.predicted.corr(q.measured), include_groups=False)})
    assert (g.size() == 16).all()
    b, c = (fit.loc[("scaled", m)] for m in ("bolt_tiny", "c2"))
    near = fit.loc["scaled"].error.sort_values()
    assert near.iloc[4] > 2 * near.iloc[3]  # "right in half of the cases that we tested"
    q = d.set_index(["kind", "model", "src", "arm", "at"]).loc[("scaled", "bolt_tiny", "sense", "midnight", -1)]
    says(SUPP, rf"it leaves {q.predicted:.0f}\% at 16:00 against a measured {q.measured:.0f}\%", "The decline was right in half of the cases that we tested")
    assert near.index[:4].isin([("bolt_tiny", "sense", "incumbent"), ("bolt_tiny", "uci", "incumbent"),
                                ("bolt_tiny", "uci", "midnight"), ("c2", "uci", "incumbent")]).all()
    order = b.error.sort_values()
    assert order.index[-1] == ("sense", "midnight")
    says(SUPP, f"at the other 16 origins by {order.iloc[0]:.0f} to {order.iloc[2]:.0f} percentage points on average in three of the four cases and by "
         f"{order.iloc[3]:.0f} after training at midnight in SENSE, with correlations of {b['corr'].min():.2f} to {b['corr'].max():.2f}",
         f"misses the share by {c.error.min():.0f} to {c.error.max():.0f} points on average, with correlations of {c['corr'].min():.2f} to {c['corr'].max():.2f}",
         f"with correlations of {fit.loc['plain', 'corr'].min():.2f} to {fit.loc['plain', 'corr'].max():.2f}")
    far = d[(d.kind == "scaled") & (d["at"] != own) & (d.model == "c2")]
    low = far.groupby(["src", "arm"]).apply(lambda q: (q.predicted - q.measured).mean(), include_groups=False)
    assert (low < -10).sum() == 3  # "falls too fast in three of the four cases"


def test_intermediate():
    d = pd.read_csv(T.DATA / "bias_intermediate.csv").set_index(["mode", "assigned", "data"]).sort_index()
    a, b = (d.loc[(m, 12)] for m in ("issue_lead", "target_clock"))
    assert a.lo.min() > 0 and b.lo["sense"] > 0 > b.lo["uci"]
    says(SUPP, rf"the pooled bias was {a.value['sense']:.1f}\% in SENSE and {a.value['uci']:.1f}\% in Portugal",
         rf"Fixed positions reduced the pooled bias to {b.value['sense']:.1f} and {b.value['uci']:.1f}\%, and only the interval for Portugal then included zero")


def test_library_example():
    d = pd.read_csv(T.DATA / "library.csv").set_index(["spacing", "metric"], verify_integrity=True)
    s = pd.read_csv(T.DATA / "library_searches.csv")
    day, hour, other = (d.loc[k] for k in ("daily", "hourly", "hourly_instead"))
    assert len(s) == 10 and (s.step_size == 24).all() and (d.searches == 10).all()
    v, w = day.value, hour.value
    assert abs(v.late_out / v.early_out - 1) < 0.05 and day.lo.held < 0 < day.hi.held  # "about equally accurate"
    noon, night = (other.loc[k] for k in ("late_out", "early_out"))
    x, y = (d.loc[(k, "relative")] for k in ("daily", "hourly"))
    says(SUPP, "The search chose windows a day apart in all ten runs", rf"raises the error from {v.early_in:.1f} to {v.late_in:.1f}\% of the mean load",
         rf"about equally accurate, at {v.early_out:.1f} and {v.late_out:.1f}\%", rf"The bias against the update was {x.value:.1f}\% ({interval(x)})",
         rf"ranged from {x.min_run:.0f} to {x.max_run:.0f}\%, the largest for a network whose in-sample error at midnight had fallen to {day.min_run.early_in:.1f}\%",
         rf"the bias was {y.value:.1f}\% ({interval(y)}). The two backtests then put the benefit of the update at {w.train:.1f} and {w.held:.1f}\%")
    assert s.gap_daily.idxmax() == s.in_daily.idxmin() and x.lo > 0 and x.min_run > 0 and y.value < x.value / 2  # both predictions held
    assert abs(w.held - w.train) < y.value  # "These percentages differ by less than the bias"
    says(SUPP, f"although only {WORDS[s.daily_tried.min()]} to {WORDS[s.daily_tried.max()]} of the ten configurations in a run had them",
         f"{s.passes_daily.min():.0f} to {s.passes_daily.max():.0f} times instead of {s.passes_hourly.min():.0f} to {s.passes_hourly.max():.0f} times",
         rf"hourly windows lowered the error by {noon.value:.0f}\% at noon ({interval(noon, d=0)}) and by {night.value:.0f}\% at midnight ({interval(night)})")


def test_library_validation():
    """The configurations chosen by the search, fitted with both spacings and scored on the same validation days."""
    d = pd.read_csv(T.DATA / "library_validation.csv").set_index(["seed", "scored", "spacing"]).loss.unstack("spacing")
    ratio = (d.hourly / d.daily).unstack("scored")
    assert len(ratio) == 10 and (ratio.library > 1).all() and (ratio.every_hour < 1).all() and (ratio.midnight < 1).sum() == 1
    worse, better = (100 * (ratio.library.min() - 1), 100 * (ratio.library.max() - 1)), (100 * (1 - ratio.every_hour.max()), 100 * (1 - ratio.every_hour.min()))
    says(SUPP, rf"the loss of hourly windows was {worse[0]:.0f} to {worse[1]:.0f}\% higher",
         rf"hourly windows had the lower loss for all ten, by {better[0]:.0f} to {better[1]:.0f}\%",
         "daily windows had the lower loss for nine of the ten")
    q = pd.read_csv(T.DATA / "library.csv").query("spacing == 'hourly_instead'").set_index("metric").value  # the same comparison by cross-fitting
    says(SUPP, rf"hourly windows were only {q.early_out_validation_days:.0f}\% better at midnight in cross-fitting, against {q.early_out_other_days:.0f}\% on all other days")


def test_library_grid():
    """The default searches of three networks on two datasets."""
    d = pd.read_csv(T.DATA / "library_grid.csv").set_index(["data", "network", "spacing", "metric"], verify_integrity=True)
    p = pd.read_csv(T.DATA / "library_grid_predictions.csv").set_index(["data", "network"], verify_integrity=True)
    s = pd.read_csv(T.DATA / "library_grid_searches.csv").set_index(["data", "network", "seed"], verify_integrity=True)
    first, load, traffic = ("load", "NHITS"), [("load", "DLinear"), ("load", "PatchTST")], [("traffic", n) for n in ("DLinear", "NHITS", "PatchTST")]
    new = [*load, *traffic]
    old = pd.read_csv(T.DATA / "library.csv").set_index(["spacing", "metric"])
    assert len(p) == 6 and d.loc[first].value.loc[old.index].equals(old.value)  # the example is one of the six
    daily = (s.step_size == 24).groupby(level=[0, 1]).sum()
    assert daily.eq(p.daily_chosen).all() and p.searches.eq(10).all() and p.loc[new].fitted.tolist() == [10, 5, 10, 10, 5]
    says(MAIN, f"the search chose it in {daily.sum()} of {p.searches.sum()} runs",
         f"the search chose it in {daily.sum()} of {p.searches.sum()} runs", f"It chose daily windows in {daily.sum()} of the {p.searches.sum()} runs",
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
    assert len(clear) == 4 and night[first] > 0 and at("hourly_instead", "early_out", "lo")[first] > 0  # at midnight hourly windows were better for the example only
    says(PAPER, rf"hourly windows lowered the held-out error at noon by {noon[clear].min():.0f} to {noon[clear].max():.0f}\% in four of the six combinations, "
         "and daily windows had the lower held-out error at midnight in five",
         rf"Their bias with daily windows ranged from {bias.min():.1f} to {bias.max():.1f}\% and was clear in four of the six combinations, but not for DLinear and PatchTST on traffic. With hourly windows it lay between ${small.min():.1f}$ and {small.max():.1f}\%")
    assert sorted(k for k in p.index if lower["daily", "relative"][k] > 0) == sorted([first, *load, ("traffic", "NHITS")]) and bias.gt(0).all()
    level = {(w, t): at(w, f"{t}_out") for w in ("daily", "hourly") for t in ("early", "late")}
    ratio = (level["daily", "late"] / level["daily", "early"])[traffic]
    v = pd.read_csv(T.DATA / "library_grid_validation.csv").set_index(["data", "network", "seed", "scored", "spacing"], verify_integrity=True).loss.unstack("spacing")
    change = 100 * (1 - v.hourly / v.daily).unstack("scored").loc[lambda q: [k[:2] in new for k in q.index]]
    assert len(change) == 50 and (change.every_hour > 0).all() and (change.midnight < 0).all() and night[new].lt(0).all() and at("hourly_instead", "early_out", "hi")[new].lt(0).all()
    every = 100 * (1 - v.hourly / v.daily).unstack("scored")  # all six combinations, the example included
    assert len(every) == 60
    assert (every.every_hour > 0).sum() == 60 and (every.midnight < 0).sum() == 59  # the chosen configurations under both spacings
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
    says(MAIN, "We had decided to call this a pattern only if three predictions each held in four of five further combinations. "
         "The choice of daily windows did; the gain at noon and the bias held in three")
    gap = at("daily", "gap", "lo")[new] > 0
    assert gap.sum() == 4 and (at("hourly", "gap").abs() < at("daily", "gap").abs() / 2)[new].all()  # "in four by the difference between the benefits"
    a, b = (d.xs(m, level=3).loc[lambda q: q.index.get_level_values(2) != "hourly_instead"] for m in ("train", "held"))
    opposite = (a.value * b.value < 0) & (a.lo * a.hi > 0) & (b.lo * b.hi > 0)
    assert len(opposite) == 12 and not opposite.any()  # none qualifies for the table of reversals


def test_predictions():
    """The table of written predictions: its caption counts the outcomes in its last column."""
    table = SUPP[SUPP.index(r"\label{tab:plans}"):]  # a table over two pages: the rows follow the head that is repeated on the second
    rows = [r.split("&") for r in table[table.index(r"\endhead"):table.index(r"\bottomrule")].split(r"\\") if "&" in r]
    held = [r[2].strip() for r in rows]
    assert all(len(r) == 3 for r in rows)
    part = [h for h in held if h.startswith("Held in") or "failed" in h]
    whole = [h for h in held if h.startswith("Held") and h not in part]
    failed = [h for h in held if h.startswith("Failed")]
    assert len(part) + len(whole) + len(failed) == len(rows)
    says(SUPP, f"Of {len(rows)} written predictions, {len(whole)} held, {WORDS[len(part)]} held in part and {WORDS[len(failed)]} failed")


def test_audit():
    papers = pd.read_csv(T.HERE / "audit/papers.csv")
    tutorials = pd.read_csv(T.HERE / "audit/tutorials.csv").query("in_counts == 'yes'")
    silent = [d[d.train_origin == "not_stated"] for d in (papers, tutorials)]
    n = len(silent[0]), len(silent[1])
    says(MAIN, f"coded {len(papers)} studies and {len(tutorials)} tutorials for us", f"found no statement of the training origins in {n[0]} of the studies and {n[1]} of the tutorials")
    says(SUPP, f"Eleven of the {len(papers)} studies and {n[1]} of the {len(tutorials)} tutorials do not say where their training windows start", "For eight of these tutorials the code of the library shows",
         "for the other four the code is not public", "Of the 11 studies without stated training origins, nine evaluate on later dates only")
    assert n[0] == 11 and (silent[0].evaluation == "later").sum() == 9 and silent[1].library_class.isin(["random", "stride 1"]).sum() == 8 and (silent[1].library_class == "unknown").sum() == 4
    assert not (papers.compares == "origin").any() and not (tutorials.compares == "origin").any()
    libraries = pd.read_csv(T.HERE / "audit/libraries.csv")
    assert len(libraries) == 15 and SUPP.count(" & Yes") == libraries.scores_fitted_model_on_training_dates.str.contains("^Yes|: yes").sum() == 9
    says(MAIN, "Nine of 15 forecasting libraries permit this, and none warns that it favours the training origin", "Twelve of 15 forecasting libraries train on random or on all origins by default",
         "The search of NeuralForecast offers the forecast horizon as one of two window spacings")
    says(SUPP, "By default, twelve train on random origins, on every origin or on one row per time step", "Nine libraries can also score a fitted model on the dates it was trained on",
         "For 30 of 36 models, one of the two spacings on offer equals the forecast horizon")


def test_norm_term():
    """Gradient estimates of the norm term, and the level of error as a second reading (last appendix on gradients)."""
    every = pd.read_csv(T.DATA / "size_terms.csv")
    d = T.size_fits().set_index(["model", "src"])
    assert len(d) == 26 and d[["kept", "measured_kept", "bias", "measured_bias"]].notna().all().all()
    named = [("t0", "cases"), ("t3", "cases"), ("tfm25", "gfc12")]  # named in the plan, in the order of the text
    rest = d.drop(named)
    first, found, rho = 100 - d.kept, 100 - d.measured_kept, lambda q: q.kept.corr(q.measured_kept, method="spearman")
    assert (first.loc[named] > first.median()).all() and rho(d) > 0  # the prediction held
    whole = lambda v: "{:.0f}, {:.0f} and {:.0f}".format(*v.loc[named])  # noqa: E731
    tenth = lambda v: "{:.1f}, {:.1f} and {:.1f}".format(*v.loc[named])  # noqa: E731
    says(SUPP, rf"The estimated share lost was {whole(first)}\% in these three cases, against {whole(found)}\% measured and an estimated median of {first.median():.0f}\% over all cases",
         rf"Their estimated bias was {tenth(d.bias)}\%, against {tenth(d.measured_bias)}\% measured (Table~\ref{{tab:sizeterm}}). These three kept the largest bias of all 26 cases")
    assert d.measured_bias.loc[named].min() > rest.measured_bias.abs().max()
    assert (d.bias - d.measured_bias).loc[named].abs().max() < 3
    part = {m: rho(q) for m, q in d.groupby("model")}
    says(SUPP, f"The rank correlation of the shares was {rho(d):.2f} over all cases and {rho(rest):.2f} without the three. "
         f"By model it was {part['t0']:.2f} for T0~gamma, {part['t3']:.2f} for TimesFM~3.0 and {part['bolt']:.2f} for Chronos-Bolt Tiny",
         rf"at most {rest.measured_bias.abs().max():.1f}\% in absolute value, whereas the interval of its estimate is {(rest.bias_hi - rest.bias_lo).median():.0f} points wide in the median",
         rf"three of the 64 targets supply {d.top3['bolt'].min():.0f} to {d.top3['bolt'].max():.0f}\% of the estimated optimism at the earlier origin")
    assert ((d.kept_lo <= d.measured_kept_hi) & (d.kept_hi >= d.measured_kept_lo)).all() and "overlap in all 26 cases" in SUPP
    r = every.query("trained == 'early'").assign(r=lambda q: q.bias / q.measured_bias).groupby("src").r.agg(["min", "max"])
    says(SUPP, f"the estimate was {r['min'].gfc12:.1f} to {r['max'].gfc12:.1f} times the measured bias for load and {r['min'].m_dense:.1f} to {r['max'].m_dense:.1f} times for traffic")
    level = pd.read_csv(T.DATA / "bias_level.csv").set_index(["sample", "model"])
    full, other = level.loc[("all dates", "all")], level.loc[("other half", "all")]
    says(SUPP, f"was {full.rank_correlation:.2f} over the 24 cases, and {other.rank_correlation:.2f} ({other.lo:.2f} to {other.hi:.2f}) when the two quantities came from separate halves of the dates")


def test_worth_of_the_update():
    """What the midnight update is worth by time of day, in large misses and in energy (Figure 1c and its appendix)."""
    b = pd.read_csv(T.DATA / "worth_blocks.csv").set_index(["src", "block", "metric"]).sort_index()
    first, rest, day = "00:00 to 06:00", ["06:00 to 12:00", "12:00 to 18:00", "18:00 to 24:00"], "whole day"
    for s in T.SOURCES:  # the whole day is the published comparison
        for m, k in (("in_sample", "train"), ("held_out", "held"), ("bias", "bias")):
            ref = B.one(k, study="main", src=s, model="bolt_tiny", trained="early", setting="validated")
            np.testing.assert_allclose(b.loc[(s, day, m)][["value", "lo", "hi"]].astype(float), ref[["value", "lo", "hi"]].astype(float), rtol=2e-4, atol=2e-4)
    full = lambda r: rf"{r.value:.1f}\% ({signed(r.lo)} to {r.hi:.1f})"  # noqa: E731
    h, i, late = ({s: b.loc[(s, first, m)] for s in T.SOURCES} for m in ("held_out", "in_sample", "later"))
    assert all(22 < v.value < 28 for v in (h["sense"], late["sense"]))  # "a quarter of the error in the first six hours"
    says(MAIN, "the update removed a quarter of the error in the first six hours of the next day",
         rf"the error fell by {full(h['sense'])} in the first six hours of the day and not at all after 08:00",
         rf"the in-sample backtest showed {i['sense'].value:.1f} instead of {h['sense'].value:.1f}\%",
         rf"or {h['uci'].value:.1f}\% in the first six hours")
    says(SUPP, rf"the update lowered the CRPS of the first six hours by {full(h['sense'])} in SENSE and by {full(h['uci'])} in Portugal, and on later dates by {full(late['sense'])} and {full(late['uci'])}")
    for s in T.SOURCES:  # the three predictions on the time of day
        assert h[s].value > 3 * b.loc[(s, day, "held_out")].value and b.loc[(s, rest[-1], "held_out")].value < 1
        assert i[s].value < h[s].value and b.loc[(s, first, "bias")].lo > 0
    bias = {s: b.xs("bias", level="metric").loc[s].drop(day) for s in T.SOURCES}
    assert all((v.lo > 0).all() for v in bias.values()) and bias["sense"].value.min() >= 4 and bias["sense"].value.max() < 6
    says(SUPP, rf"{bias['sense'].value.min():.1f} to {bias['sense'].value.max():.1f}\% in SENSE and {bias['uci'].value.min():.1f} to {bias['uci'].value.max():.1f}\% in Portugal, with every interval above zero")
    loss = {s: b.xs("in_sample", level="metric").loc[s].loc[rest] for s in T.SOURCES}
    held = pd.concat([b.xs("held_out", level="metric").loc[s].loc[rest] for s in T.SOURCES])
    assert all((v.hi < 0).all() for v in loss.values()) and ((held.lo < 0) & (held.hi > 0)).all()
    says(MAIN, rf"losses of {-loss['sense'].value.max():.1f} to {-loss['sense'].value.min():.1f}\% where no held-out change differed clearly from zero")
    says(SUPP, rf"of {-loss['sense'].value.max():.1f} to {-loss['sense'].value.min():.1f}\% in SENSE and {-loss['uci'].value.max():.1f} to {-loss['uci'].value.min():.1f}\% in Portugal, with every interval below zero",
         "In the other three quarters of the day no held-out interval excluded zero")
    # the table and the half hours of Figure 1c
    for s in T.SOURCES:
        for k in (first, *rest, day):
            says(SUPP, " & ".join(T.cell(b.loc[(s, k, m)]) for m in ("in_sample", "held_out", "bias", "later")))
    st = pd.read_csv(T.DATA / "worth_steps.csv").query("src == 'sense'").set_index(["metric", "half_hour"]).sort_index()
    out, ins = st.loc["held_out"], st.loc["in_sample"]
    np.testing.assert_array_equal(out.index, np.arange(48))
    assert 31 < out.value[0] < 37 and out.value[16:].max() < 0.1 and st.loc["later"].value[16:].max() < 0.5  # "nothing after 08:00"
    assert (out.value - ins.value).min() > 3.5 and (out.value - ins.value).max() < 6.5  # "about five points below"
    says(MAIN, "a third of the error in the first half hour and a quarter over the first six hours, and nothing after 08:00", "about five points below the held-out one all day")
    says(SUPP, rf"In the first half hour the reduction was {out.value[0]:.0f}\% in SENSE, and after 08:00 no half hour had a held-out estimate above 0.1\% there")
    # large misses and energy
    m = pd.read_csv(T.DATA / "worth_misses.csv").set_index(["src", "measure"])
    v = lambda k: [m.loc[(s, k)] for s in T.SOURCES]  # noqa: E731
    both = lambda k, unit=r"\%": " and ".join(rf"{r.value:.1f}{unit} ({signed(r.lo)} to {r.hi:.1f})" for r in v(k))  # noqa: E731
    share = v("large_miss_share_early_pct")
    says(SUPP, rf"a large miss in {share[0].value:.1f}\% of the half hours in SENSE and in {share[1].value:.1f}\% in Portugal",
         rf"The update removed {both('large_miss_reduction_pct')} of them, against {both('median_error_reduction_pct')} of the absolute error of the median",
         rf"the differences of {both('reduction_misses_minus_error_points', ' points')} include zero")
    diff = v("reduction_misses_minus_error_points")
    assert all(r.value > 0 and r.lo < 0 for r in diff)  # the prediction held in the estimates only
    e = {k: m.loc[("sense", k)].value for k in m.loc["sense"].index}
    w, wu = m.loc[("sense", "abs_error_reduction_kwh_weighted_pct")], m.loc[("uci", "abs_error_reduction_kwh_weighted_pct")]
    assert e["series"] == 77 and abs(e["abs_error_removed_mwh_a_year"] - 1000) < 50
    says(SUPP, rf"the 77 sites drew {e['use_gwh_a_year']:.0f}\,GWh a year from the grid, and the absolute error of the median forecast of 16:30 summed to {e['abs_error_early_gwh_a_year']:.1f}\,GWh a year",
         rf"The update removed 1.0\,GWh of it, or {w.value:.1f}\% ({w.lo:.1f} to {w.hi:.1f})",
         rf"account for {e['share_of_removed_error_in_four_largest_contributions_pct']:.0f}\% of this amount",
         rf"unchanged ({wu.value:.1f}\%, {signed(wu.lo)} to {wu.hi:.1f})")
    # the cases with a clear held-out benefit
    d = B.pick(B.ALL, study="domains", trained="early", setting="selected")
    clear = d[d.held_lo > 0]
    ratio = clear.train / clear.held
    assert len(d) == 24 and len(clear) == 11 and 0.45 < ratio.median() < 0.55 and (clear.train < 0).sum() == 4
    says(MAIN, rf"In the eleven cases in which the update clearly lowered the held-out error, by {clear.held.min():.1f} to {clear.held.max():.1f}\%, the in-sample backtest showed half of this benefit in the median and a negative estimate in four")
    says(SUPP, rf"the update lowered the held-out error by {clear.held.min():.1f} to {clear.held.max():.1f}\%. The in-sample estimate was a median of {100 * ratio.median():.0f}\% of the held-out one in these cases and negative in four")


def test_leaderboards():
    """Distances between the entries of two public leaderboards on 29 December 2026 (practice/leaderboards.py)."""
    d = pd.read_csv(T.DATA / "leaderboards_20261229.csv")
    e = {k: np.sort(v.relative_error.to_numpy()) for k, v in d.groupby("board")}
    f, g = e["fev-bench"], e["GIFT-Eval"]
    tenth, step = ([100 * (v[9] / v[0] - 1) for v in (f, g)], [100 * np.median(v[1:10] / v[:9] - 1) for v in (f, g)])
    inside = lambda limit: [int((100 * (v / v[0] - 1) <= limit).sum()) for v in (f, g)]  # noqa: E731
    says(SUPP, f"({len(f)} and {len(g)} entries)", rf"The tenth entry had an error {tenth[0]:.1f}\% above the first on fev-bench and {tenth[1]:.1f}\% on GIFT-Eval, and neighbours among the first ten differed by a median of {step[0]:.1f} and {step[1]:.1f}\%")
    assert inside(2.5) == [3, 4] and inside(4.6) == [8, 9] and inside(9.3) == [23, 28]
    says(SUPP, r"Three and four entries lay within 2.5\% of the first, eight and nine within 4.6\%, and 23 and 28 within 9.3\%")
    says(MAIN, rf"the tenth entry on the leaderboards of fev-bench and GIFT-Eval had an error {tenth[0]:.1f} and {tenth[1]:.1f}\% above the first at the end of 2026",
         r"For scale, the first and the tenth entry of two public leaderboards differ by about 5\%")
    assert all(4.5 < x < 5.5 for x in tenth)


def test_mix_without_bias():
    """The weight on the earlier origin at which the bias of an in-sample backtest is zero (appendix on the training mix)."""
    r = pd.read_csv(T.DATA / "ridge_root.csv").set_index(["src", "w"])
    ends = {s: (r.loc[(s, 1.0)].expected, r.loc[(s, 0.0)].expected) for s in T.SOURCES}
    says(SUPP, f"{ends['sense'][0]:.4f} and ${ends['sense'][1]:.4f}$ times the noise variance per date in SENSE, and {ends['uci'][0]:.4f} and ${ends['uci'][1]:.4f}$ in Portugal")
    root = {s: r.loc[s].iloc[0] for s in T.SOURCES}
    for s in T.SOURCES:
        v = r.loc[s].expected.to_numpy()
        assert (np.sign(v[:-1]) != np.sign(v[1:])).sum() == 1 and abs(root[s].root_expected - root[s].line_expected) < 0.1  # the prediction
        assert round(root[s].line_expected, 2) == 0.50 and round(root[s].root_expected, 2) == 0.50
    says(SUPP, f"at $w^*={root['sense'].root_expected:.3f}$ in SENSE and {root['uci'].root_expected:.3f} in Portugal, where the line through the two ends gives 0.50 in both, "
         f"and the difference measured by cross-fitting changed sign at {root['sense'].root_measured_bias_pct:.3f} and {root['uci'].root_measured_bias_pct:.3f}")
    pct = r.loc["sense"].measured_bias_pct
    says(SUPP, rf"the two ends are ${pct.loc[0.0]:.1f}$ and {pct.loc[1.0]:.1f}\% in SENSE, and a line through them would put the root at {root['sense'].line_measured_bias_pct:.2f}")
    t = pd.concat([pd.read_csv(T.DATA / f"ridge_terms_{s}.csv") for s in T.SOURCES]).query("lam == 1 and not fixed and dates == 'all'")
    t = t.groupby(["src", "design"]).mean(numeric_only=True)
    a, b = t.loc[("sense", "early")], t.loc[("sense", "late")]
    says(SUPP, f"the distance term was {a.distance:.2f} after training at 16:30 and ${b.distance:.2f}$ after midnight, and the norm term ${a['size']:.2f}$ and {b['size']:.2f}")
    for s in T.SOURCES:  # the two ends of the stored regressions, and what equal weights leave: the prediction that failed
        early, late, both = (t.loc[(s, k)].expected_early - t.loc[(s, k)].expected_late for k in ("early", "late", "both"))
        np.testing.assert_allclose([early, late], ends[s], rtol=1e-6)
        assert abs(early + late) / 2 < 1e-3 and abs(both) < 1e-3 and np.sign(both) != np.sign(early + late)
    ratio = [t.loc[(s, "late")].held_early / t.loc[(s, "early")].held_early for s in T.SOURCES]
    assert 4 < min(ratio) < 5 and 7 < max(ratio) < 8  # "four to seven times as high"
    # pairs of fits that differ only in the training origin
    pairs = []
    for study in ("main", "default", "confirm"):
        q = B.pick(B.ALL, study=study)
        keys = ["src", "model", "setting"] + (["passes"] if study == "confirm" else [])
        for _, g in q[q.trained.isin(["early", "late"])].groupby(keys):
            pairs.append((study, g.src.iloc[0], g.model.iloc[0], g[g.trained == "early"].bias.item(), g[g.trained == "late"].bias.item()))
    tr = B.pick(B.ALL, study="trees").set_index(["src", "setting"])
    pairs += [("trees", s, "lightgbm", tr.loc[(s, "large")].bias, tr.loc[(s, "large_midnight")].bias) for s in T.SOURCES]
    p = pd.DataFrame(pairs, columns=["study", "src", "model", "early", "late"])
    assert p.groupby("study").size().to_dict() == dict(main=5, default=2, confirm=12, trees=2)
    assert len(p) == 21 and (p.early > 0).all() and (p.late < 0).all() and (p.early > -p.late).all()
    w = -p.late / (p.early - p.late)
    one = p[(p.study == "main") & (p.model == "bolt_tiny")].set_index("src")
    half = (one.early + one.late) / 2
    says(SUPP, rf"for example {one.early.sense:.1f} against {signed(one.late.sense)}\% in SENSE and {one.early.uci:.1f} against {signed(one.late.uci)}\% in Portugal for Chronos-Bolt Tiny",
         f"a weight of {w.min():.2f} to {w.max():.2f} on the earlier origin (median {w.median():.2f})", rf"{half.sense:.1f}\% in SENSE and {half.uci:.1f}\% in Portugal. We have no network fits")
    alt = B.pick(B.ALL, study="domains", trained="both", setting="selected").set_index(["src", "model"])
    left = [alt.loc[(s, "bolt")] for s in T.SOURCES]
    says(SUPP, rf"Chronos-Bolt Tiny kept {left[0].bias:.1f}\% ({left[0].bias_lo:.1f} to {left[0].bias_hi:.1f}) in SENSE and {left[1].bias:.1f}\% ({signed(left[1].bias_lo)} to {left[1].bias_hi:.1f}) in Portugal")
    clear = alt[(alt.bias_lo > 0) | (alt.bias_hi < 0)]
    assert len(alt) == 24 and len(clear) == 9 and (clear.bias > 0).all()  # "all nine intervals that excluded zero lay on the side of the earlier origin"
    both = [tr.loc[(s, "large_both")] for s in T.SOURCES]
    sums = [(tr.loc[(s, "large")].bias + tr.loc[(s, "large_midnight")].bias) / 2 for s in T.SOURCES]
    assert all(np.sign(x.bias) == np.sign(y) and abs(x.bias - y) < abs(x.bias) for x, y in zip(both, sums, strict=True))  # the prediction
    says(SUPP, rf"kept {both[0].bias:.1f}\% ({both[0].bias_lo:.1f} to {both[0].bias_hi:.1f}) in SENSE and {both[1].bias:.1f}\% ({both[1].bias_lo:.1f} to {both[1].bias_hi:.1f}) in Portugal, near the half sums of {sums[0]:.1f} and {sums[1]:.1f}\%")
    # the dates divided between the origins: where the bias over all dates changes sign
    s = B.shares().query("setting == 'common' and dates == 'all' and decay == 'flat'").pivot_table(index=["src", "model"], columns="metric", values="value")
    s = s[s.index.isin(MODELS, level="model")][[f"bias_{k}" for k in (0, 10, 30, 50, 70, 90, 100)]]
    x, cross = np.array([0, 10, 30, 50, 70, 90, 100]) / 100, []
    for v in s.to_numpy():
        (k,) = np.flatnonzero(np.sign(v[:-1]) != np.sign(v[1:]))
        cross.append(x[k] - v[k] * (x[k + 1] - x[k]) / (v[k + 1] - v[k]))
    line = (-s.bias_0 / (s.bias_100 - s.bias_0)).median()
    assert len(s) == 10 and (s.bias_50 > 0).all()
    says(SUPP, f"changed sign at a share of {min(cross):.2f} to {max(cross):.2f} of the dates at 16:30 for the ten pretrained combinations with a constant rate (median {np.median(cross):.2f}, against {line:.2f} from the line), and at equal shares it was positive in all ten")


def test_removal_mix():
    """The mix without bias when single dates are removed (second proposition, appendix on the training mix)."""
    r = pd.read_csv(T.DATA / "ridge_mix_roots.csv").set_index(["src", "leads"])
    day, first, rest = "whole day", "first six hours", "other 18 hours"
    for s in T.SOURCES:  # the table
        for k in (day, first, rest):
            q = r.loc[(s, k)]
            says(SUPP, f"{k.capitalize()} & ${T.num(q.gain_at_half)}$ & ${T.num(q.bias_at_half)}$ & ${q.root_measured:.2f}$ & ${q.root_removal:.2f}$ & ${q.root_first_order:.2f}$")
    sd, sf, ud, uf = (r.loc[k] for k in (("sense", day), ("sense", first), ("uci", day), ("uci", first)))
    says(MAIN, f"$w^*$ was {sd.root_measured:.2f} and {ud.root_measured:.2f} over the day",
         rf"it was {sf.root_measured:.2f} in SENSE, where the update lowered the held-out error by {sf.gain_at_half:.0f}\%, and {uf.root_measured:.2f} in Portugal, where it raised it by {-uf.gain_at_half:.0f}\%")
    says(SUPP, f"changes sign at {sd.root_measured:.2f} in SENSE and {ud.root_measured:.2f} in Portugal",
         rf"the update lowers the held-out error by {sf.gain_at_half:.1f}\% in SENSE and raises it by {-uf.gain_at_half:.1f}\% in Portugal",
         rf"The mix without bias is then {sf.root_measured:.2f} in SENSE and {uf.root_measured:.2f} in Portugal, and equal weights leave a bias of {sf.bias_at_half:.1f} and {signed(uf.bias_at_half)}\%")
    far = [(r[k] - r.root_measured).abs().max() for k in ("root_removal", "root_first_order")]
    says(SUPP, f"puts the mix within {np.ceil(1000 * far[0]) / 1000:.3f} of the cross-fitted one in all six rows, and its first-order form within {np.ceil(1000 * far[1]) / 1000:.3f}")
    assert (np.sign(r.left_at_half) == np.sign(r.bias_at_half)).all()  # what equal weights leave has the sign of the first-order remainder
    old = pd.read_csv(T.DATA / "ridge_root.csv").groupby("src").root_expected.first()
    says(SUPP, f"gives one mix for every part of the day, {old.sense:.3f} and {old.uci:.3f}")
    # the other penalties: three predictions
    q = pd.read_csv(T.DATA / "ridge_mix_penalties_roots.csv").set_index(["src", "lam", "leads"])
    f = q.xs(first, level="leads").root_measured
    says(SUPP, f"the mix without bias was {f.sense[0.1]:.2f} and {f.sense[10.0]:.2f} in SENSE and {f.uci[0.1]:.2f} and {f.uci[10.0]:.2f} in Portugal")
    assert f.sense[0.1] < 0.45 < f.sense[10.0] < 0.5 and (f.uci > 0.52).all()  # held in three of four
    both = pd.concat([r.reset_index(), q.reset_index()])
    gap = (both.root_removal - both.root_measured).abs()
    assert len(both) == 18 and (gap <= 0.03).all()
    says(SUPP, f"the removal of single dates lay within {np.ceil(1000 * gap.max()) / 1000:.3f} of cross-fitting")
    six = both[both.leads == first]
    assert len(six) == 6 and (np.sign(six.bias_at_half) == np.sign(six.left_at_half)).all()

