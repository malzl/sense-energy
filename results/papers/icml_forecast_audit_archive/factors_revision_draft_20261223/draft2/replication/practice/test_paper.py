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
CURVES = {(s, m): pd.read_csv(T.DATA / f"saved_curves_{s}_{m}.csv").set_index(["arm", "metric", "at"]).sort_index()
          for s in T.SOURCES for m in ("bolt", "c2")}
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
    """The bias is the product of its two factors and turns the held-out into the in-sample benefit (Appendix C.1)."""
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
    share = B.one("acquired", src="sense", **keys).value, 100 - B.one("kept", src="sense", **keys).value
    says(MAIN, rf"acquired an optimism of {share[0]:.1f}\% of the held-out loss at 16:30 and lost {share[1]:.0f}\% of it by midnight. "
         rf"The product is a bias of {s.value:.1f}\% (95\% interval {interval(s)})",
         rf"Updating at midnight lowered CRPS by {hs.value:.1f}\% held out ({interval(hs)}) but appeared to raise it by {-train:.1f}\% in-sample ({interval(inside, -1)}, Appendix Figure",
         rf"In Portugal the held-out benefit was {hu.value:.1f}\% ({interval(hu)}) and the bias {u.value:.1f}\% ({interval(u)})",
         rf"the midnight update lowered the error by {hs.value:.1f}\%. On the training dates it appeared to raise it by {-train:.1f}\%")
    assert s.value > hs.value and u.value > hu.value and s.lo > 1 and u.lo > 1 and hs.lo < 0.05 and hu.lo < 0  # larger and better established
    assert 1.75 < s.value / hs.value < 2 and 1.75 < (hs.value - train) / hs.value < 2  # "almost twice the benefit it was meant to measure"
    late = [x.value for x in both("bias", study="main", model="bolt_tiny", trained="late")]
    says(MAIN, rf"After training at midnight it was {signed(late[0])} and {signed(late[1])}\%")
    v = pd.read_csv(T.HERE.parent / "tables/issue_values.csv").set_index(["model", "src", "arm", "metric", "extra"]).sort_index()
    curves = {k: v.loc[("bolt", "sense", "incumbent", k)]["mean"].loc[1:15] for k in ("train", "held", "later")}
    assert curves["train"].max() < 0 and all(curves[k].loc[8:].min() > 0 for k in ("held", "later"))  # caption of Figure 1
    windows, random = ([B.one("bias", study="main", src=k, model=m, trained=arm).value for k in T.SOURCES for m in ("bolt_tiny", "c2")] for arm in ("windows", "random"))
    warm = {a: B.one("bias", study="main", src="noaa", model="bolt_tiny", trained=a) for a in ("early", "random", "windows")}
    windows.append(warm["windows"].value)
    says(MAIN, rf"random origins left {min(random):.1f} to {max(random):.1f}\% on the electricity datasets and {warm['random'].value:.1f} of {warm['early'].value:.1f}\% on hourly temperature",
         rf"Sampled windows left {min(windows):.1f} to {max(windows):.1f}\%")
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
    night = [r(k, "midnight", "policy") for k in T.SOURCES]
    says(MAIN, rf"left a benefit of {one['bolt'][0]:.1f}\% in SENSE and {one['bolt'][1]:.1f}\% in Portugal")
    assert all(b > 2 * a for a, b in zip(one["bolt"], night, strict=True))  # "more than doubled the benefit"
    free = {k: r(k, "initial", "later", "c2") for k in T.SOURCES}
    loss = {a: v.loc[("c2", "sense", a, "later_loss")]["mean"] for a in ("initial", "incumbent")}
    assert 0 < (loss["initial"][0] - loss["initial"][15]) - (loss["incumbent"][0] - loss["incumbent"][15]) < 0.2  # "the absolute benefit fell slightly"
    says(SUPP, rf"For Chronos-2 in SENSE it rose from {free['sense']:.1f} to {one['c2'][0]:.1f}\%")
    d = pd.read_csv(T.DATA / "bias_intermediate.csv").query("mode == 'issue_lead'").set_index(["assigned", "data"])
    near = d.loc[1]
    assert near.lo.min() > 0 and round(near.value.min()) == round(near.value.max())
    says(MAIN, rf"targets trained only at 17:00 still favoured the 16:30 forecast over the one at midnight by {near.value.iloc[0]:.0f}\%, whereas for training at 20:00 the intervals include zero")
    away = d.loc[2]
    assert away.lo.max() < 0 < away.hi.min()
    says(SUPP, rf"For dates trained at 20:00 it was {away.value['sense']:.1f}\% in SENSE and {away.value['uci']:.1f}\% in Portugal, with intervals that include zero")


def test_leads():
    change = max(abs(B.one("bias", study="main", src=s, model="bolt_tiny", trained="early, all leads").value
                     - B.one("bias", study="main", src=s, model="bolt_tiny", trained="early").value) for s in T.SOURCES)
    says(MAIN, f"changed the bias by at most {change:.1f} points")


def test_random_origins():
    d = pd.read_csv(T.DATA / "bias_resampled.csv").set_index(["src", "metric"])
    a, b = (d.loc[(s, "bias_narrowing")] for s in T.SOURCES)
    says(SUPP, f"reduced the bias by {a.estimate:.1f} points in SENSE ({a.joint_lo:.1f} to {a.joint_hi:.1f}) and {b.estimate:.1f} in Portugal ({b.joint_lo:.1f} to {b.joint_hi:.1f})")
    left = d.xs("bias_random", level="metric")
    assert left.joint_lo["sense"] > 0 > left.joint_lo["uci"]  # "included zero in Portugal but not in SENSE"
    fixed = [[B.one("bias", study="main", src=s, model="bolt_tiny", trained=t).value for t in ("early", "early, fixed positions")] for s in T.SOURCES]
    says(SUPP, rf"fixed positions reduced the bias from {fixed[0][0]:.1f} to {fixed[0][1]:.1f}\% in SENSE and from {fixed[1][0]:.1f} to {fixed[1][1]:.1f}\% in Portugal")


def test_unbounded_gap():
    """Appendix C.1: the difference between the two percentages has no limit, the bias has one."""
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
    assert everywhere.lo < 0 < everywhere.hi and abs(everywhere.value) < 0.05  # both rules give the same rounded reduction
    says(MAIN, rf"CRPS on later dates fell by {a.value:.1f}\% relative to never updating, against {b.value:.1f}\% when held-out losses decided or every site updated")


def test_eight_datasets():
    d = B.pick(B.ALL, study="domains").set_index(["setting", "trained", "model", "src"]).sort_index()
    one, alt = (d.loc[("selected", a)] for a in ("early", "both"))
    left = alt[clear(alt, "bias")]
    assert len(one) == len(alt) == 24 and one.bias_lo.min() > 0 and len(left) == 9 and left.bias.min() > 0
    m, end = ((d.loc[(k, "early")].bias.median(), d.loc[(k, "both")].bias.abs().median()) for k in ("selected", "16"))
    says(MAIN, rf"with intervals above zero and a median of {m[0]:.1f}\%", rf"on all eight datasets, by a median of {m[0]:.0f}\% of the held-out error", rf"across the 24 cases from {m[0]:.1f} to {m[1]:.1f}\%",
         "where 15 of the 24 intervals include zero and the other nine still favour the early forecast", "Nine intervals still exclude zero, all on the side of the early forecast")
    ratio = alt.bias.abs() / one.bias
    assert 0.19 < ratio.median() < 0.21  # "usually removes most of it"
    says(MAIN, f"removed more than half of the bias in {(ratio < 0.5).sum()} of the 24 cases")
    most = max(alt.bias.max(), *(B.pick(B.ALL, study=k, trained="random").bias.max() for k in ("main", "confirm", "default")))
    says(MAIN, rf"Even equal training left up to {most:.0f}\% in our experiments")
    apart = {(k, a): d.loc[(k, a)][lambda q: q.train * q.held < 0] for k in ("selected", "16") for a in ("early", "both")}
    assert all((apart[k, "early"].train < 0).all() for k in ("selected", "16"))  # the in-sample estimate favours the early forecast
    odd = apart["16", "both"].iloc[0]
    assert odd.held_lo < 0 < odd.held_hi
    says(SUPP, rf"the held-out benefit was ${odd.held:.1f}$\% and could not be distinguished from zero")
    n = {k: len(q) for k, q in apart.items()}
    assert n["selected", "both"] == 0 and n["16", "early"] == 15 and n["16", "both"] == 1, n
    says(MAIN, f"preferred the same forecast in all 24 cases, whereas they had disagreed in {n['selected', 'early']} after training at the earlier origin")
    says(SUPP, f"had opposite signs in {n['selected', 'early']} of the 24 cases", "After alternating, the signs agreed in all 24", "they differed in 15 cases and in one")
    cases = alt.xs("cases", level="src").bias
    assert cases.min() > alt.drop("cases", level="src").bias.abs().max()  # "COVID-19 cases kept the most"
    says(MAIN, rf"with {cases.min():.1f} to {cases.max():.1f}\% left for the three models")
    mean = lambda q: ((q.acquired + q.acquired_late) / 2).median()  # noqa: E731  # optimism over both origins, each relative to its own loss
    level = [mean(d.loc[("16", a)]) for a in ("early", "both")]
    says(SUPP, rf"mean optimism over the two origins was {level[0]:.1f}\% of the held-out loss after training at the earlier origin only and {level[1]:.1f}\% when the origin alternated")
    assert all(9 < x < 11 for x in level)  # "about a tenth" in the main text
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
    e = pd.read_csv(T.HERE.parent / "domains/tables/estimates.csv", dtype={"stage": str}).set_index(["stage", "arm", "metric", "model", "source"]).sort_index()
    train, held = (e.loc[("selected", "fixed", k)].value for k in ("train", "held"))
    later, base = (e.loc[("later", a, "benefit")].value for a in ("fixed", "base"))
    near, far = (abs(x - later) for x in (held, train))
    says(MAIN, f"missed the benefit observed there by {near.median():.1f} points in the median, against {far.median():.1f} for the in-sample estimate, "
         f"and had the wrong sign in seven of the 24 cases, against {(train * later < 0).sum()}", f"the benefit shrank in {(later < base).sum()} of 24 cases")
    assert (held * later < 0).sum() == 7
    speed = held.xs("seattle", level="source"), later.xs("seattle", level="source")
    assert speed[0].max() < 0
    says(SUPP, rf"suggested that updating raises CRPS by {-speed[0].max():.1f} to {-speed[0].min():.1f}\%, although it later reduced it by {speed[1].min():.1f} to {speed[1].max():.1f}\%")
    gain = e.loc[("later", "contrast", "midnight")].value
    says(MAIN, rf"lowered the CRPS of the update in {(gain > 0).sum()} of 24 cases, by a median of {gain.median():.1f}\%")


def test_reversed_decisions():
    d = B.pick(B.ALL)
    early = d[d.trained.str.startswith("early")]  # whatever the loss window, the positions and the length of the history
    helps = early[early.held_lo > 0]
    found = T.reversed_decisions()
    assert len(found) == 19 and (found.held > 0).all() and (found.trained == "early").all() and (found.axis == "origin").all()
    says(MAIN, f"This paper makes {len(early)} comparisons of two origins for models trained at the earlier one, many of them for the same fits after different numbers of passes. In {len(helps)} of them the interval for the held-out benefit lay above zero. "
         f"The in-sample backtest favoured the early forecast in {(helps.train < 0).sum()} of these, and in {len(found)} its interval excluded zero as well", "The 19 cases come from eight pairs of model and dataset, all with electricity data")
    assert found.groupby(["model", "src"]).ngroups == 8 and set(found.src) == {"sense", "uci", "gfc12"} and "bolt_tiny" not in set(found.model)
    against = d[d.bias < 0]
    assert (against.held_hi < 0).sum() == 1 and not ((d.held_hi < 0) & (d.train > 0)).any()  # the opposite error and why it could hardly occur
    says(SUPP, f"only one of the {len(against)} comparisons with a negative bias had a held-out interval below zero")
    context = B.ALL[B.ALL.axis != "origin"]
    says(SUPP, f"We searched {len(d)} comparisons", "Nineteen qualify", f"In {len(early)} of the {len(d)} the model had been trained at the earlier origin only",
         f"lay above zero in {len(helps)} of these and below zero in {(early.held_hi < 0).sum()}. The in-sample benefit was negative in {(helps.train < 0).sum()} of the {len(helps)}", f"None of the {len(context)} comparisons of context lengths")
    assert not (clear(context, "train") & clear(context, "held") & (context.train * context.held < 0)).any()
    single = B.fixed()
    single = single[~single.model.str.startswith("rank")]
    more = single[clear(single, "train") & clear(single, "held") & (single.train * single.held < 0)]
    assert len(single) == 5600 and (more.held > 0).all()
    says(SUPP, f"The table leaves out the {len(single):,} single settings", f"Another {len(more)} of these would qualify")
    assert (found[["train_lo", "train_hi", "held_lo", "held_hi"]].abs() < 0.05).any(axis=1).any()  # "Limits shown as 0.0 lie just beyond zero"


def test_two_factors():
    """Figure 3b and Section 5.3."""
    f = B.compared()
    says(MAIN, "Both factors for the 40 comparisons")
    lost = 100 * f.bias / f.acquired
    assert len(f) == 40 and lost.max() > 97 and round(f.acquired.min()) == 1
    says(MAIN, rf"it ranged from {lost.min():.0f}\% to almost all of the optimism, whereas the optimism ranged from {f.acquired.min():.0f} to {f.acquired.max():.0f}\% of the held-out loss")
    a, b = np.log(f.acquired), np.log(lost)
    part = np.cov(a, a + b)[0, 1] / np.var(a + b, ddof=1)
    assert 0.77 < part < 0.84  # "about four fifths of the variance of the bias"
    says(SUPP, rf"accounts for {100 * part:.0f}\% of the variance of the logarithm of the bias and the share lost for {100 * (1 - part):.0f}\%")
    more = pd.concat([f, B.pick(B.ALL, study="grid", trained="early")])
    a, b = np.log(more.acquired), np.log(100 * more.bias / more.acquired)
    part = np.cov(a, a + b)[0, 1] / np.var(a + b, ddof=1)
    assert len(more) == 68
    says(SUPP, rf"With these added, the shares of the variance given below would be {100 * part:.0f} and {100 * (1 - part):.0f}\%")
    lora = B.pick(B.ALL, study="grid", trained="early", model="c2_lora").bias
    assert len(lora) == 4
    says(MAIN, rf"at the validated setting their bias was {lora.min():.1f} to {lora.max():.1f}\%")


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
    says(MAIN, rf"puts the share lost at midnight at {s['sum']:.0f} and {u['sum']:.0f}\%, against {s.measured:.0f} and {u.measured:.0f}\% measured")
    says(SUPP, rf"For $\lambda=1$ it leaves {100 - s['sum']:.0f}\% of the optimism at midnight in SENSE and {100 - u['sum']:.0f}\% in Portugal")
    assert all(0.35 < -k["size"] / k.distance < 0.45 for k in (u, s))  # "about two fifths"
    each = d.xs(("both", "all"), level=("design", "dates"))
    assert each.distance.abs().max() < 1e-6
    says(SUPP, rf"left a norm term of ${T.num(each['size'].min())}$ to {each['size'].max():.1f}\%",
         rf"Cross-fitting gave ${each.measured.min():.1f}$ to {each.measured.max():.1f}\%")
    at_one = each.xs(1.0, level="lam")
    assert at_one["sum"].abs().max() < 1 and 2 < at_one.measured.abs().max() < 3
    says(MAIN, r"the predicted bias is below 1\% of the optimism at 16:30 (at most 3\% measured")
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
    says(MAIN, "agrees with cross-fitting (open circles) to within five percentage points. Shading")
    says(SUPP, f"was within {max(worst):.1f} percentage points of the cross-fitted share")


def test_ridge_formula():
    d = pd.concat([pd.read_csv(T.DATA / f"ridge_{s}.csv").assign(src=s) for s in T.SOURCES])
    error = 100 * (d.predicted / d.held - 1).abs()
    says(SUPP, rf"by {error.median():.2f}\% in the median over all settings and origins and by at most {error.max():.1f}\%")


def test_shares_of_optimism():
    one, far, low, back = [], [], [], []
    for key, c in CURVES.items():
        for arm, near, end in (("incumbent", 1, 15), ("midnight", 14, -1)):
            one.append(c.loc[(arm, "share", near)].value)
            far.append(c.loc[(arm, "share", end)].value)
            low.append(c.loc[(arm, "share")].value.min())
            back += [(*key, arm)] if far[-1] > low[-1] else []
    v = {s: CURVES[s, "c2"].loc[("midnight", "share")].value for s in T.SOURCES}
    assert round(v["sense"][7]) == round(v["uci"][7]) and all(v[s][7] < 50 and 78 < v[s][-1] < 85 for s in v)
    says(MAIN, rf"one new reading removes {100 - max(one):.0f} to {100 - min(one):.0f}\% of the optimism of the two networks", rf"optimism falls to between {min(low):.0f} and {max(low):.0f}\% of the peak",
         rf"At the far end of the evening, the two networks (CRPS) still have {min(far):.0f} to {max(far):.0f}\% of it", "In seven of the eight cases, part of it returns toward the far end of the evening")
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
    says(MAIN, r"rose from at most 10\% to more than 90\% for three small models trained from scratch",
         rf"For Chronos-Bolt Tiny it rose from {b['uci', 'actual']} to {b['uci', 'aligned']}\% in Portugal and from {b['sense', 'actual']} to "
         rf"{b['sense', 'aligned']}\% in SENSE, where hiding the new readings alone did as much")
    assert abs(d["sense", "bolt", "mask"] - d["sense", "bolt", "aligned"]) < 1.5


def test_model_combinations():
    d = B.pick(B.ALL, study="grid")
    assert d.groupby(["trained", "model", "src"]).size().eq(2).all()
    g = d.groupby(["trained", "model", "src"]).bias.mean()  # both learning-rate schedules of a model share its data and folds
    pre = g[g.index.isin(MODELS, level="model")]
    early, late, windows = (pre[k] for k in ("early", "late", "windows"))
    assert len(early) == 10 and early.min() > 0 and late.max() < 0
    says(MAIN, rf"with medians of {early.median():.1f} and {signed(late.median())}\%")
    line, patch = (sorted(g["early", m]) for m in ("linear", "patch"))
    assert f"{line[0]:.1f}" == f"{line[1]:.1f}"
    says(SUPP, rf"{line[0]:.1f}\% in both datasets for the linear model and {patch[0]:.1f} and {patch[1]:.1f}\% for the PatchTST variant",
         rf"between {early.min():.1f} and {early.max():.1f}\% with a median of {early.median():.1f}\%",
         rf"between {signed(late.min())} and {signed(late.max())}\% with a median of {signed(late.median())}\%",
         rf"between {signed(windows.min())} and {windows.max():.1f}\%",
         f"excluded zero in all 28 rows of Table~\\ref{{tab:crossmodels}} after training at 16:30 and in {clear(d[d.trained == 'late'], 'bias').sum()} of 28 after training at midnight")
    assert (d[d.trained == "early"].bias_lo > 0).all()


def test_shares_of_dates():
    """Section 5.5 and Appendix F.2: the bias and the difference in optimism against the share of dates trained at 16:30."""
    d = B.shares().query("setting == 'common'").set_index(["dates", "decay", "metric", "model", "src"]).sort_index()
    at = (10, 30, 50, 70, 90)
    q = d.loc["all"]
    large = lambda v: v[v.index.isin(MODELS, level="model")]  # noqa: E731
    small = lambda v: v[~v.index.isin(MODELS, level="model")]  # noqa: E731
    clear_off = lambda v: int(((v.lo > 0) | (v.hi < 0)).sum())  # noqa: E731
    # one divisor for all shares
    off = pd.concat([q.loc[(k, f"fixed_off_{s}")] for k in ("flat", "linear") for s in at])
    bend = pd.concat([q.loc[(k, "fixed_rel_off")].value for k in ("flat", "linear")])
    assert len(off) == 140 and len(bend) == 28
    says(SUPP, rf"deviated from the line by {bend.min():.0f} to {bend.max():.0f}\% of the distance between the two single origins on average",
         f"The interval for the deviation excluded zero in {clear_off(off)} of the 140 comparisons, about as many as chance alone would produce")
    assert clear_off(off) <= 10
    # the bias of Equation (2)
    off = {k: pd.concat([q.loc[(k, f"off_{s}")] for s in at]) for k in ("flat", "linear")}
    pre, scratch = {k: large(v) for k, v in off.items()}, pd.concat([small(v) for v in off.values()])
    assert len(pre["flat"]) == len(pre["linear"]) == 50 and len(scratch) == 40
    size = {k: (v.value.abs().max(), v.value.abs().mean()) for k, v in pre.items()}
    says(MAIN, f"stayed within {size['flat'][0]:.1f} points of the straight line between the two single origins and within {size['flat'][1]:.1f} on average "
         f"({size['linear'][0]:.1f} and {size['linear'][1]:.1f} with a falling rate)",
         f"sagged up to {scratch.value.abs().max():.1f} points below the line, because their held-out loss at 16:30, by which we divide, rose when few dates were trained there")
    says(SUPP, f"it stayed within {size['flat'][0]:.1f} points of the line and deviated from it by {size['flat'][1]:.1f} on average. "
         f"With a falling rate the two numbers were {size['linear'][0]:.1f} and {size['linear'][1]:.1f}. The interval for the deviation excluded zero in {clear_off(pd.concat(pre.values()))} of these 100 comparisons",
         f"the bias lies below the line at every inner share, by up to {scratch.value.abs().max():.1f} points and by {scratch.value.abs().mean():.1f} on average")
    assert scratch.value.max() < 0
    loss = pd.concat([q.loc[(k, "loss_0")].value for k in ("flat", "linear")]) - 100
    more, chronos = small(loss), large(loss)[lambda v: v.index.get_level_values("model") != "ttm"]
    assert len(more) == 8 and len(chronos) == 16
    says(SUPP, rf"their held-out loss there was {more.min():.0f} to {more.max():.0f}\% higher than with all dates, against at most {chronos.max():.0f}\% for the four Chronos configurations")
    left, line = (large(q.loc[("flat", m)].value) for m in ("left_70", "line_70"))
    says(SUPP, rf"the line leaves a median of {line.median():.0f}\% of the bias of 16:30 alone, and the pretrained configurations kept {left.median():.0f}\% (range {left.min():.0f} to {left.max():.0f})")
    assert 45 < left.median() < 56  # "about half of the bias was left"
    ends = q.loc[("flat", "fixed_ends")].value
    says(SUPP, f"the mean of the two single-origin values lay {large(ends).min():.1f} to {large(ends).max():.1f} points on the side of the early forecast",
         f"In the two models trained from random weights it lay between ${small(ends).min():.1f}$ and {small(ends).max():.1f}")
    # each group of dates against its share, with one divisor
    v = d.value
    own = {k: pd.DataFrame({x: v.loc[(z, "flat", f"fixed_{x}")] for x in at}) for k, z in (("early", "at_1630"), ("late", "at_midnight"))}
    single = [q.loc[("flat", f"fixed_{k}")].value for k in (0, 100)]
    part = {"early": pd.DataFrame({x: x / 100 * (own["early"][x] - single[1]) for x in at}), "late": pd.DataFrame({x: (1 - x / 100) * (own["late"][x] - single[0]) for x in at})}
    a, b = (large(own[k]).median() for k in ("early", "late"))
    says(SUPP, rf"rose from {a[90]:.1f}\% for the dates trained at 16:30 when they were 90\% of all dates to {a[10]:.1f}\% when they were 10\%, "
         rf"and from {signed(b[10])} to {signed(b[90])}\% for the dates trained at midnight")
    add, take = (large(part[k]).median() for k in ("early", "late"))
    says(SUPP, f"the dates at 16:30 add at most {add.max():.1f} points and the dates at midnight take away at most {-take.min():.1f} (medians by share)")
    add, take = (small(part[k]).median() for k in ("early", "late"))
    says(SUPP, f"the two contributions reach {add.max():.1f} and {signed(take.min())} points and again offset each other")
    # the ridge regressions
    r = pd.concat(pd.read_csv(T.DATA / f"ridge_shares_{s}.csv") for s in T.SOURCES).query("lam == 1").groupby(["src", "dates", "share"]).mean(numeric_only=True)
    r = r.assign(gap=r.distance + r["size"], found=r.measured_early - r.measured_late).assign(late=lambda q: q.expected_early - q.gap)
    first, second = r.xs("at_1630", level="dates"), r.xs("at_midnight", level="dates")
    lost = pd.concat([first.gap / first.expected_early, -second.gap / second.late]) * 100, pd.concat([first.found / first.measured_early, -second.found / second.measured_late]) * 100
    assert len(lost[0]) == 20
    says(SUPP, rf"each group loses {lost[0].min():.0f} to {lost[0].max():.0f}\% of its optimism at the other origin according to the proposition with $\lambda=1$ ({lost[1].min():.0f} to {lost[1].max():.0f}\% measured)")
    says(MAIN, rf"each group still loses {lost[0].min():.0f} to {lost[0].max():.0f}\% of its optimism at the other origin")
    grown, bend, kept = {}, {}, {}
    for k in ("gap", "found"):
        whole = r.xs("all", level="dates")[k].unstack()
        grown[k] = pd.concat([first[k].unstack()[10] / whole[100], second[k].unstack()[90] / whole[0]])
        bend[k] = (pd.concat([whole[x] - x / 100 * whole[100] - (1 - x / 100) * whole[0] for x in at], axis=1).div(whole[100], axis=0) * 100).abs().max(axis=1)
        kept[k] = 100 * whole[70] / whole[100]
    says(SUPP, f"to {grown['gap'].min():.1f} to {grown['gap'].max():.1f} times its value at a single origin for a group of 10\\% ({grown['found'].min():.1f} to {grown['found'].max():.1f} times measured)",
         rf"lies within {bend['gap'].max():.1f}\% of its value at 16:30 from the straight line, and the measured one within {bend['found']['sense']:.1f}\% in SENSE and {bend['found']['uci']:.1f}\% in Portugal",
         rf"the proposition leaves {kept['gap']['sense']:.0f}\% of the difference in SENSE and {kept['gap']['uci']:.0f}\% in Portugal, against {kept['found']['sense']:.0f} and {kept['found']['uci']:.0f}\% measured")
    held = r.xs("all", level="dates").held_early.unstack()
    assert all(4 < x < 7.5 for x in held[0] / held[100])  # "four to seven times as high"
    # groups of dates by Equation (2)
    groups = [pd.concat([d.loc[(k, z, f"bias_{s}")] for z in ("flat", "linear") for s in at]) for k in ("at_1630", "at_midnight")]
    assert [len(v) for v in groups] == [140, 140] and groups[0].value.min() > 0 and groups[1].value.max() < 0
    says(SUPP, f"The interval excluded zero in {(groups[0].lo > 0).sum()} and {(groups[1].hi < 0).sum()} of them")
    half = [large(d.loc[(k, "flat", "bias_50")]).value.median() for k in ("at_1630", "at_midnight", "all")]
    says(MAIN, rf"The median over the ten combinations was {half[0]:.1f}\% for dates trained at 16:30, ${half[1]:.1f}$\% for dates trained at midnight and {half[2]:.1f}\% for all dates")
    says(SUPP, rf"the medians over the ten pretrained combinations were {half[0]:.1f} and {signed(half[1])}\%, and {half[2]:.1f}\% over all dates")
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
    says(MAIN, rf"the bias was then {s.value:.1f}\% in both SENSE ({interval(s)}) and Portugal ({interval(u)})")
    d = B.pick(B.ALL, **keys)
    assert d[d.trained == "early"].bias_min.min() > 0  # "positive in each of the four repetitions"
    late = both("bias", trained="late", **keys)
    rest = d[d.trained.isin(["random", "windows"])].bias.abs().max()
    assert all(x.hi < 0 for x in late)
    held, train = ([x.value for x in both(m, trained="early", **keys)] for m in ("held", "train"))
    assert min(train[0], held[0]) > 0 > max(train[1], held[1])  # "It changed no decision"
    says(MAIN, "It changed no decision, because both backtests favoured the update in SENSE and the early forecast in Portugal",
         f"This makes {1000 * 32 / 365:.0f} passes over one year of daily targets", rf"stayed within {np.ceil(10 * rest) / 10:.1f}\% of zero with random origins or with the sampled windows that AutoGluon uses")
    small = [x.value for k, m in (("default", "bolt_tiny"), ("chronos2", "c2")) for x in both("bias", study=k, model=m, trained="early")]
    says(MAIN, rf"was {min(small):.0f} to {max(small):.0f}\% after the default number of steps in two libraries")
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
    says(MAIN, f"Chronos-2 passes each target {passes.min():.0f} to {passes.max():.0f} times at the default settings", f"Its bias was {text}, about a quarter and a half of the held-out benefit")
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
    says(MAIN, rf"random origins raised its CRPS for Chronos-Bolt Tiny by {change['sense', 'random']:.1f} and {change['uci', 'random']:.1f}\%")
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
    says(MAIN, rf"the bias against its midnight update was {g[0].value:.0f}\% ({interval(g[0], d=0)}) for traffic, where the update was also {-held[0].value:.0f}\% worse on held-out days, "
         rf"and {g[1].value:.0f}\% ({interval(g[1], d=0)}) for load", rf"With random origins it was {free[0].value:.1f} and {free[1].value:.1f}\%, the second still above zero")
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
    says(MAIN, rf"would have stopped after one pass, with a bias of {stop[0].value:.0f} and {stop[1].value:.0f}\%")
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
    says(MAIN, rf"which acquired an optimism of {learnt[0]:.0f} and {learnt[1]:.0f}\% in one pass, against {small[0]:.0f} and {small[1]:.0f}\% for Chronos-Bolt Tiny")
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
    """Figure 3a: optimism at equal summed learning rates, interpolated between the passes at a constant rate of 1e-5."""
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
    says(MAIN, f"a falling rate gave {fall.min():.2f} to {fall.max():.2f} times the optimism of a constant one")
    says(SUPP, f"had {fall.min():.2f} to {fall.max():.2f} times the optimism of the constant rate",
         f"it was {slow.min():.2f} to {slow.max():.2f} times and with $10^{{-4}}$ {fast.min():.2f} to {fast.max():.2f} times as large")
    c2 = fast["c2"]
    assert c2.max() < fast.drop("c2").min() + 0.1 and 0.2 < c2.median() < 0.3 and (fast < 1).mean() > 0.8 and round(1 / fast.min()) == 5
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
    says(MAIN, r"had a bias of about 2\% at the library default")
    says(SUPP, rf"whose bias was {a.value:.1f} and {b.value:.1f}\%")
    a, b = both("bias", setting="large", **keys)
    several = both("bias", setting="large_both", **keys)
    late = both("bias", setting="large_midnight", **keys)
    assert min(a.lo, b.lo) > 0 and max(x.hi for x in late) < 0
    says(MAIN, rf"and of {a.value:.1f} and {b.value:.1f}\% with larger trees. Adding rows built at midnight cut the latter to {several[0].value:.1f} and {several[1].value:.1f}\%")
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
         rf"and the median bias from {m.bias['1']:.1f} to {m.bias['16']:.1f}\%", r"the bias grew from about 1 to about 7\%, and with a sixteenth of the days it ended equally high")
    assert all(0.8 < g[s, 1.0, 1] < 1.3 and 6.5 < g[s, 1.0, 16] < 7.5 and abs(g[s, 0.0625, 16] - g[s, 1.0, 16]) < 0.5 for s in T.SOURCES)
    ends = {(v, e): (x.xs(e, level="passes").min(), x.xs(e, level="passes").max()) for v, x in (("a", a), ("g", g)) for e in (1, 16)}
    says(SUPP, rf"It lay between {ends['a', 1][0]:.1f} and {ends['a', 1][1]:.1f}\% of the held-out loss after one pass and between {ends['a', 16][0]:.1f} and {ends['a', 16][1]:.1f}\% after 16",
         rf"from between {ends['g', 1][0]:.1f} and {ends['g', 1][1]:.1f}\% to between {ends['g', 16][0]:.1f} and {ends['g', 16][1]:.1f}\%",
         rf"with {g['sense', 1.0, 1]:.1f}\% against {g['sense', 0.0625, 1]:.1f}\% in SENSE and {g['uci', 1.0, 1]:.1f}\% against {g['uci', 0.0625, 1]:.1f}\% in Portugal after one pass",
         *(f"{g[s, 1.0, 1]:.1f}, {g[s, 0.25, 4]:.1f} and {g[s, 0.0625, 16]:.1f}" for s in T.SOURCES))
    ratio = {k: [[v[s, 1.0, e] / v[s, 0.0625, e] for e in (1, 2, 4)] for s in T.SOURCES] for k, v in (("gap", gap), ("bias", g))}
    assert [[x > 2 for x in q] for q in ratio["gap"]] == [[True, True, False], [True, False, False]] and np.max(ratio["bias"]) < 2  # the first prediction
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
    left = [x[2] for x in best]
    says(MAIN, rf"was lowest after two to eight, with a bias of {min(left):.1f} to {max(left):.1f}\%")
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
    assert all(abs(best[s, names[3]] - best[s, names[0]]) < 0.35 for s in T.SOURCES)  # "about the same bias"
    says(MAIN, "at its lowest error Chronos-Bolt Base had about the same bias")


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
         rf"and mixed lengths still left {-mixed[0].value:.1f} and {-mixed[1].value:.1f}\%")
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
    pair = pd.concat([t3, t0]).ratio
    says(MAIN, f"An estimate from the gradients of one fit was {pair.min():.1f} to {pair.max():.1f} times the measured bias for TimesFM~3.0 and T0~gamma and typically "
         f"{mid['bolt'].min():.0f} to {mid['bolt'].max():.0f} times for Chronos-Bolt Tiny")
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
    says(MAIN, "chose training windows spaced a day apart in all ten runs", rf"raises the error from {v.early_in:.1f} to {v.late_in:.1f}\% of the mean load")
    assert abs(v.late_out / v.early_out - 1) < 0.05 and day.lo.held < 0 < day.hi.held  # "about equally accurate"
    x, y = (d.loc[(k, "relative")] for k in ("daily", "hourly"))
    says(SUPP, "chose windows a day apart in all ten runs", rf"raises the error from {v.early_in:.1f} to {v.late_in:.1f}\% of the mean load",
         rf"about equally accurate, at {v.early_out:.1f} and {v.late_out:.1f}\%", rf"The bias against the update was {x.value:.1f}\% ({interval(x)})",
         rf"ranged from {x.min_run:.0f} to {x.max_run:.0f}\%, the largest for a network whose in-sample error at midnight had fallen to {day.min_run.early_in:.1f}\%",
         rf"the bias was {y.value:.1f}\% ({interval(y)}). The two backtests then put the benefit of the update at {w.train:.1f} and {w.held:.1f}\%")
    assert s.gap_daily.idxmax() == s.in_daily.idxmin() and x.lo > 0 and x.min_run > 0 and y.value < x.value / 2  # both predictions held
    assert abs(w.held - w.train) < y.value  # "These percentages differ by less than the bias"
    says(SUPP, f"{s.passes_daily.min():.0f} to {s.passes_daily.max():.0f} times instead of {s.passes_hourly.min():.0f} to {s.passes_hourly.max():.0f} times",
         rf"{other.value.late_out:.0f}\% lower at noon ({interval(other.loc['late_out'], d=0)}) and {other.value.early_out:.0f}\% lower at midnight ({interval(other.loc['early_out'])})")


def test_library_validation():
    """The configurations chosen by the search, fitted with both spacings and scored on the same validation days."""
    d = pd.read_csv(T.DATA / "library_validation.csv").set_index(["seed", "scored", "spacing"]).loss.unstack("spacing")
    ratio = (d.hourly / d.daily).unstack("scored")
    assert len(ratio) == 10 and (ratio.library > 1).all() and (ratio.every_hour < 1).all() and (ratio.midnight < 1).sum() == 1
    says(MAIN, "Hourly windows had the lower error in all ten runs when scored at every hour, but in only one when scored at midnight")
    says(SUPP, rf"the loss of hourly windows was {100 * (ratio.library.min() - 1):.0f} to {100 * (ratio.library.max() - 1):.0f}\% higher",
         rf"hourly windows had the lower loss for all ten, by {100 * (1 - ratio.every_hour.max()):.0f} to {100 * (1 - ratio.every_hour.min()):.0f}\%",
         "daily windows won for nine of the ten")


def test_norm_term():
    """Section 5.5 and Appendix J.2: gradient estimates of the norm term, and the level of error as a second reading."""
    every = pd.read_csv(T.DATA / "size_terms.csv")
    d = T.size_fits().set_index(["model", "src"])
    assert len(d) == 26 and d[["kept", "measured_kept", "bias", "measured_bias"]].notna().all().all()
    named = [("t0", "cases"), ("t3", "cases"), ("tfm25", "gfc12")]  # named in the plan, in the order of the text
    rest = d.drop(named)
    first, found, rho = 100 - d.kept, 100 - d.measured_kept, lambda q: q.kept.corr(q.measured_kept, method="spearman")
    assert (first.loc[named] > first.median()).all() and rho(d) > 0 and "Both conditions were met" in SUPP
    whole = lambda v: "{:.0f}, {:.0f} and {:.0f}".format(*v.loc[named])  # noqa: E731
    tenth = lambda v: "{:.1f}, {:.1f} and {:.1f}".format(*v.loc[named])  # noqa: E731
    says(SUPP, rf"The estimated share lost was {whole(first)}\% in the three named cases, against {whole(found)}\% measured and an estimated median of {first.median():.0f}\% over all cases",
         rf"Their estimated bias was {tenth(d.bias)}\%, against {tenth(d.measured_bias)}\% measured. These three kept the largest bias of all 26 cases")
    assert d.measured_bias.loc[named].min() > rest.measured_bias.abs().max()
    says(MAIN, "come within three points of the largest remainders but are too imprecise for the smaller ones")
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
