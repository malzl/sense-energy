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
    train = B.one("train", src="sense", **keys).value
    share = B.one("acquired", src="sense", **keys).value, 100 - B.one("kept", src="sense", **keys).value
    says(MAIN, rf"acquired an optimism of {share[0]:.1f}\% of the held-out loss at 16:30 and lost {share[1]:.0f}\% of it by midnight. "
         rf"The product is a bias of {s.value:.1f}\% ({interval(s)}), almost twice the held-out benefit of {hs.value:.1f}\%",
         rf"In Portugal the bias was {u.value:.1f}\% ({interval(u)}) and the benefit {hu.value:.1f}\%",
         rf"The midnight update lowered its error by {hs.value:.1f}\% on held-out dates, but appeared to raise it by {-train:.1f}\% on the same dates in-sample")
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
    says(MAIN, rf"left a benefit of {one['bolt'][0]:.1f}\% in SENSE and {one['bolt'][1]:.1f}\% in Portugal")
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
    says(MAIN, rf"Chronos-2 fell behind by {min(worst):.1f} to {max(worst):.1f}\% in the middle of the evening")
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


def test_site_choice():
    d = {s: pd.read_csv(T.DATA / f"site_rules_{s}.csv").fillna({"minus": ""}).set_index(["rule", "minus"]) for s in T.SOURCES}
    a, b, diff = (d["sense"].loc[k] for k in (("in", ""), ("held", ""), ("held", "in")))
    assert diff.lo > 0 and all(d["uci"].loc[k].lo < 0 < d["uci"].loc[k].hi for k in (("held", "in"), ("held", "all"), ("in", "all")))
    everywhere = d["sense"].loc[("held", "all")]
    assert everywhere.lo < 0 < everywhere.hi and abs(everywhere.value) < 0.05
    says(SUPP, rf"the two rules reduced CRPS on later dates by {a.value:.1f}\% ({interval(a)}) and {b.value:.1f}\% ({interval(b)}). "
         f"The difference of {diff.value:.1f} points excluded zero ({interval(diff)})")
    a, b = (d["uci"].loc[k] for k in (("in", ""), ("held", "")))
    says(SUPP, rf"The reductions were {a.value:.1f}\% ({interval(a)}) and {b.value:.1f}\% ({interval(b)})")


def test_eight_datasets():
    d = B.pick(B.ALL, study="domains").set_index(["setting", "trained", "model", "src"]).sort_index()
    one, alt = (d.loc[("selected", a)] for a in ("early", "both"))
    left = alt[clear(alt, "bias")]
    assert len(one) == len(alt) == 24 and one.bias_lo.min() > 0 and len(left) == 9 and left.bias.min() > 0
    m = one.bias.median(), alt.bias.abs().median()
    says(MAIN, rf"Such a backtest favoured an update only if its held-out benefit exceeded {np.floor(m[0]):.0f}\% (median", "biased against the update in all 24 cases",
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
    says(MAIN, rf"COVID-19 cases kept a bias of {cases.min():.1f} to {cases.max():.1f}\%")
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
    says(SUPP, f"It missed it by {near.median():.1f} percentage points in the median, against {far.median():.1f}, and was closer in {(near < far).sum()} of 24 comparisons",
         f"had the wrong sign in {(train * later < 0).sum()} comparisons and the held-out benefit in seven")
    assert (held * later < 0).sum() == 7
    change = e.loc[("later", "fixed", "change_in_benefit")]
    np.testing.assert_allclose(change.value, later - base, atol=1e-6)
    assert len(change) == 24 and (change.hi < 0).sum() == 10 and not (change.lo > 0).any()
    says(MAIN, "(ten of 24 intervals below zero, none above)", "Ten of the 24 intervals lie below zero and none above", "clearly reduced the benefit of updating in ten of the 24 cases and clearly raised it in none",
         "Ten of the 24 intervals after training at the earlier origin (circles) lie below zero and none above", "the loss of benefit was clear in ten of 24 cases, not in all",
         f"cut the benefit of updating by up to {-change.value.min():.0f} percentage points")
    says(SUPP, "Ten of the 24 intervals for its change lie below zero and none above")
    fall = {k: (base["bolt", k], later["bolt", k]) for k in ("seattle", "favorita")}
    says(MAIN, rf"Its benefit fell from {fall['seattle'][0]:.1f} to {fall['seattle'][1]:.1f}\% for traffic speeds and from {fall['favorita'][0]:.1f} to {signed(fall['favorita'][1])}\% for retail transactions")
    assert (later - base).groupby("model").min().idxmin() == "bolt" and set((later - base).loc["bolt"].nsmallest(2).index) == set(fall)  # "The losses were largest for Chronos-Bolt Tiny"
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
         f"improved the update in {(gain > 0).sum()} of the 24 cases, hardly changed the early forecast")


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


def test_shares_of_optimism():
    far, low, back = [], [], []
    for key, c in CURVES.items():
        for arm, end in (("incumbent", 15), ("midnight", -1)):
            far.append(c.loc[(arm, "share", end)].value)
            low.append(c.loc[(arm, "share")].value.min())
            back += [(*key, arm)] if far[-1] > low[-1] else []
    v = {s: CURVES[s, "c2"].loc[("midnight", "share")].value for s in T.SOURCES}
    assert round(v["sense"][7]) == round(v["uci"][7]) and all(v[s][7] < 50 and 78 < v[s][-1] < 85 for s in v)
    says(MAIN, rf"falls to between {min(low):.0f} and {max(low):.0f}\% of the peak elsewhere")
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
    says(MAIN, r"rose from at most 10\% to more than 90\% for three small models trained from scratch")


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
    says(MAIN, f"though {1000 * 32 / 365:.0f} over those of a single series", rf"or with random origins, the bias stayed within {np.ceil(10 * rest) / 10:.1f}\% of zero")
    small = [x.value for k, m in (("default", "bolt_tiny"), ("chronos2", "c2")) for x in both("bias", study=k, model=m, trained="early")]
    says(MAIN, rf"{min(small):.0f} to {max(small):.0f}\% with default numbers of steps")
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
    says(MAIN, rf"the update was worth {s.value:.1f} and {signed(u.value)}\%")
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
    says(MAIN, "including a failed prediction on the length of the archive and a measure of the bias that we adopted after the results")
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
    says(MAIN, rf"the error at 16:30 fell by {whole['sense']:.0f}\% in SENSE and {whole['uci']:.0f}\% in Portugal, while the error at midnight rose by {rise['sense']:.1f} and {rise['uci']:.1f}\%",
         "Averaged over both origins, the error was lowest after two passes")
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


def test_library_example():
    d = pd.read_csv(T.DATA / "library.csv").set_index(["spacing", "metric"], verify_integrity=True)
    s = pd.read_csv(T.DATA / "library_searches.csv")
    day, hour, other = (d.loc[k] for k in ("daily", "hourly", "hourly_instead"))
    assert len(s) == 10 and (s.step_size == 24).all() and (d.searches == 10).all()
    v, w = day.value, hour.value
    says(MAIN, "chose a single origin per day in all ten runs", "In all ten runs, the default search of the library chose training windows a day apart", "All ten chose daily windows",
         rf"their error was {v.early_out:.1f}\% of the mean load at midnight and {v.late_out:.1f}\% at noon. "
         rf"With windows an hour apart, the same configurations had errors of {w.early_out:.1f} and {w.late_out:.1f}\%",
         rf"With daily windows, the in-sample error was {v.early_in:.1f}\% of the mean load at midnight and {v.late_in:.1f}\% at noon")
    assert abs(v.late_out / v.early_out - 1) < 0.05 and day.lo.held < 0 < day.hi.held  # "about equally accurate"
    noon, night = (other.loc[k] for k in ("late_out", "early_out"))
    says(MAIN, rf"lowered the error of the noon forecast by {noon.value:.0f}\% (95\% interval {interval(noon, d=0)}) and that of the midnight forecast by {night.value:.0f}\% ({interval(night)})",
         rf"at midnight, where both spacings train it, this brought no more than these {night.value:.0f}\%", rf"training at every hour lowered the held-out error at noon by {noon.value:.0f}\%")
    x, y = (d.loc[(k, "relative")] for k in ("daily", "hourly"))
    says(MAIN, rf"its bias was {x.value:.1f}\% with daily windows against {y.value:.1f}\% with hourly ones")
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
    says(MAIN, rf"hourly windows looked {worse[0]:.0f} to {worse[1]:.0f}\% worse. At every hour of the same validation days, they were {better[0]:.0f} to {better[1]:.0f}\% better",
         "At every hour, hourly windows had the lower loss for all ten. At midnight alone, daily windows kept the lower loss for nine")
    says(SUPP, rf"the loss of hourly windows was {worse[0]:.0f} to {worse[1]:.0f}\% higher",
         rf"hourly windows had the lower loss for all ten, by {better[0]:.0f} to {better[1]:.0f}\%",
         "daily windows had the lower loss for nine of the ten")
    q = pd.read_csv(T.DATA / "library.csv").query("spacing == 'hourly_instead'").set_index("metric").value  # the same comparison by cross-fitting
    says(SUPP, rf"hourly windows were only {q.early_out_validation_days:.0f}\% better at midnight in cross-fitting, against {q.early_out_other_days:.0f}\% on all other days")


def test_predictions():
    """The table of written predictions: its caption counts the outcomes in its last column."""
    table = SUPP[SUPP.index(r"\label{tab:plans}"):]
    rows = [r.split("&") for r in table[table.index(r"\midrule"):table.index(r"\bottomrule")].replace(r"\midrule", "").split(r"\\") if "&" in r]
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
         "For 30 of its 36 models, the search of NeuralForecast offers the forecast horizon as one of two window spacings")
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
