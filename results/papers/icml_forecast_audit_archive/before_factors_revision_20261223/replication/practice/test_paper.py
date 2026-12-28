"""The numbers that the text quotes from the practice study, rebuilt from the stored aggregates.

Each test builds the wording from the tables and looks for it in main.tex and supplements.tex.
"""

import re

import numpy as np
import pandas as pd
import tables as T

ROOT = T.HERE.parents[1]
MAIN = (ROOT / "main.tex").read_text()
SUPP = (ROOT / "supplements.tex").read_text()
CURVES = {(s, m): pd.read_csv(T.DATA / f"saved_curves_{s}_{m}.csv").set_index(["arm", "metric", "at"]).sort_index()
          for s in T.SOURCES for m in ("bolt", "c2")}


def says(text, *phrases):
    flat = re.sub(r"\s+", " ", text)
    for p in phrases:
        assert p in flat, p


def pct(x, d=0):
    return T.num(x, d)


def test_tables():
    T.check()


def test_main_experiment():
    v = pd.read_csv(T.HERE.parent / "tables/issue_values.csv").set_index(["model", "src", "arm", "metric", "extra"]).sort_index()

    def r(src, arm, metric, model="bolt"):
        q = v.loc[(model, src, arm, metric, 15)]
        return q.rename({"mean": "value"})

    s, u = (r(k, "incumbent", "gap") for k in T.SOURCES)
    hs, hu = (r(k, "incumbent", "held") for k in T.SOURCES)
    held, train = hs.value, r("sense", "incumbent", "train").value
    says(MAIN, rf"lowered CRPS by {held:.1f}\% held out (95\% interval {interval(hs)}) but appeared to raise it by {-train:.1f}\% in-sample, "
         f"a gap of {s.value:.1f} points ({interval(s)}; Appendix",
         rf"In Portugal the held-out benefit was {hu.value:.1f}\% ({interval(hu)}) and the gap {u.value:.1f} points ({interval(u)})",
         rf"the midnight update lowered the error by {held:.1f}\%. On the training dates it appeared to raise it by {-train:.1f}\%",
         f"off by {s.value:.1f} percentage points")
    assert s.value > held and u.value > hu.value and s.lo > 0 and u.lo > 0 and hu.lo < 0  # larger and better established
    late = [-r(k, "midnight", "gap").value for k in T.SOURCES]
    says(MAIN, f"the update looked {late[0]:.1f} and {late[1]:.1f} points better than it was")
    curves = {k: v.loc[("bolt", "sense", "incumbent", k)]["mean"].loc[1:15] for k in ("train", "held", "later")}
    assert curves["train"].max() < 0 and all(curves[k].loc[8:].min() > 0 for k in ("held", "later"))  # caption of Figure 1
    windows = [r(k, "native", "gap", m).value for k in T.SOURCES for m in ("bolt", "c2")]
    random = [r(k, "uniform", "gap", m).value for k in T.SOURCES for m in ("bolt", "c2")]
    says(MAIN, f"random origins left {min(random):.1f} to {max(random):.1f} points. Sampled windows left {min(windows):.1f} to {max(windows):.1f}")
    left = {(k, m, e): v.loc[(m, k, "native", "gain", e)]["mean"] for k in T.SOURCES for m in ("bolt", "c2") for e in (0, 15)}
    share = max(x / v.loc[(m, k, "incumbent", "gain", e)]["mean"] for (k, m, e), x in left.items())  # optimism after sampled windows
    says(SUPP, *(f"{left[k, m, 0]:.2f} and {left[k, m, 15]:.2f}" for k in T.SOURCES for m in ("bolt", "c2")),
         rf"at most {100 * share:.0f}\% of the values after training at 16:30 only")
    # accuracy on later dates
    assert all(7.5 < r(k, "initial", "later").value < 8 for k in T.SOURCES)  # "almost 8%"
    one = {m: [r(k, "incumbent", "policy", m).value for k in T.SOURCES] for m in ("bolt", "c2")}
    night = {m: [r(k, "midnight", "policy", m).value for k in T.SOURCES] for m in ("bolt", "c2")}
    says(MAIN, rf"left a benefit of {one['bolt'][0]:.1f}\% in SENSE and {one['bolt'][1]:.1f}\% in Portugal")
    assert all(b > 2 * a for a, b in zip(one["bolt"], night["bolt"], strict=True))  # "more than doubled the benefit"
    assert max(b - a for a, b in zip(one["c2"], night["c2"], strict=True)) < 1
    free = {k: r(k, "initial", "later", "c2").value for k in T.SOURCES}
    assert min(free["sense"], one["c2"][0]) > 7  # "stayed above 7%"
    assert one["c2"][0] > 0.97 * free["sense"] and 0.6 < one["c2"][1] / free["uci"] < 0.72  # "lost nothing in SENSE and about a third in Portugal"
    d = pd.read_csv(T.HERE.parent / "tables/intermediate.csv").astype({"assigned": str}).query("mode == 'issue_lead'").set_index("assigned")
    assert len(d.loc["1"]) == 2 and d.loc["1"].gap.min() > 20 and d.loc["2"].gap_lo.max() < 0  # trained at 17:00 and at 20:00
    c = pd.read_csv(T.HERE.parent / "tables/issue_checks.csv").query("arm == 'incumbent'").set_index(["model", "src"])["median"]
    size = {"sense": 1190, "uci": 1440}  # training targets per fit
    n = {m: [c[m, k] * batch / size[k] for k in T.SOURCES] for m, batch in (("bolt", 32), ("c2", 256))}
    says(MAIN, f"had passed over them {min(n['bolt']):.0f} to {max(n['bolt']):.0f} times for Chronos-Bolt Tiny and "
         f"{min(n['c2']):.0f} to {max(n['c2']):.0f} times for Chronos-2")


def test_leads():
    d = pd.read_csv(T.HERE.parent / "tables/transfer_metrics.csv").query("metric == 'gap'").set_index(["src", "arm"])["mean"]
    change = max(abs(d[k, "all_leads"] - d[k, "incumbent"]) for k in T.SOURCES)
    says(MAIN, f"changed the gap of Chronos-Bolt Tiny by at most {change:.1f} points")


def test_site_choice():
    d = {s: pd.read_csv(T.DATA / f"site_rules_{s}.csv").fillna({"minus": ""}).set_index(["rule", "minus"]) for s in T.SOURCES}
    a, b, diff = (d["sense"].loc[k] for k in (("in", ""), ("held", ""), ("held", "in")))
    assert diff.lo > 0 and all(d["uci"].loc[k].lo < 0 < d["uci"].loc[k].hi for k in (("held", "in"), ("held", "all"), ("in", "all")))
    everywhere = d["sense"].loc[("held", "all")]
    assert everywhere.lo < 0 < everywhere.hi and abs(everywhere.value) < 0.1  # "did as well as the held-out choice"
    says(MAIN, rf"CRPS on later dates fell by {a.value:.1f}\% relative to never updating, against {b.value:.1f}\% when held-out losses decided")


def test_eight_datasets():
    d = pd.read_csv(T.HERE.parent / "domains/tables/estimates.csv", dtype={"stage": str})
    d = d.set_index(["stage", "arm", "metric", "model", "source"]).sort_index()
    gap, alt = (d.loc[("selected", a, "gap_pp")] for a in ("fixed", "alternate"))
    train, held = (d.loc[("selected", "fixed", k)] for k in ("train", "held"))
    assert len(gap) == 24 and gap.lo.min() > 0 and ((alt.lo > 0) | (alt.hi < 0)).sum() == 2
    m = gap.value.median(), alt.value.abs().median()
    long = d.loc[("16", "fixed", "gap_pp")].value.median(), d.loc[("16", "alternate", "gap_pp")].value.abs().median()
    says(MAIN, f"by a median of {m[0]:.1f} percentage points", f"with intervals above zero and a median of {m[0]:.1f} points",
         f"across the 24 cases from {m[0]:.1f} to {m[1]:.1f} points", f"from {long[0]:.1f} to {long[1]:.1f} when both schedules ran for exactly 16 passes")
    level = [np.mean([100 * d.loc[("16", a, r)].value / d.loc[("16", a, h)].value for r, h in (("R_early", "early_hold"), ("R_mid", "late_hold"))])
             for a in ("alternate", "fixed")]
    says(SUPP, rf"it was {level[0]:.1f}\% of the held-out loss when the origin alternated and {level[1]:.1f}\% when it did not")
    assert all(9 < x < 11 for x in level)  # "about a tenth" in the main text
    kept = alt[(alt.lo > 0) | (alt.hi < 0)].value.sort_values()
    assert kept.index.tolist() == [("t3", "cases"), ("t0", "cases")]
    part = kept / gap.value[kept.index]
    assert 0.3 < part.iloc[0] < 0.37 and 0.47 < part.iloc[1] < 0.55  # "a third and a half of the bias"
    says(MAIN, f"For two models {kept.iloc[0]:.1f} and {kept.iloc[1]:.1f} points remained, a third and a half of the bias")
    scale = {s: q.value.unstack("arm") for s, q in ((s, d.loc[s].reset_index().query("metric in ['R_early', 'R_mid', 'early_hold']")
             .set_index(["metric", "model", "source", "arm"])) for s in ("selected",))}["selected"].fixed
    relative = 100 * (scale["R_early"] - scale["R_mid"]) / scale["early_hold"]
    assert len(relative) == 24 and relative.min() > 0
    says(SUPP, f"with a median of {relative.median():.1f} points against {m[0]:.1f}")
    t0 = ("t0", "noaa")
    says(MAIN, rf"updating reduced the CRPS of T0~gamma by {train.value[t0]:.1f}\% in-sample and by {held.value[t0]:.1f}\% held out")
    flip = train.value * held.value < 0
    clear = flip & ((train.lo > 0) | (train.hi < 0)) & ((held.lo > 0) | (held.hi < 0))
    assert clear[clear].index.tolist() == [("t0", "uci")]
    says(MAIN, f"In {flip.sum()} cases the two backtests disagreed on the sign, although both intervals excluded zero only for T0~gamma in Portugal")
    later, base = (d.loc[("later", a, "benefit")].value for a in ("fixed", "base"))
    near, far = (abs(x.value - later) for x in (held, train))
    says(MAIN, f"in {(near < far).sum()} of the 24 cases, and missed it by {near.median():.1f} points in the median against {far.median():.1f}",
         f"it shrank in {(later < base).sum()} of 24 cases")
    speed = held.value.xs("seattle", level="source"), later.xs("seattle", level="source")
    assert speed[0].max() < 0
    says(MAIN, rf"For traffic speeds, however, it missed a benefit of {speed[1].min():.0f} to {speed[1].max():.0f}\%")
    gain = d.loc[("later", "contrast", "midnight")].value
    says(MAIN, rf"lowered the CRPS of the update in {(gain > 0).sum()} of 24 cases, by a median of {gain.median():.1f}\%")


def test_ridge_shares():
    near = [T.ridge_share(s, False, extra=1) for s in T.SOURCES]
    assert all(30 <= x <= 40 for x in near) and all(T.ridge_share(s, False) < 10 for s in T.SOURCES)
    says(MAIN, "about a third of the optimism is left after half an hour and less than a tenth at midnight")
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
    says(MAIN, rf"at {s['sum']:.0f}\% of the optimism at 16:30 in SENSE and {u['sum']:.0f}\% in Portugal, and cross-fitting gives {s.measured:.0f} and {u.measured:.0f}\%")
    assert all(0.35 < -k["size"] / k.distance < 0.45 for k in (u, s))  # "about two fifths"
    both = d.xs(("both", "all"), level=("design", "dates"))
    assert both.distance.abs().max() < 1e-6
    says(SUPP, rf"left a size term of ${T.num(both['size'].min())}$ to {both['size'].max():.1f}\%",
         rf"Cross-fitting gave ${both.measured.min():.1f}$ to {both.measured.max():.1f}\%")
    at_one = both.xs(1.0, level="lam")
    assert at_one["sum"].abs().max() < 1 and 2 < at_one.measured.abs().max() < 3
    says(MAIN, r"the predicted bias is below 1\% and the cross-fitted one at most 3\%")
    half = pd.concat([d.xs(("divided", k), level=("design", "dates")) * v for k, v in (("early", 1), ("late", -1))])
    says(SUPP, rf"a bias of {half['sum'].min():.0f} to {half['sum'].max():.0f}\% toward their own origin "
         rf"({half.measured.min():.0f} to {half.measured.max():.0f}\% measured)")
    every = d.xs(("all", "all"), level=("design", "dates"))["sum"]
    says(SUPP, rf"had a predicted bias of {every.min():.1f} to {every.max():.1f}\%")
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
    one, far = [], []
    for c in CURVES.values():
        for arm, near, end in (("incumbent", 1, 15), ("midnight", 14, -1)):
            one.append(c.loc[(arm, "share", near)].value)
            far.append(c.loc[(arm, "share", end)].value)
    says(MAIN, rf"One new reading removes {100 - max(one):.0f} to {100 - min(one):.0f}\% of it")
    v = {s: CURVES[s, "c2"].loc[("midnight", "share")].value for s in T.SOURCES}
    assert round(v["sense"][7]) == round(v["uci"][7]) and all(v[s][7] < 50 and 78 < v[s][-1] < 85 for s in v)
    says(MAIN, rf"at the other end of the evening {min(far):.0f} to {max(far):.0f}\% is left",
         rf"still have {min(far):.0f} to {max(far):.0f}\% of their optimism at the far end of the evening")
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
    says(MAIN, rf"For Chronos-Bolt Tiny it rose from {b['uci', 'actual']} to {b['uci', 'aligned']}\% in Portugal and from {b['sense', 'actual']} to "
         rf"{b['sense', 'aligned']}\% in SENSE, where hiding the new readings alone did as much")
    assert abs(d["sense", "bolt", "mask"] - d["sense", "bolt", "aligned"]) < 1.5


def test_model_combinations():
    d = pd.read_csv(T.HERE.parent / "tables/grid_selected.csv")
    g = d.groupby(["schedule", "model", "src"]).gap.mean()
    scratch = g.index.isin(["linear", "patch"], level="model")
    early, late, windows = (g[~scratch][k] for k in ("early", "late", "sampled"))
    assert len(early) == 10 and early.min() > 0 and late.max() < 0
    says(MAIN, f"with medians of {early.median():.1f} and $-{-late.median():.1f}$ points")
    line, patch = (sorted(g["early", m]) for m in ("linear", "patch"))
    says(SUPP, f"{line[0]:.1f} and {line[1]:.1f} points for the linear model and {patch[0]:.1f} and {patch[1]:.1f} for the PatchTST variant",
         f"between {early.min():.1f} and {early.max():.1f} points with a median of {early.median():.1f}",
         f"between $-{-late.min():.1f}$ and $-{-late.max():.1f}$ with a median of $-{-late.median():.1f}$",
         f"between $-{-windows.min():.1f}$ and {windows.max():.1f}")


def test_divided_dates():
    d = pd.read_csv(T.HERE.parent / "tables/exposure_halves.csv")
    d = d[(d.metric == "gap") & (d.schedule == "balanced") & ~d.model.isin(["linear", "patch"])]
    g = d.groupby(["half", "model", "src"]).value.mean()
    a, m, both = (g[h].median() for h in ("at_1630", "at_midnight", "all"))
    says(MAIN, f"fell to {both:.1f} points for the pretrained models",
         f"dates trained at 16:30 kept a median gap of {a:.1f} points and dates trained at midnight one of $-{-m:.1f}$")
    says(SUPP, f"was {a:.1f} points for dates trained at 16:30, $-{-m:.1f}$ for dates trained at midnight and {both:.1f} for all dates")


def test_alternating_targets():
    d = pd.read_csv(T.HERE.parent / "domains/tables/halves.csv", dtype={"stage": str})
    d = d[(d.metric == "gap") & (d.stage == "selected") & (d.arm == "alternate")].set_index(["half", "model", "source"]).value
    first, second = d["first_early"], d["first_update"]
    assert len(first) == len(second) == 24
    says(MAIN, f"still have the larger gap in {(first > second).sum()} of the 24 cases")


def test_temperature():
    v = pd.read_csv(T.HERE.parent / "tables/issue_values.csv").set_index(["model", "src", "arm", "metric", "extra"])
    e = pd.read_csv(T.HERE.parent / "domains/tables/estimates.csv", dtype={"stage": str}).set_index(["model", "source", "stage", "arm", "metric"])
    small, large = v.loc[("bolt", "noaa", "incumbent", "gap", 15)], e.loc[("bolt", "noaa", "selected", "fixed", "gap_pp")]
    says(SUPP, f"The gap is much wider than the {large.value:.1f} points of the same model on the same targets")
    says(SUPP, rf"was {small['mean']:.1f} points too low (95\% interval {small.lo:.1f} to {small.hi:.1f})")


def test_validation_at_one_origin():
    d = pd.read_csv(T.HERE.parent / "domains/tables/estimates.csv", dtype={"stage": str})
    g = d[(d.metric == "gap_pp") & (d.arm == "fixed") & (d.stage == "early_selection")]
    v = pd.read_csv(T.HERE.parent / "domains/tables/validation.csv").query("arm == 'fixed'")
    assert len(g) == 24 and g.lo.min() > 0
    says(MAIN, f"With the number of passes chosen at the earlier origin alone, the median gap was {g.value.median():.1f} points")
    every = pd.read_csv(T.HERE.parent / "domains/tables/validation.csv")
    says(SUPP, f"the last checkpoint for {(every.selected == 16).sum()}, {(v.selected == 16).sum()} of which had trained at the earlier origin only")
    says(SUPP, f"changed {(v.selected != v.early_selection).sum()} of the {len(v)} fits",
         f"between {g.value.min():.1f} and {g.value.max():.1f} points")


def test_default_budget():
    d = T.studies("default").xs(("bolt_tiny", 1.0, 1), level=("model", "share", "stage"))
    gap = d.xs("gap", level="metric")
    s, u = gap.loc[("sense", "early")], gap.loc[("uci", "early")]
    assert f"{s.value:.1f}" == f"{u.value:.1f}" and min(s.min_run, u.min_run) > 0
    says(MAIN, f"the gap was {s.value:.1f} points in both SENSE ({s.lo:.1f} to {s.hi:.1f}) and Portugal ({u.lo:.1f} to {u.hi:.1f})")
    assert gap.loc[(slice(None), "late"), "hi"].max() < 0
    assert gap.loc[(slice(None), ["random", "windows"]), "value"].abs().max() < 0.25
    held, train = (d.xs(k, level="metric").value for k in ("held", "train"))
    says(MAIN, rf"Held out, the update lowered CRPS by {held['sense', 'early']:.1f}\% in SENSE, against {train['sense', 'early']:.1f}\% in-sample, "
         rf"and raised it by {-held['uci', 'early']:.1f}\% in Portugal", f"This makes {1000 * 32 / 365:.0f} passes over one year of daily targets")
    says(SUPP, rf"the update lowered CRPS by {held['sense', 'early']:.1f}\% in SENSE and raised it by {-held['uci', 'early']:.1f}\% in Portugal")


def test_default_chronos2():
    d = T.studies("chronos2").xs(("c2", "early", 1.0, 1), level=("model", "arm", "share", "stage"))
    g, over, held, train = ({s: d.loc[(s, m)] for s in T.SOURCES} for m in ("gap", "gap_over_96", "held", "train"))
    fits = pd.read_csv(T.DATA / "fits_chronos2.csv")
    passes = 1000 * 256 / fits.n
    assert len(fits) == 10 and all(x.lo > 0 for x in g.values()) and all(x["reps"] == 1 for x in g.values())
    a, b = (f"{g[s].value:.1f} points in SENSE ({interval(g[s])})" if s == "sense" else f"{g[s].value:.1f} in Portugal ({interval(g[s])})" for s in T.SOURCES)
    says(MAIN, f"Chronos-2 passes each target {passes.min():.0f} to {passes.max():.0f} times at the default settings", f"a similar gap of {a} and {b}")
    says(SUPP, f"so each target is passed {passes.min():.0f} to {passes.max():.0f} times", f"the gap was {a} and {b}",
         rf"{held['sense'].value:.1f}\% held out against {train['sense'].value:.1f}\% in-sample in SENSE and {held['uci'].value:.1f}\% against {train['uci'].value:.1f}\% in Portugal",
         "by " + " and ".join(f"{-over[s].value:.1f}{' points' * (s == 'sense')} ({interval(over[s], -1)})" for s in T.SOURCES))
    small = T.studies("default").xs(("bolt_tiny", "early", 1.0, 1, "gap"), level=("model", "arm", "share", "stage", "metric")).value
    assert all(1.3 < x < 1.8 for x in (*small, *(g[s].value for s in T.SOURCES)))  # "about 1.5 points for two networks"


def test_later_dates():
    d = pd.read_csv(T.DATA / "later_default.csv").set_index(["src", "arm", "metric"]).sort_index()
    s, u = (d.loc[(k, "early", "total")] for k in T.SOURCES)
    assert s.lo < 0 < s.hi and u.hi < 0
    same = d.xs("same", level="metric").value
    assert same.loc[(slice(None), ["random", "windows"])].min() > 4
    assert min(d.loc[(k, a, "total")].lo for k in T.SOURCES for a in ("random", "windows")) > 0  # "still beat the same early forecast"; the benefit is gone in both, "already removed it"
    total = d.xs("total", level="metric").value
    rest = total[total.index.get_level_values("arm") != "early"]
    says(SUPP, rf"no clear difference in SENSE ({s.value:.1f}\%, {interval(s)}) and raised CRPS by {-u.value:.1f}\% in Portugal ({interval(u, -1)})",
         rf"still beat its early forecast, by {rest.min():.1f} to {rest.max():.1f}\%")
    change = d.xs("early_change", level="metric").value
    says(MAIN, rf"raised the CRPS of Chronos-Bolt Tiny at 16:30 by {change['sense', 'random']:.1f} and {change['uci', 'random']:.1f}\% with the default budget on all days")
    says(SUPP, rf"was {change['sense', 'random']:.1f}\% higher in SENSE and {change['uci', 'random']:.1f}\% higher in Portugal than after training at 16:30 only")


def test_dip():
    at, other, free = [], [], []
    for c in CURVES.values():
        k = c.loc[("incumbent", "kink_in")]
        at.append(k.value[0])
        other.append(k.value.drop(0).abs().max())
        free.append(abs(c.loc[("uniform", "kink_in", 0)].value))
        assert k.lo[0] > 0
    says(MAIN, rf"was {min(at):.1f} to {max(at):.1f}\% higher than at 16:30 itself", rf"never exceeded {max(other):.1f}\%")
    assert max(free) < 0.25
    says(SUPP, rf"the dip there was {min(at):.1f} to {max(at):.1f}\%", rf"Elsewhere it was at most {max(other):.1f}\% in absolute value")
    d = T.studies("default").xs(("bolt_tiny", "early", 1.0, 1), level=("model", "arm", "share", "stage"))
    a, b, c, e = (d.loc[(s, k)] for k in ("kink_in", "kink_out") for s in T.SOURCES)
    says(MAIN, rf"The dip was only {a.value:.1f}\% in SENSE with the default budget")
    says(SUPP, rf"was then {a.value:.1f}\% in SENSE ({a.lo:.1f} to {a.hi:.1f}) and {b.value:.1f}\% in Portugal ({b.lo:.1f} to {b.hi:.1f}) in-sample",
         rf"{c.value:.1f}\% ($-{-c.lo:.1f}$ to {c.hi:.1f}) and {e.value:.1f}\% ({e.lo:.1f} to {e.hi:.1f}) held out")


def test_confirmation():
    d = pd.read_csv(T.DATA / "confirm.csv").set_index(["src", "arm", "passes", "metric"], verify_integrity=True).sort_index()

    def r(src, metric, arm="early", passes=8):
        return d.loc[(src, arm, passes, metric)]

    both = ("m_dense", "gfc12")
    g, one, night, free = ([r(s, "gap", *k) for s in both] for k in (("early", 8), ("early", 1), ("late", 8), ("random", 8)))
    held, train, later = ([r(s, m) for s in both] for m in ("held", "train", "later"))
    says(MAIN, rf"was {g[0].value:.0f} points ({interval(g[0], d=0)}) for traffic, where the update was also {-held[0].value:.0f}\% worse on held-out days, and {g[1].value:.0f} ({interval(g[1], d=0)}) for load",
         f"With random origins it was {free[0].value:.1f} and {free[1].value:.1f} points, the second still above zero")
    assert free[0].lo < 0 < free[1].lo
    rest = {k: r("gfc12", f"{k}_other") for k in ("gap", "held", "train")}  # zones without copies
    begun = [r("gfc12", f"gap_{k}", passes=n) for k, n in (("other", 1), ("other", 2), ("other", 4), ("equal", 1), ("equal", 8))]
    says(MAIN, f"In the other seven, a split we had not planned, the gap was {rest['gap'].value:.0f} points")
    assert -100 < rest["train"].value < -90 and rest["train"].hi < 0 and 0 < free[0].value < free[1].value
    assert all(round(x.value / 10) == 1 for x in (one[0], begun[0]))  # "about 10 points" after one pass
    assert r("gfc12", "gap_other", "late").hi < 0 and r("gfc12", "gap_other", "random").value < rest["gap"].value / 2
    says(SUPP, f"was {begun[3].value:.1f} points after one pass and {begun[4].value:.1f} after eight",
         f"it was {begun[0].value:.1f} ({interval(begun[0])}) and {rest['gap'].value:.1f} ({interval(rest['gap'])})",
         f"after two passes ({begun[1].value:.1f}) and four ({begun[2].value:.1f})")
    assert begun[1].value < begun[3].value < begun[2].value
    assert train[1].value < -100 and train[1].hi < 0 < held[1].lo  # "more than double the error", against a held-out reduction
    assert all(x.lo > 0 for x in g + one) and all(x.hi < 0 for x in night)
    same = [r("gfc12", "gap_merged", arm) for arm in ("early", "late", "random")]
    assert all(np.isclose(x.value, y.value) for x, y in zip(same, (g[1], night[1], free[1]), strict=True))
    share = [100 * f.value / x.value for f, x in zip(free, g, strict=True)]
    says(SUPP, f"was {g[0].value:.1f} points for traffic and {g[1].value:.1f} for load",
         f"it was $-{-night[0].value:.1f}$ and $-{-night[1].value:.1f}$",
         rf"it was {free[0].value:.1f} and {free[1].value:.1f} points, or {share[0]:.0f} and {share[1]:.0f}\% of the gap",
         f"to {interval(same[0], d=0)} points",
         rf"waiting raises CRPS by {-train[1].value:.0f}\%. On held-out days waiting lowered it by {held[1].value:.0f}\%, and on later dates by {later[1].value:.0f}\%",
         rf"which was {-held[0].value:.0f}\% worse than the early forecast both held out and on later dates. The in-sample backtest put this loss at {-train[0].value:.0f}\%")
    assert round(-later[0].value) == round(-held[0].value)
    stop = [r("m_dense", "gap", "early", 4), r("gfc12", "gap", "early", 1)]
    grown = [r(s, "growth") for s in both]
    dip, wide, patch = ([r(s, m, a) for s in both] for m, a in (("kink_in_8", "early"), ("kink_in_8", "random"), ("patch", "early")))
    says(SUPP, f"where the gap was {stop[0].value:.1f} ({interval(stop[0])}) and {stop[1].value:.1f} points ({interval(stop[1])})",
         f"by {grown[0].value:.1f} points ({interval(grown[0])}) for traffic and by {grown[1].value:.1f} ({interval(grown[1])}) for load",
         rf"was {dip[0].value:.1f} and {dip[1].value:.1f}\% higher than at 16:00", rf"There it was {wide[0].value:.1f} and {wide[1].value:.1f}\%, again the largest",
         f"by {patch[0].value:.2f} ({interval(patch[0], d=2)}) for traffic and {patch[1].value:.2f} ({interval(patch[1], d=2)}) for load")
    says(MAIN, rf"with the default budget and {dip[0].value:.0f} and {dip[1].value:.0f}\% in the planned test",
         rf"also dipped by {wide[0].value:.1f} and {wide[1].value:.1f}\% at the first origin of their range",
         f"after four passes and one, with gaps of {stop[0].value:.0f} and {stop[1].value:.0f} points")
    scale = [d.loc[(s, "early", 8, "share_early")].value * (1 - d.loc[(s, "early", 8, "kept_late")].value / 100) for s in both]
    says(SUPP, f"{scale[0]:.0f} and {scale[1]:.0f} points in place of {g[0].value:.0f} and {g[1].value:.0f} in the planned test",
         f"the two gaps would be {scale[0]:.0f} points for traffic and {scale[1]:.0f} for load")
    fall = [100 * (1 - r(s, "R_late", "random").value / r(s, "R_early", "random").value) for s in both]
    assert fall[0] < 12 and 25 < fall[1] < 33  # "nearly level for traffic and falls by about 30% from 16:00 to midnight for load"
    assert all(4 < x.value < 5 for x in wide) and all(r(s, "kink_in_excess", a).lo > 0 for s in both for a in ("early", "random"))


def test_crossed():
    c = pd.read_csv(T.DATA / "crossed.csv").set_index(["model", "src", "share", "passes", "metric"], verify_integrity=True).sort_index()
    own = pd.read_csv(T.DATA / "confirm.csv").set_index(["src", "arm", "passes", "metric"], verify_integrity=True).sort_index()
    b = T.studies("passes")
    stage = {1: 1, 2: 2, 4: 3, 8: 4}
    new, old = ("m_dense", "gfc12"), tuple(T.SOURCES)

    def tiny(src, passes, m):
        if src in new:
            return c.loc[("bolt_tiny", src, 1.0, passes, m)].value
        r = b.loc[(src, "bolt_tiny", "early", 0.25, stage[passes])].value
        return {"gap": r.gap, "share_early": 100 * r.R_early / r.out_early, "kept_late": 100 * r.R_late / r.R_early}[m]

    def tfm(src, passes, m, share=0.25):
        return own.loc[(src, "early", passes, m)] if src in new else c.loc[("tfm25", src, share, passes, m)]

    every = new + old
    one, eight = ([tfm(s, k, "gap").value / tiny(s, k, "gap") for s in every] for k in (1, 8))
    assert min(one) >= 4 and max(one) < 7.05 and min(eight) > 4.5 and max(eight) < 14.5  # "four to seven", "five to 14 times"
    assert all(tfm(s, k, "gap").lo > 0 for s in every for k in (1, 2, 4, 8))
    data = [f(s, 1) / f(q, 1) for f in (lambda s, k: tiny(s, k, "gap"), lambda s, k: tfm(s, k, "gap").value) for s in new for q in old]
    assert min(data) > 1.5 and max(data) < 4.5  # "two to four times as large for traffic and load"
    learnt, small = ([f(s) for s in every] for f in (lambda s: tfm(s, 1, "share_early").value, lambda s: tiny(s, 1, "share_early")))
    says(MAIN, "its gap was four to seven times as large on the same data",
         rf"was {min(learnt):.0f} to {max(learnt):.0f}\% lower on training days than on held-out ones, against {min(small):.0f} to {max(small):.0f}\% for Chronos-Bolt Tiny")
    says(SUPP, rf"was {learnt[0]:.0f}\% of the held-out loss for traffic, {learnt[1]:.0f}\% for load, {learnt[2]:.0f}\% in SENSE and {learnt[3]:.0f}\% in Portugal",
         rf"it was {small[0]:.0f}, {small[1]:.0f}, {small[2]:.0f} and {small[3]:.0f}\%")
    kept, other = ([f(s) for s in every] for f in (lambda s: tfm(s, 8, "kept_late").value, lambda s: tiny(s, 8, "kept_late")))
    says(SUPP, rf"{min(kept):.0f} to {max(kept):.0f}\% against {min(other):.0f} to {max(other):.0f}\%")
    assert all(x < y for x, y in zip(kept, other, strict=True))
    says(MAIN, rf"TimesFM~2.5 kept only {min(kept):.0f} to {max(kept):.0f}\%")
    half = b.value.xs(("bolt_tiny", "early", "gap"), level=("model", "arm", "metric"))  # Figure 3b
    days = [half[s, 1.0, k] / half[s, 0.0625, k] for s in old for k in range(1, 6)]
    model = [tfm(s, k, "gap", f).value / half[s, f, stage[k]] for s in old for f in (0.25, 0.0625) for k in stage]
    assert max(days) < 2.3 and min(days) > 0.85
    assert round(min(model)) == 6 and round(max(model)) == 14  # "the choice of model by a factor of six to 14"
    few = [tfm(s, k, "gap", 0.0625).value for k in (1, 8) for s in old]
    many = [tfm(s, k, "gap").value for k in (1, 8) for s in old]
    says(SUPP, f"its gap was {few[0]:.1f} points in SENSE and {few[1]:.1f} in Portugal after one pass and {few[2]:.1f} and {few[3]:.1f} after eight, "
         f"against {many[0]:.1f}, {many[1]:.1f}, {many[2]:.1f} and {many[3]:.1f} with a quarter")
    for s in old:
        both = {k: tfm(s, k, "out_early").value + tfm(s, k, "out_late").value for k in (1, 2, 4, 8)}
        assert min(both, key=both.get) == 2
    two = [tfm(s, 2, "gap") for s in old]
    says(SUPP, f"the gap was {two[0].value:.1f} points in SENSE ({interval(two[0])}) and {two[1].value:.1f} in Portugal ({interval(two[1])})")
    est = pd.read_csv(T.HERE.parent / "domains/tables/estimates.csv", dtype={"stage": str})
    m = est[(est.metric == "gap_pp") & (est.arm == "fixed")].groupby("stage").value.median()
    says(SUPP, f"the median was {m['1']:.1f} points after one pass and {m['8']:.1f} after eight")
    first = [*est[(est.metric == "gap_pp") & (est.arm == "fixed") & (est.stage == "1")].value, *(tiny(s, 1, "gap") for s in every),
             *(tfm(s, 1, "gap").value for s in every if s != "gfc12"), own.loc[("gfc12", "early", 1, "gap_other")].value, *few[:2]]
    assert min(first) < 1
    says(MAIN, f"After a single pass it ranged from below 1 to {max(first):.0f} points")
    big = est[(est.metric == "gap_pp") & (est.arm == "fixed") & est.model.isin(["t0", "t3"]) & est.source.isin(old)].groupby("stage").value
    says(SUPP, f"their gaps were {big.min()['1']:.1f} to {big.max()['1']:.1f} points after one pass and {big.min()['8']:.1f} to {big.max()['8']:.1f} after eight")


def interval(r, sign=1, d=1):
    """The interval as the text writes it, optionally with the sign turned."""
    lo, hi = sorted((sign * r.lo, sign * r.hi))
    return " to ".join(f"$-{-x:.{d}f}$" if round(x, d) < 0 else f"{abs(x):.{d}f}" for x in (lo, hi))


def test_rates():
    d = pd.read_csv(T.DATA / "rates.csv")
    top = d[np.isclose(d.rate, 1e-3)].set_index(["src", "model"]).value
    d = d[np.isclose(d.rate, 1e-5)].set_index(["src", "model"]).value
    assert all(round(x) == 14 for x in (top["sense", "c2_lora"], top["uci", "c2_lora"])) and max(d["sense", "c2_lora"], d["uci", "c2_lora"]) < 0.5
    says(SUPP, f"at $10^{{-3}}$ it left {top['sense', 'c2_lora']:.1f} and {top['uci', 'c2_lora']:.1f}")
    says(MAIN, f"Chronos-2 had gaps of {d['sense', 'c2']:.0f} and {d['uci', 'c2']:.0f} points after eight passes", "but below half a point with low-rank adapters")
    says(SUPP, f"left a gap of {d['sense', 'c2']:.1f} points in SENSE and {d['uci', 'c2']:.1f} in Portugal",
         f"of rank eight at the same rate left {d['sense', 'c2_lora']:.1f} and {d['uci', 'c2_lora']:.1f}")


def test_trees():
    d = T.studies("trees").droplevel(["model", "share", "stage"])
    s, u = (d.loc[k] for k in T.SOURCES)
    a, b = (x.loc[("default", "gap")] for x in (s, u))
    assert min(a.lo, b.lo) > 0 and all(1.75 < x.value < 2.5 for x in (a, b))
    says(MAIN, "With the library default of 100 trees with 31 leaves the gap was about two points")
    says(SUPP, f"whose gaps were {a.value:.1f} and {b.value:.1f} points")
    a, b = (x.loc[("large", "gap")] for x in (s, u))
    assert min(a.lo, b.lo) > 0
    says(MAIN, f"it was {a.value:.1f} points in SENSE and {b.value:.1f} in Portugal")
    train, held = ([-x.loc[("large", k)].value for x in (s, u)] for k in ("train", "held"))
    assert all(22 < x < 28 for x in train) and all(2.3 < x < 3.6 for x in held)
    says(MAIN, r"raise the absolute error by about a quarter on the training dates, against about 3\% held out",
         f"large boosted trees reached {min(a.value, b.value):.0f} to {max(a.value, b.value):.0f} points")
    both, large, late = ([x.loc[k].value for x in (s, u)] for k in ("large_both", "large", "large_midnight"))
    cost, gain = ([100 * (b[k] / v[k] - 1) for b, v in zip(both, large, strict=True)] for k in ("out_early", "out_late"))
    assert min(v.held for v in both) > 5 and max(cost) < 0.25  # "worthwhile", "almost no cost"
    scale = [100 * (v.R_early - v.R_late) / v.out_early for v in large]
    says(SUPP, f"{scale[0]:.0f} and {scale[1]:.0f} in place of {a.value:.0f} and {b.value:.0f} for the larger boosted trees")
    says(MAIN, f"cut the gap to {both[0].gap:.1f} and {both[1].gap:.1f} points and made the update worthwhile, at almost no cost")
    assert min(v.gap for v in large) > 20 and all(r["reps"] == 4 for _, r in d.iterrows())
    runs = [x.loc[("large", "gap")] for x in (s, u)]
    says(SUPP, f"({runs[0].min_run:.1f} to {runs[0].max_run:.1f} and {runs[1].min_run:.1f} to {runs[1].max_run:.1f})",
         rf"to {100 * large[0].R_early / large[0].out_early:.0f}\% of the held-out error in SENSE and "
         rf"{100 * large[1].R_early / large[1].out_early:.0f}\% in Portugal, against {100 * large[0].R_late / large[0].out_late:.0f}\% "
         rf"and {100 * large[1].R_late / large[1].out_late:.0f}\% at midnight",
         f"to $-{-late[0].gap:.1f}$ and $-{-late[1].gap:.1f}$ points",
         rf"lowered the held-out error by {late[0].held:.0f}\% in SENSE and {late[1].held:.0f}\% in Portugal",
         rf"then rose by {cost[0]:.1f}\% and {cost[1]:.1f}\% at 16:30 and fell by {-gain[0]:.1f}\% and {-gain[1]:.1f}\% at midnight")


def test_passes():
    d = T.studies("passes").xs(("bolt_tiny", "early"), level=("model", "arm")).reorder_levels(["metric", "src", "share", "stage"])
    g, r, e, h = (d.loc[m].value for m in ("gap", "R_early", "out_early", "held"))
    est = pd.read_csv(T.HERE.parent / "domains/tables/estimates.csv", dtype={"stage": str})
    m = est[(est.metric == "gap_pp") & (est.arm == "fixed")].groupby("stage").value.median()
    says(MAIN, f"its median rose from {m['1']:.1f} points after one pass to {m['16']:.1f} after 16",
         "it grew from about one point to about nine, and with a sixteenth of the days it ended almost as high")
    assert all(0.8 < g[s, 1.0, 1] < 1.4 and 8.5 < g[s, 1.0, 5] < 9.75 and 7.4 < g[s, 0.0625, 5] < 7.9 for s in T.SOURCES)
    assert all(g[s, 1.0, k] > g[s, 0.0625, k] - 0.3 for s in T.SOURCES for k in range(1, 6))  # "offered no protection"
    diff = d.loc["gap_minus_sixteenth"]
    assert len(diff) == 10 and diff.lo.lt(0).all() and diff.hi.gt(0).all()  # "the intervals for the differences included zero"
    fits = pd.read_csv(T.DATA / "fits_passes.csv").query("arm == 'early'")
    updates = fits.updates.str.split("/", expand=True).astype(int)
    same = pd.concat([updates[1][fits.share == 1], updates[3][fits.share == 0.25], updates[5][fits.share == 0.0625]])
    assert same.min() >= 100 and same.max() <= 180
    first, last = (e.xs(k, level="stage") for k in (1, 5))
    fall = 100 * (1 - last / first)
    assert all((e[s, f].loc[1:].diff().dropna() < 0).all() for s in T.SOURCES for f in (1.0, 0.25, 0.0625))
    says(SUPP, rf"by {fall.min():.0f} to {fall.max():.0f}\% from the first pass to the last",
         f"between {r.xs(1, level='stage').min():.2f} and {r.xs(1, level='stage').max():.2f} units after one pass and between "
         f"{r.xs(5, level='stage').min():.2f} and {r.xs(5, level='stage').max():.2f} after 16",
         f"from between {g.xs(1, level='stage').min():.1f} and {g.xs(1, level='stage').max():.1f} points to between "
         f"{g.xs(5, level='stage').min():.1f} and {g.xs(5, level='stage').max():.1f}",
         f"with {g['sense', 1.0, 1]:.1f} against {g['sense', 0.0625, 1]:.1f} points in SENSE and {g['uci', 1.0, 1]:.1f} against "
         f"{g['uci', 0.0625, 1]:.1f} in Portugal, and in SENSE also after two, with {g['sense', 1.0, 2]:.1f} against {g['sense', 0.0625, 2]:.1f}",
         *(f"{g[s, 1.0, 1]:.1f}, {g[s, 0.25, 3]:.1f} and {g[s, 0.0625, 5]:.1f}" for s in T.SOURCES),
         rf"fell from {h['sense', 1.0, 1]:.1f}\% after one pass over all days to $-{-h['sense', 1.0, 5]:.1f}$\% after 16 in SENSE, "
         rf"and from {h['uci', 1.0, 1]:.1f}\% to $-{-h['uci', 1.0, 5]:.1f}$\% in Portugal")
    late = d.loc["out_late"].value
    mean, rise, best = (e + late) / 2, {}, []
    for s in T.SOURCES:  # stopping at the lowest mean held-out error over both origins
        for f in (1.0, 0.25, 0.0625):
            k = mean[s, f].loc[1:].idxmin()
            best.append((s, f, 2 ** (k - 1), g[s, f, k]))
        rise[s] = 100 * (late[s, 1.0, 5] / late[s, 1.0, 1] - 1)
    assert {(f, n) for _, f, n, _ in best} == {(1.0, 2), (0.25, 4), (0.25, 8), (0.0625, 8)}
    left = [x[3] for x in best]
    says(MAIN, f"was lowest after two to eight, with gaps of {min(left):.1f} to {max(left):.1f} points")
    says(SUPP, rf"by {rise['sense']:.1f}\% in SENSE and {rise['uci']:.1f}\% in Portugal over the same range",
         f"the gap was then between {min(left):.1f} and {max(left):.1f} points")
    assert min(h[s, 1.0, 1] for s in T.SOURCES) > 0
    for s in T.SOURCES:  # the first prediction, factor of two for up to four passes
        ratio = [g[s, 1.0, k] / g[s, 0.0625, k] for k in (1, 2, 3)]
        assert ratio[0] > 2 and (ratio[1] > 2) == (s == "sense") and ratio[2] < 2


def test_sizes():
    d = pd.concat([T.studies("passes"), T.studies("sizes")]).xs(("early", 0.0625), level=("arm", "share")).sort_index()
    names = [f"bolt_{k}" for k in ("tiny", "mini", "small", "base")]
    g = d.xs("gap", level="metric").value
    ends = [[g[s, m, 5] for s in T.SOURCES] for m in ("bolt_tiny", "bolt_base")]
    assert all(1.8 < y / x < 2.4 for x, y in zip(*ends, strict=True))
    says(MAIN, "that of Chronos-Bolt Base, with 205 million weights, was about twice that of Chronos-Bolt Tiny",
         "at the lowest error of each the two gaps were about equal")
    says(SUPP, f"from {ends[0][0]:.1f} to {ends[1][0]:.1f} points in SENSE and from {ends[0][1]:.1f} to {ends[1][1]:.1f} in Portugal")
    assert all((g[s].xs(5, level="stage")[names].diff().dropna() > 0).all() for s in T.SOURCES)  # "rose with the number of parameters"
    a, b = (d.loc[(s, "bolt_base", 5, "gap_minus_tiny")] for s in T.SOURCES)
    assert min(a.lo, b.lo) > 0
    says(SUPP, f"exceeded that of Chronos-Bolt Tiny by {a.value:.1f} points ({interval(a)}) and {b.value:.1f} ({interval(b)})")
    early, late = (d.xs(k, level="metric").value for k in ("out_early", "out_late"))
    best = {}
    for s in T.SOURCES:
        low = [early[s, m].loc[1:].min() for m in names]
        assert low == sorted(low, reverse=True)  # "the larger networks also forecast better"
        for m in names:
            k = ((early[s, m] + late[s, m]) / 2).loc[1:].idxmin()
            assert 2 ** (k - 1) == (4 if m == "bolt_base" else 8)
            best[s, m] = g[s, m, k]
    v = best.values()
    says(SUPP, f"the gap was between {min(v):.1f} and {max(v):.1f} points",
         f"It was {best['sense', names[3]]:.1f} and {best['uci', names[3]]:.1f} points for the largest model and {best['sense', names[0]]:.1f} and "
         f"{best['uci', names[0]]:.1f} for the smallest")
    assert all(best[s, names[3]] - best[s, names[0]] < 0.15 for s in T.SOURCES)  # "about as large as that of the small one"


def overstated(r, m="gap_over_96"):
    """In-sample minus held-out benefit of the full history, with its interval."""
    q = r.loc[m]
    return pd.Series(dict(value=-q.value, lo=-q.hi, hi=-q.lo))


def test_context():
    d = T.studies("passes").xs(("bolt_tiny", 0.25), level=("model", "share"))
    full, short = ({s: [overstated(d.loc[(s, a, k)]) for k in range(1, 6)] for s in T.SOURCES} for a in ("early", "early96"))
    s, u = full["sense"][2], full["uci"][2]
    assert min(s.lo, u.lo) > 0
    says(MAIN, f"overstated this benefit by {s.value:.1f} and {u.value:.1f} points")
    says(SUPP, f"by {s.value:.1f} points in SENSE ({interval(s)}) and {u.value:.1f} in Portugal ({interval(u)})")
    s, u = short["sense"][2], short["uci"][2]
    assert max(s.hi, u.hi) < 0
    says(MAIN, f"Training on the last 96 readings alone turned the bias around, to {-s.value:.1f} and {-u.value:.1f} points")
    says(SUPP, f"it understated the same benefit by {-s.value:.1f} points ({interval(s, -1)}) and {-u.value:.1f} ({interval(u, -1)})")
    for v in (full, short):  # "Both errors grew with the number of passes"
        assert all(abs(v[k][4].value) > abs(v[k][3].value) > abs(v[k][2].value) > max(abs(v[k][j].value) for j in (0, 1)) for k in T.SOURCES)
    assert f"{full['sense'][4].value:.1f}" == f"{full['uci'][4].value:.1f}"
    says(SUPP, f"they reached {full['sense'][4].value:.1f} points in both datasets with the full history and "
         f"{-short['sense'][4].value:.1f} and {-short['uci'][4].value:.1f} with the short one")
    assert all(short[k][j].hi > 0 for k in T.SOURCES for j in (0, 1))
    held = d.xs((3, "held_over_96"), level=("stage", "metric")).value
    says(MAIN, rf"by {held['sense', 'early']:.1f}\% in SENSE and {held['uci', 'early']:.1f}\% in Portugal compared with the last 96 alone")
    says(SUPP, rf"by {held['sense', 'early']:.1f}\% in SENSE and {held['uci', 'early']:.1f}\% in Portugal after training on it, "
         rf"but by only {held['sense', 'early96']:.1f}\% and {held['uci', 'early96']:.1f}\%")
    d = T.studies("default").xs(("bolt_tiny", 1.0, 1), level=("model", "share", "stage"))
    a, b, c, e = (overstated(d.loc[(s, k)]) for k in ("random", "windows") for s in T.SOURCES)
    says(SUPP, f"by {a.value:.1f} points in SENSE ({interval(a)}) and {b.value:.1f} in Portugal ({interval(b)}) after training at random origins, "
         f"and by {c.value:.1f} ({interval(c)}) and {e.value:.1f} ({interval(e)}) after training on sampled windows")
    says(MAIN, f"With the default budget, the backtest still overstated the benefit by {c.value:.1f} points ({interval(c)}) and {e.value:.1f} ({interval(e)})")


def test_random_weights():
    d = T.studies("scratch").xs(("bolt_scratch", 1.0), level=("model", "share"))
    end = {(s, a): d.loc[(s, a, 5)] for s in T.SOURCES for a in ("windows", "windows_mixed")}
    full, mixed = ([overstated(end[s, a]) for s in T.SOURCES] for a in ("windows", "windows_mixed"))
    assert all(x.lo < 0 < x.hi for x in full + mixed)  # G2 failed, last sentence of the caption
    assert all(m.value > 0.5 * f.value for f, m in zip(full, mixed, strict=True))  # G3 failed
    gap = [r.loc["gap"] for r in end.values()]
    assert max(abs(g.value) for g in gap) < 1  # G1 held
    says(SUPP, f"overstated its benefit by {full[0].value:.1f} points in SENSE ({interval(full[0])}) and {full[1].value:.1f} in Portugal ({interval(full[1])}), "
         f"and mixed lengths still left {mixed[0].value:.1f} and {mixed[1].value:.1f} points")
    fine = T.studies("default").xs(("bolt_tiny", "windows", 1.0, 1, "gap_over_96"), level=("model", "arm", "share", "stage", "metric"))
    wide = [(f.hi - f.lo) / (fine.hi - fine.lo)[s] for f, s in zip(full, T.SOURCES, strict=True)]
    says(SUPP, f"intervals are {min(wide):.0f} to {max(wide):.0f} times as wide as those of the pretrained network")
    assert max(g.hi - g.lo for g in gap) < 1.2 * max(f.hi - f.lo for f in full)  # "similarly wide intervals"
    loss = {s: [d.loc[(s, "windows", k, "out_early")].value for k in (4, 5)] for s in T.SOURCES}
    left = [100 * end[s, "windows"].loc["R_early"].value / loss[s][1] for s in T.SOURCES]
    fall = [100 * (1 - b / a) for a, b in loss.values()]
    says(SUPP, rf"it came to {left[0]:.0f}\% of the held-out loss in SENSE and {left[1]:.0f}\% in Portugal, and that loss was still falling, by {fall[0]:.0f} and {fall[1]:.0f}\% over the last eight passes")
    says(MAIN, "a small model trained from random weights, was inconclusive")


def test_gradient_estimates():
    d = pd.read_csv(T.DATA / "gradients.csv").query("kind == 'mean'")
    d = d.assign(ratio=d.gap / d.measured_gap)
    assert (d.gap > 0).all() and (d.measured_gap > 0).all()
    assert (d.groupby(["model", "src"]).size() == 5).all() and len(d) == 24 * 5
    t3, t0, bolt = (d[d.model == m] for m in ("t3", "t0", "bolt"))
    mid = {k: q.groupby("passes").ratio.median() for k, q in (("t3", t3), ("t0", t0), ("bolt", bolt))}
    both = pd.concat([t3, t0]).ratio
    assert 0.1 < both.min() < both.max() < 10  # "of the right order"
    says(MAIN, "It pointed toward the training origin in all 24 cases", f"at {both.min():.1f} to {both.max():.1f} times the measured gap",
         f"made it {mid['bolt'].min():.0f} to {mid['bolt'].max():.0f} times too large in the median")
    rank = {k: q.groupby("passes")[["gap", "measured_gap"]].apply(lambda v: v.corr("spearman").iloc[0, 1]) for k, q in (("t3", t3), ("t0", t0), ("bolt", bolt))}
    late = pd.concat([rank["t3"][[4, 8, 16]], rank["t0"][[16]]])
    rest = pd.concat([rank["t3"][[1, 2]], rank["t0"][[1, 2, 4, 8]], rank["bolt"]])
    says(SUPP, "positive in all 24 cases", f"It was {t3.ratio.min():.1f} to {t3.ratio.max():.1f} times the measured gap for TimesFM~3.0 and {t0.ratio.min():.1f} to {t0.ratio.max():.1f} times for T0~gamma",
         f"lay between {mid['t3'].min():.1f} and {mid['t3'].max():.1f} for the first and between {mid['t0'].min():.1f} and {mid['t0'].max():.1f} for the second",
         f"it was {mid['bolt'][1]:.0f} after one pass and {mid['bolt'][16]:.0f} after 16, and single cases ranged from {bolt.ratio.min():.0f} to {bolt.ratio.max():.0f}",
         f"with rank correlations of {late.min():.2f} to {late.max():.2f}", f"they lay between ${rest.min():.2f}$ and {rest.max():.2f}")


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
    assert near.iloc[4] > 2 * near.iloc[3]
    says(MAIN, f"reproduce the decline to within {near.iloc[0]:.0f} to {near.iloc[3]:.0f} percentage points in four of the eight cases and fall too fast in the others")
    q = d.set_index(["kind", "model", "src", "arm", "at"]).loc[("scaled", "bolt_tiny", "sense", "midnight", -1)]
    says(SUPP, rf"it leaves {q.predicted:.0f}\% at 16:00 against a measured {q.measured:.0f}\%")
    assert fit.loc["scaled"].error.sort_values().index[:4].isin([("bolt_tiny", "sense", "incumbent"), ("bolt_tiny", "uci", "incumbent"),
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


def test_library_example():
    d = pd.read_csv(T.DATA / "library.csv").set_index(["spacing", "metric"], verify_integrity=True)
    s = pd.read_csv(T.DATA / "library_searches.csv")
    day, hour, other = (d.loc[k] for k in ("daily", "hourly", "hourly_instead"))
    assert len(s) == 10 and (s.step_size == 24).all() and (d.searches == 10).all()
    v, w = day.value, hour.value
    says(MAIN, "chose training windows spaced a day apart in all ten runs",
         rf"raises the error from {v.early_in:.1f} to {v.late_in:.1f}\% of the mean load")
    assert abs(v.late_out / v.early_out - 1) < 0.05 and day.lo.held < 0 < day.hi.held  # "about equally accurate"
    says(SUPP, "chose windows a day apart in all ten runs",
         rf"raises the error from {v.early_in:.1f} to {v.late_in:.1f}\% of the mean load", rf"about equally accurate, at {v.early_out:.1f} and {v.late_out:.1f}\%",
         rf"from {day.min_run.gap:.0f} points to {day.max_run.gap:,.0f}, for a network whose in-sample error at midnight had fallen to {day.min_run.early_in:.1f}\%",
         rf"the gap was {w.gap:.1f} points, because the two backtests put the benefit of the update at {w.train:.1f} and {w.held:.1f}\%")
    assert s.gap_daily.idxmax() == s.in_daily.idxmin()  # the widest gap belongs to the network with the lowest in-sample error
    assert day.lo.gap > 0 and day.min_run.gap > 0 and abs(w.gap) < v.gap / 2  # H1 and H2
    says(SUPP, f"{s.passes_daily.min():.0f} to {s.passes_daily.max():.0f} times instead of {s.passes_hourly.min():.0f} to {s.passes_hourly.max():.0f} times",
         rf"{other.value.late_out:.0f}\% lower at noon ({interval(other.loc['late_out'], d=0)}) and {other.value.early_out:.0f}\% lower at midnight ({interval(other.loc['early_out'])})")
