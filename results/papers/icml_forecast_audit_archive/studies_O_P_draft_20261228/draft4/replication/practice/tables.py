"""LaTeX rows for the tables on input similarity, training budgets, shares of dates, context length and checks.

    python practice/tables.py [name ...]        # print the rows of every table, or of the named ones
check() asserts that the rows in supplements.tex and main.tex are the ones produced here.
"""

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from bias import ALL, compared, fixed, one, shares  # noqa: E402

DATA = HERE / "tables"
SOURCES = {"sense": "SENSE", "uci": "Portugal"}
PASSES = (1, 2, 4, 8, 16)
TRAINED = {"early": "16:30", "late": "Midnight", "random": "Random origins", "windows": "Sampled windows"}


def num(x, d=1):
    s = f"{x:.{d}f}"
    return s.lstrip("-") if float(s) == 0 else s


def cell(r, d=1):
    return f"${num(r.value, d)}$ [${num(r.lo, d)}$, ${num(r.hi, d)}$]"


def lines(rows):
    """Rows of a table. None starts a new block."""
    return "\n".join(r"\midrule" if r is None else " & ".join(r) + r"\\" for r in rows)


def blocks(rows):
    """One block of rows per dataset, with its name on the first row and a rule between blocks."""
    out = []
    for k, (src, dataset) in enumerate(SOURCES.items()):
        part = rows(src)
        part[0][0] = dataset
        out += ([None] if k else []) + part
    return lines(out)


def studies(name):
    d = pd.read_csv(DATA / f"studies_{name}.csv")
    return d.set_index(["src", "model", "arm", "share", "stage", "metric"], verify_integrity=True).sort_index()


def targets(name, src, model, arm, share):
    """Smallest and largest number of training targets per fit."""
    d = pd.read_csv(DATA / f"fits_{name}.csv")
    n = d[(d.src == src) & (d.model == model) & (d.arm == arm) & (d.share == share)].n
    assert len(n) and n.gt(0).all()
    return f"{n.min():,}--{n.max():,}"


def ridge_share(src, fixed, trained="16:30", extra=15, lam=1.0):
    d = pd.read_csv(DATA / f"ridge_{src}.csv")
    d = d[(d.fixed == fixed) & (d.share == 1) & (d.lam == lam) & (d.trained == trained)].set_index("extra")
    r = d.predicted - d.inside
    return 100 * r[extra] / r[0 if trained == "16:30" else 15]


def ridge_terms(src):
    """Distance, size and measured difference in optimism between 16:30 and midnight, in per cent of the optimism at
    16:30 of the regression trained only there (predicted for the two terms, cross-fitted for the measured one)."""
    d = pd.read_csv(DATA / f"ridge_terms_{src}.csv")
    d = d[~d.fixed].groupby(["lam", "design", "dates"]).mean(numeric_only=True)
    own = d.xs(("early", "all"), level=("design", "dates"))
    scale = lambda c: own[c].reindex(d.index.get_level_values("lam")).to_numpy()  # noqa: E731
    out = 100 * d[["distance", "size"]].div(scale("expected_early"), axis=0)
    out["sum"] = out.distance + out["size"]
    out["measured"] = 100 * (d.measured_early - d.measured_late) / scale("measured_early")
    return out


def terms():
    """Both terms of the proposition for three penalties and six ways to assign training origins."""
    names = {("early", "all"): "16:30", ("late", "all"): "Midnight", ("both", "all"): "Both, equal weight",
             ("divided", "early"): "Divided, dates at 16:30", ("divided", "late"): "Divided, dates at midnight",
             ("all", "all"): "All 17 origins"}
    d = [ridge_terms(s) for s in SOURCES]
    rows = []
    for lam in (0.1, 1.0, 10.0):
        rows += ([None] if rows else []) + [[rf"\multicolumn{{9}}{{@{{}}l}}{{\textit{{Penalty $\lambda={lam:g}$}}}}"]]
        rows += [[name, *(f"${num(x, 0)}$" for q in d for x in q.loc[(lam, *k)])] for k, name in names.items()]
    return lines(rows)


def skill():
    """Accuracy of models trained at one origin, relative to random origins, by forecast origin."""
    rows = []
    for k, (model, name) in enumerate({"bolt": "Bolt Tiny", "c2": "Chronos-2"}.items()):
        rows += [None] if k else []
        for i, (src, dataset) in enumerate(SOURCES.items()):
            d = pd.read_csv(DATA / f"skill_curves_{src}_{model}.csv").set_index(["arm", "metric", "at"], verify_integrity=True)
            for j, (arm, trained, own, far) in enumerate((("incumbent", "16:30", 0, 15), ("midnight", "Midnight", 15, 0))):
                at = [cell(d.loc[(arm, "excess_later", o)]) for o in (own, far)]
                more = [cell(d.loc[(arm, m, -99)]) for m in ("far", "peak")]
                link = cell(d.loc[(arm, "link", -99)], 2)
                rows.append([name if i + j == 0 else "", dataset if j == 0 else "", trained, *at, *more, link])
    return lines(rows)


def positions():
    """Share of optimism left at midnight after training at 16:30, when only part of the positions shifts."""
    d = pd.read_csv(DATA / "positions.csv")
    d = d[(d.metric == "retained_pct") & (d.extra == 15)].set_index(["source", "model", "view"], verify_integrity=True).sort_index()
    names = {"linear": "Linear", "mlp": "Two-layer network", "stride8": "PatchTST variant", "bolt": "Chronos-Bolt Tiny"}
    rows = []
    for src, dataset in SOURCES.items():
        ends = [f"${num(ridge_share(src, f), 0)}$" for f in (False, True)]
        rows.append([dataset, "Ridge, removal formula", ends[0], "", "", "", ends[1]])
        for m, name in names.items():
            views = ("actual", "mask", "input", "output", "aligned")
            rows.append(["", name, *(cell(d.loc[(src, m, v)], 0) for v in views)])
    return lines(rows)


def kinks():
    """Mean loss half an hour earlier and later, relative to the loss at the training origin on the same dates (%)."""
    rows = []
    for src, dataset in SOURCES.items():
        for m, name in (("bolt", "Chronos-Bolt Tiny"), ("c2", "Chronos-2")):
            d = pd.read_csv(DATA / f"saved_curves_{src}_{m}.csv").set_index(["arm", "metric", "at"]).sort_index()
            v = [d.loc[("incumbent", k, 0)] for k in ("kink_in", "kink_out")]
            other = d.loc[("incumbent", "kink_in")].drop(0).value.abs().max()
            rows.append([dataset if m == "bolt" else "", name, cell(v[0]), cell(v[1]), f"${num(other)}$",
                         cell(d.loc[("uniform", "kink_in", 0)])])
    return lines(rows)


def passes():
    """Bias and optimism at 16:30 after 1 to 16 passes over all days, a quarter and a sixteenth of them."""
    out = []
    for metric, title in (("bias", "Bias"), ("acquired", "Optimism at 16:30")):
        out += ([None] if out else []) + [[rf"\multicolumn{{8}}{{@{{}}l}}{{\textit{{{title}}}}}"]]
        for src, dataset in SOURCES.items():
            for f, name in ((1.0, "All"), (0.25, "A quarter"), (0.0625, "A sixteenth")):
                key = dict(study="passes", src=src, model="bolt_tiny", trained="early", setting=f"{f:g} of the days")
                out.append([dataset if f == 1 else "", name, targets("passes", src, "bolt_tiny", "early", f),
                            *(cell(one(metric, passes=p, **key)) for p in PASSES)])
    return lines(out)


def default():
    """Library budgets on all days: benefit of updating in-sample and held out, the bias, and the benefit on later dates
    of each midnight forecast over the 16:30 forecast of the model trained at 16:30."""
    later = pd.read_csv(DATA / "later_default.csv").set_index(["src", "arm", "metric"], verify_integrity=True).sort_index()

    def part(src):
        rows = [["", "Chronos-Bolt Tiny" if arm == "early" else "", name,
                 *(cell(one(m, study="default", src=src, trained=arm)) for m in ("train", "held", "bias")), cell(later.loc[(src, arm, "total")])]
                for arm, name in TRAINED.items()]
        rows.append(["", "Chronos-2", TRAINED["early"], *(cell(one(m, study="chronos2", src=src)) for m in ("train", "held", "bias")), ""])
        return rows

    return blocks(part)


def sizes():
    """Bias by the size of Chronos-Bolt, a sixteenth of the days."""
    names = {"tiny": 9, "mini": 21, "small": 48, "base": 205}

    def part(src):
        return [["", name.capitalize(), str(size),
                 *(cell(one("bias", study="passes" if name == "tiny" else "sizes", src=src, model=f"bolt_{name}", trained="early",
                            setting="0.0625 of the days", passes=p)) for p in (1, 4, 16))]
                for name, size in names.items()]

    return blocks(part)


def rates():
    """Bias after eight passes by learning rate and number of trained weights, one repetition."""
    d = fixed().query("trained == 'early, all leads' and passes == 8")
    names = {"bolt_tiny": ("Chronos-Bolt Tiny", "9"), "bolt_mini": ("Chronos-Bolt Mini", "21"), "c2": ("Chronos-2", "119"),
             "rank2": ("Chronos-2, LoRA rank 2", "0.3"), "c2_lora": ("Chronos-2, LoRA rank 8", "1.2"),
             "rank32": ("Chronos-2, LoRA rank 32", "4.8")}

    def part(src):
        return [["", name, weights, *(cell(one("bias", d, src=src, model=m, setting=f"{rate:g} flat")) if m[:4] != "rank" or rate == 1e-4 else ""
                                      for rate in (1e-6, 1e-5, 1e-4, 1e-3))]
                for m, (name, weights) in names.items()]

    return blocks(part)


def trees():
    """LightGBM: number of trees, benefit of updating in-sample and held out, and the bias."""
    d = studies("trees")
    names = {"default": ("Library default", "16:30"), "large": ("Larger model", "16:30"),
             "large_midnight": ("", "Midnight"), "large_both": ("", "Both origins")}

    def part(src):
        return [["", size, origin, f"${d.loc[(src, 'lightgbm', arm, 1.0, 0, 'trees')].value:.0f}$",
                 *(cell(one(m, study="trees", src=src, setting=arm)) for m in ("train", "held", "bias"))]
                for arm, (size, origin) in names.items()]

    return blocks(part)


def context():
    """Benefit of the full history over the last 96 readings, in-sample and held out, all at 16:30."""
    rule = [("passes", "early", "0.25 of the days", 4, "16:30, full history", "4 passes"),
            ("passes", "early96", "0.25 of the days", 4, "16:30, last 96 readings", "4 passes"),
            ("default", "windows", "default budget", None, "Sampled windows, full history", "default"),
            ("scratch", "windows", "from random weights", 16, "Random weights, windows, full history", "16 passes"),
            ("scratch", "windows_mixed", "from random weights", 16, "Random weights, windows, mixed histories", "16 passes")]

    def part(src):
        rows = []
        for study, arm, setting, n, name, budget in rule:
            key = dict(study=study, src=src, trained=arm, setting=setting, axis="context 96") | ({"passes": n} if n else {})
            rows.append(["", name, budget, cell(one("train", **key)), cell(one("held", **key)), cell(flip(one("bias", **key)))])
        return rows

    return blocks(part)


def flip(r):
    """The same bias seen from the other forecast."""
    return pd.Series({"value": -r.value, "lo": -r.hi, "hi": -r.lo})


def confirm():
    """Fixed analysis: TimesFM 2.5 on two further datasets after eight passes, and without the four similar zones."""
    d = pd.read_csv(DATA / "confirm.csv").set_index(["src", "arm", "passes", "metric"], verify_integrity=True).sort_index()
    rows = []
    for src, end, zones, dataset in (("m_dense", "", "all", "Madrid traffic"), ("gfc12", "", "all", "Load in 11 zones"),
                                     ("gfc12", "_other", "seven zones", "Seven of the zones")):
        rows += [None] if rows else []
        for arm, name in (("early", "16:00"), ("late", "Midnight"), ("random", "Random")):
            key = dict(study="confirm", src=src, trained=arm, setting=zones, passes=8)
            rows.append([dataset if arm == "early" else "", name, *(cell(one(m, **key)) for m in ("train", "held", "bias")),
                         cell(d.loc[(src, arm, 8, "later" + end)])])
    return lines(rows)


def crossed():
    """Bias after training at the earlier origin only, for both models on all four datasets."""
    rows, passes = [], (1, 2, 4, 8)

    def row(dataset, name, **key):
        rows.append([dataset, name, *(cell(one("bias", trained="early", passes=p, **key)) for p in passes)])

    for src, dataset in (("m_dense", "Madrid traffic"), ("gfc12", "Load in 11 zones")):
        row(dataset, "Chronos-Bolt Tiny", study="crossed", src=src, model="bolt_tiny")
        row("", "TimesFM 2.5", study="confirm", src=src, setting="all")
    rows.append(None)
    for src, dataset in SOURCES.items():
        row(dataset, "Chronos-Bolt Tiny", study="passes", src=src, setting="0.25 of the days")
        row("", "TimesFM 2.5", study="crossed", src=src, model="tfm25", setting="0.25 of the days")
    return lines(rows)


def share_line():
    """Bias of all dates by the share trained at 16:30, the others at midnight, with one budget for all shares, and the bias
    of the dates trained at each origin at equal shares."""
    d = shares().query("setting == 'common' and decay == 'flat'").set_index(["dates", "model", "src", "metric"]).value.sort_index()
    rows = []
    for model, name in CONFIGURATIONS.items():
        for src, dataset in SOURCES.items():
            q = d["all", model, src]
            rows.append([name if src == "sense" else "", dataset, *(f"${num(q[f'bias_{s}'])}$" for s in (0, 10, 30, 50, 70, 90, 100)), f"${num(q['mean_off'])}$",
                         *(f"${num(d[k, model, src, 'bias_50'])}$" for k in ("at_1630", "at_midnight")), f"${q['loss_0'] / 100:.2f}$"])
    return lines(rows)


CONFIGURATIONS = {"bolt_tiny": "Chronos-Bolt Tiny", "bolt_mini": "Chronos-Bolt Mini", "c2": "Chronos-2", "c2_lora": "Chronos-2 (LoRA)",
                  "ttm": "TinyTimeMixer R2", "linear": "Linear", "patch": "PatchTST variant"}


def distinct():
    """Every comparison of two origins once: without the seven zones, which repeat the fits for all 11, and without the
    repeats that arise when several rules choose the same number of passes in every fold."""
    d = ALL[(ALL.axis == "origin") & (ALL.setting != "seven zones")]
    return d.drop_duplicates(["study", "src", "model", "trained", "train", "held", "bias"])


def reversed_decisions():
    """Comparisons in which the backtests disagree in sign and both intervals exclude zero, by study, data, model and budget."""
    d = distinct()
    clear = lambda m: (d[f"{m}_lo"] > 0) | (d[f"{m}_hi"] < 0)  # noqa: E731
    return d[(d.train * d.held < 0) & clear("train") & clear("held")]


def reversals():
    data = {"gfc12": "Load in 11 zones", "sense": "SENSE", "uci": "Portugal"}
    models = {"tfm25": "TimesFM 2.5", "t0": "T0 gamma", "bolt": "Chronos-Bolt Tiny", "bolt_mini": "Chronos-Bolt Mini",
              "bolt_small": "Chronos-Bolt Small", "bolt_base": "Chronos-Bolt Base"}
    chosen = {"selected": "both origins", "early_selection": "earlier origin", "shared": "shared"}
    d = reversed_decisions()
    d = d.assign(a=d.src.map(list(data).index), b=d.model.map(list(models).index), c=d.setting.isin(chosen))
    rows, last = [], None
    for r in d.sort_values(["a", "b", "c", "passes"]).itertuples():
        where = data[r.src]
        n = f"{r.passes:.0f}" if not (r.c or r.study == "grid") else chosen.get(r.setting, "with the rate")
        rows += [None] if last and last != where else []
        rows.append([where if where != last else "", models[r.model], n,
                     *(cell(pd.Series(dict(value=getattr(r, m), lo=getattr(r, m + "_lo"), hi=getattr(r, m + "_hi")))) for m in ("train", "held", "bias"))])
        last = where
    return lines(rows)


DATASETS = {"sense": "SENSE", "uci": "Portugal", "noaa": "Temperature", "seattle": "Traffic speed", "redset": "Cloud workload",
            "favorita": "Transactions", "cases": "COVID-19 cases", "admissions": "Admissions", "m_dense": "Madrid traffic", "gfc12": "Load in 11 zones"}


def both_factors():
    """The 40 comparisons in the figure of the two factors, with the share lost, in per cent of the optimism at the training origin."""
    d = compared()
    return d.assign(lost=100 * d.bias / d.acquired)


def factors_eight():
    """Both factors and their product on the eight datasets, for the number of passes chosen by validation."""
    d = both_factors().query("study == 'domains'").set_index(["src", "model"])[["acquired", "lost", "bias"]]
    return lines([DATASETS[s], *(f"${num(x, n)}$" for m in ("bolt", "t3", "t0") for x, n in zip(d.loc[(s, m)], (1, 0, 1), strict=True))]
                 for s in DATASETS if s in d.index.unique("src"))


def factors_other():
    """Both factors and their product in every other experiment with a fixed budget."""
    names = {"main": "Main experiment", "default": "Default budget", "chronos2": "Default budget", "confirm": "Confirmation",
             "trees": "Trees", "library": "Library example"}
    models = {"bolt_tiny": "Chronos-Bolt Tiny", "c2": "Chronos-2", "tfm25": "TimesFM 2.5", "lightgbm": "LightGBM", "nhits": "NHITS"}
    d = both_factors().query("study != 'domains'")
    d = d.assign(a=d.study.map(list(names).index), b=d.src.map(list(DATASETS).index)).sort_values(["a", "model", "setting", "b"], kind="stable")
    rows, last = [], None
    for r in d.itertuples():
        model = models[r.model] + {"large": ", larger", "default": ", default"}.get(r.setting, "")
        where = "Load in eight zones" if r.study == "library" else DATASETS[r.src]
        rows.append([names[r.study] if names[r.study] != last else "", where, model, f"${num(r.acquired)}$", f"${num(r.lost, 0)}$", f"${num(r.bias)}$"])
        last = names[r.study]
    return lines(rows)


def size_fits():
    """The last scored pass of every replayed fit that trained each target at both origins or at random ones."""
    d = pd.read_csv(DATA / "size_terms.csv").query("trained != 'early'")
    return d[d.passes == d.groupby(["model", "src"]).passes.transform("max")]


def size_terms():
    models = {"bolt": "Chronos-Bolt Tiny", "t3": "TimesFM 3.0", "t0": "T0 gamma", "tfm25": "TimesFM 2.5"}
    d, rows = size_fits(), []
    for m, name in models.items():
        q = d[d.model == m].set_index("src")
        rows += [None] if rows else []
        for k, src in enumerate(s for s in DATASETS if s in q.index):
            r = q.loc[src]
            cells = [cell(pd.Series(dict(value=r[v], lo=r[lo], hi=r[hi])), n) for v, lo, hi, n in (
                ("kept", "kept_lo", "kept_hi", 0), ("measured_kept", "measured_kept_lo", "measured_kept_hi", 0),
                ("bias", "bias_lo", "bias_hi", 1), ("measured_bias", "measured_lo", "measured_hi", 1))]
            rows.append(["" if k else name, DATASETS[src], *cells])
    return lines(rows)


def audit():
    """Counts of coded studies and tutorials by training origin, evaluation dates and reported comparison."""
    d = pd.read_csv(HERE / "audit/papers.csv")
    t = pd.read_csv(HERE / "audit/tutorials.csv").query("in_counts == 'yes'")
    fine = d.model_class == "tsfm_finetune"
    assert (len(d), fine.sum(), len(t)) == (30, 12, 16)
    sets = d[fine], d[~fine], t.assign(origin_reason=None)

    def counts(pick):
        return [str(int(pick(q).sum())) for q in sets]

    origin = [("Not stated", lambda q: q.train_origin == "not_stated"),
              ("Sliding or random windows", lambda q: q.train_origin == "sliding"),
              ("One fixed origin although others exist", lambda q: (q.train_origin == "fixed") & (q.origin_reason == "gate")),
              ("A single possible origin", lambda q: (q.train_origin == "fixed") & (q.origin_reason == "grid"))]
    dates = [("Later dates only", "later"), ("Overlap with the training period", "overlap"), ("Not stated", "not_stated"), ("None", "none")]
    pairs = [("Lead times", "lead"), ("Forecast origins for the same target", "origin")]
    parts = [("Training origins", [[n, *counts(f)] for n, f in origin]),
             ("Evaluation", [[n, *counts(lambda q, k=k: q.evaluation == k)] for n, k in dates]),
             ("Comparison", [[n, *counts(lambda q, k=k: q.compares == k)] for n, k in pairs])]
    out = []
    for k, (head, rows) in enumerate(parts):
        out += ([None] if k else []) + [[head if i == 0 else "", *r] for i, r in enumerate(rows)]
    return lines(out)


def library():
    """Example in an unmodified library: errors of the forecast at midnight and of its noon update by training windows."""
    d = pd.read_csv(DATA / "library.csv").set_index(["spacing", "metric"], verify_integrity=True)
    rows = []
    for spacing, name in (("daily", "A day apart"), ("hourly", "An hour apart")):
        q = d.loc[spacing]
        rows += [None] if rows else []
        rows += [[name if part == "in" else "", days, num(q.value[f"early_{part}"]), num(q.value[f"late_{part}"]), cell(q.loc[benefit])]
                 for part, days, benefit in (("in", "Training days", "train"), ("out", "The same days held out", "held"),
                                             ("later", "Later days", "later"))]
        rows.append(["", "Bias", "", "", cell(one("bias", study="library", setting=f"{spacing} windows"))])
    return lines(rows)


def library_grid():
    """Default searches of three networks on two datasets: choices, wins at common origins, bias and held-out error."""
    d = pd.read_csv(DATA / "library_grid.csv").set_index(["data", "network", "spacing", "metric"], verify_integrity=True)
    p = pd.read_csv(DATA / "library_grid_predictions.csv").set_index(["data", "network"], verify_integrity=True)
    rows = []
    for data, name in (("load", "Load"), ("traffic", "Traffic")):
        rows += [None] if rows else []
        for i, network in enumerate(("DLinear", "NHITS", "PatchTST")):
            n, q = p.loc[(data, network)], d.loc[(data, network)]
            assert n.searches == n.validated == 10
            rows.append([name if i == 0 else "", network, *(str(n[k]) for k in ("daily_chosen", "hourly_wins_every_hour", "hourly_wins_midnight")),
                         *(cell(q.loc["hourly_instead", k], 0) for k in ("late_out", "early_out")), *(cell(q.loc[k, "relative"]) for k in ("daily", "hourly"))])
    return lines(rows)


SCORES = {"crps": "CRPS", "pinball": "Pinball loss", "median": "Median error"}


def score_cases(chosen="fit"):
    """Bias of the repeated fits on the eight datasets under each score, by training schedule (rows: dataset and model)."""
    d = pd.read_csv(DATA / "scores_domains.csv").query("chosen == @chosen and metric == 'bias'")
    return d.set_index(["score", "trained", "src", "model"], verify_integrity=True).sort_index()


def scores():
    """The bias under three scores: the complete cases of the eight-dataset comparison and the main experiment."""
    d = score_cases()
    m = pd.read_csv(DATA / "scores_main.csv").query("metric == 'bias'").set_index(["score", "src", "trained"], verify_integrity=True)
    rows = []
    for k, name in SCORES.items():
        e, a = d.loc[k, "early"], d.loc[k, "both"]
        rows.append([name, f"{(e.value > 0).sum()}, {(e.lo > 0).sum()}", f"${num(e.value.median())}$ (${num(e.value.min())}$ to ${num(e.value.max())}$)",
                     f"${num(a.value.abs().median())}$", *(cell(m.loc[(k, s, t)]) for s in SOURCES for t in ("early", "late"))])
    return lines(rows)


def matched():
    """The stored default searches with one validation objective for all ten configurations of a search."""
    d = pd.read_csv(DATA / "library_matched_summary.csv").set_index(["data", "network"], verify_integrity=True)
    rows = []
    for data, name in (("load", "Load"), ("traffic", "Traffic")):
        rows += [None] if rows else []
        for i, network in enumerate(("DLinear", "NHITS", "PatchTST")):
            q = d.loc[(data, network)]
            assert q.searches == q.with_both_spacings == q.same_candidate == 10
            saved = [cell(pd.Series(dict(value=q[k], lo=q[k + "_lo"], hi=q[k + "_hi"])), 0)
                     for k in ("every_hour_noon", "every_hour_midnight", "midnight_noon_noon", "midnight_noon_midnight")]
            rows.append([name if i == 0 else "", network, *(str(int(q[k])) for k in ("library_hourly", "every_hour_hourly", "midnight_noon_hourly")), *saved])
    return lines(rows)


TABLES = {f.__name__: f for f in (skill, terms, positions, kinks, passes, default, sizes, rates, trees, context, confirm, crossed, share_line, factors_eight, factors_other,
                                  reversals, size_terms, audit, library, library_grid, scores, matched)}


def check():
    paper = "".join((HERE.parents[1] / f"{n}.tex").read_text() for n in ("main", "supplements"))
    for name, f in TABLES.items():
        assert f() in paper, name


if __name__ == "__main__":
    for name in sys.argv[1:] or TABLES:
        print(f"%{name}\n{TABLES[name]()}")
