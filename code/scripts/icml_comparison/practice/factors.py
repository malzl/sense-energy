"""One table of all comparisons of two forecasts in the paper: both benefits, the gap, the bias and its two factors.

For an earlier forecast s and a later (or better-informed) one t, with L the mean loss in-sample or held out and
R = L_out - L_in the optimism:
    train, held   100 [1 - L(t) / L(s)], the benefit in each backtest
    gap           held - train, in percentage points
    bias          100 [R(s) - R(t)] / L_out(s). The in-sample backtest favours t only if held > bias.
    acquired      100 R(s) / L_out(s), optimism of the earlier forecast
    kept          100 R(t) / R(s), so that bias = acquired * (1 - kept / 100)
For models trained at the later origin, `acquired_late` = 100 R(t) / L_out(t) and `kept_early` = 100 R(s) / R(t) give the
same factors seen from there. Losses, draws and intervals are those of the original summaries, and the benefits and gaps
are compared with the published ones (check_factors.py). `passes` is the mean number of passes over a training target and
`dose` the sum of the learning rate over these passes, in units of 1e-5.

    python factors.py main        # also: practice, trees, planned, domains, grid. Then: python factors.py merge

factors.csv holds one row per comparison, factors_grid.csv.gz the 5,600 fixed settings of the comparison across models.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
CODE = ROOT / "code/scripts/icml_comparison"
EXP = ROOT / "results/experiments/icml_comparison"
paths = [str(CODE / d) for d in ("recall", "overlap", "transfer_views", "families", "domains")]
paths += [str(ROOT / "code/scripts/icml_2027"), str(EXP / "recall/issue_extension")]
if "domains" in sys.argv[1:]:  # both this folder and `families` have a module called report
    sys.path[:0] = paths
else:
    sys.path += paths
OUT = EXP / "practice/tables"
COLS = ["study", "src", "model", "trained", "setting", "axis", "passes", "dose", "runs", "metric", "value", "lo", "hi", "min_run", "max_run"]


def cut(a, b):
    return 100 * (1 - b / a)


def measures(z):
    """z: draws x (in-sample s, in-sample t, held out s, held out t)."""
    a, b, x, y = z.T
    rs, rt = x - a, y - b
    out = dict(train=cut(a, b), held=cut(x, y), gap=cut(x, y) - cut(a, b), bias=100 * (rs - rt) / x, acquired=100 * rs / x)
    out |= dict(acquired_late=100 * rt / y, in_early=a, in_late=b, out_early=x, out_late=y, R_early=rs, R_late=rt)
    with np.errstate(divide="ignore", invalid="ignore"):
        out |= dict(kept=100 * rt / rs, kept_early=100 * rs / rt)
    return out


def table(z, key, runs):
    """z: pooled estimate, one row per repetition, then the draws."""
    rows = []
    for name, v in measures(z).items():
        if name.startswith("kept") and not np.isfinite(v).all():
            continue
        single = v[1 : 1 + runs] if runs else np.array([np.nan])
        rows.append([*key, runs, name, v[0], *np.percentile(v[1 + runs :], [2.5, 97.5]), single.min(), single.max()])
    return rows


def main_experiment():
    """Chronos-Bolt Tiny and Chronos-2 on non-overlapping dates, and the further schedules of Chronos-Bolt Tiny."""
    import forecast_transfer as ft
    import issue_summary as s

    root, rows = ft.OUT.parent, []
    name = dict(incumbent="early", midnight="late", uniform="random", native="windows")
    for model, sources in (("bolt", ("sense", "uci", "noaa")), ("c2", ("sense", "uci"))):
        for src in sources:
            if src == "noaa":
                from issue_weather import episodes

                old, future = episodes()
            else:
                old, future = ft.ordered(src), ft.later(src)
            g, d, orders = old[3].repeat(2), old[4].ravel(), {}
            for arm in s.ARMS:
                (t, w, _), stops = s.collect(root, src, model, arm, len(g), len(future[1]), orders)
                e = 0 if t.shape[2] == 2 else 1
                z = s.estimators(np.concatenate([t[..., [e, -1]], w[..., [e, -1]]], 2), g, d)
                n = np.mean([ft.design(len(g) // 2, r, i)[0].sum() * 2 for r in range(4) for i in range(5)])
                batch, rate = (256, 0.1) if model == "c2" else (32, 1.0)
                k = np.asarray(stops) / 1000
                passes = np.mean(1000 * k * batch / n)
                dose = np.mean(1000 * batch / n * rate * (k - k**2 / 2))  # the rate falls linearly to zero at step 1,000
                rows += table(z, ["main", src, {"bolt": "bolt_tiny"}.get(model, model), name[arm], "validated", "origin", passes, dose], 4)
    import transfer_estimates as te

    further = dict(early="16:00", aligned_early="16:00, fixed positions", aligned_incumbent="early, fixed positions", all_leads="early, all leads")
    for src in ft.SOURCES:
        _, _, _, g, d = ft.ordered(src)
        g, d, nf, compare = g.repeat(2), d.ravel(), len(ft.later(src)[1]), {}
        for arm in ft.ARMS:
            if arm in name:
                continue
            tr, held, _, info = zip(*(te.pool(src, arm, r, len(g), nf, compare) for r in range(4)), strict=True)
            t = ft.assessment(arm)
            c = [int(np.flatnonzero(t == 336)[0]), len(t) - 1]
            x = np.concatenate([np.stack(tr)[..., c], np.stack(held)[..., c]], 2)
            m = pd.DataFrame([v for part in info for v in part])
            z = s.estimators(x, g, d)
            rows += table(z, ["main", src, "bolt_tiny", further[arm], "validated", "origin", (m.steps * 32 / m.n_train).mean(), np.nan], 4)
    return rows


def practice():
    """Studies A, B, C, E and G on all days, comparisons of origins and of context lengths."""
    import design as D
    import report as r

    rows, group = [], {s: D.electricity(s)[3] for s in D.SOURCES}
    for tag, src, model, arm, share, reps in r.studies():
        got = r.load(tag, src, model, arm, share, reps, group[src])
        if got is None:
            continue
        parts, info, _, stages = got
        z = r.draws(parts)
        inn, out = (q.reshape(len(z), stages, len(D.VIEWS)) for q in np.split(z, 2, axis=1))
        n, runs = info[:, 2].mean(), len(parts)
        for k in range(1, stages):
            if tag in ("default", "chronos2"):
                batch, rate = (256, 0.1) if tag == "chronos2" else (32, 1.0)
                passes = 1000 * batch / n
                dose, setting = passes * rate / 2, "default budget"
            elif tag == "scratch":
                passes, dose, setting = 2 ** (k - 1), np.nan, "from random weights"
            else:
                passes = 2 ** (k - 1)
                dose, setting = passes, f"{share:g} of the days"
            for axis, s, t in [("origin", r.EARLY, r.LATE), *((f"context {c}", v, r.EARLY) for c, v in r.SHORT.items())]:
                pair = np.stack([inn[:, k, s], inn[:, k, t], out[:, k, s], out[:, k, t]], 1)
                rows += table(pair, [tag, src, model, arm, setting, axis, passes, dose], runs)
    return rows


def trees():
    import design as D
    import report as r

    rows = []
    for src in D.SOURCES:
        _, _, _, g, day = D.electricity(src)
        for arm in ("default", "large", "large_midnight", "large_both"):
            parts = []
            for rep in range(D.REPS):
                files = [D.OUT / "trees" / f"{src}-{arm}-{rep}-{k}.npz" for k in range(D.FOLDS)]
                if not all(p.exists() for p in files):
                    continue
                inn = out = a = b = 0
                for p in files:
                    with np.load(p) as f:
                        e, tr, te = f["err"].astype(float), f["train"], f["test"]
                    inn, out, a, b = inn + e * tr[:, None], out + e * te[:, None], a + tr.astype(int), b + te
                ok = a > 0
                parts.append((np.concatenate([inn[ok] / a[ok, None], out[ok]], 1), g[ok], day[ok]))
            trained = dict(large_midnight="late", large_both="both").get(arm, "early")
            rows += table(r.draws(parts), ["trees", src, "lightgbm", trained, arm, "origin", np.nan, np.nan], len(parts))
    return rows


def planned():
    """The confirmation, TimesFM 2.5 against Chronos-Bolt Tiny, and the library example."""
    import confirm as C
    import confirm_report as cr
    import library_report as lib
    import report as r

    rows = []
    for src in C.FOLDER:
        _, _, series, day = C.data(src)["train"]
        zones = [("all", np.ones(len(series), bool))] + ([("seven zones", ~np.isin(series, cr.SAME))] if src == "gfc12" else [])
        for arm in C.ARMS:
            parts, _ = cr.load(src, arm, day)
            for name, m in zones:
                inn, out = np.split(r.draws([(p[m], series[m], day[m]) for p in parts]), 2, axis=1)
                for k, p in enumerate(C.STAGES, 1):
                    c = slice(2 * k, 2 * k + 2)
                    rows += table(np.c_[inn[:, c], out[:, c]], ["confirm", src, "tfm25", arm, name, "origin", p, p], C.REPS)
    seeds = [s for s in range(1, 11) if (lib.L.OUT / f"fit_{s}_24.csv").exists()]
    searches = pd.read_csv(OUT / "library_searches.csv")
    for spacing, name in lib.SPACINGS.items():
        z = r.draws(lib.parts([lib.load(s, spacing)[0] for s in seeds]))
        trained = "early" if name == "daily" else "random"
        rows += table(z, ["library", "gfc12", "nhits", trained, f"{name} windows", "origin", searches[f"passes_{name}"].median(), np.nan], len(seeds))
    import crossed as x
    import design as D

    for src, model, share, reps in [(s, "bolt_tiny", 1, C.REPS) for s in C.FOLDER] + [(s, "tfm25", f, 1) for s in D.SOURCES for f in x.SHARES]:
        if model == "bolt_tiny":
            _, _, g, day = C.data(src)["train"]
        else:
            _, _, _, g, day = D.electricity(src)
        parts, *_ = x.pooled(src, model, share, reps, g, day)
        inn, out = np.split(r.draws(parts, None), 2, axis=1)
        for k, p in enumerate(x.STAGES, 1):
            c = slice(2 * k, 2 * k + 2)
            rows += table(np.c_[inn[:, c], out[:, c]], ["crossed", src, model, "early", f"{share:g} of the days", "origin", p, p], reps)
    return rows


def domains():
    """Three foundation models on eight datasets, trained at the earlier origin or alternating between both."""
    import domain_scores as ds
    from arms import saved
    from dual_stats import boot
    from panels import SOURCES, fit, tr

    rows, steps = [], (*fit.EPOCHS[1:], "selected", "early_selection", "shared")
    for src in SOURCES:
        meta, _ = ds.stats(src)
        n = len(meta[0])
        for name in ds.MODELS:
            res, used = np.zeros((2, 4, len(steps), n, 4)), np.zeros((2, 4, 5, 3))
            for r, i in np.ndindex(4, 5):
                train, val, test, _ = tr.split(n, r, i)
                cr = []
                for arm in fit.ARMS:
                    with np.load(saved(f"{name}-{src}-{r}-{i}-{arm}.npz")) as f:
                        assert np.array_equal(f["val"], val)
                        cr.append(f["cr"].astype(float))
                v = np.stack([c[:, val].mean((1, 2)) for c in cr])
                for a, c in enumerate(cr):
                    pick = [v[a].argmin(), c[:, val, 0].mean(1).argmin(), v.mean(0).argmin()]
                    used[a, r, i] = np.array(fit.EPOCHS)[pick]
                    chosen = np.concatenate([c[1:], c[pick]])
                    res[a, r, :, :, :2] += chosen * train[:, None] / 3
                    res[a, r, :, :, 2:] += chosen * test[:, None]
            for a, arm in enumerate(("early", "both")):
                for j, step in enumerate(steps):
                    p = step if isinstance(step, int) else used[a, :, :, j - len(steps)].mean()
                    rows += table(boot(res[a, :, j], meta), ["domains", src, name, arm, str(step), "origin", p, p], 4)
        print(src, flush=True)
    return rows


def grid():
    """Seven configurations, ten schedules and two forms of the learning rate on two electricity datasets."""
    import grid_summary as gs
    import transfer_estimates as est

    g, rows = gs.grid, []
    name = dict(early="early", late="late", balanced="50% early", varied="varied", sampled="windows", all_leads="early, all leads")
    for src in g.SOURCES:
        meta = gs.metadata(src)
        tr, _, te = np.stack(meta.masks, axis=1)
        for model in g.MODELS:
            for decay in g.DECAYS:
                for plan in g.SCHEDULES:
                    folds, used = [], []
                    for i in range(5):
                        with np.load(g.pathof(model, src, i, plan, decay), allow_pickle=False) as f:
                            cr, best = f["cr"].astype(float), tuple(f["best"])
                        used.append((g.EPOCHS[best[1]], 10.0 ** (5 - g.RATES[best[0]])))
                        folds.append(np.concatenate([cr[best][None], cr[:, 1:].reshape(-1, *cr.shape[2:])]))
                    x = np.stack(folds)
                    ok = np.isfinite(x).all((0, 2, 3))
                    x = x[:, ok]
                    z = np.concatenate([gs.pooling(x, tr, 3), gs.pooling(x, te, 1)], -1)  # settings x dates x 4
                    flat = np.moveaxis(z, 1, 0).reshape(z.shape[1], -1)
                    z = np.vstack([flat.mean(0), est.weighted(meta.g, meta.d, flat)]).reshape(-1, len(x[0]), 4)
                    used, fall = np.array(used), 0 if decay == "flat" else 1 / 32  # linear: down to zero after 16 passes
                    total = used[:, 0] - fall * used[:, 0] ** 2
                    keys = [("validated", used[:, 0].mean(), (total * used[:, 1]).mean())]
                    keys += [(f"{10.0**-k:g} {decay}", e, (e - fall * e**2) * 10.0 ** (5 - k)) for k in g.RATES for e in g.EPOCHS[1:]]
                    keys = [k for k, u in zip(keys, ok, strict=True) if u]
                    trained = name.get(plan) or f"{plan[3:]}% early"
                    for s, (label, p, dose) in enumerate(keys):
                        label = f"validated {decay}" if label == "validated" else label
                        rows += table(z[:, s], ["grid", src, model, trained, label, "origin", p, dose], 0)
        for rank in (2, 32):  # Chronos-2 with smaller and larger adapters, eight passes at 1e-4
            for plan in ("all_leads", "late"):
                x = []
                for i in range(5):
                    with np.load(EXP / f"recall/transfer_views/rank/{src}_{rank}_{plan}_{i}.npz") as f:
                        assert np.array_equal(f["train"], meta.masks[i][0]) and np.array_equal(f["test"], meta.masks[i][2])
                        x.append(f["cr"].astype(float))
                z = np.concatenate([gs.pooling(np.stack(x)[:, None], m, k)[0] for m, k in ((tr, 3), (te, 1))], -1)
                z = np.vstack([z.mean(0), est.weighted(meta.g, meta.d, z)])
                rows += table(z, ["grid", src, f"rank{rank}", name[plan], "0.0001 flat", "origin", 8, 80], 0)
        print(src, flush=True)
    return rows


def wide(d, metrics):
    """One row per comparison: every metric with its interval, and the range of the bias over single runs."""
    key = COLS[:9]
    d = d.assign(passes=d.passes.fillna(-1), dose=d.dose.fillna(-1))
    w = d[d.metric.isin(metrics)].pivot(index=key, columns="metric", values=["value", "lo", "hi"])
    out = pd.concat({m + end: w[c, m] for m in metrics for c, end in (("value", ""), ("lo", "_lo"), ("hi", "_hi"))}, axis=1)
    b = d[d.metric == "bias"].set_index(key)
    out = out.assign(bias_min=b.min_run, bias_max=b.max_run).reset_index()
    return out.assign(passes=out.passes.where(out.passes >= 0), dose=out.dose.where(out.dose >= 0))


if __name__ == "__main__":
    parts = dict(main=main_experiment, practice=practice, trees=trees, planned=planned, domains=domains, grid=grid)
    if sys.argv[1] == "merge":
        d = pd.concat([pd.read_csv(OUT / f"factors_{k}.csv") for k in parts], ignore_index=True)
        assert not d.duplicated([*COLS[:7], "metric"]).any()
        fixed = (d.study == "grid") & ~d.setting.str.startswith("validated")
        a = wide(d[~fixed], ["train", "held", "gap", "bias", "acquired", "kept", "acquired_late", "kept_early"])
        b = wide(d[fixed], ["train", "held", "gap", "bias", "acquired", "kept"]).drop(columns=["runs", "bias_min", "bias_max"])
        a.to_csv(OUT / "factors.csv", index=False, float_format="%.6g")
        b.to_csv(OUT / "factors_grid.csv.gz", index=False, float_format="%.6g", compression={"method": "gzip", "mtime": 0})
        print(len(a), "comparisons and", len(b), "with a fixed rate and number of passes")
    else:
        d = pd.DataFrame(parts[sys.argv[1]](), columns=COLS)
        d.to_csv(OUT / f"factors_{sys.argv[1]}.csv", index=False, float_format="%.6g")
        print(sys.argv[1], len(d[d.metric == "bias"]), "comparisons")
