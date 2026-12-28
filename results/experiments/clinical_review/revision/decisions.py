"""Re-score the original four-hour rule, new controls and realised changes in peak power."""

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from study import BASE, CACHE, V2, cohorts, masks, native13, paths, readmodel, scale, w, write

FIX = w.HOSPITAL
C3 = w.ISSUED
SEASON = "season and day type"
ROLL = "28 calendar days"
TREE = "refitted tree"
FRESH = "fresh Chronos"
PERFECT = "hindsight"
OBJECTIVE = "forecast reduction"
SEASON_ID = (w.date.month.to_numpy() % 12) // 3
with np.load(V2 / "panel.npz") as z:
    weekday = w.date.dayofweek.to_numpy()
    TYPE = np.where(
        z["holiday"][::48].astype(bool), 2, np.minimum(weekday // 5 + (weekday == 6), 2)
    )


def best(value):
    tie = np.isclose(value, value.max(1, keepdims=True), rtol=0, atol=1e-12)
    return tie / tie.sum(1, keepdims=True)


def dot(p, z):
    return np.einsum("ij,ij->i", p, z)


def limits(x):
    """Power (kW) inside and outside each admissible window. One row per day."""
    assert x.shape[1] == 48 and np.isfinite(x).all() and (x >= 0).all()
    inside = sliding_window_view(x, 8, axis=1).max(-1)
    left = np.maximum.accumulate(x, axis=1)[:, :40]
    right = np.maximum.accumulate(x[:, ::-1], axis=1)[:, ::-1][:, 8:]
    outside = np.maximum(np.pad(left, ((0, 0), (1, 0))), np.pad(right, ((0, 0), (0, 1))))
    peak = x.max(1, keepdims=True)
    np.testing.assert_allclose(np.maximum(inside, outside), np.broadcast_to(peak, inside.shape))
    return peak, inside, outside


def benefits(x, rate=0.1, rebound=False):
    peak, inside, outside = limits(x)
    if rebound:
        outside = outside + rate * w.mass(x, 4) / 40
    saving = peak - np.maximum((1 - rate) * inside, outside)
    assert np.all(saving <= rate * peak + 1e-7)
    return saving


def gains(x):
    peak = x.max(1, keepdims=True)
    assert peak.min() > 0
    saved = benefits(x)
    return dict(
        capture=100 * w.mass(w.timing(x), 4),
        reduction=100 * saved / peak,
        saved_kw=saved,
        full=100 * (saved >= 0.1 * peak - 1e-8),
        any=100 * (saved > 1e-8),
        rebound=100 * benefits(x, rebound=True) / peak,
        cut5=100 * benefits(x, 0.05) / peak,
        cut20=100 * benefits(x, 0.20) / peak,
    )


def expected_saving(paths):
    # Compute mean reduction across the 28 forecast profiles, no outcome information.
    x = paths.transpose(0, 2, 1).reshape(-1, 48)
    return benefits(x).reshape(len(paths), -1, 41).mean(1)


def adaptive(sub, early, profile=None):
    """Use only the last complete pre-issue day and earlier days."""
    start = "2024-06" if early else "2025-06"
    out = {k: np.zeros((len(sub), 48)) for k in [FIX, SEASON, ROLL]}
    for j in sub.j.unique():
        ix = np.flatnonzero(sub.j.to_numpy() == j)
        d = sub.d.to_numpy()[ix]
        valid = w.valid[:, j]
        y = w.y[:, j] if profile is None else profile[j]
        prev = np.flatnonzero(valid & (w.date < start))
        assert prev.max() <= d.min() - 2
        timing = np.zeros_like(y)
        timing[valid] = w.timing(y[valid])
        out[FIX][ix] = timing[prev].mean(0)
        code = SEASON_ID * 3 + TYPE
        for k in np.unique(code[d]):
            a = prev[code[prev] == k]
            assert len(a)
            out[SEASON][ix[code[d] == k]] = timing[a].mean(0)
        roll = d[:, None] + np.arange(-29, -1)
        assert np.all(valid[roll].any(1))
        out[ROLL][ix] = timing[roll].sum(1) / valid[roll].sum(1, keepdims=True)
    for p in out.values():
        np.testing.assert_allclose(p.sum(1), 1)
    return out


def screen(sub, early, percentile=0.995, floor=0.25):
    """Short unanticipated upward steps followed by a sustained level shift.
    Descriptive marker only. No date from the evaluation year enters thresholds.
    """
    day = sub.d.to_numpy()
    start = "2024-06" if early else "2025-06"
    flag = np.zeros(len(sub), bool)
    covered = np.zeros(len(sub), float)
    for j in sub.j.unique():
        take = np.flatnonzero(sub.j.to_numpy() == j)
        x = np.where(w.valid[:, j, None], w.y[:, j], np.nan).ravel()
        # Last 4 readings before the step, first 4 from the step onward.
        pairs = sliding_window_view(np.pad(x, (4, 3), constant_values=np.nan), 8)
        prior = pairs[:, :4]
        after = pairs[:, 4:]
        step = after[:, 0] - prior[:, 3]
        base = prior.mean(1)
        hist = np.repeat(w.date < start, 48)
        threshold = max(floor * np.nanmean(x[hist]), np.nanquantile(step[hist], percentile))
        observed = np.isfinite(pairs).all(1)
        hit = (step > threshold) & (after.min(1) > base + 0.75 * threshold) & observed
        flag[take] = hit.reshape(-1, 48)[day[take]].any(1)
        covered[take] = observed.reshape(-1, 48)[day[take]].sum(1)
    return flag, covered


def summarize(sub, mask, values, weights=None):
    j = sub.j.to_numpy()[mask]
    sites, ix = np.unique(j, return_inverse=True)
    wt = np.ones(len(j)) if weights is None else weights[mask]
    ids = np.bincount(ix, wt)
    v = values[mask]
    if v.ndim == 1:
        v = v[:, None]
    by = np.zeros((len(ids), v.shape[1]))
    np.add.at(by, ix, v * wt[:, None])
    return (by / ids[:, None]).mean(0) if weights is None else by.sum(0) / wt.sum()


def meta(sub, take):
    g = sub[take]
    return dict(
        records=len(g),
        dates=g.day.nunique(),
        hospitals=g.j.nunique(),
        trusts=w.r.trust.iloc[g.j].nunique(),
        blocks=(g.slotday // 14).nunique(),
    )


def paired(sub, mask, values):
    """Paired differences. Sparse blocks get deletion diagnostics only."""
    s = sub[mask]
    ids, ix = np.unique(s.j, return_inverse=True)
    tr = pd.factorize(w.r.trust.to_numpy()[ids])[0]
    day = s.slotday.to_numpy() // 14
    nb = int(sub.slotday.max() // 14) + 1
    k = day * len(ids) + ix
    count = np.bincount(k, minlength=nb * len(ids)).reshape(nb, -1)
    tab = np.zeros((count.size, values.shape[1]))
    np.add.at(tab, k, values[mask])
    tab = tab.reshape(nb, len(ids), -1)
    by = tab.sum(0) / count.sum(0)[:, None]
    lo = hi = np.full(by.shape[1], np.nan)
    if len(np.unique(day)) >= 10 and len(set(tr)) >= 4:
        b = np.random.default_rng(413).exponential(size=(3999, nb))
        t = np.random.default_rng(1324).exponential(size=(3999, tr.max() + 1))[:, tr]
        reps = (b @ tab.reshape(nb, -1)).reshape(3999, len(ids), -1) / (b @ count)[:, :, None]
        lo, hi = np.quantile(
            (reps * t[:, :, None]).sum(1) / t.sum(1, keepdims=True), [0.025, 0.975], axis=0
        )
    out = dict(delta=by.mean(0), lo=lo, hi=hi, better=(by > 1e-8).sum(0))
    for name, group in [("hospital", np.arange(len(ids))), ("trust", tr)]:
        if len(set(group)) > 1:
            vals = np.stack([by[group != z].mean(0) for z in np.unique(group)])
            out[name + "_min"] = vals.min(0)
            out[name + "_max"] = vals.max(0)
    remaining = count.sum(0) - count
    good = (count.sum(1) > 0) & (remaining.sum(1) > 0)
    if good.any():
        diff = (tab.sum(0) - tab)[good]
        keep = remaining[good] > 0
        deleted = (diff / np.maximum(remaining[good, :, None], 1)).sum(1) / keep.sum(
            1, keepdims=True
        )
        out.update(
            block_min=deleted.min(0),
            block_max=deleted.max(0),
            min_sites_after_deletion=np.full(len(lo), keep.sum(1).min()),
        )
    return pd.DataFrame(out)


def period_peak(sub, x, choices):
    """Expected reduction in maximum over available days. Integrate exactly over independent ties."""
    residual = x.max(1)[:, None] - benefits(x)
    rows = []
    for j in np.unique(sub.j):
        take = sub.j.to_numpy() == j
        base = x[take].max()
        # A day with a peak below the smallest possible period peak cannot matter.
        keep = take & (x.max(1) >= residual[take].min(1).max() - 1e-9)
        z = residual[keep]
        knots = np.unique(z)
        row = []
        for p in choices.values():
            # CDF of maximum is the product over days. Include tied masses.
            prob = np.stack(
                [
                    np.bincount(np.searchsorted(knots, zz), weights=pp, minlength=len(knots))
                    for zz, pp in zip(z, p[keep], strict=True)
                ]
            )
            cdf = prob.cumsum(1).prod(0)
            assert np.isclose(cdf[-1], 1)
            row.append(base - np.diff(np.r_[0, cdf]) @ knots)
        rows.append(np.c_[row, np.asarray(row) * 100 / base])
    return np.stack(rows)


def experiment(early, full=True):
    _, test, sub = w.panel()
    sub = sub[sub.j.isin(w.acute)]
    models = {}
    if not early:
        models[TREE] = readmodel(w.MODELS[TREE])
        if full:
            np.testing.assert_array_equal(
                np.load(CACHE / "keys.npy"), test[["j", "first", "last"]].to_numpy()
            )
            models.update({k: readmodel(k) for k in ["tree", "nn_calendar", "nn_weather"]})
            models[FRESH] = native13(test, sub)
    period, sub, p, truth, groups = w.assemble(early, models)
    extra = adaptive(sub, early)
    np.testing.assert_allclose(extra[FIX], p[FIX])
    p.update(extra)
    groups = masks(sub, early, groups)
    flag, seen = screen(sub, early)
    j = sub.j.to_numpy()
    x = 2 * w.y[sub.d, j]
    if not early:
        source = models[FRESH] if full else readmodel(w.MODELS[C3])
        pred, _ = paths(test, sub, source)
        np.testing.assert_allclose(w.timing(pred).mean(2), p[FRESH if full else C3])
        issue = FRESH if full else C3
    else:
        source = np.load(V2 / "forecasts/confirm_d01/large_c32768_temp.npy", mmap_mode="r")
        issue = C3
    above = x.max(1) > 2 * source[sub.index, :, -1].max(1)
    groups.update(
        {
            "no step": ~flag,
            "high no step": groups["high peak"] & ~flag,
            "hot no step": groups["hot afternoon"] & ~flag,
            "step": flag,
            "above every q95": above,
        }
    )
    benefits_by_start = gains(x)
    controls = {k: w.windows(v, 4, "uniform") for k, v in p.items()}
    controls[w.START] = np.broadcast_to(np.eye(41)[16], (len(sub), 41))
    if not early:
        controls[OBJECTIVE] = best(expected_saving(pred))
    controls[PERFECT] = best(benefits_by_start["reduction"])
    rewards = {
        k: {metric: dot(prob, z) for metric, z in benefits_by_start.items()}
        for k, prob in controls.items()
    }
    for k in p:
        rewards[k]["timing_crps_h"] = w.score(p[k], truth)
    groups_by_site = cohorts(j, early)
    rows = []
    diffs = []
    screens = []
    peaks = []
    influence = []
    for name, mask in groups_by_site.items():
        for regime, idx in groups.items():
            take = mask & idx
            if not take.any():
                continue
            head = dict(period=period, group=name, sample=regime, **meta(sub, take))
            for rule, metrics in rewards.items():
                values = np.column_stack(list(metrics.values()))
                scores = dict(zip(metrics, summarize(sub, take, values), strict=True))
                rows.append(dict(**head, rule=rule, **scores))
            if name == "acute" and regime in ("all", "high peak", "hot afternoon", "cold morning"):
                archive = pd.read_csv(BASE / "window/pairs.csv")
                ref = archive[
                    (archive.period == period)
                    & (archive.hours == 4)
                    & (archive.tie_rule == "uniform")
                    & (archive["sample"] == regime)
                    & (archive.baseline == FIX)
                ].iloc[0]
                np.testing.assert_allclose(
                    [summarize(sub, take, rewards[k]["capture"])[0] for k in (FIX, C3)],
                    [ref.baseline_pct, ref.issued_pct],
                    atol=1e-6,
                )
            if regime in (
                "all",
                "hot afternoon",
                "high peak",
                "cold day",
                "Oct-Mar",
                "cold morning",
                "Dec-Feb",
                "no step",
                "high no step",
                "hot no step",
            ):
                keys = ["capture", "reduction", "saved_kw", "full", "rebound"]
                baselines = [FIX, ROLL, SEASON, w.RECENT, "calendar"] + (
                    [] if early else [TREE, "nn_weather"] if full else [TREE]
                )
                if name != "acute":
                    baselines = [FIX, SEASON]
                comparisons = [(issue, k) for k in baselines]
                if not early and name == "acute":
                    comparisons += [(OBJECTIVE, issue), (OBJECTIVE, FIX)]
                for model, refname in comparisons:
                    arr = np.column_stack([rewards[model][k] - rewards[refname][k] for k in keys])
                    delta = paired(sub, take, arr)
                    for n, key in enumerate(keys):
                        diffs.append(
                            dict(
                                **head,
                                model=model,
                                reference=refname,
                                metric=key,
                                **delta.iloc[n].to_dict(),
                            )
                        )
                    if refname == FIX and model == issue:
                        for label, wt in [
                            (
                                "prior site import",
                                scale[j] / np.bincount(j[take], minlength=77)[j].clip(min=1),
                            ),
                            ("daily import", x.sum(1)),
                            ("pooled", np.ones(len(j))),
                        ]:
                            for k in ["capture", "reduction", "saved_kw"]:
                                a, b = [
                                    np.average(rewards[m][k][take], weights=wt[take])
                                    for m in (model, refname)
                                ]
                                influence.append(
                                    dict(
                                        **head,
                                        weights=label,
                                        metric=k,
                                        issued=a,
                                        fixed=b,
                                        gain=a - b,
                                    )
                                )
        for pct, floor in [(0.99, 0.15), (0.995, 0.25), (0.999, 0.5)]:
            hit, covered = screen(sub, early, pct, floor)
            for regime in ("all", "high peak", "hot afternoon", "cold day", "above every q95"):
                t = groups[regime] & mask
                if not t.any():
                    continue
                screens.append(
                    dict(
                        period=period,
                        group=name,
                        sample=regime,
                        quantile=pct,
                        floor=floor,
                        **meta(sub, t),
                        flagged=hit[t].sum(),
                        pct_pooled=hit[t].mean() * 100,
                        pct_equal=summarize(sub, t, hit * 100)[0],
                        available_pct=100 * covered[t].mean() / 48,
                        above95=100 * above[t].mean(),
                        above95_if_step=100 * above[t & hit].mean() if (t & hit).any() else np.nan,
                        above95_no_step=100 * above[t & ~hit].mean()
                        if (t & ~hit).any()
                        else np.nan,
                    )
                )
    power = period_peak(sub, x, controls)
    for name, mask in cohorts(np.unique(j), early).items():
        for i, k in enumerate(controls):
            z = power[mask, i]
            peaks.append(
                dict(
                    period=period,
                    group=name,
                    rule=k,
                    n=len(z),
                    mean_kw=z[:, 0].mean(),
                    mean_pct=z[:, 1].mean(),
                    median_pct=np.median(z[:, 1]),
                    zero=np.isclose(z[:, 0], 0, atol=1e-6).sum(),
                )
            )
    return rows, diffs, screens, peaks, influence


if __name__ == "__main__":
    import sys

    full = "--check" not in sys.argv
    for name, first, second in zip(
        ["schedules", "comparisons", "steps", "period_peak", "weights"],
        experiment(False, full),
        experiment(True, full),
        strict=True,
    ):
        write(name if full else "private/" + name, first + second)
