"""Evaluate distributions of peaks and coincidence at fixed rosters of clinical sites.
All data arrays remain in memory. Summary tables contain no site identifiers.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from tomo_lib import margin_draws, sample_crps

HERE = Path(__file__).resolve().parent
N = 64
labels = [
    "peak",
    "peak_time",
    "near_peak_count",
    "ramp",
    "ramp_end_time",
    "gap",
    "relative_gap",
    "contribution_share",
    "step",
    "p90_loss",
    "p90_above",
    "p90_level",
    "peak_bias",
    "contribution_at_peak",
    "near_component",
    "peak_within_hour",
]


def features(total, scale):
    # total in series of complete days, with half hours on the last dimension.
    k = total.argmax(-1)
    peak = total.max(-1)
    ramps = np.abs(np.diff(total, axis=-1))
    return np.stack(
        (
            100 * peak / scale,
            k,
            (total >= 0.9 * peak[..., None]).sum(-1),
            100 * ramps.max(-1) / scale,
            ramps.argmax(-1) + 1,
        ),
        axis=-1,
    )


def calc(x, obs, scale, parts=None):
    # x (dates,members,slots) or (dates,children,members,slots).
    # obs is either an observed parent profile or the child profiles.
    if parts is None:
        parts = x.ndim == 4
    if parts:
        total = x.sum(1)
        actual = obs.sum(1)
    else:
        total = x
        actual = obs
    peak = total.max(-1)
    ref = actual.max(-1)
    g = features(total, scale)
    f = features(actual, scale)
    agg = sample_crps(g.swapaxes(1, 2), f)
    p90 = np.sort(peak, axis=-1)[:, int(np.ceil(0.9 * N)) - 1]
    result = dict(zip(labels[:5], agg.T))
    result["p90_level"] = p90 * 100 / scale
    result["p90_above"] = 100.0 * (ref > p90)
    result["p90_loss"] = np.maximum(0.9 * (ref - p90), 0.1 * (p90 - ref)) * 100 / scale
    result["peak_bias"] = 100 * (peak.mean(-1) - ref) / scale
    result["step"] = sample_crps(total.swapaxes(1, 2), actual).mean(-1) * 100 / scale
    # Probability that a draw places its first peak within an hour of the realised peak.
    result["peak_within_hour"] = 100 * (np.abs(g[:, :, 1] - f[:, None, 1]) <= 2).mean(-1)
    if parts:

        def more(v, parent):
            at = parent.argmax(-1)
            top = parent.max(-1)
            peaks = v.max(-1)
            sumpeak = peaks.sum(1)
            val = np.take_along_axis(v, at[:, None, :, None], axis=-1)[..., 0]
            assert ((sumpeak - top) >= -1.0e-3 * np.maximum(top, 1)).all()
            assert np.all(top > 0)
            return [
                100 * (sumpeak - top) / scale,
                100 * (sumpeak - top) / sumpeak,
                100 * val / top[:, None],
                100 * val / scale,
                100 * (val >= 0.9 * peaks).mean(1),
            ]

        vf = more(x, total)
        va = more(obs[:, :, None], actual[:, None])
        for key, p, o in zip(
            ["gap", "relative_gap", "contribution_share", "contribution_at_peak", "near_component"],
            vf,
            va,
        ):
            z = sample_crps(p, o[..., 0])
            result[key] = z if z.ndim == 1 else z.mean(1)
    return pd.DataFrame(result)


def randomise(a, rng):
    # The first site is an arbitrary anchor. Permuting every site also randomises the anchor.
    ix = rng.random(size=a.shape[:-1]).argsort(axis=2)
    return np.take_along_axis(a, ix[..., None], axis=2)


def repeat(a, obs, scale, rng):
    return sum(calc(randomise(a, rng), obs, scale) for _ in range(8)) / 8


def parent_match(x, ref):
    # Keep whole paths for every site. Minimise squared distance to parent draws by
    # conditional linear assignments. Two passes in opposite order, largest sites first.
    out = x.copy()
    for b in range(len(x)):
        y = out[b]
        resid = ref[b] - y.sum(0)
        order = np.argsort(-y.mean((1, 2)))
        start = np.sum(resid**2)
        for sweep in (order, order[::-1]):
            for h in sweep:
                other = resid + y[h]
                _, col = linear_sum_assignment(-(other @ y[h].T))
                y[h] = y[h, col]
                resid = other - y[h]
        assert np.sum(resid**2) <= start * (1 + 1e-5) + 1e-5
    return out


def metric_frame(d, name, idx):
    return d.assign(method=name, idx=idx)


def control(q, perc, head, al, rng):
    z = margin_draws(q, perc, N)
    ar = rng.normal(size=z.shape)
    for k in range(1, 48):
        ar[:, :, k] = 0.9 * ar[:, :, k - 1] + np.sqrt(0.19) * ar[:, :, k]
    z = np.take_along_axis(z, ar.argsort(1).argsort(1), axis=1)
    end = margin_draws(head, al, N)
    high = z.max(-1)
    low = z.min(-1)
    m = np.take_along_axis(end[:, :, 1], high.argsort(1).argsort(1), axis=1)
    l = np.minimum(m, np.take_along_axis(end[:, :, 2], low.argsort(1).argsort(1), axis=1))
    return l[..., None] + (z - low[..., None]) * (m - l)[..., None] / np.maximum(
        (high - low)[..., None], 1.0e-9
    )


def observation(x, scale):
    tot = x.sum(1)
    v = tot.max(-1)
    p = x.max(-1)
    t = tot.argmax(-1)
    current = np.take_along_axis(x, t[:, None, None], axis=-1)[..., 0]
    assert (v > 0).all()
    return pd.DataFrame(
        dict(
            peak=100 * v / scale,
            gap=100 * (p.sum(-1) - v) / scale,
            relative_gap=100 * (1 - v / p.sum(-1)),
            near_peak_count=(tot >= v[:, None] * 0.9).sum(1),
            near_component=100 * (current >= p * 0.9).mean(1),
            at_peak=100 * (current == p).mean(1),
            dominant_share=100 * current.max(1) / v,
            same_slot=100 * (x.argmax(2) == t[:, None]).all(1),
            first_peak_share=100 * (x.argmax(2) == t[:, None]).mean(1),
        )
    )


def score_levels(frame, info, name):
    x = frame.join(info[["group", "day", "m"]], on="idx")
    cols = [m for m in labels if m in x]
    groups = {"all": np.ones(len(x), bool), "2": x.m == 2, "3-6": x.m.between(3, 6), "7+": x.m >= 7}
    rows = []
    for group, sel in groups.items():
        subs = x[sel]
        s = subs.groupby(["method", "group"])[cols].mean().groupby("method").mean()
        counts = subs.groupby("method").agg(
            cases=("idx", "size"), dates=("day", "nunique"), units=("group", "nunique")
        )
        rows.append(counts.join(s).reset_index().assign(size=group))
    pd.concat(rows, ignore_index=True).to_csv(
        HERE / (name + "_levels.csv"), float_format="%.7f", index=False
    )


def compare(scores, info, pairs, name):
    metrics = [m for m in labels if m in scores]
    matrices = {k: g.set_index("idx")[metrics] for k, g in scores.groupby("method")}
    rows = []
    cache = {}
    for var, base in pairs:
        idx = matrices[var].index.intersection(matrices[base].index).sort_values()
        assert len(idx) > 0
        for size in ["all", "2", "3-6", "7+"]:
            m = info.loc[idx, "m"]
            keep = {"2": m == 2, "3-6": m.between(3, 6), "7+": m >= 7, "all": m > 0}[size]
            subidx = idx[keep]
            if not len(subidx):
                continue
            key = (tuple(subidx),)
            if key not in cache:
                ids = info.loc[subidx, "group"].to_numpy()
                dates = info.loc[subidx, "day"]
                day = ((dates - dates.min()).dt.days // 14).to_numpy()
                trust = info.loc[subidx, "trust"].to_numpy()
                clusters = pd.factorize(trust)[0]
                rng = np.random.default_rng(413)
                d = rng.exponential(size=(3999, day.max() + 1))
                u = rng.exponential(size=(3999, clusters.max() + 1))
                W = np.empty((4000, len(day)))
                for j in np.unique(ids):
                    k = ids == j
                    t = d[:, day[k]]
                    W[1:, k] = u[:, clusters[k][0], None] * t / t.sum(1, keepdims=True)
                    W[0, k] = 1 / k.sum()
                W /= W.sum(1, keepdims=True)
                cache[key] = W
            W = cache[key]
            a, b = matrices[var].loc[subidx], matrices[base].loc[subidx]
            cols = [col for col in metrics if a[col].notna().all() and b[col].notna().all()]
            va = W @ a[cols].to_numpy()
            vb = W @ b[cols].to_numpy()
            group = info.loc[subidx, "group"].to_numpy()
            diff = (a[cols] - b[cols]).groupby(group).mean()
            for h, col in enumerate(cols):
                res = va[:, h] - vb[:, h]
                use_ratio = col not in ["p90_above", "p90_level", "peak_bias", "peak_within_hour"]
                contrast = 100 * res / vb[:, h] if use_ratio else res
                lo, hi = np.percentile(contrast[1:], [2.5, 97.5])
                rows.append(
                    dict(
                        size=size,
                        baseline=base,
                        alternative=var,
                        metric=col,
                        units=len(diff),
                        cases=len(subidx),
                        dates=info.loc[subidx, "day"].nunique(),
                        before=vb[0, h],
                        after=va[0, h],
                        change=contrast[0],
                        lo=lo,
                        hi=hi,
                        change_units="percent" if use_ratio else "points",
                        negative=int((diff[col] < 0).sum()),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(HERE / (name + "_comparisons.csv"), float_format="%.7f", index=False)
    return df


def analyse(env):
    from concurrent.futures import ThreadPoolExecutor

    d = env["cases"]
    trusts = env["trusts"]
    group = env["group"]
    obs = env["obs"]
    scale = env["scale"]
    ss = env["ss"]
    sp = env["sp"]
    ts = env["ts"]
    tp = env["tp"]
    th = env["th"]
    sh = env["sh"]
    tq = env["tq"]
    sq = env["sq"]
    al = env["al"]
    lv = env["levels"]
    if "subset48" not in env:
        # A separate reconstruction with only adjacent pairs and the full day.
        # Keep the random starting draws, weights per answer and iterations identical.
        orig_mask, orig_used = env["masks"], env["used"]
        idx = np.r_[np.arange(47), env["daily"]]
        try:
            assert np.array_equal(orig_used, np.arange(221))
            env["masks"], env["used"] = orig_mask[idx], idx
            _, _, env["subset48"] = env["reconstruct"]("base_c8192_test", d, ss, env["subset"])
            # Match the weight of the half-hourly quantiles relative to all
            # aggregate answers after averaging the objective over time sets.
            _, _, env["weighted48"] = env["reconstruct"](
                "base_c8192_test", d, ss, env["subset"], len(idx) / len(orig_used)
            )
        finally:
            env["masks"], env["used"] = orig_mask, orig_used
    valid = trusts.index.isin(group)
    info = trusts.loc[valid, ["j", "day", "trust"]].rename(columns={"j": "group"}).copy()
    info["m"] = trusts.loc[valid, "members"].str.len()
    design = d[["j", "day"]].rename(columns={"j": "group"}).copy()
    design["trust"] = d.j.map(env["roster"].trust)
    design["m"] = design.trust.map(info.groupby("trust").m.first())
    with np.load(env["V2"] / "panel.npz") as data:
        raw = data["y"].reshape(-1, 48, len(scale)).transpose(0, 2, 1)
        allowed = ~data["clock_change"][::48].astype(bool)
        weekday = pd.DatetimeIndex(data["day"][::48]).weekday.to_numpy()

    def one(jj):
        z = trusts.loc[valid & trusts.j.eq(jj)].sort_values("day")
        ids = z.index.to_numpy()
        mem = z.iloc[0].members
        rng = np.random.default_rng(814 + int(jj))
        sidx = np.stack([group[i] for i in ids])
        sites = d.j.to_numpy()[sidx]
        assert np.all(sites == mem)
        sc = ts[ids[0]]
        pa = tp[ids].astype(float)
        children = sp[sidx].astype(float)
        truth = obs[sidx].astype(float)
        pt = truth.sum(1)
        assert np.isfinite(truth).all()
        assert np.isfinite(children).all() and np.isfinite(pa).all()
        fr = []
        sr = []

        def add(m, x, i=ids):
            fr.append(metric_frame(x, m, i))

        extra = observation(truth, sc)
        a = sh[sidx, 1].astype(float)
        b = th[ids, 1].astype(float)

        def fail(tol, slice):
            return (
                (a[:, :, slice] - tol * scale[mem][None, :, None]) > (b[:, None, slice] + tol * sc)
            ).any((1, 2))

        extra["inc"] = 100.0 * fail(0, slice(None))
        extra["inc_1"] = 100.0 * fail(0.01, slice(None))
        extra["inc_mid_1"] = 100.0 * fail(0.01, (al >= 0.1) & (al <= 0.9))
        extra["idx"] = ids

        def sscore(name, v, positions=sidx):
            flat = positions.ravel()
            by_site = v.reshape(-1, N, 48)
            order = pd.Series(d.j.to_numpy()[flat])
            vs = []
            for j in np.unique(order):
                sy = (order == j).to_numpy()
                rows = flat[sy]
                vs.append(
                    metric_frame(calc(by_site[sy], obs[rows].astype(float), scale[j]), name, rows)
                )
            sr.append(pd.concat(vs))

        direct = margin_draws(th[ids], al, N)[:, :, 1] / sc * 100
        add("direct_peak", pd.DataFrame({"peak": sample_crps(direct, pt.max(1) / sc * 100)}))
        add("direct_paths", calc(pa, pt, sc))
        ends = control(tq[ids], lv, th[ids], al, rng)
        add("extrema", calc(ends, pt, sc))
        sscore("site_paths", children)
        direct_s = margin_draws(sh[sidx.ravel()], al, N)[:, :, 1] * 100 / ss[sidx.ravel(), None]
        sr.append(
            metric_frame(
                pd.DataFrame(
                    dict(
                        peak=sample_crps(
                            direct_s, obs[sidx.ravel()].max(1) * 100 / ss[sidx.ravel()]
                        )
                    )
                ),
                "direct_peak",
                sidx.ravel(),
            )
        )
        siteends = control(sq[sidx.ravel()], lv, sh[sidx.ravel()], al, rng).reshape(children.shape)
        sscore("extrema", siteends)
        # Average over the same eight random permutations in each model comparison.
        per_seed = rng.bit_generator.state

        def replay(x):
            st = np.random.default_rng(413)
            st.bit_generator.state = per_seed
            return repeat(x, truth, sc, st)

        add("sum_extrema", replay(siteends))
        short = env["subset48"][sidx].astype(float)
        add("sum_short", replay(short))
        sscore("short", short)
        weighted = env["weighted48"][sidx].astype(float)
        add("sum_weighted", replay(weighted))
        sscore("weighted", weighted)
        marginals = margin_draws(sq[sidx.ravel()], lv, N).reshape(children.shape)
        exact = np.take_along_axis(marginals, children.argsort(2).argsort(2), axis=2)
        add("sum_reordered", replay(exact))
        sscore("reordered", exact)
        add("sum_random", repeat(children, truth, sc, rng))
        # Perfect positive dependence of daily peak magnitudes only, with each profile intact.
        ranked = np.take_along_axis(children, children.max(-1).argsort(2)[..., None], axis=2)
        add("sum_aligned_peak", calc(ranked, truth, sc))
        matched = parent_match(randomise(children, rng), pa)
        assert np.array_equal(np.sort(matched.max(-1), 2), np.sort(children.max(-1), 2))
        add("sum_matched", calc(matched, truth, sc))
        # A parent forecast can impose its exact trajectory through the predicted site shares.
        total = matched.sum(1)
        shares = np.divide(
            matched, total[:, None], out=np.zeros_like(matched), where=total[:, None] > 0
        )
        shares += (total[:, None] == 0) / len(mem)
        fixed = pa[:, None] * shares
        np.testing.assert_allclose(fixed.sum(1), pa, atol=1.0e-6)
        add("parent_allocated", calc(fixed, truth, sc))
        sscore("allocated", fixed)

        # Control with previously observed profiles. Use intact and independently
        # permuted versions of exactly the same 64 days at every component.
        complete = allowed & np.isfinite(raw[:, mem, :]).all((1, 2))
        eidx = np.flatnonzero(complete)
        assert (z["last"].to_numpy() == z["first"].to_numpy() - 16).all()
        available = np.searchsorted(eidx * 48 + 47, z["last"].to_numpy(), side="right")
        assert available.min() >= 64
        donors = eidx[available[:, None] + np.arange(-64, 0)]
        assert np.all(donors * 48 + 47 <= z["last"].to_numpy()[:, None])
        hist = raw[donors][:, :, mem, :].transpose(0, 2, 1, 3).astype(float)
        add("days_shared", calc(hist, truth, sc))
        # The same weekday of the week, with up to 64 past observations.
        # Use the most recent 64 complete days of the same weekday when available.
        selected = []
        same = []
        for r, (k, cut) in enumerate(zip(z["first"].to_numpy() // 48, available)):
            available_wd = eidx[:cut]
            these = available_wd[weekday[available_wd] == weekday[k]]
            if len(these) >= 64:
                selected.append(r)
                same.append(these[-64:])
        if same:
            hd = raw[np.stack(same)][:, :, mem, :].transpose(0, 2, 1, 3).astype(float)
            add("days_weekday", calc(hd, truth[selected], sc), ids[selected])
        add("days_random", repeat(hist, truth, sc, rng))
        wd = weekday[donors]
        wdperm = 0
        for rep in range(8):
            ix = (wd[:, None, :] + rng.random(hist.shape[:-1])).argsort(axis=2)
            v = np.take_along_axis(hist, ix[..., None], axis=2)
            assert np.all(
                np.take_along_axis(wd[:, None, :], ix, axis=2) == np.sort(wd, axis=1)[:, None]
            )
            wdperm = wdperm + calc(v, truth, sc) / 8
        add("days_random_weekday", wdperm)
        # Ranks of earlier forecast errors on jointly observed and eligible days.
        e = z["first"].to_numpy() + 47
        counts = e.searchsorted(z["last"].to_numpy(), side="right")
        select = counts >= 64
        dd = counts[select, None] + np.arange(-64, 0)
        assert (e[dd] <= z["last"].to_numpy()[select, None]).all()
        pos = sidx[select]
        srefs = sidx[dd].transpose(0, 2, 1)
        allrefs = np.unique(srefs)
        u = np.zeros(sq.shape[:2], dtype="f")
        for r in allrefs:
            for t in range(48):
                u[r, t] = np.interp(obs[r, t], sq[r, t], lv)
        rank = (u[srefs] + rng.random((*srefs.shape, 48)) * 1.0e-6).argsort(2).argsort(2)
        marg = margin_draws(sq[pos.ravel()], lv, N).reshape((*pos.shape, N, 48))
        base = np.take_along_axis(marg, rank, axis=2)
        aff = truth[select]
        add("errors_shared", calc(base, aff, sc), ids[select])
        add("errors_random", repeat(base, aff, sc, rng), ids[select])
        sscore("errors", base, pos)
        # Retain exactly the history-based sequence and pairing. Impose only each
        # site's direct daily high and low with a linear change within each path.
        aims = margin_draws(sh[pos.ravel()], al, N).reshape(*pos.shape, N, 3)

        def adjust(key, me):
            return np.take_along_axis(aims[:, :, :, key], me.argsort(2).argsort(2), axis=2)

        mx = base.max(-1)
        mn = base.min(-1)
        high = adjust(1, mx)
        low = np.minimum(high, adjust(2, mn))
        rescaled = (
            low[:, :, :, None]
            + (base - mn[:, :, :, None])
            * ((high - low) / np.maximum(mx - mn, 1.0e-9))[:, :, :, None]
        )
        add("errors_extrema", calc(rescaled, aff, sc), ids[select])
        sscore("errors_extrema", rescaled, pos)
        # Hold the reconstructed site trajectories fixed, pair by the rank of the
        # earlier forecast error in daily energy using the same joint donor days.
        old = sidx[dd].transpose(0, 2, 1)
        past = obs[old].sum(-1) - sh[old, 0, 12]
        want = past.argsort(2).argsort(2)
        curr = children[select]
        perm = np.take_along_axis(curr.sum(3).argsort(2), want, axis=2)
        shuffled = np.take_along_axis(curr, perm[..., None], axis=2)
        add("sum_history", calc(shuffled, aff, sc), ids[select])
        print("Completed trust with", len(mem), "sites and", len(ids), "days", flush=True)
        return pd.concat(fr), pd.concat(sr), extra

    with ThreadPoolExecutor(5) as pool:
        out = list(pool.map(one, sorted(info.group.unique())))
    F, S, O = [pd.concat(t, ignore_index=True) for t in zip(*out)]
    assert not F.duplicated(["idx", "method"]).any() and not S.duplicated(["idx", "method"]).any()
    # Check that the parent-based allocation reproduces every aggregate score.
    cols = labels[:5]
    x = F[F.method == "parent_allocated"].set_index("idx")[cols].sort_index().to_numpy()
    y = F[F.method == "direct_paths"].set_index("idx")[cols].sort_index().to_numpy()
    print("Maximum score difference after exact allocation", np.abs(x - y).max(0), flush=True)
    score_levels(F, info, "trust")
    score_levels(S, design, "site")
    B = O.set_index("idx").join(info)
    num = O.columns.drop("idx")
    desc = []
    for label, seg in [
        ("all", B),
        ("2", B[B.m == 2]),
        ("3-6", B[B.m.between(3, 6)]),
        ("7+", B[B.m >= 7]),
    ]:
        by = seg.groupby("group")[list(num)].mean()
        h = by.mean().to_dict()
        h.update(
            size=label,
            trusts=len(by),
            cases=len(seg),
            sites=seg.groupby("group").m.first().sum(),
            dates=seg.day.nunique(),
            violations=int(round(seg.inc.sum() / 100)),
            violations1=int(round(seg.inc_1.sum() / 100)),
            violations1_mid=int(round(seg.inc_mid_1.sum() / 100)),
        )
        desc.append(h)
    pd.DataFrame(desc).to_csv(HERE / "description.csv", index=False, float_format="%.6f")
    print(pd.DataFrame(desc).round(3).to_string(index=False), flush=True)
    # Site score accuracy against the previous study on matched origins.
    archived = (
        pd.read_parquet(env["EX"] / "scores_variants_base_c8192_test_full.parquet")
        .query("method=='recon'")
        .set_index("case")
    )
    new = S.query("method=='site_paths'").set_index("idx")
    ids = new.index.intersection(archived.index)
    print("Matched to existing site scores", len(ids), flush=True)
    for k, j, mult in [
        ("peak", "peak", 100),
        ("step", "step_crps", 100),
        ("ramp", "ramp", 100),
        ("peak_time", "tpeak", 1),
        ("near_peak_count", "broad", 1),
    ]:
        print(
            k, np.round([new.loc[ids, k].mean(), mult * archived.loc[ids, j].mean()], 4), flush=True
        )
    cp = compare(
        F,
        info,
        [
            ("days_shared", "days_random"),
            ("days_shared", "days_random_weekday"),
            ("sum_random", "sum_extrema"),
            ("sum_random", "sum_short"),
            ("sum_random", "sum_weighted"),
            ("sum_random", "sum_reordered"),
            ("sum_aligned_peak", "days_shared"),
            ("sum_aligned_peak", "days_weekday"),
            ("sum_random", "days_shared"),
            ("sum_random", "days_weekday"),
            ("sum_random", "errors_extrema"),
            ("sum_random", "direct_peak"),
            ("sum_random", "errors_random"),
            ("errors_shared", "errors_random"),
            ("sum_matched", "sum_random"),
            ("sum_aligned_peak", "sum_random"),
            ("sum_history", "sum_random"),
            ("parent_allocated", "sum_matched"),
            ("parent_allocated", "sum_random"),
            ("sum_random", "errors_shared"),
            ("sum_matched", "errors_shared"),
            ("sum_matched", "direct_peak"),
            ("direct_paths", "direct_peak"),
            ("direct_paths", "extrema"),
            ("direct_paths", "sum_random"),
            ("direct_paths", "errors_shared"),
        ],
        "trust",
    )
    compare(
        S,
        design,
        [
            ("site_paths", "direct_peak"),
            ("site_paths", "extrema"),
            ("site_paths", "errors"),
            ("allocated", "site_paths"),
            ("site_paths", "errors_extrema"),
            ("site_paths", "short"),
            ("site_paths", "weighted"),
            ("site_paths", "reordered"),
        ],
        "site",
    )
    print(
        cp[cp["size"].eq("all") & cp.metric.isin(["peak", "relative_gap", "contribution_share"])][
            ["baseline", "alternative", "metric", "change", "lo", "hi"]
        ]
        .round(3)
        .to_string(index=False)
    )
