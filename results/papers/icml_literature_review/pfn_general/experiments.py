"""Evaluate the frozen networks with matched archived and fresh public forecasts."""

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
from combination import fit, pieces
from nonlinear_ref import paired, project, reconcile
from path_model import HERE, features, load
from streams import Q13, arrange, hospital, public, quantiles


def crps(x, y):
    # B x H x P draws, B x P truth
    n = x.shape[1]
    weight = (2 * np.arange(n) + 1 - n) / n**2
    return np.abs(x - y[:, None]).mean(1) - np.einsum("bn...,n->b...", np.sort(x, axis=1), weight)


def primary(x):
    return np.concatenate([x, x.mean(-1, keepdims=True), x.max(-1, keepdims=True)], -1)


def extra(x):
    m = x.shape[-1]
    a = max(1, m // 5)
    b = m - max(0, m // 7)
    sub = x[..., a:b]
    high = x.max(-1)
    low = x.min(-1)
    return np.stack(
        [
            sub.max(-1),
            sub.mean(-1),
            np.abs(np.diff(x, axis=-1)).max(-1),
            (x[..., 1:] + x[..., :-1]).max(-1) * 0.5,
            x.argmax(-1).astype(float),
            (x >= (0.9 * high + 0.1 * low)[..., None]).sum(-1),
        ],
        -1,
    )


def weights(m):
    return np.r_[np.ones(m) / m, 1, 1] / 3


def affine(z, m, r):
    # Keep path ordering and impose the two direct full-period forecasts as far as feasible.
    x = z[:, :, :m]
    mean = z[:, :, m] / m
    high = np.maximum(z[:, :, m + r], mean)
    xc = x - x.mean(-1, keepdims=True)
    gap = xc.max(-1)
    out = (
        mean[:, :, None]
        + xc * np.divide(high - mean, gap, out=np.zeros_like(gap), where=gap > 1.0e-10)[:, :, None]
    )
    return out


@torch.inference_mode()
def run(z, M, available, nets, detail):
    r, m = M.shape
    x = z[:, :, :m]
    origin = x.mean((1, 2), keepdims=True)
    strength = np.maximum(x.std((1, 2), keepdims=True), 1.0e-5)
    kind = np.r_[np.ones(m), M.sum(1), np.ones(r)]
    a = torch.from_numpy(((z - origin * kind) / strength).astype("f"))
    state = features(a, torch.Tensor(M), torch.from_numpy(available))
    cand = state[3].numpy().astype(float) * strength[..., None]
    pred = [model(state).numpy().astype(float) * strength + origin for model in nets]
    both = np.mean(pred, axis=0)
    out = {
        "Bottom up": x,
        "Sums WLS": x + cand[:, :, :, 0],
        "Ridge": x + cand[:, :, :, 1],
        "Ridge light": x + cand[:, :, :, 2],
        "Projection": project(z, M, available),
        "UKF": reconcile(z, M, available),
        "Paired": paired(z, M, available),
        "Learned": both,
    }
    if available[m] and available[m + r]:
        out["Full day"] = affine(z, m, r)
    if detail:
        out.update({f"Seed {i + 1}": v for i, v in enumerate(pred)})
        out["Half ridge"] = x + 0.5 * cand[:, :, :, 1]
        out["Half learned"] = 0.5 * (x + both)
    return out


def bootstrap(unit, group, dates, rng):
    # Multiplier intervals on whole families and common two-week blocks,
    # with equal weight per task or site before the multipliers are applied.
    codes = pd.factorize(unit)[0]
    sub = np.unique(codes)
    gid = pd.factorize(group)[0]
    w = rng.exponential(size=(1999, gid.max() + 1))
    by_day = rng.exponential(size=(1999, dates.max() + 1))
    out = np.zeros((len(w), len(unit)))
    for u in sub:
        ix = codes == u
        t = by_day[:, dates[ix]]
        out[:, ix] = w[:, gid[ix][0], None] * t / t.sum(1, keepdims=True)
    return out / out.sum(1, keepdims=True)


def evaluate(g, nets, n, variant, with_joint=False):
    m = g["y"].shape[1]
    M = g["M"]
    r = len(M)
    p = m + 2
    assert (M[0] == 1).all()
    # Additional interval used for scoring is absent from every input mask.
    held = np.zeros(m)
    held[max(1, m // 5) : m - max(0, m // 7)] = 1
    assert not (M == held).all(1).any()
    y = g["y"]
    src = g["source"]
    z = arrange(g["q"], g["pit"], n)
    avail = np.ones(m + 2 * r, bool)
    if variant == "Missing":
        avail[m:] = np.arange(2 * r) % 2 == 1
    if variant == "Sums only":
        avail[m + r :] = False
    if variant == "Peaks only":
        avail[m : m + r] = False
    if variant == "Held out":
        avail[m] = False
        avail[m + r] = False
    if variant == "Weather":
        q = quantiles(g["mixed"], n, Q13)
        u = g["w_pit"][:, -n:] + np.random.default_rng(413).uniform(-1e-8, 1.0e-8, size=q.shape)
        z[:, :, :m] = np.take_along_axis(q, u.argsort(1).argsort(1), axis=1)
    if variant == "Unpaired":
        ix = np.random.default_rng(880).random(size=z[:, :, m:].shape).argsort(1)
        z[:, :, m:] = np.take_along_axis(z[:, :, m:], ix, axis=1)
    detail = n == 8 and variant == "Full"
    out = run(z, M, avail, nets, detail)
    if variant == "Full":
        base = np.sort(z[:, :, :m], axis=1)
        for key in ["Learned", "Full day", "Projection"]:
            order = out[key].argsort(1, kind="stable").argsort(1)
            out[key + " ranks"] = np.take_along_axis(base, order, axis=1)
    # Both temporal-only benchmarks are available independently of aggregate heads.
    if detail:
        out["Recent days"] = g["recent"][:, -n:]
    sel = slice(None)
    if with_joint:
        sel = g["subset"]
        y = y[sel]
        z = z[sel]
        out = {k: v[sel] for k, v in out.items()}
        paths = g["path"]
        out["PathFM full"] = paths
        # The stratification of PathFM uses the native count. Sample a reproducible subset.
        selp = np.random.default_rng(891).choice(paths.shape[1], size=n, replace=False)
        out["PathFM"] = paths[:, selp]
        out["PathFM ranks"] = np.take_along_axis(
            np.sort(z[:, :, :m], axis=1), out["PathFM"].argsort(1).argsort(1), axis=1
        )
    if src == "SENSE":
        out = {k: v.clip(min=0) for k, v in out.items()}
    xy = {k: primary(v) for k, v in out.items()}
    truth = primary(y)
    unseen = extra(y)
    if avail[m] and avail[m + r]:
        xy["Direct"] = np.concatenate(
            [z[:, :, :m], z[:, :, m : m + 1] / m, z[:, :, m + r : m + r + 1]], -1
        )
        if variant == "Full":
            qq = quantiles(g["q"][sel], 64)
            xy["Direct 64"] = np.concatenate(
                [qq[:, :, :m], qq[:, :, m : m + 1] / m, qq[:, :, m + r : m + r + 1]], -1
            )
    dates = g["dates"][sel]
    metrics = {}
    for k, v in xy.items():
        assert np.isfinite(v).all()
        score = crps(v, truth)
        a = score @ weights(m)
        metrics[k] = {
            "combined": a,
            "step": score[:, :m].mean(-1),
            "sum": score[:, m],
            "peak": score[:, m + 1],
        }
        if k in out:
            assert np.allclose(v[:, :, :m].sum(-1) / m, v[:, :, m]) and np.all(
                v[:, :, :m].max(-1) == v[:, :, m + 1]
            )
            more = crps(extra(out[k]), unseen)
            metrics[k].update(
                dict(
                    zip(
                        [
                            "unseen_max",
                            "unseen_mean",
                            "ramp",
                            "two_period_peak",
                            "peak_time",
                            "near_peak",
                        ],
                        more.T,
                    )
                )
            )
    # Aggregate historical information for score fitting; no evaluation labels in the live comparison.
    pools = {}
    if detail and not with_joint:
        names = [
            "Bottom up",
            "Sums WLS",
            "Ridge",
            "Ridge light",
            "Paired",
            "Projection",
            "UKF",
            "Full day",
            "Direct",
        ]
        for target in ["combined", "peak"]:
            w = weights(m) if target == "combined" else np.eye(1, p, p - 1).ravel()
            active = w > 0
            stack = np.stack([xy[k][:, :, active] for k in names], axis=1)
            L, Q = pieces(stack, truth[:, active], w[active])
            exp = L + Q.diagonal(axis1=1, axis2=2)
            np.testing.assert_allclose(
                exp, np.stack([metrics[k][target] for k in names], axis=1), atol=2.0e-8, rtol=1.0e-6
            )
            pools[target] = (L, Q, names)
    return dict(name=g["name"], group=g["group"], dates=dates, metrics=metrics, pools=pools)


def pool_scores(lst, source):
    rows = []
    for target in ["combined", "peak"]:
        for kind in ["paths", "including_direct"]:
            ids = slice(None, -1 if kind == "paths" else None)
            coeff = []
            for g in lst:
                l, q, _ = g["pools"][target]
                coeff.append((l[:, ids], q[:, ids, ids]))
            meanL = np.stack([l.mean(0) for l, q in coeff])
            meanQ = np.stack([q.mean(0) for l, q in coeff])
            for i, g in enumerate(lst):
                L, Q = coeff[i]

                def solve(l, q):
                    return fit(l, q)

                def score(w):
                    return L @ w + np.einsum("bij,i,j->b", Q, w, w)

                w = solve(meanL[i], meanQ[i])
                best = score(w)
                assert best.mean() <= np.min(meanL[i] + meanQ[i].diagonal()) + 1.0e-6
                row = dict(
                    hindsight=best,
                    uniform=score(np.ones_like(w) / len(w)),
                    fixed=(L + Q.diagonal(axis1=1, axis2=2))[
                        :, np.argmin(meanL[i] + meanQ[i].diagonal())
                    ],
                )
                if source == "SENSE":
                    # Use only outcomes available at the time of each forecast.
                    # Refit per fortnight on at most the last 84 eligible dates.
                    val = np.full(len(L), np.nan)
                    for block in np.unique(g["dates"] // 14):
                        ix = np.flatnonzero(g["dates"] // 14 == block)
                        past = np.flatnonzero(g["dates"] <= block * 14 - 2)[-84:]
                        if len(past) < 28:
                            continue
                        w0 = solve(L[past].mean(0), Q[past].mean(0))
                        val[ix] = score(w0)[ix]
                    row["rolling"] = val
                # All rows with finite scores use exactly matched dates.
                for name, val in row.items():
                    keep = np.isfinite(val)
                    if not keep.any():
                        continue
                    record = dict(
                        source=source, metric=target, method=name, choices=kind, n=int(keep.sum())
                    )
                    record["score"] = val[keep].mean()
                    for k in [
                        "Bottom up",
                        "Ridge",
                        "Full day",
                        "Learned",
                        "Direct",
                        "Direct 64",
                        "Projection",
                        "Paired",
                    ]:
                        record[k] = g["metrics"][k][target][keep].mean()
                    rows.append(record)
    dd = pd.DataFrame(rows)
    data = []
    for keys, seg in dd.groupby(["source", "metric", "choices", "method"]):
        row = dict(zip(["source", "metric", "choices", "method"], keys))
        row.update(cases=int(seg.n.sum()), units=len(seg))
        for k in dd.columns[6:]:
            row[k] = 100 * (1 - np.exp(np.log(seg.score / seg[k]).mean()))
        data.append(row)
    pd.DataFrame(data).to_csv(HERE / (source + "_pools.csv"), index=False, float_format="%.7f")


def tabulate(lst, src, n, variant, matched):
    rows = []
    groups = pd.factorize(np.array([g["group"] for g in lst]))[0]
    for metric in lst[0]["metrics"]["Bottom up"]:
        names = [k for k, val in lst[0]["metrics"].items() if metric in val]
        unit = np.stack([[g["metrics"][k][metric].mean() for k in names] for g in lst])
        assert np.isfinite(unit).all() and (unit >= -1.0e-8).all()

        def viable(k):
            return k not in [
                "Learned",
                "Half learned",
                "Recent days",
                "Direct",
                "Direct 64",
            ] and not k.startswith("Seed")

        # Dimensionless reference: log score ratios to bottom up per task.
        # Regularise exact zero scores on tied timing/count outcomes symmetrically.
        keep = unit[:, names.index("Bottom up")] > 1.0e-12
        if not keep.any():
            continue
        rows_present = np.maximum(unit[keep], 1.0e-12)
        avg = np.log(rows_present).mean(0)
        fixed = min([k for k in names if viable(k)], key=lambda k: avg[names.index(k)])
        neural = names.index("Learned")
        prior_loss = avg[neural]
        best_neural = rows_present[:, neural]
        if (
            n == 8
            and variant == "Full"
            and metric
            in ["combined", "peak", "ramp", "unseen_max", "unseen_mean", "two_period_peak"]
        ):
            # Paired common calendar blocks across all sites and weights by trust.
            rng = np.random.default_rng(991)
            idx = np.flatnonzero(keep)
            u = rng.exponential(size=(1999, groups.max() + 1))[:, groups[idx]]
            u /= u.sum(1, keepdims=True)
            a = np.zeros((len(u), len(names)))
            if src == "SENSE":
                day = rng.exponential(size=(len(u), 25))
                for j, i in enumerate(idx):
                    g = lst[i]
                    block = g["dates"] // 14
                    sums = np.stack(
                        [
                            np.bincount(block, weights=g["metrics"][k][metric], minlength=25)
                            for k in names
                        ],
                        1,
                    )
                    a += np.log((day @ sums).clip(min=1.0e-13)) * u[:, j, None]
            else:
                a = u @ np.log(rows_present)
            ci = np.percentile(100 * (1 - np.exp(a[:, neural, None] - a)), [2.5, 97.5], axis=0)
        else:
            ci = np.full((2, len(names)), np.nan)
        for i, k in enumerate(names):
            rows.append(
                dict(
                    source=src,
                    history=n,
                    variant=variant,
                    matched=matched,
                    metric=metric,
                    method=k,
                    units=len(rows_present),
                    cases=sum(len(g["dates"]) for g, t in zip(lst, keep) if t),
                    best_path_rule=fixed,
                    relative_to_BU=100 * np.exp(avg[i] - avg[names.index("Bottom up")]),
                    gain=100 * (1 - np.exp(prior_loss - avg[i])),
                    lo=ci[0, i],
                    hi=ci[1, i],
                    wins=int((best_neural < rows_present[:, i]).sum()),
                )
            )
    if src == "Public" and variant == "Full" and not matched:
        raw = [
            dict(
                task=g["name"],
                family=g["group"],
                cases=len(g["dates"]),
                history=n,
                method=k,
                **{m: a.mean() for m, a in v.items()},
            )
            for g in lst
            for k, v in g["metrics"].items()
        ]
        pd.DataFrame(raw).to_csv(HERE / f"public_{n}.csv", index=False, float_format="%.10g")
    return pd.DataFrame(rows)


def process(source, stream, nets):
    data = list(stream())
    configs = [
        ("Full", 8, False),
        ("Full", 16, True),
        ("Full", 4, False),
        ("Full", 16, False),
        ("Sums only", 8, False),
        ("Peaks only", 8, False),
        ("Missing", 8, False),
        ("Held out", 8, False),
        ("Unpaired", 8, False),
    ]
    if source == "SENSE":
        configs.extend([("Weather", 8, False), ("Full", 28, True), ("Full", 28, False)])
    if os.environ.get("MATCHED_ONLY") == "1":
        configs = [c for c in configs if c[2]]
    start = time.monotonic()
    out = []
    with ThreadPoolExecutor(max_workers=int(os.environ.get("PFN_THREADS", "5"))) as pool:
        for var, n, match in configs:
            items = list(pool.map(lambda d: evaluate(d, nets, n, var, match), data))
            tab = tabulate(items, source, n, var, match)
            if var == "Full" and n == 8:
                pool_scores(items, source)
            out.append(tab)
            if var == "Full" and n == 8:
                print(
                    tab[tab.metric.eq("combined")][["method", "relative_to_BU", "gain", "lo", "hi"]]
                    .round(3)
                    .to_string(index=False),
                    flush=True,
                )
            print(source, var, n, match, round(time.monotonic() - start, 1), flush=True)
            fn = HERE / (source + "_results.csv")
            if os.environ.get("MATCHED_ONLY") == "1":
                orig = pd.read_csv(fn)
                out = [orig[~(orig.matched & (orig.history == n) & (orig.variant == var))], tab]
            pd.concat(out, ignore_index=True).to_csv(fn, index=False, float_format="%.7f")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    nets = load()
    for name, stream in [("SENSE", hospital), ("Public", public)]:
        if len(sys.argv) == 1 or name in sys.argv[1:]:
            process(name, stream, nets)
