"""Paired evaluations. Each entry is one forecast case. Summaries exported without identifiers."""

import sys

import numpy as np
import pandas as pd
import torch
from data import LOCAL, OUT, load
from fit import model_file, predict
from peak_spans import STEP, B, H, T, gap, recover

K = (T // 12, T // 6, T // 4)
FOUR = K[1]
SEEDS = (413, 103, 1709)


def wins(a, r):
    mask = np.isclose(a, a.max(1, keepdims=True), rtol=0, atol=1.0e-12)
    return (mask * r).sum(1) / mask.sum(1)


def band(z):
    return np.clip(z[:, None, :] / STEP - np.arange(4)[None, :, None], 0, 1)


def span_cdf(p):
    return p[:, :, :-1].reshape(-1, B, H, T).sum(3).cumsum(2)


def from_span(p, k):
    return np.diff(recover(p, k) * np.arange(1, B + 1)[None, :, None], axis=1, prepend=0)


def path_summary(paths):
    # For a given distance from the maximum the shortest cover fits in k slots
    # iff the largest feasible k-slot reduction reaches that distance.
    duration = []
    by_k = {}
    for k in range(1, H + 1):
        g = gap(paths, k)
        z = g.max(2)
        duration.append(band(z).mean(2))
        if k in K:
            by_k[k] = np.stack([np.clip(g / STEP - i, 0, 1).mean(1) for i in range(B)], axis=1)
    return np.stack(duration, 2), by_k


def history(domain, refresh=False):
    if not refresh and (LOCAL / domain / "ranks.npz").exists():
        return
    for name in ["daily", "alt"]:
        paths = load(domain, "test", name)
        arr = []
        for i in range(0, len(paths), 256):
            f, b = path_summary(paths[i : i + 256])
            arr.append(dict(dur=f, **{"s" + str(k): b[k] for k in K}))
        np.savez(
            LOCAL / domain / ("ranks.npz" if name == "daily" else "other.npz"),
            **{key: np.concatenate([a[key] for a in arr]) for key in arr[0]},
        )
    print("history complete", domain, flush=True)


def summarize(meta, results):
    ids, j = np.unique(meta.j.to_numpy(), return_inverse=True)
    b = pd.factorize(meta.b, sort=True)[0]
    clusters = meta.groupby("j").cluster.first().reindex(ids).to_numpy()
    c = pd.factorize(clusters)[0]
    idx = b * len(ids) + j

    def table(v):
        return np.bincount(
            idx, weights=np.asarray(v, dtype=float), minlength=(b.max() + 1) * len(ids)
        ).reshape(-1, len(ids))

    n = table(np.ones(len(j)))
    w = np.random.default_rng(413).exponential(size=(3999, len(n)))
    wt = np.random.default_rng(1324).exponential(size=(len(w), c.max() + 1))[:, c]
    weights = (wt / wt.sum(1, keepdims=True)) / (w @ n)
    rows = []
    for name, scores in results.items():
        for metric, vals in scores.items():
            assert np.isfinite(vals).all(), (name, metric)
            for ref in [
                "history",
                "hist_mix",
                "nested",
                "nested_mix",
                "value_mix",
                "length_mix",
                "survival_mix",
                "separate_mix",
                "hindsight",
            ]:
                if ref not in results or metric not in results[ref]:
                    continue
                a = table(vals)
                z = table(vals - results[ref][metric])
                delta = z.sum(0) / n.sum(0)
                interval = np.quantile(((w @ z) * weights).sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        method=name,
                        metric=metric,
                        ref=ref,
                        mean=(a.sum(0) / n.sum(0)).mean(),
                        diff=delta.mean(),
                        low=interval[0],
                        high=interval[1],
                        smaller=(delta < 0).sum(),
                        larger=(delta > 0).sum(),
                        series=len(ids),
                        days=meta.day.nunique(),
                        N=len(j),
                        clusters=len(set(c)),
                        blocks=len(n),
                    )
                )
    return pd.DataFrame(rows)


def policy(values, true):
    a = 0
    out = {}
    for k in K:
        for i in [0, 1, 3]:
            reward = wins(values[k][:, i], true[k][:, i])
            a = a + reward / 9
            if k == FOUR and i == 1:
                out["four"] = 100 * reward
    out["nine"] = 100 * a
    return out


def integral(p):
    return {k: x.cumsum(1) / np.arange(1, 5)[None, :, None] for k, x in p.items()}


def mix(p, q):
    return {k: 0.5 * (p[k] + q[k]) for k in K}


def evaluate(
    domain,
    source=None,
    frac=100,
    seeds=SEEDS,
    methods=("nested", "value", "length", "separate", "survival"),
):
    if source is None:
        source = domain
    tag = domain + "_" + source + "_" + str(frac) + "_" + "-".join(map(str, seeds))
    print(tag, flush=True)
    hist = np.load(LOCAL / domain / "ranks.npz")
    other = np.load(LOCAL / domain / "other.npz")
    xt = load(domain, "test", "x")
    meta = pd.read_csv(LOCAL / domain / "test" / "index.csv")
    raw = load(domain, "test", "y")
    labels = load(domain, "test", "label")
    tdur = span_cdf(labels)
    tval = {
        k: np.minimum(gap(raw, k)[:, None, :] / (STEP * np.arange(1, 5)[None, :, None]), 1)
        for k in K
    }
    ts = band(gap(raw, FOUR))

    def duration(f):
        cf = (24 / T) * (f * f - 2 * f * tdur + tdur).sum(2)
        return {"duration": cf.mean(1), "near": cf[:, 0]}

    def gap_loss(s):
        return 100 * STEP * (s * s - 2 * s * ts + ts).sum(1).mean(1)

    def assess(f, p, coherent=True):
        metrics = policy(integral(p), tval)
        if f is not None:
            metrics.update(duration(f))
        if coherent:
            assert np.max(np.diff(p[FOUR], axis=1)) < 2.0e-5
            metrics["gap"] = gap_loss(p[FOUR])
        # Scores of band event probabilities regardless of consistency across bands
        metrics["integrated"] = gap_loss(p[FOUR])
        metrics["violations"] = 100 * (np.diff(p[FOUR], axis=1) > 0.01).mean((1, 2))
        return metrics

    hp = {k: hist["s" + str(k)] for k in K}
    lp = {k: other["s" + str(k)] for k in K}
    hd = hist["dur"]
    ld = other["dur"]
    assert np.allclose(tval[FOUR], recover(labels, FOUR), atol=2.0e-6)
    histval = integral(hp)
    r = {
        "history": assess(hd, hp),
        "alt": assess(ld, lp),
        "hist_mix": assess((hd + ld) / 2, mix(hp, lp)),
        "hindsight": policy(tval, tval),
    }
    seedrows = []
    for name in methods:
        scores = []
        for seed in seeds:
            file = model_file(source, name, seed, frac)
            if not file.exists():
                if frac != 100 and name == "survival":
                    continue
                raise FileNotFoundError(file)
            pp = predict(source, name, seed, frac, xt)
            if name == "length":
                f = pp[:, :, :-1].cumsum(2)
                one = duration(f)
                duo = duration((f + hd) / 2)
            elif name == "value":
                values = {k: pp.reshape(-1, B, H, T)[:, :, k - 1, : T - k + 1] for k in K}
                one = policy(values, tval)
                duo = policy(mix(values, histval), tval)
            else:
                if name == "survival":
                    # Sort across bands to get a monotone forecast per window.
                    p = {
                        k: np.sort(pp.reshape(-1, B, H, T)[:, :, k - 1, : T - k + 1], axis=1)[
                            :, ::-1
                        ]
                        for k in K
                    }
                    f = None
                else:
                    p = {k: from_span(pp, k) for k in K}
                    f = span_cdf(pp)
                one = assess(f, p, name != "separate")
                duo = assess(None if f is None else 0.5 * (f + hd), mix(p, hp), name != "separate")
            scores.append((one, duo))
            for suffix, a in [("", one), ("_mix", duo)]:
                vals = pd.DataFrame(a).groupby(meta.j).mean().mean()
                seedrows.append(dict(method=name + suffix, seed=seed, **vals.to_dict()))
            del pp
        if not scores:
            continue
        for i, k in enumerate([name, name + "_mix"]):
            r[k] = {
                metric: np.mean([s[i][metric] for s in scores], axis=0) for metric in scores[0][i]
            }
        print(name, len(scores), flush=True)
    seeds_df = pd.DataFrame(seedrows)
    seeds_df.to_csv(OUT / (tag + "_seeds.csv"), index=False)
    summary = summarize(meta, r)
    summary.to_csv(OUT / (tag + ".csv"), index=False)
    print(
        summary.query('ref=="history"')
        .pivot(index="method", columns="metric", values="mean")
        .round(5)
        .to_string(),
        flush=True,
    )
    if domain == "nhs":
        sub = meta.acute.to_numpy()
        summarize(
            meta[sub], {name: {k: z[sub] for k, z in y.items()} for name, y in r.items()}
        ).to_csv(OUT / (tag + "_acute.csv"), index=False)
    return r


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    if sys.argv[1] == "history":
        for s in sys.argv[2:]:
            history(s)
    else:
        evaluate(sys.argv[1], sys.argv[2], int(sys.argv[3]), list(map(int, sys.argv[4].split(","))))
