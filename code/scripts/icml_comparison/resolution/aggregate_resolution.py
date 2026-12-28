"""Source-weighted paired comparisons and resolution diagnostics."""

import argparse
from itertools import product

import numpy as np
import pandas as pd
from paired import CADENCES, KEYS, METRICS, OUT, wait_file

PUBLIC = [s for s in CADENCES if s != "sense"]
DEST = OUT / "summary"
MODELS = ["base", "timesfm", "timestral"]


def group(x):
    cols = METRICS + ["step"]
    keys = ["engine", "method", "source", "minutes", "members"]
    if x.source.iloc[0] == "sense":
        return x.groupby([*keys, "j"])[cols].mean().groupby(keys).mean().reset_index()
    return (
        x.groupby([*keys, "window", "dim"])[cols]
        .mean()
        .groupby([*keys, "window"])
        .mean()
        .groupby(keys)
        .mean()
        .reset_index()
    )


def tables(models):
    all_tables = []
    for key in KEYS:
        for engine in models:
            x = pd.read_parquet(wait_file(OUT / "scores" / engine / (key + ".parquet")))
            counts = x.groupby(["method", "members"]).size()
            assert (counts == counts.iloc[0]).all()
            g = group(x)
            g["n"] = int(counts.iloc[0])
            all_tables.append(g)
    d = pd.concat(all_tables, ignore_index=True)
    d["name"] = d.engine + "." + d.method
    d["finest"] = d.minutes == d.source.map({s: min(c) for s, c in CADENCES.items()})
    return d


def bootstrap_weights():
    # Exact empirical bootstrap over all ordered 6-tuples, collapsed to 462 count vectors.
    a = np.array(list(product(range(6), repeat=6)))
    counts = np.stack([(a == i).sum(1) for i in range(6)], 1)
    w, f = np.unique(counts, axis=0, return_counts=True)
    return w / 6, f


def interval(x, f):
    order = np.argsort(x)
    return x[order][np.searchsorted(f[order].cumsum(), f.sum() * np.array([0.025, 0.975]))]


def gain(x):
    return 100 * (1 - np.exp(x))


def public(d):
    w, f = bootstrap_weights()
    results = []
    by = d[d.source != "sense"].copy()
    methods = sorted(by.name.unique())
    for n in [8, 16, 32]:
        g = by[by.members == n]
        for metric in METRICS + ["step"]:
            cube = g.pivot(index=["source", "minutes"], columns="name", values=metric)
            for name in methods:
                if name not in cube or cube[name].isna().any():
                    continue
                q = name.split(".")[0]
                refs = [
                    "base.pathfm",
                    q + ".baron",
                    q + ".asktwice",
                    q + ".asktwice_rank",
                    q + ".baron_rank",
                    q + ".rank_pathfm",
                    "base.history",
                ]
                if name.endswith("_group"):
                    refs.append(name.removesuffix("_group"))
                if name.startswith("base.block"):
                    refs.append("base.native")
                for ref in dict.fromkeys(refs):
                    if name == ref or ref not in cube or cube[ref].isna().any():
                        continue
                    assert (cube[[name, ref]] > 0).all().all(), (name, ref, n, metric)
                    lr = np.log(cube[name] / cube[ref])
                    traces = [np.array([lr.loc[(s, c)] for c in CADENCES[s]]) for s in PUBLIC]
                    coarse = np.array([a[0] for a in traces])
                    fine = np.array([a[-1] for a in traces])
                    mono = np.array([np.all(np.diff(a) < 0) for a in traces])
                    gc, gf = gain(w @ coarse), gain(w @ fine)
                    delta = gf - gc
                    g0, g1 = gain(coarse.mean()), gain(fine.mean())
                    results.append(
                        dict(
                            method=name,
                            ref=ref,
                            metric=metric,
                            m=n,
                            hour=g0,
                            fine=g1,
                            delta=g1 - g0,
                            wins=(fine < 0).sum(),
                            stronger=(fine < coarse).sum(),
                            monotone=mono.sum(),
                            lo=interval(gf, f)[0],
                            hi=interval(gf, f)[1],
                            delta_lo=interval(delta, f)[0],
                            delta_hi=interval(delta, f)[1],
                            median=np.median(gain(fine)),
                            loo_low=gain((fine.sum() - fine) / 5).min(),
                            loo_high=gain((fine.sum() - fine) / 5).max(),
                        )
                    )
    return pd.DataFrame(results)


def sense(models):
    all_rows = []
    for key in ["sense_60m", "sense_30m"]:
        ds = pd.concat(
            [pd.read_parquet(OUT / "scores" / model / (key + ".parquet")) for model in models]
        )
        ds = ds[ds.members == 32].copy()
        ds["name"] = ds["engine"] + "." + ds["method"]
        unique = ds[ds.name == "base.pathfm"].sort_values("item")
        n = len(unique)
        assert n == 847 and unique.j.nunique() == 77 and unique.trust.nunique() == 18
        rng = np.random.default_rng(1081)
        w = rng.exponential(size=(3999, 18))[:, unique.trust.to_numpy().astype(int)]
        w *= rng.exponential(size=(3999, 1 + int(unique.block.max())))[
            :, unique.block.to_numpy().astype(int)
        ]
        w /= w.sum(1, keepdims=True)
        for metric in METRICS + ["step"]:
            a = ds.pivot(index="item", columns="name", values=metric).dropna(axis=1)
            assert np.array_equal(a.index, unique["item"])
            point = a.mean()
            values = w @ a.to_numpy()
            for i, name in enumerate(a.columns):
                engine = name.split(".")[0]
                refs = [
                    "base.pathfm",
                    engine + ".baron",
                    engine + ".asktwice",
                    engine + ".rank_pathfm",
                    "base.history",
                ]
                if name.endswith("_group"):
                    refs.append(name.removesuffix("_group"))
                for ref in refs:
                    if ref not in a.columns or name == ref:
                        continue
                    j = a.columns.get_loc(ref)
                    ci = np.percentile(100 * (1 - values[:, i] / values[:, j]), [2.5, 97.5])
                    all_rows.append(
                        dict(
                            key=key,
                            method=name,
                            ref=ref,
                            metric=metric,
                            score=point[name],
                            gain=100 * (1 - point[name] / point[ref]),
                            lo=ci[0],
                            hi=ci[1],
                        )
                    )
    return pd.DataFrame(all_rows)


def diagnostic():
    d = pd.concat(
        [pd.read_parquet(wait_file(OUT / "diagnostics" / (k + ".parquet"))) for k in KEYS]
    )
    assert len(d) == 4534 * 3
    d["finest"] = d.minutes == d.source.map({s: min(c) for s, c in CADENCES.items()})
    cols = [
        "uniform_gap",
        "in_gap",
        "any_conflict",
        "quantile_conflict",
        "min_wasserstein",
        "min_cdf_loss",
        "min_realised_crps",
        "assigned_crps",
        "draw_crps",
        "direct_crps",
    ]
    out = d.groupby(["source", "minutes", "finest", "members"])[cols].mean()
    out["n"] = d.groupby(["source", "minutes", "finest", "members"]).size()
    out.to_csv(DEST / "bounds.csv")
    print(d.groupby("members")[["uniform_gap", "in_gap", "any_conflict"]].sum())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=MODELS)
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True, parents=True)
    df = tables(args.models)
    df.to_csv(DEST / "scores.csv", index=False)
    pp = public(df)
    pp.to_csv(DEST / "public.csv", index=False)
    print(
        pp[(pp.ref == "base.pathfm") & (pp.m == 32) & (pp.metric == "ramp")]
        .round(2)
        .to_string(index=False),
        flush=True,
    )
    sense(args.models).to_csv(DEST / "sense.csv", index=False)
    diagnostic()


if __name__ == "__main__":
    main()
