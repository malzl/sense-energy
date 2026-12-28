"""Repeat all fixed duration comparisons at eight members with a common expected reference."""

import os
from concurrent.futures import ThreadPoolExecutor
from zlib import crc32

import numpy as np
import pandas as pd
from combine_paths import assign, crps
from frequency import HERE, empirical, profiles
from grid_theory.experiment import minimax

M = int(os.getenv("PROFILE_SIZE", 8))


def error(v, y, expected=0):
    a = crps(v, y)
    if expected:
        n = v.shape[1]
        term = np.mean(np.abs(v - y[:, None]), axis=1) - a
        a += term * (n - expected) / (expected * (n - 1))
    return a.mean(1)


def losses(v, y, expected=0):
    def r(a):
        return np.max(np.abs(np.diff(a, axis=-1)), axis=-1, keepdims=True) * (a.shape[-1] - 1)

    def d(a):
        return np.abs(a[..., 0:1] - a[..., -1:])

    return {
        "level": error(v, y, expected),
        "rate": error(r(v), r(y), expected),
        "displacement": error(d(v), d(y), expected),
    }


def series(spec):
    meta, x, y, idx, dates = profiles.data(spec)
    rows = []
    for n in [4, 12, 24, 48, meta["native"]]:
        every = meta["native"] // n
        src = x[..., ::every].copy()
        t = y[..., ::every].copy()
        selected = profiles.select_whole(src)
        m = M
        whole = np.take_along_axis(src, selected[:, :m, None], axis=1)
        baseline = {"random": losses(src, t, m), "whole": losses(whole, t), "all": losses(src, t)}
        res = {}
        for seed in range(10):
            sub = np.random.default_rng(crc32(meta["series"].encode()) + seed).permuted(
                np.broadcast_to(np.arange(64), idx.shape), axis=1
            )
            paths = empirical(src, m, sub)
            cuts = np.sort(src, axis=1)
            j = 64 // m
            edge = (cuts[:, j::j] + cuts[:, j - 1 : -1 : j]) / 2
            edges = np.concatenate((cuts[:, :1], edge, cuts[:, -1:]), axis=1)
            paths["direct"] = minimax(
                paths["native"], paths["native"], edges[:, :-1], edges[:, 1:]
            )[0]
            paths["restore"] = assign(paths["interval_envelope"], np.sort(paths["rank"], axis=1))
            for k, v in paths.items():
                scores = losses(v, t)
                for f, l in scores.items():
                    res.setdefault(k, {}).setdefault(f, []).append(l)
        for k, r in res.items():
            baseline[k] = {f: np.mean(l, 0) for f, l in r.items()}
        for name in ["level", "rate", "displacement"]:
            tab = pd.DataFrame({k: v[name] for k, v in baseline.items()})
            tab["group"] = meta["task"]
            tab["series"] = meta["series"]
            tab["date"] = dates
            tab["metric"] = name
            tab["N"] = n
            rows.append(tab)
    return rows


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=5) as executor:
        df = pd.concat(
            [g for d in executor.map(series, profiles.SERIES) for g in d], ignore_index=True
        )
    names = list(df.columns[:-5])
    rows = []
    for (group, n, metric), g in df.groupby(["group", "N", "metric"]):
        a = g[names].values
        ix = pd.factorize((g.date - g.date.min()).dt.days // 14)[0]
        w = np.random.default_rng(9841).exponential(size=(2999, ix.max() + 1))[:, ix]
        avg = w @ a / w.sum(1, keepdims=True)
        for ref in ["random", "whole", "ecc", "smooth", "interval"]:
            k = names.index(ref)
            lo, hi = np.percentile(avg / avg[:, k, None], [2.5, 97.5], axis=0)
            for j, name in enumerate(names):
                rows.append(
                    dict(
                        group=group,
                        N=n,
                        metric=metric,
                        method=name,
                        ref=ref,
                        mean=a[:, j].mean(),
                        ratio=a[:, j].mean() / a[:, k].mean(),
                        low=lo[j],
                        high=hi[j],
                        cases=len(a),
                        blocks=ix.max() + 1,
                    )
                )
    tab = pd.DataFrame(rows)
    tab.to_csv(
        HERE / ("repeats.csv" if M == 8 else f"repeats{M}.csv"), index=False, float_format="%.10g"
    )
    print(
        tab.query("N>=96 and ref=='random'")
        .pivot(index=["group", "metric"], columns="method", values="ratio")
        .round(3)
        .to_string()
    )
