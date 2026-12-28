"""Pair intact site paths using earlier joint errors. CPU only, private summaries."""

import argparse
import os

import numpy as np
import pandas as pd
from baselines_full import chunks
from evaluate import crps, paths
from panel import CACHE, CLINICAL, RESULT, eligible

DEST = RESULT / "trust"
M = 32


def cohorts():
    c, y, ids, _ = eligible(all_cases=True)
    roster = pd.read_csv(CLINICAL / "roster.csv").set_index("j")
    assert c.index.equals(pd.RangeIndex(len(c)))
    assert not c.duplicated(["day", "j"]).any()
    levels = np.load(CACHE / "levels.npy")
    median = np.flatnonzero(levels == 0.5).item()
    errors = np.empty(len(c))
    for path, sel, idx in chunks(np.arange(len(c))):
        with np.load(path) as f:
            p = f["q"][idx, :, median]
        errors[sel] = (y[sel].astype(float) - p).sum(1)
    data = c.assign(case=np.arange(len(c)))
    joint = data.pivot(index="day", columns="j", values="case").sort_index()
    first, last = (c[key].to_numpy(dtype=int) for key in ["first", "last"])
    groups = []
    for _, subset in roster.groupby("trust"):
        if len(subset) < 2:
            continue
        rows = joint[subset.index].dropna().to_numpy(dtype=int)
        rows = rows[np.isfinite(y[rows]).all(axis=(1, 2))]
        assert np.isfinite(errors[rows]).all()
        assert (first[rows] == first[rows[:, :1]]).all()
        assert (last[rows] == last[rows[:, :1]]).all()
        end = first[rows[:, 0]] + 47
        assert (np.diff(end) > 0).all()
        k = end.searchsorted(last[rows[:, 0]], side="right")
        keep = (k >= 64) & np.isin(rows, ids).all(1)
        current = rows[keep]
        donors = rows[k[keep, None] - np.arange(64, 0, -1)]
        assert (first[donors] + 47 <= last[current[:, None, :]]).all()
        pos = np.searchsorted(ids, current)
        np.testing.assert_array_equal(ids[pos], current)
        actual = y[current].astype(float).sum(axis=1).max(axis=-1)
        groups.append((pos, actual, float(subset.scale_kwh.sum()), errors[donors]))
    assert len(groups) == 12 and min(len(g[0]) for g in groups) > 0
    return groups


def orders(errors, repeat, seed=729):
    """Same dates across sites. The independent alternative permutes ranks separately."""
    n, _, sites = errors.shape
    rng = np.random.default_rng([seed, repeat, sites, n])
    idx = rng.random((n, 64)).argsort(axis=1)[:, :M]
    chosen = np.take_along_axis(errors, idx[:, :, None], axis=1)
    order = np.lexsort((rng.random(chosen.shape), chosen), axis=1)
    joint = order.argsort(axis=1)
    indep = rng.random(joint.shape).argsort(axis=1)
    return indep.transpose(0, 2, 1), joint.transpose(0, 2, 1)


def evaluate(x, groups, repeats):
    assert x.shape == (18535, M, 48) and np.isfinite(x).all()
    results = []
    for pos, actual, scale, errors in groups:
        day, sites = pos.shape
        a = x[pos].astype(float)
        q = a.sum(-1).argsort(axis=2)
        ranks = np.take_along_axis(a, q[..., None], axis=2)
        means = np.empty((repeats, 2))
        for r in range(repeats):
            for col, idx in enumerate(orders(errors, r)):
                if r == 0:
                    assert (np.sort(idx, axis=2) == np.arange(M)).all()
                pairs = np.take_along_axis(ranks, idx[..., None], axis=2)
                peak = pairs.sum(axis=1).max(axis=-1)
                means[r, col] = crps(peak, actual).mean() * 100 / scale
        results.append((day, sites, *means.mean(0)))
    return pd.DataFrame(results, columns=["days", "sites", "independent", "joint"])


def summary(df):
    y = df[["independent", "joint"]].to_numpy()
    assert (y > 0).all()
    rng = np.random.default_rng(729)
    boot = y[rng.integers(len(y), size=(10000, len(y)))].mean(axis=1)
    low, high = np.percentile(100 * (1 - boot[:, 1] / boot[:, 0]), [2.5, 97.5])
    a, b = y.mean(0)
    return dict(
        days=df.days.sum(),
        trusts=len(df),
        sites=df.sites.sum(),
        independent=a,
        joint=b,
        gain=100 * (1 - b / a),
        lo=low,
        hi=high,
        improved=(y[:, 1] < y[:, 0]).sum(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", nargs="+", default=["pathfm", "shuffle"])
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    os.umask(0o077)
    DEST.mkdir(exist_ok=True)
    groups = cohorts()
    print("Cohort", len(groups), sum(len(g[0]) for g in groups), flush=True)
    for name, x in paths("sense_full", "base", args.groups):
        df = evaluate(x, groups, args.repeats)
        df.to_csv(DEST / (name + "_by_trust.csv"), index=False)
        result = dict(method=name, repeats=args.repeats, **summary(df))
        pd.DataFrame([result]).to_csv(DEST / (name + ".csv"), index=False)
        print(result, flush=True)


if __name__ == "__main__":
    main()
