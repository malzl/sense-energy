"""Cross-fitted effects on identical dates with common uncertainty weights."""

import argparse

import numpy as np
import pandas as pd
from application import weights
from vary_fold import ARMS, DEST, FOLDS, NPAIRS, PASSES, SOURCES, fname, fold, ordered, signs


def rates(x):
    er, mr, ew, mw = x
    assert np.all(er > 0) and np.all(ew > 0)
    reused = 100 * (1 - mr / er)
    withheld = 100 * (1 - mw / ew)
    return dict(
        reused=reused,
        withheld=withheld,
        distortion=withheld - reused,
        reused_early=er,
        reused_midnight=mr,
        withheld_early=ew,
        withheld_midnight=mw,
    )


def combine(y, mask):
    # y: fit x pair x date x issue time
    assert mask.dtype == bool and np.all(mask.sum(0) == 4)
    assert np.isfinite(y).all() and (y >= 0).all()
    first = mask[:, :, None, None]
    r = (first * y).sum(0) / 4
    w = (~first * y).sum(0)
    return np.concatenate([r, w], axis=-1).reshape(-1, 4)


def readout(src, arm, n):
    fit = []
    for seed in FOLDS:
        with np.load(fname(src, seed, arm)) as f:
            d = dict(f)
        k, t = fold(n, seed)
        assert np.array_equal(d["train"], k) and np.array_equal(d["tagged"], t)
        assert np.array_equal(d["bit"], signs(src, seed))
        assert all(d[f"cr_{e}"].shape == (n, 2, 2) for e in PASSES)
        fit.append(d)
    m = np.stack([d["train"] for d in fit])
    return {e: combine(np.stack([d[f"cr_{e}"] for d in fit]), m) for e in PASSES}


def table(src, arms):
    _, _, series, g, day = ordered(src)
    n = len(series)
    assert n == NPAIRS[src]
    arms = list(arms)
    scores = {a: readout(src, a, n) for a in arms}
    contrasts = [
        (u, v)
        for u, v in (("fixed", "variable"), ("undiluted", "fixed"), ("undiluted", "variable"))
        if u in arms and v in arms
    ]
    for e in PASSES:
        perdate = np.hstack([scores[a][e] for a in arms])
        indicators = np.eye(series.max() + 1)[np.repeat(series, 2)]
        sums = indicators.T @ perdate
        bysite = np.stack([rates(z.T)["distortion"] for z in np.split(sums, len(arms), axis=1)])
        index = dict(data=src, share=70, epoch=e, pairs=n, series=len(sums))

        def evaluate(z):
            results = {
                a: rates(y.T) for a, y in zip(arms, np.split(z, len(arms), axis=1), strict=True)
            }
            for u, v in contrasts:
                results[f"{u}_minus_{v}"] = {k: results[u][k] - results[v][k] for k in results[u]}
            return results

        rows = {
            a: dict(**index, regime=a, **{k: float(v[0]) for k, v in x.items()})
            for a, x in evaluate(perdate.mean(0, keepdims=True)).items()
        }
        for i, a in enumerate(arms):
            rows[a]["positive_series"] = int((bysite[i] > 0).sum())
        for u, v in contrasts:
            rows[f"{u}_minus_{v}"]["positive_series"] = int(
                (bysite[arms.index(u)] > bysite[arms.index(v)]).sum()
            )
        for b in (14, 28):
            joint = weights(
                np.repeat(g, 2), day.ravel(), np.column_stack([np.ones(2 * n), perdate]), block=b
            )
            assert len(joint) == 3999
            res = evaluate(joint[:, 1:] / joint[:, :1])
            for a, x in res.items():
                for k, v in x.items():
                    rows[a][f"{k}{b}_lo"], rows[a][f"{k}{b}_hi"] = np.percentile(v, [2.5, 97.5])
        yield from rows.values()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    t = pd.DataFrame([row for src in args.sources for row in table(src, args.arms)])
    print(
        t[
            [
                "data",
                "regime",
                "epoch",
                "reused",
                "withheld",
                "distortion",
                "distortion14_lo",
                "distortion14_hi",
                "distortion28_lo",
                "distortion28_hi",
                "positive_series",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    if not args.preview:
        t.to_csv(DEST / "vary_fold.csv", index=False)


if __name__ == "__main__":
    main()
