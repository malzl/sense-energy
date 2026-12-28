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


def add_contrasts(results):
    """Take differences within the same draw of the date and group weights."""
    contrasts = (
        ("fixed", "variable"),
        ("undiluted", "fixed"),
        ("undiluted", "variable"),
        ("undiluted", "variable_alone"),
        ("variable_alone", "variable"),
    )
    for u, v in contrasts:
        if u in results and v in results:
            results[f"{u}_minus_{v}"] = {k: results[u][k] - results[v][k] for k in results[u]}
    if all(a in results for a in ARMS):
        results["interaction"] = {
            k: results["undiluted_minus_variable_alone"][k] - results["fixed_minus_variable"][k]
            for k in results["fixed"]
        }


def leaveout(src, e, scores, groups):
    """Omit each group from all scores on both sides of the comparison."""
    ids = np.unique(groups)
    assert len(ids) > 1
    estimates = {}
    for arm, values in scores.items():
        assert values.shape == (len(groups), 4)
        residual = np.stack([values[groups != key].mean(0) for key in ids])
        estimates[arm] = rates(np.vstack([values.mean(0), residual]).T)
    add_contrasts(estimates)
    for name, row in estimates.items():
        full = row["distortion"][0]
        drops = row["distortion"][1:]
        yield dict(
            data=src,
            regime=name,
            epoch=e,
            groups=len(ids),
            distortion=full,
            minimum=drops.min(),
            maximum=drops.max(),
            positive=int((drops > 0).sum()),
            max_abs_change=np.abs(drops - full).max(),
        )


def table(src, arms, omissions=None):
    _, _, series, g, day = ordered(src)
    n = len(series)
    assert n == NPAIRS[src]
    arms = list(arms)
    scores = {a: readout(src, a, n) for a in arms}
    for e in PASSES:
        perdate = np.hstack([scores[a][e] for a in arms])
        indicators = np.eye(series.max() + 1)[np.repeat(series, 2)]
        sums = indicators.T @ perdate
        index = dict(data=src, share=70, epoch=e, pairs=n, series=len(sums))

        def evaluate(z):
            results = {
                a: rates(y.T) for a, y in zip(arms, np.split(z, len(arms), axis=1), strict=True)
            }
            add_contrasts(results)
            return results

        rows = {
            a: dict(**index, regime=a, **{k: float(v[0]) for k, v in x.items()})
            for a, x in evaluate(perdate.mean(0, keepdims=True)).items()
        }
        for a, x in evaluate(sums).items():
            rows[a]["positive_series"] = int((x["distortion"] > 0).sum())
        for b in (14, 28):
            joint = weights(
                np.repeat(g, 2), day.ravel(), np.column_stack([np.ones(2 * n), perdate]), block=b
            )
            assert len(joint) == 3999
            res = evaluate(joint[:, 1:] / joint[:, :1])
            for a, x in res.items():
                for k, v in x.items():
                    rows[a][f"{k}{b}_lo"], rows[a][f"{k}{b}_hi"] = np.percentile(v, [2.5, 97.5])
        if e == max(PASSES) and omissions is not None:
            omissions.extend(leaveout(src, e, {a: scores[a][e] for a in arms}, np.repeat(g, 2)))
        yield from rows.values()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    omissions = []
    t = pd.DataFrame([row for src in args.sources for row in table(src, args.arms, omissions)])
    leave = pd.DataFrame(omissions)
    print(leave.round(4).to_string(index=False))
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
        assert set(args.sources) == set(SOURCES) and set(args.arms) == set(ARMS), (
            "Use --preview for subsets"
        )
        assert len(t) == len(SOURCES) * len(PASSES) * 10
        assert len(leave) == len(SOURCES) * 10
        t.to_csv(DEST / "vary_fold.csv", index=False)
        leave.to_csv(DEST / "vary_fold_leaveout.csv", index=False)


if __name__ == "__main__":
    main()
