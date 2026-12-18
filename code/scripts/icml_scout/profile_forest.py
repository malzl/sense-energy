"""Chronological conditional distribution benchmark for first holidays. CPU only."""

import argparse
import time

import numpy as np
from profile_events import DEST, SOURCES, dataset, summary
from sklearn.ensemble import ExtraTreesRegressor


def features(d):
    # All features use the previous seven days at the forecast unit only.
    x = d["x"]
    work, off = d["work"], d["off"]
    t = np.arange(48) * np.pi / 24
    f = [work, off, d["sun"], d["sat"], work - off, d["sigma"], np.sin(t), np.cos(t)]
    for p in (work, off):
        avg = (p + np.roll(p, 1, 1) + np.roll(p, -1, 1)) / 3
        f.extend(
            [
                avg,
                avg - p,
                np.roll(p, 1, 1) - np.roll(p, -1, 1),
                p.mean(1)[:, None],
                p.std(1)[:, None],
            ]
        )
    f.extend([x[:, :5].std(1), d["contrast"][:, None], d["rough"][:, None]])
    return np.stack(np.broadcast_arrays(*f), axis=-1).astype("float32")


def sample(X, y, Z, rng):
    # Draw four labels per reached leaf, for every tree. Keep the same seed across specifications.
    model = ExtraTreesRegressor(
        n_estimators=24,
        min_samples_leaf=24,
        max_features=0.65,
        max_depth=13,
        random_state=51,
        n_jobs=1,
    ).fit(X, y)
    preds = []
    for tree in model.estimators_:
        a = tree.apply(X)
        b = tree.apply(Z)
        ids = np.argsort(a)
        lb, ub = np.searchsorted(a[ids], b), np.searchsorted(a[ids], b, side="right")
        sel = rng.integers(lb[:, None], ub[:, None], size=(len(b), 4))
        preds.append(y[ids[sel]])
    return np.concatenate(preds, axis=1)


def experiment(d, folds, return_forecasts=False):
    ids = np.flatnonzero(d["test"])
    x = features(d)
    y = d["y"]
    rng = np.random.default_rng(591)
    fold = rng.permutation(np.unique(d["g"]).max() + 1)[d["g"]] % folds
    n = 96
    forecasts = {}
    for name, offset, s in [("raw", 0 * y, 1 + 0 * y), ("residual", d["off"], d["sigma"])]:
        out = np.full((len(ids), 48, n), np.nan)
        target = (y - offset) / s
        for day in np.unique(d["i"][ids]):
            for f in range(folds):
                q = np.flatnonzero((d["i"][ids] == day) & (fold[ids] == f))
                if len(q) == 0:
                    continue
                train = np.flatnonzero((d["i"] < day) & (fold != f))
                assert not np.intersect1d(d["g"][ids[q]], d["g"][train]).size
                a = sample(
                    x[train].reshape(-1, x.shape[-1]),
                    target[train].ravel(),
                    x[ids[q]].reshape(-1, x.shape[-1]),
                    rng,
                )
                out[q] = offset[ids[q], :, None] + s[ids[q], :, None] * a.reshape(len(q), 48, n)
        assert np.isfinite(out).all()
        forecasts[name] = np.maximum(out, 0)
        print(name, "complete", flush=True)
    forecasts["mix"] = np.concatenate(list(forecasts.values()), axis=-1)
    if return_forecasts:
        return forecasts
    diagnostics = []
    loss = {}
    for name, f in forecasts.items():
        n = f.shape[-1]
        f.sort(axis=-1)
        factor = (2 * np.arange(n) + 1) / n - 1
        loss[name] = 100 * (np.abs(f - y[ids, :, None]).mean((1, 2)) - f.mean(1) @ factor / n)
        qr = np.quantile(f, [0.1, 0.9], axis=2)
        hit = (y[ids] >= qr[0]) & (y[ids] <= qr[1])
        W = 1 / np.bincount(d["j"][ids])[d["j"][ids]]
        diagnostics.append(np.average(hit.mean(1), weights=W))
    result = summary(d, ids, loss)
    result["coverage"] = result.model.map(dict(zip(forecasts, diagnostics, strict=True)))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=SOURCES, nargs="+", default=SOURCES)
    p.add_argument("--raw", action="store_true")
    args = p.parse_args()
    t0 = time.monotonic()
    for src in args.source:
        d = dataset(src, args.raw)
        print(src, flush=True)
        tab = experiment(d, 4)
        print(
            tab[tab.reference.eq("raw")].round(3).to_string(index=False),
            round(time.monotonic() - t0, 1),
            flush=True,
        )
        tab.to_csv(DEST / (src + "_forest.csv"), index=False)
