"""Independent check of pooled scores and intervals from individual dates."""

import numpy as np
import pandas as pd
from vary_fold import ARMS, DEST, FOLDS, PASSES, SOURCES, fname, ordered


def check(src):
    table = pd.read_csv(DEST / "vary_fold.csv")
    t = table.loc[table.data == src].set_index(["epoch", "regime"])
    assert len(t) == 18 and t.index.is_unique
    _, _, series, g, d = ordered(src)
    dates = d.ravel()
    g = np.unique(np.repeat(g, 2), return_inverse=True)[1]
    fits = {}
    for arm in ARMS:
        folds = []
        for k in FOLDS:
            with np.load(fname(src, k, arm)) as f:
                folds.append(dict(f))
        fits[arm] = folds
    # Compute pooled scores by assigning each observation to a withheld fold.
    # This avoids the weighted sums used in the original implementation.
    x = []
    for arm in ARMS:
        for epoch in PASSES:
            y = np.stack([f[f"cr_{epoch}"] for f in fits[arm]])
            mask = np.stack([f["train"] for f in fits[arm]])
            assert (mask.sum(0) == 4).all()
            w = y[(~mask).argmax(0), np.arange(len(series))]
            r = (y.sum(0) - w) / 4
            x.append(np.hstack([r.reshape(-1, 2), w.reshape(-1, 2)]))
    flat = np.hstack(x)
    for block in (14, 28):
        period = (dates - dates.min()) // block
        rng = np.random.default_rng(744103)
        groups = rng.exponential(size=(3999, g.max() + 1))
        times = rng.exponential(size=(3999, period.max() + 1))
        # Work in batches so no full matrix of date weights reaches disk.
        draws = [flat.mean(axis=0, keepdims=True)]
        for ids in np.array_split(np.arange(3999), 32):
            weights = groups[ids][:, g] * times[ids][:, period]
            draws.append((weights @ flat) / weights.sum(axis=1, keepdims=True))
        metrics = {}
        for z, (arm, e) in zip(
            np.split(np.vstack(draws), len(x), axis=1),
            [(a, k) for a in ARMS for k in PASSES],
            strict=True,
        ):
            r1, r2, w1, w2 = z.T
            r = 100 * (r1 - r2) / r1
            w = 100 * (w1 - w2) / w1
            metrics[e, arm] = np.stack((r, w, w - r, r1, r2, w1, w2))
        labels = [
            "reused",
            "withheld",
            "distortion",
            "reused_early",
            "reused_midnight",
            "withheld_early",
            "withheld_midnight",
        ]
        for (e, label), row in t.iterrows():
            if "_minus_" in label:
                u, v = label.split("_minus_")
                z = metrics[e, u] - metrics[e, v]
            else:
                z = metrics[e, label]
            np.testing.assert_allclose(z[:, 0], row[labels].astype(float), atol=1.0e-10, rtol=0.0)
            for tail, quantile in (("lo", 0.025), ("hi", 0.975)):
                cols = [f"{k}{block}_{tail}" for k in labels]
                np.testing.assert_allclose(
                    np.quantile(z[:, 1:], quantile, axis=1),
                    row[cols].astype(float),
                    atol=1.0e-10,
                    rtol=0.0,
                )
    print(src, "all 18 estimates and intervals agree")


if __name__ == "__main__":
    for panel in SOURCES:
        check(panel)
