"""Independent check of pooled scores and intervals from individual dates."""

import argparse

import numpy as np
import pandas as pd
from vary_fold import (
    ARMS,
    DEST,
    FOLDS,
    PASSES,
    SOURCES,
    background,
    fname,
    fold,
    ordered,
    sample,
    signs,
)


def audit_exposure(tensors, n, seed, epoch):
    """Recover audit rows in pair order, preserving their within-pair order."""
    order = np.random.default_rng([seed, 4977, epoch]).permutation(len(tensors))
    days = tensors[np.argsort(order)[:n]].reshape(-1, 401)
    gap = days[:, 400].astype(int)
    history = np.isfinite(days[:, :351]).sum(axis=1)
    assert np.all((gap >= 0) & (gap <= 15))
    assert np.all((history + gap >= 111) & (history + gap <= 351))
    endpoint = (gap == 15) | (gap == 0)
    full = endpoint & (history + gap == 351)
    return np.stack((endpoint, full))


def exposure_counts(src):
    """Count repeated issue times and complete evaluation windows in the variable fits."""
    raw, _, _, _, day = ordered(src)
    bank = background(src, day)
    appeared = []
    for seed in FOLDS:
        keep, _ = fold(len(raw), seed)
        bit = signs(src, seed)
        history = []
        for e in range(1, max(PASSES) + 1):
            values = sample(bank, raw, bit, seed, e, "variable")
            history.append(audit_exposure(values, keep.sum(), seed, e))
        appeared.append(np.stack(history))
    all_draws = np.concatenate(appeared, axis=-1)
    assert all_draws.shape == (max(PASSES), 2, 8 * len(raw))
    for e in PASSES:
        issue, full = all_draws[:e].any(axis=0).sum(axis=1)
        print(
            src,
            e,
            "training dates counted once per fit",
            all_draws.shape[-1],
            "same issue time",
            issue,
            "same issue time and complete history",
            full,
        )


def check_earlier(src, directory=DEST):
    """Compare every saved score with an earlier run through four passes."""
    largest = 0.0
    count = 0
    for arm in ("undiluted", "fixed", "variable"):
        for seed in FOLDS:
            previous = directory / f"vary_fold_{src}_{seed}_{arm}.npz"
            with np.load(previous) as old, np.load(fname(src, seed, arm)) as new:
                for key in ("train", "tagged", "bit"):
                    np.testing.assert_array_equal(old[key], new[key])
                for epoch in (1, 2, 4):
                    key = f"cr_{epoch}"
                    np.testing.assert_array_equal(new[key], old[key])
                    count += old[key].size
                    largest = max(largest, float(abs(old[key] - new[key]).max()))
    print(src, "earlier score cells", count, "largest absolute difference", largest)


def check(src):
    table = pd.read_csv(DEST / "vary_fold.csv")
    t = table.loc[table.data == src].set_index(["epoch", "regime"])
    assert len(t) == len(PASSES) * 10 and t.index.is_unique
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
    influence = pd.read_csv(DEST / "vary_fold_leaveout.csv")
    omitted = influence[influence.data == src].set_index("regime")
    assert len(omitted) == 10 and omitted.index.is_unique and (omitted.epoch == max(PASSES)).all()
    assert (omitted.groups == len(np.unique(g))).all()
    indicators = np.eye(g.max() + 1)[g]
    kept = flat.sum(0) - indicators.T @ flat
    rates = {}
    for z, (arm, e) in zip(
        np.split(kept, len(x), axis=1), [(a, k) for a in ARMS for k in PASSES], strict=True
    ):
        if e == max(PASSES):
            r1, r2, w1, w2 = z.T
            rates[arm] = 100 * (r2 / r1 - w2 / w1)
    for label, row in omitted.iterrows():
        if label == "interaction":
            d = (rates["undiluted"] - rates["fixed"]) - (
                rates["variable_alone"] - rates["variable"]
            )
        elif "_minus_" in label:
            u, v = label.split("_minus_")
            d = rates[u] - rates[v]
        else:
            d = rates[label]
        full = t.loc[(max(PASSES), label), "distortion"]
        computed = [full, d.min(), d.max(), int((d > 0).sum()), abs(d - full).max()]
        np.testing.assert_allclose(
            computed,
            row[["distortion", "minimum", "maximum", "positive", "max_abs_change"]].astype(float),
            atol=1.0e-10,
            rtol=0.0,
        )
    print(src, len(omitted), "group omission summaries agree")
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
            if label == "interaction":
                z = (metrics[e, "undiluted"] - metrics[e, "fixed"]) - (
                    metrics[e, "variable_alone"] - metrics[e, "variable"]
                )
            elif "_minus_" in label:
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
    print(src, len(t), "estimates and intervals agree")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check-short",
        action="store_true",
        help="Also compare to any original short runs stored in the same output directory",
    )
    parser.add_argument(
        "--exposures",
        action="store_true",
        help="Reconstruct how often variable training examples matched the evaluation inputs",
    )
    args = parser.parse_args()
    for panel in SOURCES:
        check(panel)
        if args.check_short:
            check_earlier(panel)
        if args.exposures:
            exposure_counts(panel)
