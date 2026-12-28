"""Balanced training times on electricity records, CPU only, save aggregate scores."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "code/scripts/icml_comparison/recall"))
from forward import later, ordered  # noqa: E402

OUT = ROOT / "results/experiments/icml_comparison/followup/theory"
K = 4
SLOTS = np.array([0, 1, 7, 15])
TIMES = ("16:30", "17:00", "20:00", "00:00")
RIDGE = 1.0


def sample(source):
    raw, scale, j, g, day = ordered(source)
    blocks = []
    for site, wd in np.unique(np.stack([j, day[:, 0] % 7], axis=1), axis=0):
        ids = np.flatnonzero((j == site) & (day[:, 0] % 7 == wd))
        blocks.extend(ids[: len(ids) // 2 * 2].reshape(-1, 2))
    ids = np.array(blocks).ravel()
    assert len(set(ids)) == len(ids)
    assert np.all(j[ids[::2]] == j[ids[1::2]])
    assert np.all(np.diff(day[ids].reshape(-1, 4), axis=1) >= 9)
    xx, j2, sc, _, dd = later(source)
    print(
        source,
        len(ids) // 2,
        "blocks",
        len(np.unique(j[ids])),
        "series",
        len(j2),
        "later cases",
        flush=True,
    )
    return (raw[ids].reshape(-1, 399), np.repeat(scale[ids], 2), day[ids].ravel()), (
        xx.reshape(-1, 399)[: len(j2)],
        sc,
        dd,
    )


def view(args, kind):
    raw, scale, day = args
    raw = raw.astype(float)
    hist = raw[:, :336]
    mu = hist.mean(1)
    sd = np.maximum(hist.std(1), 1e-4)
    target = (raw[:, 351:] - mu[:, None]) / sd[:, None]
    spread = np.maximum(((hist[:, 48:] - hist[:, :-48]) ** 2).mean(1) ** 0.5 / 2**0.5 / sd, 0.05)
    features = []
    for t, shift in enumerate(SLOTS):
        x = (raw[:, shift : 336 + shift] - mu[:, None]) / sd[:, None]
        if kind == "target":
            aligned = np.zeros((len(raw), 351))
            aligned[:, shift : shift + 336] = x
            x = aligned
        else:
            assert kind == "issue"
        feat = np.column_stack(
            [x / (336**0.5), np.eye(7)[day % 7], np.repeat(np.eye(4)[t : t + 1], len(x), axis=0)]
        )
        features.append(feat)
    return np.stack(features, axis=1), target, spread, 100 * sd / scale


def loss(err, sd, scale):
    z = err / sd[:, None]
    return (
        err * (2 * ndtr(z) - 1)
        + sd[:, None] * (np.sqrt(2 / np.pi) * np.exp(-0.5 * z * z) - 1 / np.sqrt(np.pi))
    ).mean(1) * scale


def fit(data, a, test=None, verify=False):
    x, y, s, scale = data
    assigned = x[np.arange(len(y)), a]
    gram = assigned.T @ assigned + RIDGE * np.eye(x.shape[-1])
    chol = cho_factor(gram)
    w = cho_solve(chol, assigned.T @ y)
    infl = cho_solve(chol, assigned.T).T
    lev = np.sum(infl * assigned, axis=1)
    assert np.max(lev) < 1
    res = (assigned @ w - y) / (1 - lev[:, None])
    result = np.empty((len(x), 4, 2))
    later_scores = []
    for u in range(4):
        err = x[:, u] @ w - y
        deleted = err + res * (x[:, u] * infl).sum(1)[:, None]
        if verify:
            for i in [2, 17, len(x) - 2]:
                keep = np.arange(len(x)) != i
                xx = assigned[keep]
                rebuild = cho_solve(
                    cho_factor(xx.T @ xx + RIDGE * np.eye(x.shape[-1])), xx.T @ y[keep]
                )
                np.testing.assert_allclose(x[i, u] @ rebuild - y[i], deleted[i], atol=1e-8)
        result[:, u, 0] = loss(err, s, scale)
        result[:, u, 1] = loss(deleted, s, scale)
        if test is not None:
            xx, yt, st, sct = test
            later_scores.append(loss(xx[:, u] @ w - yt, st, sct).mean())
    return result, np.array(later_scores)


def evaluate(src, kind, runs=24, later_runs=4):
    train, test = sample(src)
    data = view(train, kind)
    later_data = view(test, kind)
    n = len(train[0]) // 4
    rows = []
    estimates = []
    for seed in range(runs):
        rng = np.random.default_rng([4326, seed])
        assigned = rng.random((n, 4)).argsort(axis=1)
        for exchange in [False, True]:
            a = assigned.copy()
            if exchange:
                a[rng.permutation(n)[: round(0.6 * n)]] = 0
            a = a.ravel()
            weights = np.bincount(a) / len(a)
            errors, future = fit(data, a, later_data if seed < later_runs else None, seed == 0)
            matrix = np.stack([errors[a == i].mean(0) for i in range(4)])
            if not exchange:
                base = matrix.copy()
            np.testing.assert_allclose(np.tensordot(weights, matrix, axes=1), errors.mean(0))
            mix = "early" if exchange else "balanced"
            for i in range(4):
                for b in range(4):
                    reused, deleted = matrix[i, b]
                    rows.append(
                        (
                            src,
                            kind,
                            seed,
                            mix,
                            TIMES[i],
                            TIMES[b],
                            abs(SLOTS[i] - SLOTS[b]) / 2,
                            reused,
                            deleted,
                            deleted - reused,
                        )
                    )
            for b in range(4):
                ref = weights @ base[:, b, 0]
                reused, deleted = errors[:, b, :].mean(0)
                estimates.append(
                    (
                        src,
                        kind,
                        seed,
                        mix,
                        TIMES[b],
                        weights[b],
                        ref,
                        reused,
                        deleted,
                        future[b] if len(future) else np.nan,
                    )
                )
    return pd.DataFrame(
        rows,
        columns=[
            "data",
            "alignment",
            "seed",
            "mix",
            "assigned",
            "evaluated",
            "hours",
            "reused",
            "omitted",
            "advantage",
        ],
    ), pd.DataFrame(
        estimates,
        columns=[
            "data",
            "alignment",
            "seed",
            "mix",
            "evaluated",
            "weight",
            "predicted",
            "reused",
            "omitted",
            "later",
        ],
    )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cells = []
    summary = []
    for src in ["sense", "uci"]:
        for kind in ["issue", "target"]:
            c, d = evaluate(src, kind)
            cells.append(c)
            summary.append(d)
            print(
                c.query("mix=='balanced'")
                .groupby(["assigned", "evaluated"])
                .advantage.mean()
                .unstack()
            )
            print(
                d.groupby(["mix", "evaluated"])[["predicted", "reused", "omitted", "later"]].mean(),
                flush=True,
            )
            pd.concat(cells).to_csv(OUT / "matrix.csv", index=False)
            pd.concat(summary).to_csv(OUT / "pilot.csv", index=False)
