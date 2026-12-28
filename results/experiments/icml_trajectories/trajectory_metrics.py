"""Common scoring functions for trajectory and nested span forecasts."""

import numpy as np
import pandas as pd
from peak_spans import gap, recover


def select(z):
    ok = np.isclose(z, z.max(1, keepdims=True), rtol=0, atol=1.0e-12)
    return ok / ok.sum(1, keepdims=True)


def score(S, z):
    return (S * z).sum(1)


def ranks(paths):
    return paths.transpose(0, 2, 1).argsort(-1, kind="stable").argsort(-1)


def duration(paths):
    # At width k, the event of covering all near maxima occurs when the largest gap is adequate.
    # Prefix/suffix maxima allow evaluation of every duration in O(number of durations * horizon).
    z = np.ascontiguousarray(paths)
    pre = np.maximum.accumulate(z, axis=-1)
    suf = np.maximum.accumulate(z[..., ::-1], axis=-1)[..., ::-1]
    pre = np.concatenate([np.zeros_like(pre[..., :1]), pre], axis=-1)
    suf = np.concatenate([suf, np.zeros_like(suf[..., :1])], axis=-1)
    g = np.stack(
        [pre[..., -1] - np.maximum(pre[..., :-k], suf[..., k:]).min(-1) for k in range(1, 13)],
        axis=-1,
    )
    return np.clip(g[:, :, None, :] / 0.05 - np.arange(4)[None, None, :, None], 0, 1).mean(1)


def empirical_crps(paths, obs):
    m = paths.shape[1]
    return np.abs(paths - obs[:, None]).mean(axis=1) - np.einsum(
        "nm...,m->n...", np.sort(paths, axis=1), 2 * np.arange(m) + 1 - m
    ) / (m * m)


def trajectories(paths):
    assert np.isfinite(paths).all()
    g = gap(paths, 8)
    s = np.stack([np.clip(g / 0.05 - index, 0, 1).mean(1) for index in range(4)], 1)
    values = {}
    for k in (4, 8, 12):
        h = g if k == 8 else gap(paths, k)
        values[k] = np.stack([np.minimum(h / d, 1).mean(1) for d in (0.05, 0.1, 0.2)], axis=1)
    return duration(paths), s, g, values


def nested(probs):
    widths = probs[:, :, :-1].reshape(-1, 4, 12, 48).sum(3).cumsum(2)
    s = np.diff(recover(probs, 8) * np.arange(1, 5)[None, :, None], axis=1, prepend=0)
    return widths, s, None, {k: recover(probs, k)[:, [0, 1, 3], :] for k in (4, 8, 12)}


def mix(a, b):
    return (
        (a[0] + b[0]) / 2,
        (a[1] + b[1]) / 2,
        (np.concatenate([a[2], b[2]], axis=1) if b[2] is not None else None),
        {k: (a[3][k] + b[3][k]) / 2 for k in a[3]},
    )


def evaluate(raw, obs):
    f, s, g, vals = raw
    truth = duration(obs[:, None, :])
    truegap = gap(obs, 8)
    assert np.all(np.diff(s, axis=1) < 1e-5)
    b = 0.5 * (f**2 - 2 * f * truth + truth).sum(2)
    surv = np.clip(truegap[:, None, :] / 0.05 - np.arange(4)[None, :, None], 0, 1)
    binned = 5 * (s**2 - 2 * s * surv + surv).sum(1).mean(1)
    rate = 100 * score(select(s[:, :2].mean(1)), np.minimum(truegap / 0.1, 1))
    rates = []
    for k, v in vals.items():
        realized = gap(obs, k)
        for t, d in enumerate((0.05, 0.1, 0.2)):
            rates.append(100 * score(select(v[:, t, :]), np.minimum(realized / d, 1)))
    np.testing.assert_allclose(rates[4], rate, atol=1.0e-6)
    crps = (
        binned
        if g is None
        else 100 * empirical_crps(np.minimum(g, 0.2), np.minimum(truegap, 0.2)).mean(1)
    )
    return dict(
        duration=b.mean(1),
        duration_first=b[:, 0],
        four=rate,
        nine=np.mean(rates, axis=0),
        gap_exact=crps,
        gap=binned,
    )


def bootstrap(meta, summaries):
    ids, idx = np.unique(meta.j, return_inverse=True)
    tr = pd.factorize(meta.groupby("j").cluster.first().reindex(ids))[0]
    n = len(ids)
    block = pd.factorize(meta.b, sort=True)[0]
    nb = block.max() + 1
    w = np.random.default_rng(413).exponential(size=(3999, nb))
    wt = np.random.default_rng(1324).exponential(size=(3999, tr.max() + 1))[:, tr]

    def table(v):
        return np.bincount(block * n + idx, weights=v, minlength=n * nb).reshape(nb, n)

    cnt = table(np.ones(len(meta)))
    coef = wt / wt.sum(1, keepdims=True) / (w @ cnt)
    rows = []
    for model, d in summaries.items():
        for ref in ["whole_day", "nested_half", "nested_three_half"]:
            for key in d.columns:
                delta = table(d[key].to_numpy() - summaries[ref][key].to_numpy())
                val = table(d[key].to_numpy()).sum(0) / cnt.sum(0)
                draws = ((w @ delta) * coef).sum(1)
                lo, hi = np.quantile(draws, [0.025, 0.975])
                rows.append(
                    dict(
                        method=model,
                        ref=ref,
                        metric=key,
                        n=len(meta),
                        sites=n,
                        days=meta.day.nunique(),
                        mean=val.mean(),
                        diff=(delta.sum(0) / cnt.sum(0)).mean(),
                        low=lo,
                        high=hi,
                        positive=(delta.sum(0) > 0).sum(),
                    )
                )
    return pd.DataFrame(rows)
