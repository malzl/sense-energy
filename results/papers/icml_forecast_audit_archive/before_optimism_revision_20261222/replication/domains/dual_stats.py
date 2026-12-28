"""Paired uncertainty over series, dates and repetitions."""

import numpy as np
from comparison_checks import repeat_draws, N

rng = np.random.default_rng(20261221)
WEIGHTS = rng.multinomial(4, [0.25] * 4, size=N)


def boot(x, meta):
    t = repeat_draws(x, *meta, WEIGHTS)
    return np.vstack([t[0], x.mean(1), t[N + 1 :]])


def band(x):
    return [x[0], *np.percentile(x[5:], [2.5, 97.5]), x[1:5].min(), x[1:5].max()]


def summarise(q):
    e, m, x, y = q.T
    re = x - e
    rm = y - m
    gap = re - rm
    v = x - y
    apparent = e - m
    rel = 100 * (m / e - y / x)
    assert np.all(e > 0) and np.all(x > 0)
    np.testing.assert_allclose(v - gap, apparent, atol=2e-10)
    np.testing.assert_allclose(rel, 100 * (gap - re * v / x) / e, atol=2e-10)
    assert np.array_equal((v > 0) & (gap > v), (v > 0) & (apparent < 0))
    out = dict(
        early_train=e,
        late_train=m,
        early_hold=x,
        late_hold=y,
        R_early=re,
        R_mid=rm,
        difference=gap,
        value=v,
        apparent=apparent,
        train=100 * apparent / e,
        held=100 * v / x,
        gap_pp=rel,
    )
    if band(re)[1] > 0 and np.all(re > 0):
        out["retained_pct"] = 100 * rm / re
        np.testing.assert_allclose(re * (1 - rm / re), gap, atol=2.0e-10)
    return out


def record(rows, prefix, metrics):
    for k, v in metrics.items():
        rows.append([*prefix, k, *band(v)])
