"""Does it help to treat widening and narrowing separately? CPU exploratory screen."""

import sys

import numpy as np
from spread_validation import (
    WEIGHTS,
    centered,
    choice,
    folds,
    pinball,
    power,
    public,
    references,
    weather,
)


def grouped(a, y, b):
    # Separate contributions for outward moves, inward moves, and the lower tail.
    outward = np.abs(b) > np.abs(a)
    totals = []
    for w in WEIGHTS:
        d = pinball(y[:, :, None] - a - w * (b - a))
        totals.append(
            np.stack([d.sum((1, 2)), (d * outward).sum((1, 2)), d[:, :, :4].sum((1, 2))], axis=1)
        )
    return np.stack(totals, axis=-1) / (a.shape[1] * a.shape[2])


def combine(a, b, move, i, j):
    w = np.where(move, WEIGHTS[i], WEIGHTS[j])
    p = (1 - w) * a + w * b
    assert np.min(np.diff(p, axis=2)) >= -1.0e-9
    assert np.max(np.abs(p[:, :, 4])) < 1.0e-10
    return p


def check():
    rng = np.random.default_rng(20261225)
    x, y = np.sort(rng.normal(size=(2, 150, 6, 9)), axis=-1)
    x = x - x[:, :, 4:5]
    y = y - y[:, :, 4:5]
    for i in range(len(WEIGHTS)):
        for j in range(len(WEIGHTS)):
            combine(x, y, abs(y) > abs(x), i, j)


def compare(domain, model, name, train, test):
    q, y, unit, start, end = train
    r, t, labels, date, blocks = test
    assert end.max() < date.min() and np.all(end >= start)
    a, err = centered(q, y)
    records = []
    for earlier, holdout in folds(start, end):
        b = references(err[earlier], unit[earlier], unit[holdout])
        records.append(grouped(a[holdout], err[holdout], b))
    if records:
        losses, wide, left = np.concatenate(records).transpose(1, 0, 2)
        cv = choice(losses)
        expand, shrink = choice(wide), choice(losses - wide)
        lower, upper = choice(left), choice(losses - left)
    else:
        cv = expand = shrink = lower = upper = 0
    z, e = centered(r, t)
    ref = references(err, unit, labels)
    outward = abs(ref) > abs(z)
    p = combine(z, ref, outward, expand, shrink)
    u = combine(z, ref, np.arange(9) < 4, lower, upper)
    c = combine(z, ref, outward, cv, cv)
    forecasts = dict(
        raw=z,
        errors=ref,
        half=(z + ref) / 2,
        cv=c,
        direction=p,
        tails=u,
        widen=combine(z, ref, outward, expand, 0),
        narrow=combine(z, ref, outward, 0, shrink),
    )
    scores = {
        key: pinball(e[:, :, None] - offset).mean((1, 2)) for key, offset in forecasts.items()
    }
    risk = np.stack(list(scores.values()), axis=1)
    assert np.isfinite(risk).all()
    np.testing.assert_allclose(
        scores["direction"] - scores["raw"],
        scores["widen"] + scores["narrow"] - 2 * scores["raw"],
        atol=1.0e-10,
    )
    gains = 100 * (1 - risk.mean(0) / scores["raw"].mean())
    print(
        domain,
        model,
        name,
        len(e),
        *(f"{v:.6f}" for v in gains),
        *(f"{WEIGHTS[w]:.2f}" for w in (cv, expand, shrink, lower, upper)),
        flush=True,
    )
    if blocks is not None:
        _, index = np.unique(blocks, return_inverse=True)
        loss = np.stack([np.bincount(index, weights=s) for s in risk.T], axis=1)
        w = np.random.default_rng(42).exponential(size=(1999, len(loss)))
        s = w @ loss
        for key in ("raw", "errors", "cv", "tails"):
            k = list(scores).index(key)
            lo, hi = np.quantile(100 * (1 - s[:, 4] / s[:, k]), [0.025, 0.975])
            print(
                "#",
                name,
                model,
                "direction vs",
                key,
                round(100 * (1 - risk[:, 4].mean() / risk[:, k].mean()), 5),
                np.round([lo, hi], 4),
            )


if __name__ == "__main__":
    check()
    print(
        "domain model task n raw errors half cv direction tails widen narrow w_cv w_expand w_shrink w_lower w_upper"
    )
    if "--weather" in sys.argv:
        weather(compare)
    elif "--fev" in sys.argv:
        public(compare)
    else:
        power(compare)
