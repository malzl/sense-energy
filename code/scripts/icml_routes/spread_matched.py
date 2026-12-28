"""Does the reported uncertainty add predictive value beyond the median path?

Compare identical small quantile tree learners, holding the median fixed.
Use prior dates for all training. No forecasts, identifiers or labels exported.
"""

import sys

import lightgbm as lgb
import numpy as np
from spread_validation import TAU, centered, pinball, power, public, weather


def features(q, unit, kind):
    med = q[:, :, 4]
    lead = np.arange(med.shape[1])
    columns = [
        unit[:, None],
        lead[None, :],
        med,
        med.mean(1, keepdims=True),
        med.std(1, keepdims=True),
        np.diff(med, prepend=med[:, :1], axis=1),
        np.diff(med, append=med[:, -1:], axis=1),
    ]
    if kind != "point":
        width = q[:, :, -1] - q[:, :, 0]
        columns.extend([width, width.mean(1, keepdims=True)])
    if kind == "sides":
        columns.extend([med - q[:, :, 0], q[:, :, -1] - med])
    if kind in {"full", "update"}:
        columns.extend(q[:, :, j] - med for j in range(len(TAU)) if j != 4)
    assert kind in {"point", "width", "sides", "full", "update"}
    return np.stack(np.broadcast_arrays(*columns), axis=-1).reshape(-1, len(columns))


def estimate(q, y, unit, r, labels, kind):
    x = features(q, unit, kind)
    test = features(r, labels, kind)
    offset, e = centered(q, y)
    out = r - r[:, :, 4:5]
    assert x.shape[0] == y.size and np.isfinite(test).all()
    for j, tau in enumerate(TAU):
        if j == 4:
            continue
        # Same tree budget. The last variant starts at the reported quantile.
        target = e - offset[:, :, j] if kind == "update" else e
        data = lgb.Dataset(x, label=target.ravel(), categorical_feature=[0])
        learner = lgb.train(
            dict(
                objective="quantile",
                alpha=tau,
                learning_rate=0.1,
                num_leaves=8,
                min_data_in_leaf=20,
                boost_from_average=kind != "update",
                num_threads=2,
                deterministic=True,
                force_col_wise=True,
                verbosity=-1,
            ),
            data,
            num_boost_round=30,
        )
        pred = learner.predict(test, num_threads=2).reshape(out.shape[:2])
        if kind == "update":
            pred += out[:, :, j]
        out[:, :, j] = pred
    out[:, :, :4] = np.minimum(np.sort(out[:, :, :4]), 0)
    out[:, :, 5:] = np.maximum(np.sort(out[:, :, 5:]), 0)
    assert (np.diff(out, axis=2) >= 0).all() and (out[:, :, 4] == 0).all()
    return out


def compare(domain, model, name, train, test):
    q, y, unit, _, end = train
    r, t, labels, date, blocks = test
    assert end.max() < date.min() and np.all(unit >= 0) and np.all(labels >= 0)
    raw, resid = centered(r, t)
    forecasts = {"raw": raw}
    methods = ["sides"] if "--sides" in sys.argv else ["point", "width", "full", "update"]
    for method in methods:
        forecasts[method] = estimate(q, y, unit, r, labels, method)
    losses = {k: pinball(resid[:, :, None] - v).mean((1, 2)) for k, v in forecasts.items()}
    assert all(np.isfinite(s).all() for s in losses.values())
    contrasts = [
        ("point", "raw"),
        ("width", "raw"),
        ("full", "raw"),
        ("update", "raw"),
        ("width", "point"),
        ("full", "point"),
        ("full", "width"),
        ("update", "full"),
    ]
    if "--sides" in sys.argv:
        contrasts = [("sides", "raw")]
    gain = [100 * (1 - losses[a].mean() / losses[b].mean()) for a, b in contrasts]
    print(domain, model, name, len(t), *(f"{v:.6f}" for v in gain), flush=True)
    if blocks is not None:
        _, group = np.unique(blocks, return_inverse=True)
        w = np.random.default_rng(42).exponential(size=(1999, group.max() + 1))
        scores = {k: w @ np.bincount(group, weights=s) for k, s in losses.items()}
        for a, b in contrasts:
            ci = np.quantile(100 * (1 - scores[a] / scores[b]), [0.025, 0.975])
            print("#", model, name, a, "vs", b, ci.round(4))


if __name__ == "__main__":
    print(
        "domain model task n sides"
        if "--sides" in sys.argv
        else "domain model task n point width full update width_point full_point full_width update_full"
    )
    (public if "--fev" in sys.argv else weather if "--weather" in sys.argv else power)(compare)
