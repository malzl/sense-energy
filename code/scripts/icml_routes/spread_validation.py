"""Chronological outer split. Evaluate the source of uncertainty around the same median.

No forecast data saved. Weather inputs contain ECMWF open data.
"""

import sys

import numpy as np
from duration_data import PUBLIC, ROOT, TEMP, tasks, weekly
from fev_split import _dates, _specs, splits
from spread_parts import LEVELS, TAU, deciles, empirical, pinball

WEIGHTS = np.linspace(0, 1, 21)


def references(error, unit, target_unit):
    pooled = empirical(error)
    ref = np.empty((len(target_unit), *pooled.shape))
    for key in np.unique(target_unit):
        same = unit == key
        count = same.sum()
        v = count / (count + 8)
        ref[target_unit == key] = (
            pooled if not count else v * empirical(error[same]) + (1 - v) * pooled
        )
    return ref


def centered(q, y):
    return q - q[:, :, 4:5], y - q[:, :, 4]


def curves(offset, resid, reference):
    diff = reference - offset
    base = resid[:, :, None] - offset
    return np.stack([pinball(base - w * diff).mean((1, 2)) for w in WEIGHTS], axis=1)


def folds(start, end):
    dates = np.unique(start)
    if len(dates) < 2:
        return
    for part in np.array_split(dates, min(5, len(dates))):
        test = np.isin(start, part)
        # Exclude intersecting outcomes even when window dates vary by item.
        train = (end < start[test].min()) | (start > end[test].max())
        if train.sum() >= 4:
            yield train, test


def choice(scores):
    """Minimise pooled validation loss. Break numerical ties towards no change."""
    risk = scores.mean(0)
    return int(np.where(risk <= risk.min() + 1.0e-12)[0][0])


def validate(q, y, idx, start, end):
    z, e = centered(q, y)
    records = []
    past = references(e, idx, idx)
    same = choice(curves(z, e, past))
    final = 0
    for train, test in folds(start, end):
        ref = references(e[train], idx[train], idx[test])
        loss = curves(z[test], e[test], ref)
        records.append(loss)
        if start[test].max() == start.max():
            assert end[train].max() < start[test].min()
            final = choice(loss)
    if records:
        cv = choice(np.concatenate(records))
        # Stress one period at a time. Choose the largest empirically stable
        # improvement on the least favourable fold, relative to leaving it alone.
        risk = np.stack([r.mean(0) for r in records])
        relative = risk / (risk[:, 0:1] + 1.0e-12)
        robust = choice(relative.max(0, keepdims=True))
    else:
        cv = robust = 0
    return {
        "raw": 0,
        "errors": 20,
        "half": 10,
        "same": same,
        "last": final,
        "cv": cv,
        "stable": robust,
    }


def compare(domain, model, name, train, test):
    q, y, unit, start, end = train
    r, t, labels, date, blocks = test
    assert end.max() < date.min() and np.all(end >= start)
    weights = validate(q, y, unit, start, end)
    z, e = centered(r, t)
    ref = references(y - q[:, :, 4], unit, labels)
    scores = curves(z, e, ref)
    assert np.isfinite(scores).all()
    # Flags for apparent benefit, calibration reversal, and hindsight upper comparator.
    weights["oracle"] = choice(scores)
    risk = scores.mean(0)
    assert np.all(np.diff(risk, n=2) > -1.0e-8)
    gains = [100 * (1 - risk[w] / risk[0]) for w in weights.values()]
    print(
        domain,
        model,
        name,
        len(e),
        len(np.unique(start)),
        *(f"{v:.5f}" for v in gains),
        *(f"{WEIGHTS[w]:.2f}" for w in list(weights.values())[3:]),
        flush=True,
    )
    if blocks is not None:
        _, index = np.unique(blocks, return_inverse=True)
        loss = np.stack([np.bincount(index, weights=s) for s in scores.T], axis=1)
        w = np.random.default_rng(42).exponential(size=(1999, len(loss)))
        s = w @ loss
        for key in ("raw", "errors", "half", "same", "last"):
            lo, hi = np.quantile(
                100 * (1 - s[:, weights["cv"]] / s[:, weights[key]]), [0.025, 0.975]
            )
            print(
                "#",
                name,
                model,
                "cv vs",
                key,
                round(100 * (1 - risk[weights["cv"]] / risk[weights[key]]), 4),
                np.round([lo, hi], 4),
            )


def power(compare=compare):
    for name in ("sites",) if "--sense" in sys.argv else PUBLIC:
        for model in ["PathFM", "Chronos2-history"]:
            inputs = []
            for part in ("train", "test"):
                x, y, idx, block = weekly(name, part, model)
                if name == "sites" and part == "train":
                    # Calendar block indices restart at zero in the clinical test period.
                    block = block - block.max() - 1
                inputs.append((deciles(x), y, idx, block, block))
                del x
            compare("SENSE" if name == "sites" else "Power", model, name, *inputs)


def weather(compare=compare):
    from weather_paths import panels

    for name, x, y, unit, issue in panels():
        hour = issue.astype("datetime64[h]").astype(int)
        idx = unit * 24 + hour % 24
        data = deciles(x)
        if name == "IFS-fit":
            train = (data, y, idx, hour, hour + 48)
        else:
            compare("Weather", name, "air", train, (data, y, idx, hour, (hour - hour.min()) // 168))


def public(compare=compare):
    masks = splits()
    spec = _specs()
    indices = np.argmin(abs(np.array(LEVELS)[None, :] - TAU[:, None]), axis=1)
    np.testing.assert_allclose(np.array(LEVELS)[indices], TAU)
    for name, _family, sel, _ctx, y, _ in tasks():
        if name not in masks:
            continue
        train, test = masks[name]
        path = ROOT / f"experiments/icml_scout/public/data/{name}.npz"
        with np.load(path) as f:
            scale = f["se"][sel]
        start, end = _dates(path, spec[name], False)
        valid = np.isfinite(scale) & (scale > 0)
        train, test = train & valid, test & valid
        scale = np.where(valid, scale, 1.0)
        assert not np.any(train & test) and train.any() and test.any()
        for model, kind in [("PathFM", "paths"), ("Chronos3", "margins")]:
            with np.load(TEMP / f"{kind}_{name}.npz") as f:
                np.testing.assert_array_equal(f["sel"], sel)
                x = f["forecast"].astype(float)
            q = deciles(x) if kind == "paths" else np.sort(x[:, 0], axis=-1)[:, :, indices]
            q = q / scale[:, None, None]
            norm = y / scale[:, None]
            idx = np.zeros(len(y), int)
            compare(
                "FEV",
                model,
                name,
                (q[train], norm[train], idx[train], start[train], end[train]),
                (q[test], norm[test], idx[test], start[test], None),
            )


if __name__ == "__main__":
    print(
        "domain model task n periods raw errors half same last cv stable oracle w_same w_last w_cv w_stable w_oracle",
        flush=True,
    )
    if "--weather" in sys.argv:
        weather()
    elif "--fev" in sys.argv:
        public()
    else:
        power()
