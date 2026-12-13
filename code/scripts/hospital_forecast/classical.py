"""Last-week, exponentially smoothed seasonal profiles and site-fitted seasonal ARIMA."""

import json

import numpy as np
import pandas as pd
from design import DATES, load, positions
from windows import save_predictions


def val_score(p, k, a):
    ix, valid = positions(k)
    j = k.j.to_numpy()[:, None]
    y = a["y"][ix, j]
    ok = valid & np.isfinite(y)
    group = (
        pd.DataFrame(
            {
                "site": k.site,
                "e": np.where(ok, np.abs(p - y), 0).sum(axis=1),
                "y": np.where(ok, y, 0).sum(axis=1),
            }
        )
        .groupby("site")
        .sum()
    )
    return float((group.e / group.y.replace(0, np.nan)).mean() * 100)


def seasonal(k, a, halflife=None):
    target, _ = positions(k)
    j = k.j.to_numpy()[:, None]
    if halflife is None:
        return a["hist"][target - 336, j]
    weights = 2 ** (-np.arange(8) / halflife)
    return sum(a["hist"][target - 336 * w, j] * weights[w - 1] for w in range(1, 9)) / weights.sum()


def sarima(k, a, period, start, end):
    # (1,0,0)(0,1,0)_m, conditional least squares on original contiguous observations.
    dates = (
        pd.to_datetime(a["utc"], unit="ns", utc=True)
        .tz_convert("Europe/London")
        .tz_localize(None)
        .normalize()
    )
    y = a["y"][(dates >= start) & (dates <= end)]
    d = y[period:] - y[:-period]
    xx, yy = d[:-1], d[1:]
    ok = np.isfinite(xx) & np.isfinite(yy)
    den = np.where(ok, xx**2, 0).sum(axis=0, dtype="float64")
    phi = np.clip(
        np.where(ok, xx * yy, 0).sum(axis=0, dtype="float64") / np.maximum(den, 1e-8), -0.99, 0.99
    )
    j = k.j.to_numpy()
    last = k["last"].to_numpy()
    h = int((k["first"] + k.n - 1 - k["last"]).max())
    pred = np.empty((len(k), h))
    delta = a["hist"][last, j] - a["hist"][last - period, j]
    for step in range(1, h + 1):
        base = a["hist"][last + step - period, j] if step <= period else pred[:, step - period - 1]
        pred[:, step - 1] = base + delta * phi[j] ** step
    ix, _ = positions(k)
    return np.maximum(np.take_along_axis(pred, ix - last[:, None] - 1, axis=1), 0)


def run(study):
    out, k, a = load(study)
    val = k[k.split.eq("validation")]
    test = k[k.split.eq("test")]
    scores = {}
    for name, grid, func in [
        ("ema", [0.5, 1, 2, 4, 8], lambda frame, c: seasonal(frame, a, c)),
        ("sarima", [48, 336], lambda frame, c: sarima(frame, a, c, *DATES[study][:2])),
    ]:
        losses = {c: val_score(func(val, c), val, a) for c in grid}
        best = min(losses, key=losses.get)
        save_predictions(out, name, func(test, best))
        scores[name] = {"grid": losses, "selected": best}
    save_predictions(out, "last_week", seasonal(test, a))
    (out / "classical_validation.json").write_text(json.dumps(scores, indent=2))
    print(study, scores, flush=True)


if __name__ == "__main__":
    for study in DATES:
        run(study)
