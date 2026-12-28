"""Path assignment from seasonal and ridge forecast errors, CPU only.

All base templates are constructed solely from completed measurement history.
PathFM appears only as an independent comparison and is never used in fitting.
"""

import os
import sys
from pathlib import Path

os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    PYTHONDONTWRITEBYTECODE="1",
)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import combine_paths as cp
import fresh
import numpy as np
import pandas as pd
from streams import CACHE, LEVELS, Q13, V2, hospital, public, quantiles

cp.HERE = HERE


def predictions(history, starts, horizon, period, skip, outcomes, valid):
    """Fit the direct autoregression from earlier completed forecast blocks.

    Each origin predicts all leads together with common ridge coefficients.
    'starts' indexes the first forecast value. The last observed value is at
    starts - skip - 1. 'outcomes' stops before the last forecast block.
    'valid' marks fully observed historical blocks.
    """
    assert np.all(np.diff(starts) == horizon)
    assert outcomes.shape == (len(history), len(starts) - 1, horizon)
    assert valid.shape == outcomes.shape[:2]
    h = horizon
    base = starts - skip
    assert np.all(base >= period * 4)
    t = starts[:, None] + np.arange(h)
    last_season = t - period * ((np.arange(h) + skip) // period + 1)
    assert np.all(last_season < base[:, None]) and np.all(last_season - 3 * period >= 0)
    # Forecast the entire window from one origin, even when it exceeds one period.
    recent = history[:, last_season]
    seasonal = sum(history[:, last_season - k * period] for k in range(4)) / 4
    local = history[:, base - 1, None]
    width = min(h, period)
    idx = base[:, None] - np.arange(1, width + 1)
    offset = np.mean(history[:, idx] - history[:, idx - period], axis=-1, keepdims=True)
    trend = seasonal + offset
    # Relative to the four-season baseline, use last measurement, most recent
    # seasonal observation and the adjustment for the local change in level.
    feats = np.stack([local - seasonal, recent - seasonal, trend - seasonal], axis=-1)
    target = outcomes - seasonal[:, :-1]
    assert np.isfinite(feats).all()
    # Only historic blocks with final value strictly before the first missing
    # observation may enter the training examples for any given forecast.
    stop = np.searchsorted(starts[:-1] + h, base, side="right")
    assert np.all((stop == 0) | (starts[np.maximum(stop - 1, 0)] + h <= base))

    def sums(arr):
        a = np.where(valid[..., None, None], arr, 0)
        return np.concatenate([np.zeros_like(a[:, :1]), a.cumsum(axis=1)], axis=1)[:, stop]

    reg = feats[:, :-1]
    gram = sums(reg.swapaxes(-1, -2) @ reg)
    rhs = sums(reg.swapaxes(-1, -2) @ target[..., None])
    prior = np.array([0.15, 0.20, 0.10])[:, None]
    penalty = 0.1 * gram.trace(axis1=-2, axis2=-1)[..., None, None] / 3 + 1.0e-12
    beta = np.linalg.solve(gram + np.eye(3) * penalty, rhs + prior * penalty)
    ridge = seasonal + (feats @ beta)[..., 0]
    assert np.isfinite(ridge).all()
    return dict(Seasonal=seasonal, Ridge=ridge)


def templates(history, starts, h, p, skip, obs, valid, n, donor_mask=None):
    fc = predictions(history, starts, h, p, skip, obs, valid)
    # Keep the n most recent eligible earlier forecast errors as *whole* paths.
    use = valid & ((starts[:-1] + h) <= (starts[-1] - skip))
    if donor_mask is not None:
        use &= donor_mask
    assert np.all(use.sum(1) >= n)
    ids = np.sort(np.where(use, np.arange(len(starts) - 1), -1), axis=1)[:, -n:]
    assert (ids >= 0).all() and (starts[ids] + h <= starts[-1] - skip).all()
    pick = lambda v: np.take_along_axis(v, ids[:, :, None], axis=1)
    prior = pick(obs)
    errors = {k: prior - pick(v[:, :-1]) for k, v in fc.items()}
    draws = {k: v[:, -1:] + errors[k] for k, v in fc.items()}
    draws["History"] = prior
    assert all(np.isfinite(v).all() for v in draws.values())
    return draws


def sources():
    for g, (name, ctx, truth, p, group) in zip(public(), fresh.batches(), strict=True):
        assert g["name"] == name and g["group"] == group
        n = 16
        b, h = truth.shape
        scale = np.abs(ctx[:, : -16 * h]).mean(1)
        np.testing.assert_array_equal(g["y"], truth / scale[:, None])
        series = ctx / scale[:, None]
        length = series.shape[1]
        starts = np.arange(length, 4 * p - 1, -h)[::-1]
        obs = series[:, starts[:-1, None] + np.arange(h)]
        assert starts[-1] == series.shape[1] and np.isfinite(obs).all()
        inputs = (series, starts, h, p, 0, obs, np.ones(obs.shape[:2], dtype=bool), n)
        paths = templates(*inputs)
        np.testing.assert_array_equal(paths["History"], g["recent"])
        yield g, paths
    index = pd.read_parquet(CACHE / "cases.parquet")
    sites = pd.read_csv(V2 / "roster.csv").set_index("j")
    with np.load(V2 / "panel.npz") as data:
        raw = data["y"]
        hist = data["hist"]
        labels = pd.DatetimeIndex(data["day"][::48])
        safe = ~data["clock_change"][::48]
    np.testing.assert_array_equal(hist[np.isfinite(raw)], raw[np.isfinite(raw)])
    dates = []
    total = 0
    for g in hospital():
        j = g["name"]
        ix = g["subset"]
        sc = sites.loc[j, "scale_kwh"]
        look = pd.Timestamp("2025-06-01") + pd.to_timedelta(g["dates"][ix], unit="D")
        dates.extend(look)
        total += len(look)
        tab = index[index.j.eq(j)].set_index("day").loc[look]
        start = tab["first"].to_numpy()
        end = tab["last"].to_numpy()
        assert np.all(start - end == 16)
        np.testing.assert_array_equal(start, 48 * labels.get_indexer(look))
        np.testing.assert_allclose(raw[start[:, None] + np.arange(48), j] / sc, g["y"][ix])
        # Include 180 calendar days for the ridge regression. History stops strictly
        # at the issue time and omits the 15 unavailable half-hours of that day.
        h = 48
        p = 336
        n = 28
        skip = 15
        length = 180 * h + 4 * p + 48
        first = start - length
        idx = first[:, None] + np.arange(length - skip)
        assert np.all(first >= 0)
        np.testing.assert_array_equal(idx[:, -1], end)
        train = hist[idx, j].astype(float) / sc
        starts = np.arange(length, 4 * p + skip - 1, -h)[::-1]
        yy = first[:, None] + starts[:-1]
        complete = yy + h <= start[:, None] - skip
        # Exclude the incomplete issue day already at array construction.
        assert np.all(complete[:, :-1]) and not complete[:, -1].any()
        yi = yy[:, :-1, None] + np.arange(h)
        assert np.all(yi[:, :, -1] <= end[:, None])
        obs = raw[yi, j].astype(float) / sc
        obs = np.concatenate([obs, np.full_like(obs[:, :1], np.nan)], axis=1)
        ok = np.isfinite(obs).all(2) & safe[yy // h] & complete
        eligible = index[index.j.eq(j) & index.observed.eq(48) & ~index.clock_change]
        paths = templates(
            train, starts, h, p, skip, obs, ok, n, np.isin(yy, eligible["first"].to_numpy())
        )
        available = np.sort(eligible["first"].to_numpy())
        donors = available[
            np.searchsorted(available + 47, end, side="right")[:, None] + np.arange(-28, 0)
        ]
        assert np.all(donors + 47 <= end[:, None])
        np.testing.assert_array_equal(
            paths["History"], raw[donors[:, :, None] + np.arange(48), j].astype(float) / sc
        )
        np.testing.assert_allclose(paths["History"][:, -16:], g["recent"][ix])
        yield g, paths
    assert total == 1540 and len(set(dates)) == 306


def dual(x, q):
    # The current ensemble differs from the earlier errors only by a shared
    # location term at each lead. Consequently its column correlations
    # equal the empirical correlations of the actual historical errors.
    a = x - x.mean(1, keepdims=True)
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1.0e-12)
    C = a.transpose(0, 2, 1) @ a
    idx = np.arange(x.shape[-1])
    C[:, idx, idx] = 1
    d, v = np.linalg.eigh(C)
    root = (v * np.sqrt(d.clip(min=0))[:, None]) @ v.transpose(0, 2, 1)
    return cp.assign(x + (cp.assign(x, q) - x) @ root, q)


def scores(g, paths, weather=False):
    ix = g["subset"]
    n = paths["Ridge"].shape[1]
    obs = g["y"][ix]
    m = obs.shape[1]
    s = g["source"] == "SENSE"
    if weather:
        sets = {"Weather": quantiles(g["mixed"][ix], n, Q13)}
    else:
        raw = g["q"][ix, :m]
        q = quantiles(raw, n)
        lo = raw[..., np.argmin(np.abs(LEVELS - 0.05))]
        hi = raw[..., np.argmin(np.abs(LEVELS - 0.95))]
        sets = {"Full": q, "Capped": np.clip(q, lo[:, None], hi[:, None])}
    d = {}

    def score(name, x):
        if s:
            x = x.clip(min=0)
        assert np.isfinite(x).all()
        a = cp.crps(cp.primary(x), cp.primary(obs))
        b = cp.crps(cp.extra(x), cp.extra(obs))

        # One two-period change is defined at every horizon in this experiment.
        def changes(y):
            z = np.diff(y, axis=-1)
            return np.stack(
                [z.max(-1), -z.min(-1), np.abs(y[..., 2:] - y[..., :-2]).max(-1)], axis=-1
            )

        c = cp.crps(changes(x), changes(obs))
        d[name] = dict(
            step=a[:, :m].mean(-1),
            peak=a[:, -1],
            total=a[:, m],
            combined=a @ cp.weights(m),
            ramp=b[:, 2],
            peak_time=b[:, 4],
            rise=c[:, 0],
            fall=c[:, 1],
            two_step=c[:, 2],
        )

    score("PathFM", g["path"])
    for k, x in paths.items():
        score(k, x)
    for label, q in sets.items():
        for k, x in paths.items():
            ranks = cp.assign(x, q)
            exact = cp.exact(x, q)
            rough = lambda a: (np.diff(a - x, axis=-1) ** 2).sum((1, 2))
            assert np.all(rough(exact) <= rough(ranks) * (1 + 1e-8) + 1e-8)
            score(f"{label} {k} ranks", ranks)
            score(f"{label} {k} exact", exact)
            if k != "History":
                y = dual(x, q)
                np.testing.assert_array_equal(np.sort(y, axis=1), q)
                score(f"{label} {k} dual", y)
        # These two rows reproduce the reference results independently.
        score(f"{label} PathFM ranks", cp.assign(g["path"], q))
        score(f"{label} PathFM exact", cp.exact(g["path"], q))
        for k, v in d.items():
            if k.startswith(label):
                np.testing.assert_allclose(
                    v["step"], d[f"{label} PathFM ranks"]["step"], atol=2.0e-10
                )
    return dict(
        name=g["name"],
        source=g["source"] + ("_weather" if weather else "_classical"),
        group=g["group"],
        dates=g["dates"][ix],
        metrics=d,
        draws=n,
    )


def run():
    data = []
    weather = []
    for i, (g, x) in enumerate(sources()):
        if i == 24:
            cp.report(data)
            data = []
        if g["source"] == "SENSE":
            weather.append(scores(g, x, True))
        data.append(scores(g, x))
    assert len(data) == len(weather) == 77
    cp.report(data)
    cp.report(weather)
    for src, label in [("Public", "classical"), ("SENSE", "classical"), ("SENSE", "weather")]:
        table = pd.read_csv(HERE / f"{src}_{label}_transfer.csv")
        base = pd.read_csv(HERE.parents[1] / f"{src}_suppliers_transfer.csv")
        for metric in ["step", "peak", "ramp", "combined"]:
            for name, key in (
                [("Weather", "Large temp")]
                if label == "weather"
                else [("Full", "Base full"), ("Capped", "Base trimmed")]
            ):
                t = table.loc[
                    (table.metric == metric)
                    & (table.reference == f"{name} PathFM ranks")
                    & (table.method == f"{name} PathFM exact")
                ]
                r = base.loc[
                    (base.metric == metric)
                    & (base.reference == f"{key} ranks")
                    & (base.method == f"{key} exact")
                ]
                np.testing.assert_allclose(
                    t[["gain", "lo", "hi"]], r[["gain", "lo", "hi"]], atol=1.1e-6
                )
    print("All reference contrasts and marginals verified.")


if __name__ == "__main__":
    run()
