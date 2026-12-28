"""Reproduce the past-only time step selection and comparisons from score arrays."""

import argparse
import os
from datetime import datetime, timedelta

os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
)
import numpy as np
import pandas as pd
from run_grid import (
    FACTORS,
    HORIZON,
    HOURS,
    INITIAL,
    LABELS,
    ORIGINS,
    OUT,
    PANELS,
    panel,
    path,
    samples,
)

DRAWS = 3999
assert (np.diff(ORIGINS) >= 4 * max(HOURS)).all()


def seasonal(x, r, lag):
    """Same phase at past multiples of a day. Interpolate the recorded block means."""
    back = x[:, ::-1]
    j = lag * 24 / r - np.arange(1, 5)
    assert (j >= 0).all() and (j <= back.shape[1] - 1).all()
    lo = np.floor(j).astype(int)
    weight = j - lo
    return (1 - weight) * back[:, lo] + weight * back[:, np.ceil(j).astype(int)]


def empirical(x, y):
    """CRPS of an empirical distribution with equally weighted atoms and median error."""
    z = np.sort(x, axis=-1)
    n = z.shape[-1]
    a = np.abs(z - y[..., None]).mean(-1)
    d = (z * ((2 * np.arange(n) + 1) / n - 1)).mean(-1)
    score = a - d
    mae = abs(np.median(z, axis=-1) - y)
    return np.stack((score, score, score, mae), axis=-1)


def lag_features(x, r):
    # The fourth seven-hour block falls beyond a 24-hour lead, so use lag two there.
    latest = np.ceil(np.arange(1, 5) * r / 24)
    history = np.stack([seasonal(x, r, latest + u) for u in range(12)], axis=-1)
    weekly = seasonal(x, r, 7)
    return history, weekly


def ridge_predict(features, truth, warmup=8, penalty=0.05):
    """Pooled direct ridge by lead fitted to previous issuances, with fixed penalty."""
    nt, n, h, _ = features.shape
    out = np.full((nt, n, h), np.nan)
    for t in range(warmup, nt):
        for k in range(h):
            a = features[:t, :, k].reshape(t * n, -1)
            y = truth[:t, :, k].ravel()
            loc = a.mean(0)
            std = np.maximum(a.std(0), 1e-8)
            u = (a - loc) / std
            coef = np.linalg.solve(
                u.T @ u / (t * n) + penalty * np.eye(u.shape[1]), u.T @ (y - y.mean()) / (t * n)
            )
            out[t, :, k] = y.mean() + ((features[t, :, k] - loc) / std) @ coef
    return out


def calibrated(truth, point, warmup):
    """Each series and lead uses only its own previous out-of-sample residuals."""
    n, m, h = truth.shape
    out = np.full((n, m, h, 4), np.nan)
    for t in range(warmup + 1, n):
        residuals = (truth[warmup:t] - point[warmup:t]).transpose(1, 2, 0)
        out[t] = empirical(point[t, ..., None] + residuals, truth[t])
    return out


def controls(hourly, scale, r):
    """Seasonal and ridge forecasts receive only historical coarse readings."""
    x, y, _ = samples(hourly, r)
    n = len(hourly)
    start = 8
    units = np.tile(scale, len(ORIGINS))[:, None]
    x = x / units
    y = y / units
    history, week = lag_features(x, r)
    # Aggregating only completed blocks ensures that none of these features uses a future label.
    z = np.concatenate(
        (
            history[..., :3],
            week[..., None],
            history.mean(-1, keepdims=True),
            history.std(-1, keepdims=True),
            np.broadcast_to(x[:, None, -2:], (len(x), 4, 2)),
        ),
        axis=-1,
    )
    feature = z.reshape(len(ORIGINS), n, 4, -1)
    truth = y.reshape(len(ORIGINS), n, 4)
    point = ridge_predict(feature, truth, warmup=start)
    day = history[..., 0].reshape(len(ORIGINS), n, 4)
    week = week.reshape(len(ORIGINS), n, 4)
    seasonal_score = empirical(history, y).reshape(len(ORIGINS), n, 4, 4)
    return {
        k: v * 100
        for k, v in {
            "seasonal": seasonal_score,
            "lag_day": empirical(day[..., None], truth),
            "lag_week": empirical(week[..., None], truth),
            "cal_day": calibrated(truth, day, 0),
            "cal_week": calibrated(truth, week, 0),
            "ridge": calibrated(truth, point, start),
        }.items()
    }


def load(name, scale, r, f):
    data = np.load(path(name, r, f), allow_pickle=False)
    assert data.shape == (len(ORIGINS), len(scale), 4, len(LABELS))
    assert np.isfinite(data).all() and data.min() >= -1e-8
    return 100 * data / scale[None, :, None, None]


def indices(matrix, start=INITIAL, subset=None, per_series=False, frozen=False):
    """Rows are issue dates. Choose among factors using scores through date t-1 only."""
    pool = np.arange(matrix.shape[-1]) if subset is None else np.asarray(subset)
    losses = matrix[..., pool]
    if not per_series:
        losses = losses.mean(axis=1)
    past = np.cumsum(losses, axis=0)[start - 1 : -1]
    idx = pool[past.argmin(axis=-1)]
    return np.broadcast_to(idx[:1], idx.shape) if frozen else idx


def weights(n, block):
    assert n % block == 0
    z = np.random.default_rng([391, block]).exponential(size=(DRAWS, n // block))
    z = np.repeat(z, block, axis=1)
    return z / z.sum(1, keepdims=True)


def interval(delta):
    return np.percentile(delta, [2.5, 97.5])


def summary(name, r, h, count, scale, forecasts, baselines, first_date):
    n = len(scale)
    nt = len(ORIGINS)
    factors = np.array(FACTORS)
    slot24 = FACTORS.index(r)
    slot48 = FACTORS.index(2 * r)
    # Time x series x factor x metric. Every training choice uses the same metric and target set.
    z = np.stack([forecasts[f][:, :, :h].mean(2) for f in FACTORS], axis=2)
    s = z[..., 0]
    later = np.arange(INITIAL, nt)
    selections = {
        "rolling": indices(s),
        "frozen": indices(s, frozen=True),
        "two_scales": indices(s, subset=[slot24, slot48]),
        "per_series": indices(s, per_series=True),
    }
    methods = {
        "direct": z[later, :, 0],
        "slots24": z[later, :, slot24],
        "slots48": z[later, :, slot48],
        "original": forecasts[0][later, :, :h].mean(2),
    }
    for key in ["rolling", "frozen", "two_scales"]:
        methods[key] = z[later, :, selections[key]]
    methods["per_series"] = z[later[:, None], np.arange(n)[None, :], selections["per_series"]]
    for key in baselines:
        methods[key] = baselines[key][later, :, :h].mean(2)
    # Use origins 12 to 23 to compare six controls once they all have residual histories.
    ctrl_keys = list(baselines)
    loss = np.stack([v[:, :, :h, 0].mean(2) for v in baselines.values()], axis=-1)
    assert np.isfinite(loss[12:]).all()
    ctrl = indices(loss[12:], start=INITIAL - 12)
    ctrl_eval = np.stack([methods[k] for k in ctrl_keys], axis=1)
    methods["control_choice"] = ctrl_eval[np.arange(len(later)), ctrl]
    oracle_idx = s[later].mean((0, 1)).argmin()
    info = dict(
        source=name,
        series=n,
        grid_hours=r,
        target_blocks=h,
        hours=h * r,
        variant=count,
        origins=len(later),
        cases=n * len(later),
        targets=n * len(later) * h,
    )
    byfactor = []
    for j, f in enumerate(factors):
        v = z[later, :, j]
        byfactor.append(
            dict(
                **info,
                factor=f,
                slots_per_day=24 * f / r,
                initial_crps=s[:INITIAL, :, j].mean(),
                crps=v[..., 0].mean(),
                lower=v[..., 1].mean(),
                upper=v[..., 2].mean(),
                mae=v[..., 3].mean(),
                chosen=int((selections["rolling"] == j).sum()),
                chosen_per_series=int((selections["per_series"] == j).sum()),
            )
        )
    perdate = []
    for k, i in enumerate(later):
        assert selections["rolling"][k] == s[:i].mean((0, 1)).argmin()
        perdate.append(
            dict(
                **info,
                origin=i,
                stamp=first_date + timedelta(hours=int(ORIGINS[i])),
                past_origins=i,
                factor=factors[selections["rolling"][k]],
                frozen=factors[selections["frozen"][k]],
                two_factor_choice=factors[selections["two_scales"][k]],
                best_fixed_afterwards=factors[oracle_idx],
                control=ctrl_keys[ctrl[k]],
                **{m + "_crps": a[k, :, 0].mean() for m, a in methods.items()},
            )
        )
    table = []
    for m, a in methods.items():
        assert a.shape == (len(later), n, 4) and np.isfinite(a).all()
        table.append(dict(**info, method=m, **dict(zip(LABELS, a.mean((0, 1)), strict=True))))
    pairs = []
    selected = {
        key: (value[:, None] if value.ndim == 1 else value) for key, value in selections.items()
    }
    selected.update(slots24=slot24, slots48=slot48, direct=0)
    for a, b in [("rolling", m) for m in methods if m != "rolling"] + [
        ("frozen", "direct"),
        ("two_scales", "direct"),
        ("per_series", "direct"),
        ("slots24", "direct"),
        ("slots48", "direct"),
        ("slots24", "slots48"),
        ("per_series", "rolling"),
    ]:
        alt = methods[a]
        base = methods[b]
        v = alt.mean(1)
        u = base.mean(1)
        gain = 100 * (1 - v[:, 0].mean() / u[:, 0].mean())
        stats = {}
        for block in (8, 4):
            w = weights(len(later), block)
            lo, hi = interval(100 * (1 - (w @ v[:, 0]) / (w @ u[:, 0])))
            stats[f"lo{block}"] = lo
            stats[f"hi{block}"] = hi
        # Identical chosen factors share the same forecast and coupling. Their score
        # difference is exactly zero regardless of the within-block dependence.
        upper = alt[..., 2] - base[..., 1]
        lower = alt[..., 1] - base[..., 2]
        if a in selected and b in selected:
            same = selected[a] == selected[b]
            upper = np.where(same, 0, upper)
            lower = np.where(same, 0, lower)
        assert np.all(upper + 1e-8 >= alt[..., 0] - base[..., 0])
        assert np.all(lower - 1e-8 <= alt[..., 0] - base[..., 0])
        pairs.append(
            dict(
                **info,
                method=a,
                reference=b,
                gain=gain,
                **stats,
                mae_gain=100 * (1 - v[:, 3].mean() / u[:, 3].mean()),
                diff=u[:, 0].mean() - v[:, 0].mean(),
                diff_lower=-upper.mean(),
                diff_upper=-lower.mean(),
                wins_series_bound=int((upper.mean(0) < 0).sum()),
                wins_series=int((alt[:, :, 0].mean(0) < base[:, :, 0].mean(0)).sum()),
                wins_dates=int((v[:, 0] < u[:, 0]).sum()),
            )
        )
    return dict(scores=table, pairs=pairs, factors=byfactor, choices=perdate)


def evaluate(name):
    hourly, scale = panel(name)
    start = datetime(PANELS[name][1], 1, 1)
    results = {}
    for r in HOURS:
        forecasts = {f: load(name, scale, r, f) for f in [0, *FACTORS]}
        baselines = controls(hourly, scale, r)
        for setting, h in [("matched", HORIZON[r]), ("four", 4)]:
            tables = summary(name, r, h, setting, scale, forecasts, baselines, start)
            for k, rows in tables.items():
                results.setdefault(k, []).extend(rows)
    for key, rows in results.items():
        pd.DataFrame(rows).to_csv(OUT / f"{name}_{key}.csv", index=False)
    df = pd.DataFrame(results["pairs"])
    picked = df[
        (df.variant == "matched")
        & (df.method == "rolling")
        & df.reference.isin(
            ["direct", "slots24", "slots48", "seasonal", "ridge", "control_choice", "two_scales"]
        )
    ]
    print(
        picked[
            [
                "source",
                "grid_hours",
                "reference",
                "gain",
                "lo8",
                "hi8",
                "wins_series",
                "mae_gain",
                "diff_lower",
            ]
        ]
        .round(2)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=list(PANELS))
    args = parser.parse_args()
    for name in [args.source] if args.source else PANELS:
        evaluate(name)
