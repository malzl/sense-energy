"""Simulated daily peak reservation on development data only, no monetary estimates.

For each unit of excess reservation charge 1 and for each unit of shortfall
charge tau/(1-tau). The optimal action under a predictive CDF is its lower
tau quantile. The baseline empirical residual CDF and the intercept-only
direct cost minimizer give exactly the same decision.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from experiments import OUT, boot
from hierarchy import public, sense, summarize
from weather_pilot import START, STOP

WINDOW = 84
MIN_HISTORY = 28
TAUS = np.array([0.90, 0.95])
PENALTY = 0.15


def empirical(x, n):
    ordered = np.sort(x, axis=1)
    return np.take_along_axis(ordered, np.ceil(n[:, None] * TAUS).astype(int) - 1, axis=1)


def conditional(x, z, history, target, mask, steps=300):
    """Fit standardized ridge and decision-specific regression on identical examples."""
    n = mask.sum(1)
    original_x, original_z = x, z

    def mean(a):
        return np.einsum("nm,nmp->np", mask, a) / n[:, None]

    avg = mean(x)
    std = np.maximum(np.sqrt(mean((x - avg[:, None]) ** 2)), 1e-5)
    x = (x - avg[:, None]) / std[:, None]
    z = (z - avg) / std
    a = mean(history[..., None])[:, 0]
    b = np.maximum(np.sqrt(mean(((history - a[:, None]) ** 2)[..., None])[:, 0]), 1e-5)
    r = (history - a[:, None]) / b[:, None]
    x = np.concatenate([np.ones((*x.shape[:2], 1)), x], 2) * mask[..., None]
    z = np.column_stack([np.ones(len(n)), z])
    r = r * mask
    p = x.shape[-1]
    penalty = np.eye(p)
    penalty[0, 0] = 0
    xt = x.swapaxes(1, 2)
    transform = np.linalg.solve(xt @ x + n[:, None, None] * PENALTY * penalty, xt)
    beta = (transform @ r[..., None])[..., 0]
    # Each complete empirical distribution uses the same ridge fit and
    # leave-one-out residuals for both quantiles, with no tail-specific fit.
    leverage = (transform.swapaxes(1, 2) * x).sum(-1)
    error = (r - (x @ beta[..., None])[..., 0]) / (1 - leverage)
    pred = (z * beta).sum(1)
    plug = pred[:, None] + empirical(np.where(mask, error, np.inf), n)

    # ADMM for mean pinball loss + lambda/2 times squared slopes.
    # Split the residual from the unpenalized intercept and linear predictor.
    u = np.zeros((*r.shape, len(TAUS)))
    v = np.repeat(r[..., None], len(TAUS), axis=2)
    for _ in range(steps):
        coef = transform @ (r[..., None] - v - u)
        diff = r[..., None] - x @ coef
        relaxed = 1.6 * diff - 0.6 * v
        tmp = relaxed - u
        v = tmp - np.clip(tmp, TAUS - 1, TAUS)
        u = v - tmp
    # Exact intercept update at fixed slopes. Certify the quality of
    # the numerical minimizer against a feasible pinball dual objective.
    residual = r[..., None] - x[:, :, 1:] @ coef[:, 1:]
    ordered = np.sort(np.where(mask[..., None], residual, np.inf), axis=1)
    rank = np.ceil(n[:, None] * TAUS).astype(int) - 1
    coef[:, 0] = np.take_along_axis(ordered, rank[:, None, :], axis=1)[:, 0]
    direct = (z[:, None] @ coef)[:, 0]
    diff = r[..., None] - x @ coef
    loss = np.maximum(diff * TAUS, diff * (TAUS - 1)).sum(1) / n[:, None]
    primal = loss + PENALTY / 2 * (coef[:, 1:] ** 2).sum(1)
    dual = -u * mask[..., None]
    mass = dual.sum(1, keepdims=True)
    bound = np.where(mass > 0, TAUS - 1, TAUS)
    frac = np.abs(mass) / (np.abs(mass) + np.abs(bound) * n[:, None, None])
    dual = ((1 - frac) * dual + frac * bound) * mask[..., None]
    assert np.max(abs(dual.sum(1))) < 1e-8
    objective = (dual * r[..., None]).sum(1) / n[:, None] - (
        ((xt[:, 1:] @ dual) / n[:, None, None]) ** 2
    ).sum(1) / (2 * PENALTY)
    gap = primal - objective
    assert gap.min() > -1e-8
    base = target[:, None] + a[:, None]
    direct = base + b[:, None] * direct
    refine = gap.max(1) > 5e-5
    if refine.any() and steps < 4800:
        _, direct[refine], gap[refine] = conditional(
            original_x[refine],
            original_z[refine],
            history[refine],
            target[refine],
            mask[refine],
            steps * 4,
        )
    return base + b[:, None] * plug, direct, gap


def site(args):
    y, hist, forecast, dates = args
    day = np.flatnonzero(np.isfinite(y).all(1))
    scale = np.nanmean(hist)
    peak = y[day].max(1) / scale
    center = forecast[day] / scale
    features = summarize(center)
    anchor = features[:, 1]
    phase = dates[day].dayofyear.to_numpy() * 2 * np.pi / 365.25
    x = np.column_stack([features, dates[day].dayofweek >= 5, np.cos(phase), np.sin(phase)])
    error = peak - anchor
    stop = day.searchsorted(day - 1)
    idx = stop[:, None] + np.arange(-WINDOW, 0)
    mask = idx >= 0
    assert ((~mask) | (day[idx.clip(min=0)] <= day[:, None] - 2)).all()
    prior = hist.max(1) / scale
    weekly = prior[7:] - prior[:-7]
    weekly = weekly[np.isfinite(weekly)][-MIN_HISTORY:]
    prior = prior[np.isfinite(prior)][-MIN_HISTORY:]
    assert len(weekly) == MIN_HISTORY
    m = np.maximum(mask.sum(1), MIN_HISTORY)

    def pooled(past, observed):
        donor = np.concatenate([past, observed])[(idx + MIN_HISTORY).clip(min=0)]
        return empirical(np.where(np.arange(WINDOW) >= WINDOW - m[:, None], donor, np.inf), m)

    actions = {"history": pooled(prior, peak), "empirical": anchor[:, None] + pooled(weekly, error)}
    warm = stop >= MIN_HISTORY
    used = idx[warm].clip(min=0)
    plug, direct, gap = conditional(x[used], x[warm], error[used], anchor[warm], mask[warm])
    for name, q in [("ridge_cdf", plug), ("direct", direct)]:
        actions[name] = actions["empirical"].copy()
        actions[name][warm] = q
    action = np.stack(list(actions.values()), axis=1).clip(min=0)
    delta = peak[:, None, None] - action
    loss = np.maximum(-delta, delta * (TAUS / (1 - TAUS)))
    return day, warm, loss, delta > 0, gap.max(axis=0)


def summary(source, inputs):
    hist, y, g, centers, _ = inputs
    fc = centers["temp" if source == "sense" else "ridge"]
    dates = (
        pd.date_range(START, STOP)
        if source == "sense"
        else pd.date_range("2013-01-01", "2013-12-30")
    )
    assert len(dates) == len(y)
    args = [(y[:, i], hist[:, i], fc[:, i], dates) for i in range(len(g))]
    with ProcessPoolExecutor(max_workers=5) as pool:
        out = list(pool.map(site, args))
    day, warm, loss, miss = [np.concatenate([r[k] for r in out]) for k in range(4)]
    j = np.repeat(np.arange(len(g)), [len(r[0]) for r in out])
    gaps = np.max([r[4] for r in out], axis=0)
    methods = ["history", "empirical", "ridge_cdf", "direct"]
    rows = []
    for scope, keep in [("all", day >= 0), ("after28", warm)]:
        scores = np.concatenate([loss[keep], miss[keep]], axis=1)
        point, reps = boot(
            scores.reshape(keep.sum(), -1), day[keep], j[keep], g[j[keep]], draws=3999
        )
        point = point.reshape(len(g), 8, 2)
        reps = reps.reshape(-1, 8, 2)
        avg = point.mean(0)
        for i, k in [(3, 2), (3, 1), (3, 0), (2, 1), (1, 0)]:
            gains = 100 * (1 - reps[:, i] / reps[:, k])
            lo, hi = np.percentile(gains, [2.5, 97.5], axis=0)
            for q, t in enumerate(TAUS):
                rows.append(
                    dict(
                        source=source,
                        scope=scope,
                        cases=keep.sum(),
                        series=len(g),
                        groups=len(set(g)),
                        dates=len(np.unique(day[keep])),
                        fallback=(~warm[keep]).sum(),
                        quantile=t,
                        method=methods[i],
                        reference=methods[k],
                        cost=avg[i, q],
                        reference_cost=avg[k, q],
                        exceedance=avg[i + 4, q],
                        reference_exceedance=avg[k + 4, q],
                        gain=100 * (1 - avg[i, q] / avg[k, q]),
                        lower=lo[q],
                        upper=hi[q],
                        wins=(point[:, i, q] < point[:, k, q]).sum(),
                        max_standardized_gap=gaps[q],
                    )
                )
    return rows


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    rows = []
    for source, loader in [("sense", sense), ("uci", public)]:
        rows.extend(summary(source, loader()))
        table = pd.DataFrame(rows)
        table.to_csv(OUT / "decision.csv", index=False)
        print(
            table[(table.source == source) & (table.scope == "all")]
            .round(5)
            .to_string(index=False),
            flush=True,
        )
