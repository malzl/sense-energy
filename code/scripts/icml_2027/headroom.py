"""Development comparison of path and direct forecasts. All histories respect the issue date."""

import numpy as np
import pandas as pd
from experiments import OUT, SOURCES, boot, collect, member_crps, valid

TARGETS = ["mean", "peak", "ramp", "two_step", "range", "excess"]


def targets(x):
    peak = x.max(axis=-1)
    mean = x.mean(axis=-1)
    return np.stack(
        (
            mean,
            peak,
            abs(np.diff(x, axis=-1)).max(-1),
            abs(x[..., 2:] - x[..., :-2]).max(-1),
            np.ptp(x, axis=-1),
            peak - mean,
        ),
        axis=-1,
    )


def engineer(y, dates):
    n, h = y.shape
    last = 33 if h == 48 else 16
    f = pd.DataFrame(y).ffill().fillna(0.0).to_numpy()
    z = f[:, :last]
    k = np.maximum(np.arange(n)[:, None] - np.array([2, 3, 7, 14, 21, 28]), 0)
    wk = f[k[:, 2:]].mean(axis=1)
    prev = z[np.arange(n) - 1]
    prev[0] = 0

    def coarse(x):
        return np.stack([a.mean(1) for a in np.array_split(x, 6, axis=1)], 1)

    day = dates.dayofweek.to_numpy()
    c = dates.dayofyear.to_numpy() * 2 * np.pi / 365.25
    return np.column_stack(
        [
            np.eye(7)[day],
            np.sin(c),
            np.cos(c),
            coarse(prev),
            prev[:, -1],
            coarse(f[k[:, 0]]),
            coarse(f[k[:, 2]]),
            coarse(wk),
            targets(prev),
            targets(f[k[:, 2]]),
            targets(wk),
            targets(
                pd.DataFrame(f).rolling(7, min_periods=1).mean().shift(2).fillna(0.0).to_numpy()
            ),
        ]
    )


def fit(x, t, mask, idx, lam=0.15):
    a = x[mask]
    b = t[mask]
    center = a.mean(axis=0)
    std = np.maximum(a.std(axis=0), 0.005)
    a = (a - center) / std
    w = np.linalg.solve(a.T @ a + lam * len(a) * np.eye(a.shape[1]), a.T @ (b - b.mean(axis=0)))
    return b.mean(axis=0) + (x[idx] - center) / std @ w


def base(dates, y, active, first, lag=14, lam=0.15):
    stamp = dates.get_loc(first)
    scale = np.nanmean(y[stamp - 365 : stamp - 1])
    y = y / scale
    x = engineer(y, dates)
    t = np.column_stack([y, targets(y)])
    obs = valid(y, active)
    idx = np.arange(len(y))
    fc = np.full_like(t, np.nan)
    for k in range(max(stamp - 280, 90), len(y), lag):
        use = obs & (idx <= k - 2) & (idx >= k - 550)
        predict = idx[k : k + lag]
        if use.sum() >= 30:
            fc[predict] = fit(x, t, use, predict, lam)
        else:
            fc[predict] = np.nanmean(t[: k - 1], axis=0)
    test = idx[obs & (idx >= stamp)]
    archive = idx[obs & np.isfinite(fc).all(axis=1)]
    ends = archive.searchsorted(test - 1)
    assert np.min(ends) > 0
    ii = archive[np.maximum(ends[:, None] - 1 - np.arange(56) % ends[:, None], 0)]
    assert np.all(ii <= test[:, None] - 2)
    return test, ii, t, fc


def compare(arg):
    dates, y, active, first, j = arg
    h = y.shape[1]
    test, ii, t, fc = base(dates, y, active, first)
    y = t[test, :h]
    truth = t[test, h:]
    raw = t[ii, :h]
    center = fc[test, None, :h]
    residuals = raw - fc[ii, :h]
    path = (center + residuals).clip(min=0)
    ref = t[ii, h:]
    a = targets(path)
    direct = (fc[test, None, h:] + ref - fc[ii, h:]).clip(min=0)
    anchor = targets(center)
    past = targets(fc[ii, :h])
    corrected = (anchor + ref - past).clip(min=0)
    result = {
        name: member_crps(vals, truth)
        for name, vals in [
            ("raw", ref),
            ("residual", a),
            ("direct", direct),
            ("bias", corrected),
            ("average", 0.5 * (direct + a)),
        ]
    }
    # Functional shifts with the same residual donor per scenario.
    for name, q in [("direct", direct), ("bias", corrected), ("raw", ref)]:
        updated = path + (q[..., 0] - a[..., 0])[..., None]
        result["level_" + name] = member_crps(targets(updated.clip(min=0)), truth)
        for k, label in [(2, "ramp"), (5, "height")]:
            ratios = (q[..., k] / a[..., k].clip(min=0.0001)).clip(0.15, 4.0)
            upd = q[..., 0, None] + (path - a[..., 0, None]) * ratios[..., None]
            result[label + "_" + name] = member_crps(targets(upd.clip(min=0)), truth)
    return test, result


def summary(source):
    day, j, g, r = collect(source, compare)
    print(source, len(day), len(np.unique(g)), flush=True)
    names = list(r)
    vals = np.stack(list(r.values()), axis=1)
    n, m, k = vals.shape
    sites, rep = boot(vals.reshape(n, -1), day, j, g, draws=1000)
    sites = sites.reshape(-1, m, k)
    rep = rep.reshape(-1, m, k)
    avg = sites.mean(0)
    ref = names.index("residual")
    low, high = np.quantile(100 * (1 - rep / rep[:, ref : ref + 1]), [0.025, 0.975], axis=0)
    rows = []
    for i, name in enumerate(names):
        for column, target in enumerate(TARGETS):
            rows.append(
                dict(
                    source=source,
                    cases=n,
                    sites=len(sites),
                    name=name,
                    target=target,
                    score=100 * avg[i, column],
                    gain=100 * (1 - avg[i, column] / avg[ref, column]),
                    lower=low[i, column],
                    upper=high[i, column],
                    wins=(sites[:, i, column] < sites[:, ref, column]).sum(),
                )
            )
    print(pd.DataFrame(avg * 100, index=names, columns=TARGETS).round(3).to_string(), flush=True)
    return rows


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    rows = []
    for s in SOURCES:
        rows.extend(summary(s))
        pd.DataFrame(rows).to_csv(OUT / "headroom.csv", index=False)
