"""Chronological estimation of changes in the level and spread of Chronos-3 forecasts.

Run from repository root with .venv/bin/python. Input files are read-only.
The script saves aggregate comparisons only. No site identifiers or location fields are exported.
"""

import sys

from compute import (
    HERE,
    LEVELS,
    OUT,
    Panel,
    averages,
    crps13,
    geography,
    kriging,
    load_panel,
    np,
    pd,
    target_index,
    test_cases,
)
from numba import njit
from scipy.optimize import minimize

# Learn site relationships from the 112 previous completed dates, refreshed
# every 28 dates. Estimation starts only after this initial history is available.
HISTORY = 112
FIT_START = pd.Timestamp("2024-10-01")
TEST_START = pd.Timestamp("2025-06-01")


def learned(x, day, first):
    """Leave-site-out Gaussian predictions with an empirical correlation matrix.

    x[day,site] is known by 16:30 on day-1. Missing anomalies are mean-imputed
    only for historical correlation estimation. Conditioning uses observed donors.
    """
    out = np.zeros_like(x)
    for start in range(first, len(x), 28):
        past = x[start - HISTORY : start]
        assert len(past) == HISTORY
        mask = np.isfinite(past)
        n = mask.sum(0)
        centre = np.nansum(past, axis=0) / np.maximum(n, 1)
        z = np.where(mask, past - centre, 0)
        norm = np.linalg.norm(z, axis=0)
        ok = (n >= 28) & (norm > 1e-8)
        sd = np.where(ok, norm / np.sqrt(np.maximum(n - 1, 1)), 1.0)
        z = z / np.where(ok, norm, 1.0)
        z[:, ~ok] = 0
        cov = z.T @ z + 0.35 * np.eye(z.shape[1])
        for t in range(start, min(start + 28, len(x))):
            use = ok & np.isfinite(x[t])
            if not np.any(use):
                continue
            precision = np.linalg.inv(cov[np.ix_(use, use)])
            weights = -precision / np.diag(precision)[:, None]
            np.fill_diagonal(weights, 0)
            out[t, use] = sd[use] * (weights @ ((x[t, use] - centre[use]) / sd[use]))
        assert day[start - 1] < day[start]
    return out


def window(z, end, size):
    """Signed and absolute deviations within a window ending at the issue time."""
    idx = end[:, None] - np.arange(size)
    assert np.all(idx >= 0)
    x = z[idx]
    count = np.isfinite(x).sum(axis=1)
    return [
        np.where(count >= size / 2, np.nansum(v, axis=1) / np.maximum(count, 1), np.nan)
        for v in (x, abs(x))
    ]


def build(model):
    a, r = load_panel()
    r = r.sort_values("j")
    old = pd.read_parquet(OUT / "inputs/confirm.parquet")
    new = test_cases(1)
    c = pd.concat([old, new], ignore_index=True)
    assert not c.duplicated(["day", "j"]).any()
    assert c.eligible.all()
    j = c.j.to_numpy()
    idx = target_index(c)
    assert (c["last"].to_numpy() == idx[:, 0] - 16).all()
    assert np.array_equal(pd.to_datetime(a["day"][idx[:, 0]]), c.day.to_numpy())
    assert np.array_equal(r.site.to_numpy()[j], c.site.to_numpy())
    y = a["y"][idx, j[:, None]].astype(float)
    y[c.clock_change.to_numpy()] = np.nan
    scale = r.scale_kwh.to_numpy()[j]
    q = np.concatenate(
        [
            np.load(OUT / f"forecasts/{folder}/large_c32768_{model}.npy", mmap_mode="r")
            for folder in ("confirm_d01", "d01")
        ]
    ).astype(float)
    assert q.shape == (len(c), 48, 13) and (np.diff(q, axis=2) >= 0).all()
    width = np.maximum(q[:, :, 11] - q[:, :, 1], 0.01 * scale[:, None])
    err = np.clip((y - q[:, :, 6]) / width, -2, 2)
    signals = np.full(a["y"].shape, np.nan)
    signals[idx, j[:, None]] = err
    calendar = pd.date_range(c.day.min(), c.day.max())
    day = calendar.get_indexer(c.day)
    first = calendar.get_loc(FIT_START)
    end = pd.Series(c["last"].to_numpy(), index=c.day).groupby(level=0).first().to_numpy()
    assert (end[day] == c["last"].to_numpy()).all()
    assert np.all(a["slot"][end] == 32)
    assert np.all(pd.DatetimeIndex(a["day"][end]) == calendar - pd.Timedelta(days=1, unit="ns"))
    dist, same = geography(r)
    outputs = {
        key: [] for key in ("own", "all", "trust", "nearby", "external", "learned", "shuffled")
    }
    perm = np.random.default_rng(413).permutation(len(r))
    sham = dist[np.ix_(perm, perm)]
    for size in (12, 48, 336):
        for v in window(signals, end, size):
            # Centre the absolute error signal using the prior calibration year
            # through September only. Apply a constant shift to every site.
            v -= np.nanmean(v[:first])
            # Skip dates without adequate support (only the first few dates in June 2024).
            v[np.isfinite(v).sum(1) < 40] = np.nan
            values = dict(
                own=v,
                all=averages(v, np.ones_like(same)),
                trust=averages(v, same),
                nearby=kriging(v, dist, np.ones_like(same)),
                external=kriging(v, dist, (dist > 0) & ~same),
                learned=learned(v, calendar, first),
                shuffled=kriging(v, sham, np.ones_like(same)),
            )
            for key, arr in values.items():
                outputs[key].append(np.nan_to_num(arr[day, j]))
    # Calendar, forecast scale and history through 16:30. No quantity in X uses
    # a reading on the target date. Equal weight per site in the fitting loss.
    dates = pd.DatetimeIndex(c.day)
    train = (dates >= FIT_START) & (dates <= TEST_START - pd.Timedelta(days=2, unit="ns"))
    train &= np.isfinite(y).any(1)
    test = dates >= TEST_START
    assert np.array_equal(np.where(test)[0], len(old) + np.arange(len(new)))
    assert idx[train].max() < c.loc[test, "last"].min()
    info = np.column_stack(
        [
            np.ones(len(c)),
            dates.weekday >= 5,
            c.holiday.to_numpy(),
            np.log(np.maximum(0.01, width.mean(1) / scale)),
        ]
    )
    xx = {key: np.column_stack(v) for key, v in outputs.items()}
    xx["local"] = np.column_stack([info, xx["own"]])
    unscaled_local = xx["local"].copy()
    for key, u in xx.items():
        # Continuous predictors have roughly unit scale for the ridge penalty.
        avg = u[train].mean(axis=0)
        std = u[train].std(axis=0)
        if key == "local":
            avg[0] = 0
            std[0] = 1
        xx[key] = np.clip((u - avg) / np.maximum(1e-5, std), -5, 5)
    xx["unscaled_local"] = unscaled_local
    trainobs = np.isfinite(y[train])
    count = np.bincount(j[train], weights=trainobs.sum(1))
    w = 1 / (scale[train] * np.maximum(1, count[j[train]]) * np.sum(count > 0))
    fit = (y[train], q[train], width[train], w)
    print(
        model,
        "training",
        len(count[count > 0]),
        int(train.sum()),
        trainobs.sum(),
        dates[train].min().date(),
        dates[train].max().date(),
        flush=True,
    )
    return fit, xx, train, test, Panel(new, a, r), q[test], width[test]


@njit
def criterion(y, q, width, w, shift, stretch, probs):
    """CRPS and its exact derivatives for translated and rescaled quantiles.

    On each linear segment the derivative of twice the integrated quantile
    loss is 2*(I{Q(p)>y}-p) times the derivative of Q. A quantile knot at
    the nonnegativity floor contributes zero derivative.
    """
    loss = 0.0
    gradient = np.zeros((len(y), 2))
    knots = np.empty(13)
    for i in range(len(y)):
        for t in range(y.shape[1]):
            v = y[i, t]
            if not np.isfinite(v):
                continue
            m = q[i, t, 6]
            h = width[i, t]
            for k in range(13):
                knots[k] = max(0.0, m + h * shift[i] + stretch[i] * (q[i, t, k] - m))
            for k in range(14):
                a = max(k - 1, 0)
                b = min(k, 12)
                lo = 0.0 if k == 0 else probs[a]
                hi = 1.0 if k == 13 else probs[b]
                start = knots[a]
                stop = knots[b]
                cut = 1.0 if v >= stop else (0.0 if v <= start else (v - start) / (stop - start))
                span = hi - lo
                g0 = span * w[i] * ((1.0 - cut) ** 2 - lo - span / 3.0)
                g1 = span * w[i] * (1.0 - cut**2 - lo - 2.0 * span / 3.0)
                loss += g0 * (start - v) + g1 * (stop - v)
                if start > 0.0:
                    gradient[i, 0] += g0 * h
                    gradient[i, 1] += g0 * (q[i, t, a] - m)
                if stop > 0.0:
                    gradient[i, 0] += g1 * h
                    gradient[i, 1] += g1 * (q[i, t, b] - m)
    return loss, gradient


def optimise(x, fit, penalty=0.001, offset=None):
    x = np.ascontiguousarray(x, dtype=float)

    def value(b):
        par = b.reshape(2, -1)
        shift = x @ par[0]
        linear = x @ par[1]
        if offset is not None:
            shift += offset[:, 0]
            linear += offset[:, 1]
        stretch = np.clip(1 + linear, 0.2, 3.0)
        f, g = criterion(*fit, shift, stretch, LEVELS)
        g[:, 1] *= (stretch > 0.2) & (stretch < 3.0)
        return f + penalty * np.dot(b, b), (g.T @ x).ravel() + 2 * penalty * b

    b0 = np.zeros(2 * x.shape[1])
    opt = minimize(
        value,
        b0,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 700, "maxls": 50, "ftol": 1e-10, "gtol": 1e-6},
    )
    assert opt.success, opt.message
    return opt.x.reshape(2, -1)


def verify(fit):
    y, q, h, w = (a[:128] for a in fit)
    y = np.ascontiguousarray(y)
    ok = np.isfinite(y)
    rng = np.random.default_rng(55)
    u, v = rng.normal(0, 0.1, (2, len(y)))
    v += 1
    val, grad = criterion(y, q, h, w, u, v, LEVELS)
    z = np.maximum(
        0,
        q[:, :, 6, None]
        + u[:, None, None] * h[:, :, None]
        + v[:, None, None] * (q - q[:, :, 6, None]),
    )
    score = np.sum(crps13(y[ok], z[ok]) * np.broadcast_to(w[:, None], ok.shape)[ok])
    np.testing.assert_allclose(val, score, rtol=1e-9)
    for k in (0, 1):
        a, b = (u, v) if k == 0 else (v, u)
        delta = rng.normal(size=len(u)) * 1e-7
        a += delta
        hi = criterion(y, q, h, w, u, v, LEVELS)[0]
        a -= 2 * delta
        lo = criterion(y, q, h, w, u, v, LEVELS)[0]
        a += delta
        np.testing.assert_allclose((hi - lo) / 2, grad[:, k] @ delta, atol=1e-13, rtol=1.0e-4)


def run(model):
    fit, xx, train, test, panel, q, width = build(model)
    assert len(panel.y) == 1199016
    verify(fit)
    specs = {
        "local": ["local"],
        "all": ["local", "all"],
        "trust": ["local", "all", "trust"],
        "nearby": ["local", "all", "nearby"],
        "learned": ["local", "all", "learned"],
        "joint": ["local", "all", "trust", "nearby", "learned"],
        "external": ["local", "all", "external"],
        "shuffled": ["local", "all", "shuffled"],
    }
    loss = {"original": crps13(panel.y, q[panel.mask])}
    print("original", panel.scaled(loss["original"]), flush=True)
    for name, keys in specs.items():
        x = np.column_stack([xx[k] for k in keys])
        b = optimise(x[train], fit)
        shift, stretch = b @ x[test].T
        z = np.maximum(
            0,
            q[:, :, 6, None]
            + shift[:, None, None] * width[:, :, None]
            + np.clip(1 + stretch[:, None, None], 0.2, 3) * (q - q[:, :, 6, None]),
        )
        assert (np.diff(z, axis=-1) >= 0).all()
        loss[name] = crps13(panel.y, z[panel.mask])
        print(name, panel.scaled(loss[name]), flush=True)
    rows = []
    for name in specs:
        references = {"local": ["original"], "all": ["local", "original"]}.get(
            name, ["all", "local", "original"]
        )
        if name == "joint":
            references += ["learned", "trust", "nearby"]
        for ref in references:
            a, b = loss[name], loss[ref]
            result = panel.paired(a, b)
            rows.append(
                dict(
                    inputs=model,
                    model=name,
                    reference=ref,
                    crps=panel.scaled(a),
                    reference_crps=panel.scaled(b),
                    **result,
                    dates=len(np.unique(panel.day)),
                    observations=len(panel.y),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(HERE / f"calibration_{model}.csv", index=False)
    print(table.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "temp")
