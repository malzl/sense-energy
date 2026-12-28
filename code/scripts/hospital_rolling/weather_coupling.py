"""Cross site-local weather postprocessing and dependence templates through a fixed load model."""

import argparse
import multiprocessing as mp
import os
import time

import numpy as np
from grid import load, save
from numba import njit
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri
from sklearn.ensemble import RandomForestRegressor
from weather_pair import BASE, INPUT

M = 51
PROBS = (np.arange(M) + 0.5) / M
ARMS = ("raw", "emos_ecc", "emos_simschaake", "qrf_ecc", "qrf_simschaake")
STATS = ("crps", "mae", "bias", "coverage80", "width80")
ARCHIVE = BASE / "coupling.npz"


def harmonics(year):
    phase = 2 * np.pi * year / 365.25
    return np.sin(phase), np.cos(phase)


def weather_features(x, year):
    hour = np.arange(24) * np.pi / 12
    return np.stack(
        np.broadcast_arrays(
            x.mean(-1), x.std(-1), x[..., 0], np.cos(hour), np.sin(hour), *harmonics(year[:, None])
        ),
        axis=-1,
    )


def emos(train, obs, future):
    """Gaussian EMOS, fitted to the continuous CRPS, sampled on the same grid as QRF."""

    def design(x):
        return np.column_stack([np.ones(len(x)), x[:, 0], x[:, 3:]]), np.column_stack(
            [np.ones(len(x)), x[:, 1] ** 2]
        )

    X, V = design(train)

    def loss(theta):
        mu = X @ theta[:-2]
        sd = np.sqrt(V @ theta[-2:])
        z = (obs - mu) / sd
        f = 2 * ndtr(z) - 1
        g = np.sqrt(2 / np.pi) * np.exp(-0.5 * z * z) - 1 / np.sqrt(np.pi)
        crps = (sd * (z * f + g)).mean()
        return crps, np.r_[-f @ X, (g / (2 * sd)) @ V] / len(obs)

    fit = minimize(
        loss,
        np.r_[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
        method="L-BFGS-B",
        jac=True,
        bounds=[(None, None)] * 6 + [(0.01, None), (0, None)],
        options=dict(maxiter=300),
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    X, V = design(future)
    return (X @ fit.x[:-2])[:, None] + np.sqrt(V @ fit.x[-2:])[:, None] * ndtri(PROBS), fit.x


@njit(cache=True)
def leaf_quantiles(sorted_y, order, offsets, leaves, probs):
    """Sum inverse leaf sizes across trees, then invert the weighted empirical CDF."""
    n = len(sorted_y)
    out = np.empty((len(leaves), len(probs)))
    weights = np.zeros(n)
    for i in range(len(leaves)):
        weights[:] = 0.0
        for j in range(len(order)):
            leaf = leaves[i, j]
            left, right = offsets[j, leaf], offsets[j, leaf + 1]
            assert left < right
            w = 1.0 / ((right - left) * len(order))
            for k in range(left, right):
                weights[order[j, k]] += w
        level = 0
        total = 0.0
        for k in range(n):
            total += weights[k]
            while level < len(probs) and total >= probs[level]:
                out[i, level] = sorted_y[k]
                level += 1
            if level == len(probs):
                break
        assert level == len(probs)
    return out


def qrf(train, obs, future, seed):
    forest = RandomForestRegressor(
        n_estimators=32,
        min_samples_leaf=16,
        max_features=0.6,
        random_state=seed,
        bootstrap=False,
        n_jobs=1,
    )
    forest.fit(train, obs)
    by_y = np.argsort(obs)
    groups = forest.apply(train[by_y]).T
    order = np.argsort(groups, axis=1)
    offsets = np.stack(
        [np.r_[0, np.bincount(g, minlength=groups.max() + 1).cumsum()] for g in groups]
    )
    return leaf_quantiles(obs[by_y], order, offsets, forest.apply(future), PROBS)


def ranks(x, seed):
    # A common tie priority within each trajectory set preserves member identity across hours.
    perm = np.random.default_rng(seed).permutation(x.shape[-1])
    order = perm[np.argsort(x[..., perm], axis=-1, kind="stable")]
    return np.argsort(order, axis=-1)


def templates(x, y, train, test, f, seed):
    # Distance uses only issued mean/spread at each hour, never verifying temperature.
    descriptor = f[..., :2].reshape(len(f), -1)
    dist = ((descriptor[test, None] - descriptor[None, train]) ** 2).sum(-1)
    ids = np.flatnonzero(train)[np.argsort(dist, axis=1, kind="stable")[:, :M]]
    assert train[ids].all()
    return ranks(x[test], seed), ranks(y[ids].transpose(0, 2, 1), seed), ids


def features(a, j, b, t):
    """Non-weather inputs are known by 16:30 on the previous day."""
    h = a["hist"][:, j].astype(float) / a["scale"][j]
    idx = t[:, None] + np.arange(48)
    assert (idx[:, -1] - 96 < b).all()
    weekday = a["weekday"][t]
    known = [h[idx - 96], h[idx - 336], (h[idx - 672] + h[idx - 1008] + h[idx - 1344]) / 3]
    for n in (48, 336):
        known.append(h[b[:, None] - np.arange(1, n + 1)].mean(axis=1, keepdims=True))
    known.extend([a["holiday"][t, None], *harmonics(a["year"][t, None].astype(float))])
    known.extend([(weekday == d)[:, None] for d in range(1, 7)])
    return np.stack(np.broadcast_arrays(*known), axis=-1)


def conditional_load(features, temp, obs, train, validation):
    # One regularized regression per site and half-hour. Condition on realized weather for
    # fitting and residual estimation. At issue pass only the predicted weather paths.
    T = temp.repeat(2, axis=1)
    X = np.concatenate(
        [
            features,
            T[..., None],
            np.maximum(0, T[..., None] - 18),
            np.maximum(0, 12 - T[..., None]),
        ],
        axis=-1,
    )
    center = X[train].mean(axis=0)
    scale = X[train].std(axis=0).clip(min=1e-5)
    z = ((X[train] - center) / scale).transpose(1, 0, 2)
    y = obs[train]
    gram = z.transpose(0, 2, 1) @ z + 10 * np.eye(z.shape[2])
    rhs = z.transpose(0, 2, 1) @ (y - y.mean(0)).T[..., None]
    beta = np.linalg.solve(gram, rhs)[..., 0] / scale
    intercept = y.mean(0) - (center * beta).sum(-1)
    residual = obs[validation] - (intercept + (X[validation] * beta).sum(-1))
    base = intercept + (features * beta[None, :, :-3]).sum(-1)
    return base, beta[:, -3:], residual


def predict(base, beta, paths):
    z = paths.repeat(2, axis=1)
    return (
        base[..., None]
        + z * beta[:, 0, None]
        + np.maximum(0, z - 18) * beta[:, 1, None]
        + np.maximum(0, 12 - z) * beta[:, 2, None]
    )


@njit(cache=True)
def quantities(pred, errors):
    """Factorial product of weather paths and complete 48-slot validation error profiles."""
    n, h, m = pred.shape
    peak = np.empty((n, m * len(errors)))
    energy = np.empty_like(peak)
    for i in range(n):
        for j in range(m):
            for k in range(len(errors)):
                a, b = 0.0, 0.0
                for s in range(h):
                    x = max(0.0, pred[i, s, j] + errors[k, s])
                    a = max(a, x)
                    if 24 <= s < 36:
                        b += x
                peak[i, j * len(errors) + k] = a
                energy[i, j * len(errors) + k] = b
    return peak, energy


def scores(x, y):
    # CRPS of the empirical distribution with equal mass on every trajectory.
    m = x.shape[-1]
    z = np.sort(x, axis=-1)
    crps = np.abs(z - y[..., None]).mean(-1) - (z @ ((2 * np.arange(m) + 1 - m) / m**2))
    dev = (z[..., m // 2] + z[..., (m - 1) // 2]) * 0.5 - y
    lo, hi = z[..., m // 10], z[..., m - 1 - m // 10]
    return np.stack([crps, np.abs(dev), dev, (lo <= y) & (y <= hi), hi - lo], axis=-1)


def fit_site(j):
    a, w = PANEL_DATA
    seed = 20261222 + j
    t, b, split = w["t"], w["b"], w["subset"]
    temp = w["observed"][:, j].astype(float)
    x = w["forecast"][:, j].astype(float)
    obs = a["y"][t[:, None] + np.arange(48), j] / a["scale"][j]
    v = features(a, j, b, t)
    wgood = np.isfinite(temp).all(1) & np.isfinite(x).all((1, 2))
    good = wgood & a["ok"][b, j] & np.isfinite(obs).all(1) & np.isfinite(v).all((1, 2))
    train = (split == 0) & good
    val = (split == 1) & good
    test = (split == 2) & good
    wt = (split == 0) & wgood
    assert min(wt.sum(), train.sum()) >= M and val.sum() >= 1 and test.sum() > 0
    assert (t[val] + 48).max() <= b[split == 2].min()
    f = weather_features(x, a["year"][t].astype(float))
    H = f[wt].reshape(-1, f.shape[-1])
    Y = temp[wt].ravel()
    F = f[test].reshape(-1, f.shape[-1])
    e, theta = emos(H, Y, F)
    r = qrf(H, Y, F, seed)
    ecc, sim, ids = templates(x, temp, wt, test, f, seed)
    paths = [x[test]]
    for q in (e, r):
        q = q.reshape(-1, 24, M)
        for template in (ecc, sim):
            path = np.take_along_axis(q, template, axis=-1)
            np.testing.assert_array_equal(np.sort(path, axis=-1), q)
            paths.append(path)
    base, beta, errors = conditional_load(v, temp, obs, train, val)
    scale = a["scale"][j]
    peak, energy = obs.max(1), obs[:, 24:36].sum(1)
    normalizers = np.array([peak[train].mean() * 2 * scale, energy[train].mean() * scale])
    result = np.full((len(ARMS), int((split == 2).sum()), 2, len(STATS)), np.nan)
    met = np.full((3, result.shape[1], 24, len(STATS)), np.nan)
    for k, path in enumerate(paths):
        ix = test[split == 2]
        s = scores(path, temp[test])
        pred = predict(base[test], beta, path)
        if k in (0, 1, 3):
            met[(k + 1) // 2, ix] = s
            sorted_pred = np.sort(pred, axis=2)
        else:
            np.testing.assert_array_equal(s, met[(k + 1) // 2, ix])
            np.testing.assert_array_equal(sorted_pred, np.sort(pred, axis=2))
        pk, en = quantities(pred, errors)
        result[k, ix, 0] = scores(pk * 2 * scale, peak[test] * 2 * scale)
        result[k, ix, 1] = scores(en * scale, energy[test] * scale)
    return (
        j,
        met,
        result,
        normalizers,
        np.array([wt.sum(), train.sum(), val.sum(), test.sum()]),
        theta,
        ids,
    )


def run(workers=4, smoke=False):
    global PANEL_DATA
    started = time.monotonic()
    with np.load(INPUT) as f:
        PANEL_DATA = load("main"), dict(f)
    a, w = PANEL_DATA
    np.testing.assert_array_equal(a["split"], w["split"])
    np.testing.assert_array_equal(a["anchors"], w["b"][w["subset"] == 2])
    first = fit_site(0)
    print(
        "First site",
        first[4],
        "weather CRPS",
        np.nanmean(first[1][..., 0], axis=(1, 2)),
        "load CRPS",
        np.nanmean(first[2][..., 0], axis=1),
        "seconds",
        time.monotonic() - started,
    )
    if smoke:
        return
    results = [first]
    with mp.get_context("fork").Pool(workers) as pool:
        for record in pool.imap_unordered(fit_site, range(1, len(a["scale"]))):
            results.append(record)
            if len(results) % 10 == 0:
                print(
                    len(results),
                    "sites",
                    round(time.monotonic() - started, 1),
                    "seconds",
                    flush=True,
                )
    records = sorted(results, key=lambda row: row[0])
    met, load_scores, norm, n, params = (np.stack([r[i] for r in records]) for i in range(1, 6))
    rows = np.full((len(records), len(a["anchors"]), M), -1, np.int32)
    for j, r in enumerate(records):
        rows[j, np.isfinite(met[j, 0, :, 0, 0])] = r[6]
    np.testing.assert_array_equal(n[:, 3], np.isfinite(load_scores[:, 0, :, 0, 0]).sum(1))
    save(
        ARCHIVE,
        weather=met,
        scores=load_scores,
        norm=norm,
        counts=n,
        anchors=a["anchors"],
        split=a["split"],
        parameters=params,
        analogue_rows=rows,
        arms=ARMS,
        fields=STATS,
    )
    print("Completed", len(records), "sites", n.sum(0), time.monotonic() - started)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(**vars(args))
