"""Compare intra-site demand trajectories. Only the permutation across half-hours changes."""

import argparse
import os
import time

import numpy as np
from grid import save
from isotonic_demand import observation
from isotonic_source import PRIVATE, inputs, read
from numba import njit
from scipy.special import ndtri

M = 128
PROBS = (np.arange(M) + 0.5) / M
NAMES = (
    "independent",
    "common",
    "schaake",
    "error_shuffle",
    "gaussian",
    "student4",
    "gaussian_markov",
    "gumbel",
)
FIELDS = (
    "peak_crps_kw",
    "peak_mae_kw",
    "peak_coverage80",
    "peak_width_kw",
    "peak_crps_pct",
    "energy_crps_kwh",
    "energy_mae_kwh",
    "energy_coverage80",
    "energy_width_kwh",
    "energy_crps_pct",
    "variogram",
)
STARTS = np.r_[0, np.arange(7) * 48]


def ranks(x):
    """x[path,half_hour] -> permutations[half_hour,path]."""
    order = np.argsort(x, axis=0, kind="stable")
    out = np.empty_like(order, dtype=np.int32)
    np.put_along_axis(out, order, np.arange(len(x))[:, None], axis=0)
    return out.T.copy()


def latent(history, rng, shrink=0.1):
    # Break ties randomly. Normal-score correlation is regularized towards identity.
    jitter = rng.permutation(len(history))
    z = ndtri((ranks(history[jitter]) + 0.5) / len(history))
    c = z @ z.T / (z[0] @ z[0])
    c = (1 - shrink) * c + shrink * np.eye(48)
    return c


def gumbel(c, rng):
    """Exchangeable upper-tail sensitivity via a positive stable frailty sampler."""
    # Estimate one representative concordance, with the Gaussian tau transform.
    tau = np.mean((2 / np.pi) * np.arcsin(c[np.triu_indices(48, 1)]))
    alpha = 1.0 - float(np.clip(tau, 0, 0.9))
    if alpha == 1.0:
        return rng.random((M, 48))
    v = rng.uniform(1e-10, np.pi - 1e-10, (M, 1))
    w = rng.exponential(size=(M, 1))
    logS = (
        np.log(np.sin(alpha * v))
        - np.log(np.sin(v)) / alpha
        + (1 - alpha) / alpha * (np.log(np.sin((1 - alpha) * v)) - np.log(w))
    )
    # Any strictly increasing transform of the uniforms has the same ranks.
    return logS - np.log(rng.exponential(size=(M, 48)))


def templates(y, e, seed, shrink=0.1):
    """A fixed rank template until the next fortnightly update."""
    rng = np.random.default_rng(seed)
    out = np.empty((len(NAMES), 48, M), np.int32)
    noise = rng.standard_normal((M, 48))
    out[0] = ranks(noise)
    out[1] = np.arange(M)
    if len(y) < 14:
        out[2:] = out[0]
        return out
    # Balanced sampling of history rows. Independent ordering of tied values per slot.
    idx = np.resize(rng.permutation(len(y)), M)
    for k, data in [(2, y), (3, e)]:
        z = data[idx]
        order = np.lexsort((rng.random(z.shape), z), axis=0)
        np.put_along_axis(out[k].T, order, np.arange(M, dtype=np.int32)[:, None], axis=0)
    c = latent(e, rng, shrink)
    z = noise @ np.linalg.cholesky(c).T
    out[4] = ranks(z)
    out[5] = ranks(z / np.sqrt(rng.chisquare(4, size=(M, 1)) / 4))
    # First-order Markov model, with the same adjacent correlations.
    rho = c[np.arange(47), np.arange(1, 48)]
    markov = noise.copy()
    for j in range(47):
        markov[:, j + 1] = rho[j] * markov[:, j] + np.sqrt(1.0 - rho[j] ** 2) * noise[:, j + 1]
    out[6] = ranks(markov)
    out[7] = ranks(gumbel(c, rng))
    return out


@njit(cache=True)
def score_quantity(values, y, scale, normalizer, result):
    values.sort()
    n = len(values)
    crps = 0.0
    for j in range(n):
        crps += abs(values[j] - y) - values[j] * (2 * j + 1 - n) / n
    result[0] += scale * crps / n
    result[1] += scale * abs(0.5 * (values[n // 2] + values[n // 2 - 1]) - y)
    lo, hi = values[n // 10], values[n - 1 - n // 10]
    result[2] += 100.0 * (lo <= y <= hi)
    result[3] += scale * (hi - lo)
    result[4] += 100.0 * crps / n / normalizer


@njit(cache=True)
def score_paths(data, truth, orders, scale, afternoon, out):
    """Score identical marginal samples with each rank template."""
    n = orders.shape[2]
    start, stop = (24, 36) if afternoon else (0, 48)
    peak = np.empty(n)
    energy = np.empty(n)
    path = np.empty((48, n))
    pk = truth.max()
    en = truth[start:stop].sum()
    for m in range(len(orders)):
        peak[:] = 0.0
        energy[:] = 0.0
        for h in range(48):
            for j in range(n):
                x = data[h, orders[m, h, j]]
                peak[j] = max(peak[j], x)
                if start <= h < stop:
                    energy[j] += x
                path[h, j] = x
        score_quantity(peak, pk, 2 * scale, 1.0, out[m, :5])
        score_quantity(energy, en, scale, stop - start, out[m, 5:10])
        # Order-1/2 variogram score on changes over 30 minutes, three and twelve hours.
        loss = 0.0
        for lag in (1, 6, 24):
            part = 0.0
            for h in range(lag, 48):
                pred = 0.0
                for j in range(n):
                    pred += np.sqrt(abs(path[h, j] - path[h - lag, j]))
                part += (np.sqrt(abs(truth[h] - truth[h - lag])) - pred / n) ** 2
            loss += part / (48 - lag)
        out[m, 10] += loss / 3.0


@njit(cache=True)
def score_batch(q, obs, site, start, test, orders, scale, afternoon, ix, frac):
    values = np.empty((48, len(ix)))
    sums = np.zeros((len(orders), len(FIELDS)))
    for i in test:
        for h in range(48):
            x = q[i, site, h + start]
            for j in range(len(ix)):
                a = ix[j]
                values[h, j] = x[a] + frac[j] * (x[a + 1] - x[a])
        score_paths(values, obs[i, site, start : start + 48], orders, scale, afternoon, sums)
    return sums


def run(key, offset=0, window=0, source=None, limit=None, version="paths", adjusted=None):
    assert version in ("paths", "repeat", "light_shrink", "iso_pool", "iso_clock")
    assert version.startswith("iso_") == (adjusted is not None)
    seed = 20261223 if version == "repeat" else 20261222
    shrink = 0.01 if version == "light_shrink" else 0.1
    target = PRIVATE / version / f"{key}_{offset:02d}_{window}.npz"
    if target.exists() and limit is None:
        return
    a, p, _ = inputs(key, offset)
    origins = a["anchors"] + offset
    start = int((-origins[0]) % 48) if window == 0 else int(STARTS[window])
    assert start + 48 <= 336 and (window or np.all((origins + start) % 48 == 0))
    ids = (origins - origins[0]) // (14 * 48)
    q = read(key, offset, a, p) if source is None else source
    obs = np.stack([observation(a, b) for b in origins])
    y = obs[:, :, start : start + 48]
    valid = np.isfinite(y).all(2)
    a10, a50, a90 = np.searchsorted(p, [0.1, 0.5, 0.9])
    x = q[:, :, start : start + 48]
    e = (y - x[:, :, :, a50]) / np.maximum(0.01, x[:, :, :, a90] - x[:, :, :, a10])
    assert np.isfinite(e[valid]).all()
    forecasts = q if adjusted is None else adjusted
    assert forecasts.shape[2] >= start + 48
    # Each midpoint is evaluated on the native piecewise-linear quantile function.
    ix = np.clip(np.searchsorted(p, PROBS) - 1, 0, len(p) - 2)
    frac = np.clip((PROBS - p[ix]) / (p[ix + 1] - p[ix]), 0, 1)
    assert len(np.unique(np.r_[ix[frac < 1], ix[frac > 0] + 1])) == len(p)
    n = len(a["scale"]) if limit is None else limit
    scores = np.zeros((ids.max() + 1, n, len(NAMES), len(FIELDS)))
    counts = np.zeros(scores.shape[:2], dtype=int)
    history = np.zeros_like(counts)
    ends = origins + start + 48
    tic = time.monotonic()
    for g in range(len(scores)):
        first = origins[ids == g][0]
        candidate = (ends <= first) & (ends > first - 112 * 48)
        assert np.all(origins[candidate] + start + 48 <= first)
        for j in range(n):
            test = np.flatnonzero((ids == g) & valid[:, j])
            train = candidate & valid[:, j]
            counts[g, j], history[g, j] = len(test), train.sum()
            if not len(test):
                continue
            order = templates(y[train, j], e[train, j], seed + g * 1000 + j, shrink)
            assert np.all(
                np.bincount(
                    (order.reshape(-1, M) + M * np.arange(len(NAMES) * 48)[:, None]).ravel(),
                    minlength=M * 48 * len(NAMES),
                )
                == 1
            )
            scores[g, j] = score_batch(
                forecasts, obs, j, start, test, order, a["scale"][j], window == 0, ix, frac
            )
    assert counts.sum() == valid[:, :n].sum() and np.isfinite(scores).all()
    if limit is None:
        save(
            target,
            blocks=scores,
            counts=counts,
            history=history,
            anchors=a["anchors"],
            split=a["split"],
            offset=offset,
            start=start,
            methods=NAMES,
            fields=FIELDS,
            levels=p,
            members=M,
            seed=seed,
            shrink=shrink,
            version=version,
        )
    print(
        key,
        "window",
        window,
        "cases",
        counts.sum(),
        "learned",
        counts[history >= 14].sum(),
        "s",
        round(time.monotonic() - tic, 1),
        flush=True,
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--window", type=int, default=0, choices=range(8))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--version", choices=["paths", "repeat", "light_shrink"], default="paths")
    run(**vars(parser.parse_args()))
