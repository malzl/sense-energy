# ruff: noqa: E402
# Configure the numerical libraries or the path to the study code before imports.
"""Generate weather trajectories and propagate through the same fitted nonlinear demand model.
Each group of draws gets one set of order statistics per site and time. Labels keep the raw ranks.
"""

import os

for v in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"]:
    os.environ[v] = "1"
import sys
import time
from multiprocessing import get_context

import numpy as np
from response import DAY, LEVELS, OUT, W, tempfeatures
from scipy.special import ndtri

V2_RESPONSE = OUT / "response.npz"
M = 11 if "--tigge" in sys.argv else 51
if M == 11:
    OUT = OUT / "tigge"
BATCHES = 10000 // M
TOTAL = BATCHES * M
SMALL, MEDIUM, LARGE = [f"ecc_r{n}" for n in (M, M * 10, TOTAL)]
ECC = ndtri(np.arange(1, M + 1) / (M + 1))
METHODS = [
    "verified",
    "control",
    "mean",
    "raw",
    "emos_mean",
    "ecc_q",
    "ecc_mid",
    SMALL,
    MEDIUM,
    LARGE,
    "ecc_repeat",
    "break_ranks",
]


def effects(b, temp):
    # temp (case,scenario,4). One linear response on piecewise-linear temperature features per period.
    t = temp.astype(float, copy=False)
    m = t.mean(-1)
    c = np.maximum(15.5 - t, 0.0)
    h = np.maximum(t - 18, 0.0)
    d = np.stack([m, c.mean(-1), h.mean(-1), c.max(-1), h.max(-1)], -1)
    a = np.einsum("nmd,ngd->nmg", d, b[:, :, :5], optimize=False)
    a[:, :, :4] += t * b[:, None, :4, 5] + c * b[:, None, :4, 6] + h * b[:, None, :4, 7]
    a[:, :, 4] += (
        m * b[:, None, 4, 5]
        + np.maximum(15.5 - m, 0.0) * b[:, None, 4, 6]
        + np.maximum(m - 18, 0.0) * b[:, None, 4, 7]
    )
    return a * 0.2


def score_day(day):
    idx = groups[day]
    b = coeff[idx]
    x = raw[idx]
    mu = loc[idx]
    sig = scale[idx]
    ww = W[bst[idx[0]]].T.copy()
    assert np.all(bst[idx] == bst[idx[0]])
    ranks = np.lexsort(
        (np.random.default_rng([413, int(day), 0]).random(x.shape), x), axis=-1
    ).argsort(-1)
    z = ECC[ranks]
    assert np.array_equal(np.take_along_axis(np.sort(x, axis=-1), ranks, -1), x)
    eq = mu[..., None] + sig[..., None] * z
    np.testing.assert_allclose(np.mean(eq, axis=-1), mu, atol=1.0e-10)
    r = np.random.default_rng([413, int(day), 3])
    independent = np.take_along_axis(eq, r.random(eq.shape).argsort(axis=-1), -1)
    np.testing.assert_array_equal(np.sort(eq, axis=-1), np.sort(independent, axis=-1))
    first = {}

    def push(name, values):
        first[name] = np.stack([values.mean(1), values.std(1)], axis=-1)
        if mixture and test[idx[0]] and name not in ["verified", "ecc_repeat", "break_ranks"]:
            u = units[idx][:, None]
            val = mixture_q(np.ascontiguousarray(values[:, :, 4] / u), noise, LEVELS)
            peaks[name] = np.maximum(0.0, intercepts[idx][:, None] + u * val)

    peaks = {}
    for name, p in [
        ("verified", verifying[idx][:, :, None]),
        ("control", x[:, :, :1]),
        ("mean", x.mean(-1, keepdims=True)),
        ("raw", x),
        ("emos_mean", mu[:, :, None]),
        ("ecc_q", eq),
        # Midpoints of bins of equal probability give more weight to the tails.
        ("ecc_mid", mu[..., None] + sig[..., None] * ndtri((ranks + 0.5) / M)),
        ("break_ranks", independent),
    ]:
        if mixture and name in ["break_ranks", "verified"]:
            continue
        periods = p.transpose(0, 2, 1) @ ww
        e = effects(b, periods)
        if name == "raw":
            np.testing.assert_allclose(
                e[:, :2], np.einsum("nmgk,ngk->nmg", tempfeatures(periods[:, :2]), b), atol=1e-10
            )
        push(name, e)
    # Independent random Gaussian samples in every replication at each site and knot.
    # The raw rank vector of member m is used at every site and step within each replication.
    for seed in [1] if mixture else [1, 2]:
        rng = np.random.default_rng([413, int(day), seed])
        normal = rng.standard_normal((*x.shape[:2], BATCHES, M))
        normal.sort(axis=-1)
        ordered = np.take_along_axis(normal, ranks[:, :, None, :], axis=-1)
        np.testing.assert_array_equal(np.sort(ordered[:, :, :2], axis=-1), normal[:, :, :2])
        paths = (
            (mu[:, :, None, None] + sig[:, :, None, None] * ordered)
            .reshape(len(x), 6, TOTAL)
            .transpose(0, 2, 1)
        )
        period = paths @ ww
        values = effects(b, period)
        if seed == 1:
            for n in (M, 10 * M, TOTAL):
                push("ecc_r" + str(n), values[:, :n])
        else:
            push("ecc_repeat", values)
    if mixture:
        return idx, peaks
    weather = {}
    for method, w in [("raw", x), ("ecc_q", eq)]:
        # Verify the five target UTC knots 24..48. Weather CRPS measures the empirical CDF.
        y = verifying[idx, 1:]
        w = np.sort(w[:, 1:], axis=-1)
        loss = np.mean(np.abs(w - y[..., None]), axis=-1) - w @ (
            (2 * np.arange(1, M + 1) - (M + 1)) / M**2
        )
        weather[method] = loss.mean(-1)
    return idx, first, weather


def weighted_noise():
    good = (~test) & np.isfinite(peak_truth)
    resid = (
        peak_truth[good] - intercepts[good] - effects(coeff[good], Tactual[good, None])[:, 0, 4]
    ) / units[good]
    weight = 1 / np.bincount(j[good])[j[good]]
    i = np.argsort(resid)
    mid = (np.cumsum(weight[i]) - 0.5 * weight[i]) / weight.sum()
    return np.interp((np.arange(51) + 0.5) / 51, mid, resid[i])


def main():
    global \
        groups, \
        coeff, \
        raw, \
        loc, \
        scale, \
        verifying, \
        bst, \
        test, \
        mixture, \
        mixture_q, \
        noise, \
        units, \
        intercepts, \
        peak_truth, \
        j, \
        Tactual
    start = time.monotonic()
    mixture = "--mixture" in sys.argv
    path = OUT / "inputs/panel.npz"
    with np.load(V2_RESPONSE) as data, np.load(path) as a:
        d0, j0 = data["grid"], data["j"]
        assert np.array_equal(a["day"], DAY) and np.array_equal(a["j"], np.arange(77))
        ix = (
            np.isfinite(a["raw"][d0, j0]).all((1, 2))
            & np.isfinite(a["mu"][d0, j0]).all(1)
            & np.isfinite(a["sigma"][d0, j0]).all(1)
        )
        d, j, bst, coeff, test = (
            d0[ix],
            j0[ix],
            data["bst"][ix],
            data["coeff"][ix],
            data["test"][ix],
        )
        verifying = a["truth"][d, j].astype(float)
        Tactual = data["temp"][ix]
        raw, loc, scale = [a[k][d, j].astype(float) for k in ("raw", "mu", "sigma")]
        np.testing.assert_allclose(Tactual, np.einsum("ijk,ik->ij", W[bst], verifying))
        units = data["spread"][ix, -1]
        intercepts = data["offset"][ix, -1]
        peak_truth = data["truth"][ix, -1]
    assert (scale > 0).all() and raw.shape[-1] == M
    if mixture:
        from mixture import mixture_q

        noise = weighted_noise()
        assert np.all(np.diff(noise) >= 0)
        mixture_q(np.zeros((1, 51)), noise, LEVELS)
    groups = {day: np.flatnonzero(d == day) for day in np.unique(d[test] if mixture else d)}
    print("Dates", len(groups), "full panel", len(j), "test", test.sum(), flush=True)
    values = {}
    wc = {}
    with get_context("fork").Pool(int(os.environ.get("WEATHER_JOBS", 10))) as pool:
        for i, row in enumerate(pool.imap_unordered(score_day, groups)):
            idx, result = row[:2]
            for k, v in result.items():
                if k not in values:
                    values[k] = np.full((len(d), *v.shape[1:]), np.nan)
                values[k][idx] = v
            if not mixture:
                for k, v in row[2].items():
                    if k not in wc:
                        wc[k] = np.empty(len(d))
                    wc[k][idx] = v
            if (i + 1) % 75 == 0:
                print(i + 1, round(time.monotonic() - start, 1), flush=True)
    for v in values.values():
        assert np.isfinite(v[test] if mixture else v).all()
    if not mixture:
        assert set(values) == set(METHODS)
        np.testing.assert_allclose(
            values["verified"][:, :, 0], effects(coeff, Tactual[:, None])[:, 0], atol=1e-9
        )
        assert np.all(values["raw"][:, :, 1] >= 0)
    out = "mixture" if mixture else "moments"
    np.savez(
        OUT / f"{out}.npz", ix=ix, d=d, j=j, **values, **{"weather_" + k: v for k, v in wc.items()}
    )
    print(out, "completed in", round(time.monotonic() - start, 1), "seconds")


if __name__ == "__main__":
    main()
