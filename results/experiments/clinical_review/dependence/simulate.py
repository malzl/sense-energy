"""Temporal dependence and upper-tail sensitivity for daily peak forecasts.

Read the shared test and earlier archives only. Save predictions locally, aligned
to each archive's eligible day-ahead case order. No individual identifiers.
"""

import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import time

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
R = HERE.parents[1] / "hospital_forecast_v2"
PAPER = HERE.parents[2] / "papers/clinical_forecasting"
sys.path.insert(0, str(PAPER / "hierarchy"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from _paths import TAU, interpolate  # noqa: E402
from _paths import crps13 as crps13  # noqa: E402
from scipy.special import ndtri  # noqa: E402

SEED = 413
N = 28
REPS = 8
MID = (np.arange(N) + 0.5) / N
SCALE = None
DATA = {}


def ranks(x):
    return np.argsort(np.argsort(x, axis=-1, kind="stable"), axis=-1)


def archive(test):
    df = pd.read_parquet(R / ("cases/d01.parquet" if test else "inputs/confirm.parquet"))
    if test:
        df = df.loc[df.split.eq("test") & df.eligible].reset_index(drop=True)
    name = "d01" if test else "confirm_d01"
    q = np.load(R / f"forecasts/{name}/large_c32768_temp.npy", mmap_mode="r")
    with np.load(R / "panel.npz") as a:
        y = a["y"][
            df["first"].to_numpy()[:, None] + np.arange(48), df.j.to_numpy()[:, None]
        ].astype(float)
    assert q.shape == (*y.shape, 13) and (np.isfinite(y).sum(1) == df.observed).all()
    # Leave 31 May 2025 out of the training archive, as in the paper.
    start = pd.Timestamp("2025-06-01" if test else "2024-06-01")
    df = df.assign(daynum=(df.day - start).dt.days)
    df = df.loc[(df.observed == 48) & ~df.clock_change & (df.daynum < (342 if test else 364))]
    assert not df.duplicated(["j", "day"]).any()
    return df, y, q


def sample(j, test):
    df, y, forecast = DATA[test]
    g = df.loc[df.j.eq(j)].sort_values("day")
    d = g.daynum.to_numpy()
    idx = g.index.to_numpy()
    target = y[idx]
    q = np.maximum(0, forecast[idx].astype(float))
    assert np.isfinite(target).all() and np.isfinite(q).all() and np.all(np.diff(q, axis=2) >= 0)
    err = (target - q[..., 6]) / np.maximum(0.01 * SCALE[j], q[..., 11] - q[..., 1])
    end = np.searchsorted(d, d - 2, side="right")
    t = np.flatnonzero(end >= N)
    donors = end[t, None] + np.arange(-N, 0)
    assert np.all(g.day.to_numpy()[donors] + np.timedelta64(1, "D") <= g.issue.to_numpy()[t, None])
    assert np.all(d[donors] <= d[t, None] - 2)
    order = ranks(err[donors].transpose(0, 2, 1))
    return dict(case=idx[t], day=d[t], y=target[t], q=q[t], order=order, errors=err)


def gaussian_multiplier(u):
    return (ndtri(u) - ndtri(0.95)) / (ndtri(0.95) - ndtri(0.90))


def exponential_multiplier(u):
    return np.log(0.05 / (1 - u)) / np.log(2.0)


def margins(q, n=N):
    u = (np.arange(n) + 0.5) / n
    base = interpolate(u, TAU, q)
    ret = {"flat": base}
    ix = u > 0.95
    spread = (q[..., -1] - q[..., -2])[..., None]
    for name, slope in (("normal", gaussian_multiplier), ("exponential", exponential_multiplier)):
        z = base.copy()
        z[..., ix] += spread * slope(u[ix])
        assert np.all(z >= base)
        ret[name] = z
    return ret


def peak(paths):
    z = np.sort(paths.max(axis=1), axis=-1)
    return interpolate(TAU, (np.arange(z.shape[1]) + 0.5) / z.shape[1], z)


def permute(historical, size, offset=0):
    # Return the maximum within each block before shuffling blocks independently.
    if size == 1:
        return historical
    if offset == 0:
        return historical.reshape(len(historical), 48 // size, size, N).max(axis=2)
    return np.maximum.reduceat(historical, np.r_[0, np.arange(offset, 48, size)], axis=1)


def normals(z):
    """Gaussian normal scores with unit second moment at each half-hour."""
    a = ndtri((z + 0.5) / z.shape[-1])
    return a / np.sqrt(np.mean(a * a, axis=-1, keepdims=True))


def fit_copulas(order, err_prior):
    # Empirical correlation of the 28 x 48 normal score matrix.
    x = normals(order)
    c = x @ x.transpose(0, 2, 1) / N
    p = normals(ranks(err_prior.T))
    prior = p @ p.T / p.shape[1]
    # Oracle approximating shrinkage to identity, as implemented in sklearn OAS.
    trace2 = np.sum(c * c, axis=(-1, -2))
    alpha = np.minimum(1.0, (trace2 + 48**2) / ((N + 1) * np.maximum(1e-10, trace2 - 48)))
    shrunk = (1 - alpha[:, None, None]) * c + alpha[:, None, None] * np.eye(48)
    return {"rolling": c, "oas": shrunk, "prior": prior, "blend": (prior + c) / 2}, alpha


def gel(c):
    # Correlation can be singular. Tiny jitter affects no reported precision.
    return np.linalg.cholesky(c + 1e-10 * np.eye(48))


def one_site(j):
    prior = sample(j, False)
    temp = sample(j, True)
    base = {}
    for period, fields in (("earlier", prior), ("test", temp)):
        q, order, y = (fields[k] for k in ("q", "order", "y"))
        preds = {}
        m = margins(q)
        joint = {key: np.take_along_axis(value, order, axis=-1) for key, value in m.items()}
        for tail, x in joint.items():
            preds["historical_" + tail] = peak(x)
        assert np.array_equal(np.sort(joint["flat"], axis=-1), m["flat"])
        preds["common_flat"] = peak(m["flat"])
        for size in [1, 12] if period == "earlier" else [1, 2, 4, 6, 8, 12, 16, 24]:
            blocks = {
                k: permute(x, size) for k, x in joint.items() if k == "flat" or size in (1, 12)
            }
            for name, block in blocks.items():
                scores = []
                for rep in range(REPS):
                    rng = np.random.default_rng([SEED, j, block.shape[1], rep])
                    scores.append(peak(rng.permuted(block, axis=-1)))
                preds[f"blocks_{size}_{name}"] = np.stack(scores, axis=1)
        if period == "test":
            for shift in [2, 4, 6, 8, 10]:
                block = permute(joint["flat"], 12, shift)
                preds[f"sixhour_shift_{shift}"] = np.stack(
                    [
                        peak(np.random.default_rng([SEED, j, 5, rep]).permuted(block, axis=-1))
                        for rep in range(REPS)
                    ],
                    axis=1,
                )
        # Directly count cases beyond the p95 ceiling, regardless of the path model.
        ceiling = q[..., -1].max(axis=1)
        diag = {
            "above_ceiling": 100 * (y.max(axis=1) > ceiling),
            "above_marginal_95": 100 * (y > q[..., -1]).mean(axis=1),
            "above_marginal_90": 100 * (y > q[..., -2]).mean(axis=1),
            "below_marginal_10": 100 * (y < q[..., 1]).mean(axis=1),
            "marginal_coverage": 100 * ((y <= q[..., -2]) & (y >= q[..., 1])).mean(axis=1),
            "zero_tail_spacing": 100 * (q[..., -1] == q[..., -2]).mean(1),
        }
        for tail, x in m.items():
            diag["above_" + tail + "_982"] = 100 * (y > x[..., -1]).mean(axis=1)
        if period == "test":
            correlations, alpha = fit_copulas(order, prior["errors"])
            diag["oas_weight"] = alpha
            for key, cor in correlations.items():
                root = gel(cor)
                vals = {k: [] for k in m}
                for rep in range(REPS):
                    rng = np.random.default_rng([SEED, j, 100, rep])
                    order_g = ranks(root @ rng.standard_normal((len(q), 48, N)))
                    for tail in m:
                        if tail == "exponential" and key in ("oas", "rolling"):
                            continue
                        model = np.take_along_axis(m[tail], order_g, axis=-1)
                        if rep == 0:
                            assert np.array_equal(np.sort(model, axis=2), m[tail])
                        vals[tail].append(peak(model))
                for tail, v in vals.items():
                    if v:
                        preds[f"gaussian_{key}_{tail}"] = np.stack(v, axis=1)
            # Refine the empirical copula within each of the 28 rank bins. Each donor
            # day supplies ten subpaths. Shuffle only within the same rank for a slot.
            for lo in range(0, len(q), 44):
                sl = slice(lo, min(lo + 44, len(q)))
                m2 = margins(q[sl], n=N * 10)
                shape = (len(q[sl]), 48, 10 * N)
                offsets = np.broadcast_to(np.arange(10), (*shape[:2], N, 10))
                rng = np.random.default_rng([SEED, j, 200, lo])
                smooth_order = (order[sl, ..., None] * 10 + rng.permuted(offsets, axis=-1)).reshape(
                    shape
                )
                for key in [
                    "historical",
                    "gaussian_prior",
                    "gaussian_blend",
                    "gaussian_oas",
                    "gaussian_rolling",
                ]:
                    if key == "historical":
                        ix = smooth_order
                    else:
                        cor = correlations[key.split("_")[1]]
                        root = gel(cor if cor.ndim == 2 else cor[sl])
                        rng = np.random.default_rng([SEED, j, 300, lo])
                        ix = ranks(root @ rng.standard_normal(shape))
                    for tail in m2:
                        label = f"{key}_280_{tail}"
                        if label not in preds:
                            preds[label] = np.full((len(q), 13), np.nan)
                        preds[label][sl] = peak(np.take_along_axis(m2[tail], ix, axis=-1))
        z = dict(
            case=fields["case"],
            day=fields["day"],
            site=np.full(len(y), j),
            scale=np.full(len(y), SCALE[j]),
            peak=y.max(axis=1),
        )
        base[period] = {
            **z,
            **{f"q_{k}": v for k, v in preds.items()},
            **{f"diag_{k}": v for k, v in diag.items()},
        }
    return base


def main():
    global SCALE
    start = time()
    roster = pd.read_csv(R / "roster.csv").sort_values("j")
    assert np.array_equal(roster.j, np.arange(77))
    SCALE = roster.scale_kwh.to_numpy()
    DATA.update({test: archive(test) for test in [False, True]})
    with ProcessPoolExecutor(max_workers=5, mp_context=mp.get_context("fork")) as pool:
        out = []
        for j, site in enumerate(pool.map(one_site, range(77))):
            out.append(site)
            if j % 5 == 0:
                print(j + 1, "sites in", round(time() - start, 1), "s", flush=True)
    for period in ["earlier", "test"]:
        keys = out[0][period].keys()
        case = np.concatenate([o[period]["case"] for o in out])
        assert len(np.unique(case)) == len(case) == (21240 if period == "test" else 23640)
        si = np.argsort(case)
        joined = {key: np.concatenate([o[period][key] for o in out])[si] for key in keys}
        assert all(np.isfinite(v).all() for v in joined.values())
        # Use atomic replacement when refreshing the local arrays.
        tmp = HERE / (period + "_peak_forecasts.tmp.npz")
        np.savez(tmp, levels=TAU, **joined)
        os.replace(tmp, HERE / (period + "_peak_forecasts.npz"))
        print(period, len(case), len(keys), round(time() - start, 1), "s", flush=True)


if __name__ == "__main__":
    main()
