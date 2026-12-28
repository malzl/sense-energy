"""Native weather grids -> local rolling EMOS -> ECC-Q member trajectories."""

import os
import sys
import multiprocessing as mp
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.optimize import minimize
from ensemble_source import DAYS, WX, START, ROOT, ROLL, STEP, location, source_path, save

# mm per 6 hours equivalent, W/m2 for mean flux, fraction for RH.
FIELDS = dict(
    temp=(10.0, -np.inf, np.inf),
    sun_mean=(200.0, 0.0, np.inf),
    wind_mean=(5.0, 0.0, np.inf),
    humidity_mean=(1.0, 0.0, 1.0),
    rain_mean=(1.0, 0.0, np.inf),
)
LAG = 100  # final ERA5 publication buffer in days, applied to valid times
BLOCK = 30
HISTORY = 365
OUT = ROLL / "ensemble"


def rh(t, d):
    return np.clip(np.exp(17.625 * d / (243.04 + d) - 17.625 * t / (243.04 + t)), 0, 1)


def era5():
    import pandas as pd

    root = ROOT / "results/experiments"
    labels = list(pd.read_csv(root / "hospital_forecast_v2/roster.csv").sort_values("j").site)
    labels += list(pd.read_csv(root / "hospital_forecast/mobility/roster.csv").site)
    w = pd.read_parquet(
        ROOT / "code/data/interim/weather_reanalysis.parquet",
        columns=["datetime", "site_code", "t2m", "d2m", "ssrd", "tp", "u10", "v10"],
    )
    w = w[w.site_code.isin(labels)].set_index(["datetime", "site_code"]).unstack()
    ix, inv = location()
    rep = np.array([np.where(inv == i)[0][0] for i in range(len(ix))])
    dates = pd.date_range(START, periods=24 * (len(DAYS) + 10), freq="h", tz="UTC")

    def at(k):
        a = w[k].reindex(index=dates, columns=labels).to_numpy("f")
        assert np.isfinite(a).all() and (a[:, rep][:, inv] == a).all(), k
        return a[:, rep]

    t = at("t2m") - 273.15
    save(
        WX / "era5.npz",
        temp=t,
        humidity_mean=rh(t, at("d2m") - 273.15),
        wind_mean=np.hypot(at("u10"), at("v10")),
        rain_mean=at("tp") * 6000,
        sun_mean=at("ssrd") / 3600,
    )


def prepare(name):
    import pandas as pd

    path = WX / name
    path.mkdir(exist_ok=True)
    if (path / "info.npz").exists():
        return
    first = {"ifs": "2022-12-07", "aifs": "2025-07-02", "hindcast": "2023-01-01"}[name]
    days = np.where(DAYS >= np.datetime64(first))[0]
    assert all(source_path(name, i).exists() for i in days), name
    m = 4 if name == "hindcast" else 51
    step = STEP if name == "ifs" else np.arange(6 if m == 4 else 0, 73 if m == 4 else 229, 6)
    mask = (step > 0) & (step <= 228)
    h = step[mask]
    _, actual = location()
    forecast = np.load(source_path(name, days[0]))["inv"] if m == 4 else actual
    pair, inv = np.unique(np.c_[forecast, actual], axis=0, return_inverse=True)
    shape = (len(days), len(pair), len(h), m)
    print(name, shape, flush=True)
    raw = {
        k: np.lib.format.open_memmap(path / (k + "_raw.npy"), "w+", dtype="f", shape=shape)
        for k in FIELDS
    }
    fixes = pd.read_csv(ROLL / "weather_originals.csv")
    repaired = 0
    for j, i in enumerate(days):
        with np.load(source_path(name, i)) as f:
            assert f["init"] == DAYS[i].astype("datetime64[ns]").astype("i8")
            if m == 4:
                np.testing.assert_array_equal(f["inv"], forecast)
            z = f["values"][:, mask]
        if not np.isfinite(z).all():
            assert name == "ifs", (i, np.isnan(z).sum())
            # Audited negative accumulation increments only.
            d = int(str(DAYS[i]).replace("-", ""))
            for field, s, member in np.unique(np.argwhere(~np.isfinite(z))[:, :3], axis=0):
                k = {4: "tp", 5: "ssrd"}[field]
                r = fixes[
                    (fixes.run == d)
                    & (fixes.step == h[s])
                    & (fixes.member == member)
                    & (fixes.field == k)
                ]
                n = np.isnan(z[field, s, member]).sum()
                assert len(r) == 1 and n == r.negative.iloc[0], (d, h[s], member, k, n)
                z[field, s, member] = np.nan_to_num(z[field, s, member])
                repaired += n
        t, d, u, v, pr, sun = z
        for k, b in zip(
            FIELDS, [t, np.maximum(0, sun), np.hypot(u, v), rh(t, d), np.maximum(0, pr) * 21600]
        ):
            raw[k][j] = b.transpose(2, 0, 1)[pair[:, 0]]
    print(name, "repaired", repaired, flush=True)
    for a in raw.values():
        a.flush()
    with np.load(WX / "era5.npz") as obs:
        target = {}
        for k in FIELDS:
            index = days[:, None] * 24 + h[None, :]
            v = obs[k][:, pair[:, 1]]
            if k in ["rain_mean", "sun_mean"]:
                acc = np.cumsum(v, axis=0, dtype="d")
                width = np.diff(np.r_[0, h])
                y = np.maximum(0, (acc[index] - acc[index - width]) / width[None, :, None])
            else:
                y = v[index]
            target[k] = y.transpose(0, 2, 1).astype("f")
    save(path / "obs.npz", **target)
    save(path / "info.npz", days=days, hours=h, map=inv.ravel(), members=m, repairs=repaired)


# CRPS and gradient for a normal distribution with censoring at either endpoint.
def objective(theta, X, V, y, lo, hi):
    mu = X @ theta[:-2]
    sd = np.sqrt(V @ theta[-2:])
    z = (y - mu) / sd
    lower = (lo - mu) / sd
    upper = (hi - mu) / sd

    def phi(v):
        return np.exp(-0.5 * v * v) * 0.3989422804014327

    F = 2 * ndtr(z) - 1
    ds = 2 * phi(z)
    dm = -F
    v = (y - mu) * F
    mass = 1.0
    if np.isfinite(lo):
        a = ndtr(lower)
        mass = mass - ndtr(np.sqrt(2) * lower)
        dm = dm + a * a
        ds = ds - 2 * a * phi(lower)
        v = v - (lo - mu) * a * a
    if np.isfinite(hi):
        b = ndtr(-upper)
        mass = mass - ndtr(-np.sqrt(2) * upper)
        dm = dm - b * b
        ds = ds - 2 * b * phi(upper)
        v = v + (hi - mu) * b * b
    ds -= mass / np.sqrt(np.pi)
    return (v + sd * ds).mean(), np.r_[dm @ X, (0.5 * ds / sd) @ V] / len(y)


def design(x, h, scale):
    mean = x.mean(axis=-1, dtype="d") / scale
    var = x.var(axis=-1, dtype="d") / (scale**2)
    f = np.broadcast_to(h * np.pi / 12, mean.shape)
    return np.stack([np.ones_like(mean), mean, np.sin(f), np.cos(f)], -1), np.stack(
        [np.ones_like(var), var], -1
    )


def ecc(x, z, seed):
    # Random tie order shared by all grid cells for the same forecast time.
    rng = np.random.default_rng(seed)
    tie = rng.random(x.shape, dtype=np.float32)
    order = np.lexsort((tie, x), axis=-1)
    result = np.empty_like(x)
    np.put_along_axis(result, order, z, axis=-1)
    return result


def cell(i):
    x = RAW[:, i]
    scale, lo, hi = FIELDS[KEY]
    X, V = design(x, HOURS, scale)
    y = OBS[:, i].astype("d") / scale
    m = x.shape[-1]
    normal = ndtri((np.arange(m) + 0.5) / m)
    z = np.empty_like(x)
    # First period without verified history is saved as raw, never labelled calibrated.
    z[:WARM] = np.sort(x[:WARM], axis=-1)
    fitted = []
    for start in range(WARM, len(x), BLOCK):
        stop = min(len(x), start + BLOCK)
        for group in np.unique(GROUP):
            where = GROUP == group
            end = start - LAG - int(np.ceil(HOURS[where].max() / 24))
            assert end >= 30 and (end - 1) * 24 + HOURS[where].max() < (start - LAG) * 24
            past = slice(max(0, end - HISTORY), end)
            A = X[past][:, where].reshape(-1, 4)
            B = V[past][:, where].reshape(-1, 2)
            Y = y[past][:, where].ravel()
            theta = np.array([0.0, 1.0, 0.0, 0.0, 0.01, 1.0])
            opt = minimize(
                objective,
                theta,
                args=(A, B, Y, lo, hi),
                jac=True,
                method="L-BFGS-B",
                bounds=[
                    (None, None),
                    (0, None),
                    (None, None),
                    (None, None),
                    (1e-6, None),
                    (0, None),
                ],
                options={"maxiter": 500, "maxls": 60, "ftol": 1e-8},
            )
            if not np.isfinite(opt.fun) or not opt.success:
                raise RuntimeError((KEY, i, start, group, opt.message))
            th = opt.x
            fitted.append(np.r_[i, start, stop, group, end, th])
            mu = X[start:stop, where] @ th[:4]
            sd = np.sqrt(V[start:stop, where] @ th[4:])
            z[start:stop, where] = scale * np.clip(mu[..., None] + sd[..., None] * normal, lo, hi)
    if KEY == "sun_mean":
        z[np.max(x, axis=-1) == 0] = 0
    out = ecc(x, z, 20261225 + list(FIELDS).index(KEY))
    assert np.isfinite(out).all() and np.array_equal(np.sort(out, axis=-1), z)
    assert np.array_equal(out[:WARM], x[:WARM])
    CAL[:, i] = out
    w = (2 * np.arange(m) + 1 - m) / (m * m)

    def score(a):
        return np.abs(a - y[..., None] * scale).mean(axis=-1) - np.sort(a, axis=-1) @ w

    return fitted, np.stack([score(x), score(out)])


def calibrate(name, key, n):
    global RAW, OBS, KEY, CAL, HOURS, GROUP, WARM
    KEY = key
    path = WX / name
    if (path / (key + "_fit.npz")).exists():
        return
    info = np.load(path / "info.npz")
    HOURS = info["hours"]
    GROUP = np.searchsorted([24, 48, 96, 144, 192, 228], HOURS)
    WARM = LAG + int(np.ceil(HOURS.max() / 24)) + 30
    RAW = np.load(path / (key + "_raw.npy"), mmap_mode="r")
    OBS = np.load(path / "obs.npz")[key]
    CAL = np.lib.format.open_memmap(path / (key + "_ecc.npy"), "w+", dtype="f", shape=RAW.shape)
    with mp.get_context("fork").Pool(n) as pool:
        results = pool.map(cell, range(RAW.shape[1]), chunksize=1)
    CAL.flush()
    score = np.stack([r[1] for r in results], axis=2)
    params = np.concatenate([r[0] for r in results])
    save(path / (key + "_fit.npz"), theta=params, warm=WARM, lag=LAG, crps=score.astype("f"))
    print(
        name,
        key,
        "first calibrated",
        DAYS[info["days"][WARM]],
        "raw,ecc",
        score[:, WARM:].mean(axis=(1, 2, 3)),
        flush=True,
    )


if __name__ == "__main__":
    os.umask(0o077)
    if not (WX / "era5.npz").exists():
        era5()
    for name in sys.argv[1:]:
        prepare(name)
        for key in FIELDS:
            calibrate(name, key, 12)
