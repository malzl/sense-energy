"""Reproduce the classical experiments and retain private, fresh-issue CPU errors.

The April evaluation uses a new estimation and validation split. All checks
operate on fresh issues without the old rolling scores. Eligibility applies at
the actual issue, with 336 future half-hours and no stale rows.
All model factors are numeric arrays or LightGBM model text. No pickle loading.
"""

import argparse
import multiprocessing as mp
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from grid import PRIV, P
from models import EXTERNAL, PLAIN, REFERENCES, VISITS, Fit, dataset
from verify import targets

# 'combined' includes spatial peer features. The full weather arm is nonspatial.
ARMS = REFERENCES + PLAIN + ["refit"] + [k for k in EXTERNAL if k != "combined"] + VISITS
DIRECTORY = PRIV / "cpu_residuals"
STEP = 28 * 48
CHANGED_VISITS = {"visits", "stale"}


def check_panel(a, visit):
    # All ends are exclusive. Confirmation uses wall time, independent of DST.
    dates = (
        ["2024-04-01", "2024-09-30", "2024-10-01", "2024-10-31", "2024-11-01", "2025-01-01"]
        if visit
        else ["2023-06-01", "2025-01-31", "2025-02-01", "2025-03-31", "2025-04-01", "2026-05-09"]
    )
    expected = np.array(dates, dtype="datetime64[ns]").astype("i8")
    tr, te, va, ve, ts, stop = a["split"]
    actual = np.r_[a["wall"][[tr, te, va, ve, ts]], a["wall"][stop - 1] + 1_800_000_000_000]
    np.testing.assert_array_equal(actual, expected)
    assert te + 48 == va and ve + 48 == ts and a["anchors"][0] == ts - 15
    np.testing.assert_allclose(a["scale"], np.nanmean(a["y"][tr:te].astype(float), axis=0))


def inputs(arm):
    # Separate article check. Reuse the corrected KH03 vintages and issued
    # weather without changing the configurations of the running queue.
    if arm == "joint":
        return inputs("beds")
    if arm not in ARMS:
        raise ValueError(f"Outside the current nonspatial CPU study: {arm}")
    a = dataset(visit=arm in VISITS)
    check_panel(a, arm in VISITS)
    if arm == "beds":
        # A November revision of an older quarter must not supersede September's release.
        days = a["wall"][::48].astype("datetime64[ns]").astype("datetime64[D]")
        changed = (days >= np.datetime64("2025-11-26")) & (days < np.datetime64("2026-02-20"))
        with np.load(PRIV / "beds_asof.npz") as f:
            for name in ("available", "occupied_fraction"):
                expected = a["loc"][name].copy()
                expected[changed] = expected[np.flatnonzero(changed)[0] - 1]
                np.testing.assert_array_equal(f[name], expected)
                a["loc"][name] = f[name]
        a["changed_beds"] = changed
    if arm in EXTERNAL + VISITS:
        path = PRIV / ("visit_weather.npz" if arm in VISITS else "main_weather.npz")
        with np.load(path) as f:
            a["ifs"] = dict(f)
        a["w"].update(a["ifs"])
        a["long"] = True
    return a


def store(path, **values):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if shutil.disk_usage(path.parent).free < 12 * 2**30:
        raise OSError("Private CPU archive would breach the disk reserve")
    tmp = path.with_suffix(f".{os.getpid()}.part.npz")
    np.savez_compressed(tmp, **values)
    tmp.replace(path)


def snapshot(fit, path):
    """Minimal parameters needed to reproduce all 103 quantiles."""
    packed = dict(arm=fit.arm, levels=P, last=fit.last, split=fit.a["split"])
    if fit.arm in CHANGED_VISITS:
        packed["visit_release_slot"] = 33
    if fit.arm in ("beds", "joint"):
        packed["beds_asof"] = True
    if "kde" in fit.arm:
        packed["kde"] = fit.a["_kde"]
    else:
        packed["calibration"] = fit.q
        model = fit.fits[0]
        if fit.arm in ("lear", "tiny"):
            many = [model[k] for k in range(len(model))] if fit.arm == "lear" else [model]
            for k, (scaler, pred) in enumerate(many):
                packed[f"mean{k}"] = scaler.mean_
                packed[f"scale{k}"] = scaler.scale_
                if fit.arm == "lear":
                    packed[f"coef{k}"] = pred.coef_
                    packed[f"intercept{k}"] = pred.intercept_
                else:
                    packed["layers"] = pred.n_layers_
                    for i, value in enumerate(pred.coefs_):
                        packed[f"weight{i}"] = value
                        packed[f"bias{i}"] = pred.intercepts_[i]
        elif model is not None:
            packed["trees"] = np.frombuffer(model.model_to_string().encode(), dtype=np.uint8)
    store(path, **packed)


def reload_estimator(arm, z, n):
    if "trees" in z:
        import lightgbm as lgb

        return lgb.Booster(model_str=z["trees"].tobytes().decode())
    if arm not in ("lear", "tiny"):
        return None

    from sklearn.linear_model import Lasso
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    models = {}
    for k in range(n if arm == "lear" else 1):
        scaler = StandardScaler()
        scaler.mean_, scaler.scale_ = z[f"mean{k}"], z[f"scale{k}"]
        scaler.n_features_in_ = len(scaler.mean_)
        if arm == "lear":
            pred = Lasso()
            pred.coef_, pred.intercept_ = z[f"coef{k}"], z[f"intercept{k}"][()]
        else:
            pred = MLPRegressor()
            pred.n_layers_ = int(z["layers"])
            pred.n_outputs_ = 1
            pred.out_activation_ = "identity"
            pred.coefs_ = [z[f"weight{i}"] for i in range(pred.n_layers_ - 1)]
            pred.intercepts_ = [z[f"bias{i}"] for i in range(pred.n_layers_ - 1)]
        pred.n_features_in_ = scaler.n_features_in_
        models[k] = make_pipeline(scaler, pred)
    return models if arm == "lear" else models[0]


class Replay(Fit):
    """Read the exact fitted factors without training or access to volatile RAM."""

    def __init__(self, arm, root=DIRECTORY, a=None):
        self.a = inputs(arm) if a is None else a
        self.arm, self.weeks = arm, 0
        self.folder = root / arm
        self.last = None
        self.epochs = {}
        epoch = self.a["anchors"][0]
        for b in self.a["anchors"]:
            if arm == "refit" and b >= epoch + STEP:
                epoch = b
            self.epochs[b] = epoch

    def forecast(self, b, offsets=None):
        epoch = self.epochs[b]
        if self.last != epoch:
            with np.load(self.folder / f"model_{epoch}.npz") as f:
                z = dict(f)
            if str(z["arm"]) != self.arm or int(z["last"]) != epoch:
                raise ValueError("Mismatched fitted model")
            np.testing.assert_array_equal(z["split"], self.a["split"])
            if self.arm in CHANGED_VISITS and int(z["visit_release_slot"]) != 33:
                raise ValueError("Wrong visit release time")
            if self.arm in ("beds", "joint") and not z["beds_asof"]:
                raise ValueError("Outdated quarterly bed release")
            np.testing.assert_array_equal(z["levels"], P)
            if "kde" in z:
                self.a["_kde"] = z["kde"]
            else:
                self.q = z["calibration"]
                self.fits = {0: reload_estimator(self.arm, z, len(self.a["scale"]))}
            self.last = epoch
        return super().forecast(b, offsets)


def audit_crps(a, b, q, data):
    """Independently integrate squared CDF errors for a valid site and lead each day."""
    valid = np.flatnonzero(np.isfinite(data["residual"]))
    if not len(valid):
        return
    site, h = np.unravel_index(valid[(b // 48 * 37) % len(valid)], data["residual"].shape)
    y = np.float32(a["y"][b + h, site] / a["scale"][site])
    x = q[site, h].astype(float)
    dx = np.diff(x)
    lower = np.clip(y - x[:-1], 0, dx)
    mid = P[:-1] + np.diff(P) * np.divide(lower, dx, out=np.zeros_like(dx), where=dx > 0)

    def integral(width, left, right):
        return np.sum(width * (left**2 + left * right + right**2) / 3)

    score = max(0, x[0] - y, y - x[-1])
    score += integral(lower, P[:-1], mid) + integral(dx - lower, 1 - mid, 1 - P[1:])
    np.testing.assert_allclose(score, data["crps"][site, h], atol=2e-6, rtol=2e-6)


def error(a, b, q, u=0):
    obs, ok, _ = targets(a, b, len(a["scale"]))
    return np.where(ok[:, u, None], q[:, :336, len(P) // 2] - obs[u : u + 336].T, np.nan)


def audit_visits(a, arm):
    """Check all issue slots and forecast leads, including the 16:30 release boundary."""
    from features import visit_days

    shift = 7 * int(arm == "stale")
    for day in a["split"][[0, 2, 4]] // 48:
        u = 48 * day + np.arange(48)[:, None]
        t = u + np.arange(384)
        d, w = visit_days(u, t, bool(shift))
        latest = day - 1 - (u % 48 < 33).astype(int) - shift
        np.testing.assert_array_equal(d, latest)
        np.testing.assert_array_equal(w, latest - (latest - t // 48) % 7)
    print(arm, "verified visit availability at 16:30 following day", flush=True)


def daily(arm, root=DIRECTORY, smoke=False):
    from cadence_scores import score_fresh, write_issue

    tic = time.monotonic()
    folder = root / arm
    path = folder / "daily.npz"
    if path.exists():
        with np.load(path) as old:
            np.testing.assert_array_equal(old["split"], inputs(arm)["split"])
        print(arm, "already archived", flush=True)
        return
    a = inputs(arm)
    if arm in CHANGED_VISITS:
        audit_visits(a, arm)
    fit = Fit(a, arm, deadline=None)
    replay = Replay(arm, root=root, a=a)
    bs = a["anchors"]
    if smoke:
        # Start, pre-transition, near the end and right-censored end.
        cut = np.flatnonzero(np.diff(bs) > 48)
        ix = np.unique(np.r_[0, cut[:1], len(bs) - 2, len(bs) - 1])
        if arm == "refit":
            ix = np.array([0, 27, 28, 29])
        bs = bs[ix]
    errors = np.empty((len(bs), 1, len(a["scale"]), 336), dtype="f")
    last = None
    for i, b in enumerate(bs):
        q = fit.forecast(b, [0])
        if last != fit.last:
            snapshot(fit, folder / f"model_{fit.last}.npz")
            last = fit.last
            np.testing.assert_array_equal(replay.forecast(b, [0]), q)
        data = score_fresh(a, b, q[0], P)
        audit_crps(a, b, q[0], data)
        errors[i, 0] = data["residual"]
        np.testing.assert_array_equal(errors[i, 0], error(a, b, q[0]))
        if smoke:
            np.testing.assert_array_equal(replay.forecast(b, [0]), q)
            np.testing.assert_array_equal(fit.forecast(b, [0, 24])[0], q[0])
        else:
            write_issue("cpu_" + arm, b, 0, data)
        if i % 48 == 0:
            print(arm, i + 1, len(bs), round(time.monotonic() - tic, 1), flush=True)
    store(
        path,
        split=a["split"],
        anchors=bs,
        offsets=np.array([0]),
        scale=a["scale"],
        wall_ns=a["wall"][bs, None],
        utc_ns=a["utc"][bs, None],
        error=errors,
    )
    with np.load(path) as f:
        np.testing.assert_array_equal(f["error"], errors)
    print(
        arm,
        "verified",
        len(bs),
        "dates",
        int(np.isfinite(errors).sum()),
        "errors",
        path.stat().st_size,
        "bytes",
        round(time.monotonic() - tic, 1),
        "seconds",
        flush=True,
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--only", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        with (
            tempfile.TemporaryDirectory(dir=PRIV) as folder,
            mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool,
        ):
            pool.starmap(daily, [(k, Path(folder), True) for k in args.only], chunksize=1)
    else:
        with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
            pool.map(daily, args.only, chunksize=1)
