"""Existing SENSE controls and forward-only load baselines for Portugal."""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from sampling import GAP, PROBS, ROOT, empirical, read, save


def truth(d):
    return d["x"][d["j"][:, None], d["day"][:, None] * 48 + np.arange(48)]


def sense():
    d = read("sense")
    path = ROOT / "results/experiments/hospital_forecast_v2"
    cases = pd.read_parquet(path / "cases/d01.parquet")
    cases = cases[cases.split.eq("test") & cases.eligible].reset_index(drop=True)
    loc = pd.MultiIndex.from_frame(cases[["first", "j"]]).get_indexer(
        pd.MultiIndex.from_arrays([d["day"] * 48, d["j"]])
    )
    assert (loc >= 0).all() and len(np.unique(loc)) == len(loc)
    np.testing.assert_array_equal(cases["last"].to_numpy()[loc] + 1, d["origin"])
    y = truth(d)
    scale = d["scale"][d["j"]]
    result = {}
    for name, file in [
        ("lightgbm", "lgb_long"),
        ("lear", "lear"),
        ("seasonal", "weekly_persistence"),
        ("chronos3_large", "large_c32768_none"),
    ]:
        arr = np.load(path / "forecasts/d01" / (file + ".npy"), mmap_mode="r")
        assert arr.shape == (len(cases), 48, 13)
        q = arr[loc][:, :, [1, 2, 4, 5, 6, 7, 8, 10, 11]].transpose(0, 2, 1)
        result[name] = empirical(q, y, scale)
    save("sense_refs", **result)
    print("SENSE", {name: round(a.mean(), 3) for name, a in result.items()}, flush=True)


def fill(y):
    # Only the clock-change days of this public panel are missing.
    ok = np.isfinite(y).all(1)
    z = y.copy()
    assert ok[0] and ok.sum() > len(ok) * 0.98
    for i in np.flatnonzero(~ok):
        assert i >= 7 and ok[i - 7]
        z[i] = y[i - 7]
    return z


def uci_lear_and_seasonal(d):
    sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast_v2"))
    # Avoid a collision with the historical module called references.
    from lear_v2 import aic_path

    start = time.monotonic()
    t = d["day"].min()
    out = {key: np.empty(len(d["day"])) for key in ["lear", "seasonal"]}
    for site, values in enumerate(d["x"]):
        y = values.reshape(-1, 48).astype(float)
        z = fill(y)
        days = np.arange(7, len(y))
        x = np.column_stack(
            [z[days - 1, :33], z[days - 2], z[days - 3], z[days - 7], np.eye(7)[d["dow"][days]]]
        )
        valids = np.isfinite(y[days]).all(1)
        # 112 validation days, with two days of separation before evaluation.
        fit_start = t - 114
        prediction = np.empty_like(z)
        for k in range(fit_start, len(y), 28):
            matched = (days <= k - 2) & valids
            evals = days[(days >= k) & (days < k + 28)]
            train_x, train_y = x[matched], y[days[matched]]
            future = x[evals - 7]
            fits = []
            for w in [56, 84, 364, len(train_y)]:
                X, Y = train_x[-w:], train_y[-w:]
                med = np.median(X[:, :177], axis=0)
                spread = np.median(abs(X[:, :177] - med), axis=0) / 0.6745
                spread = np.where(spread > 1e-9, spread, X[:, :177].std(0))
                kept = np.flatnonzero(spread > 1e-9)

                def transform(a, kept=kept, med=med, spread=spread):
                    return np.column_stack(
                        [np.arcsinh((a[:, kept] - med[kept]) / spread[kept]), a[:, 177:]]
                    )

                ztrain = transform(X)
                zfuture = transform(future) - ztrain.mean(0)
                ztrain -= ztrain.mean(0)
                gram = ztrain.T @ ztrain
                my = np.median(Y, 0)
                sy = np.median(abs(Y - my), 0) / 0.6745
                sy = np.where(sy > 1e-9, sy, Y.std(0))
                sy = np.where(sy > 1e-9, sy, 1.0)
                a = np.arcsinh((Y - my) / sy)
                ac = a - a.mean(0)
                cross = ztrain.T @ ac
                beta = np.empty_like(cross)
                for h in range(48):
                    v = np.sum(ac[:, h] ** 2)
                    beta[:, h] = aic_path(
                        gram, cross[:, h].copy(), v, len(Y), max(v / len(Y), 1e-12), 0.0, 5
                    )[0]
                with np.errstate(over="ignore"):
                    fits.append(np.clip(my + sy * np.sinh(a.mean(0) + zfuture @ beta), 0, Y.max(0)))
            prediction[evals] = np.mean(fits, 0)
        rows = d["j"] == site
        test = d["day"][rows]
        # Validation residual quantiles by clock time. Recent history rescales the errors.
        cal = np.arange(fit_start, t - 2)
        cal = cal[np.isfinite(y[cal]).all(1)]

        def weekly(idx, z=z):
            return np.maximum(z.ravel()[idx[:, None] * 48 - GAP + np.arange(-336, 0)].mean(1), 1e-4)

        for name, p in [("lear", prediction), ("seasonal", np.roll(z, 7, axis=0))]:
            residual = (y[cal] - p[cal]) / weekly(cal)[:, None]
            q = (
                p[test, None]
                + weekly(test)[:, None, None] * np.quantile(residual, PROBS, axis=0)[None]
            )
            out[name][rows] = empirical(q.clip(0), y[test], np.repeat(d["scale"][site], len(test)))
        if (site + 1) % 10 == 0:
            print("Portugal LEAR", site + 1, round(time.monotonic() - start, 1), flush=True)
    save("uci_lear", **out)
    print("Portugal LEAR", {key: round(a.mean(), 3) for key, a in out.items()}, flush=True)


def trees(d):
    import lightgbm as lgb

    start = time.monotonic()
    t = d["day"].min()
    hist = np.stack([fill(x.reshape(-1, 48)) for x in d["x"]])
    assert np.isfinite(hist).all()

    def features(days, j):
        labels = np.zeros((len(j), 48), np.float32)
        a = hist[j[:, None], days[:, None] - np.arange(2, 8)]
        issue = hist[j, days - 1, :33]
        level = (issue.sum(1) + a.sum((1, 2)) + hist[j, days - 8, 33:].sum(1)) / 336
        level = np.maximum(level, 1e-4)

        def standardize(x):
            return x / level[:, None]

        dow = d["dow"][days]
        date = 2 * np.pi * d["doy"][days] / 365
        variables = [
            dow,
            dow > 4,
            np.sin(date),
            np.cos(date),
            j,
            np.log1p(level),
            *[func(issue, axis=1) / level for func in (np.mean, np.std, np.max, np.min)],
            issue[:, -1] / level,
            issue[:, -4:].mean(1) / level,
            a[:, 0].mean(1) / level,
            a[:, -1].mean(1) / level,
        ]
        week = np.stack([hist[j, days - lag] for lag in (7, 14, 21, 28)], axis=1)
        cols = [
            np.arange(48) + labels,
            *[v[:, None] + labels for v in variables],
            *[standardize(hist[j, days - lag]) for lag in (2, 3, 7, 14, 21, 28)],
            standardize(week.mean(1)),
            standardize(week.std(1)),
            standardize(a.mean(1)),
            standardize(a.std(1)),
        ]
        feat = np.stack(cols, axis=-1).astype("float32")
        return feat.reshape(-1, feat.shape[2]), level

    days, j = np.where(np.isfinite(d["x"].reshape(len(hist), -1, 48)).all(2).T)
    train = (days >= t - 366) & (days <= t - 2)
    days, j = days[train], j[train]
    assert (days.max() + 1) * 48 <= d["origin"].min()
    x, level = features(days, j)
    y = (hist[j, days] / level[:, None]).ravel()
    x0, s0 = features(d["day"], d["j"])
    preds = []
    for alpha in PROBS:
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            num_leaves=63,
            n_estimators=240,
            min_child_samples=100,
            learning_rate=0.05,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.9,
            random_state=729,
            n_jobs=4,
            verbosity=-1,
            force_col_wise=True,
        )
        model.fit(x, y)
        preds.append(model.booster_.predict(x0, num_threads=4).reshape(-1, 48) * s0[:, None])
        print("Portugal LightGBM", alpha, round(time.monotonic() - start, 1), flush=True)
    q = np.stack(preds, axis=1).clip(0)
    loss = empirical(q, truth(d), d["scale"][d["j"]])
    save("uci_trees", lightgbm=loss)
    print("Portugal LightGBM", loss.mean(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["lear", "trees"])
    args = parser.parse_args()
    os.umask(0o077)
    if args.method == "lear":
        sense()
        uci_lear_and_seasonal(read("uci"))
    else:
        trees(read("uci"))


if __name__ == "__main__":
    main()
