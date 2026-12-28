"""Chronological baseline forecasts at the same two origins as the released models."""

import time

import numpy as np
from common import CONFIGS, DECILES, ORIGINS, cases, context, crps, repaired, save
from experiments import panel, valid
from lightgbm import LGBMRegressor
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler


def calibration(p, y, series, nseries):
    errors = y - p
    quant = np.empty((nseries, 48, 9))
    # Blend each local residual quantile with the pooled value at the same half hour.
    pool = np.quantile(errors, DECILES, axis=0).T
    for s in range(nseries):
        v = errors[series == s]
        if len(v) < 14:
            quant[s] = pool
        else:
            local = np.quantile(v, DECILES, axis=0).T
            quant[s] = 0.9 * local + 0.1 * pool
    return quant


def pack(x, dates, j, origin, historical):
    n = len(x)
    gap = 15 if origin == "early" else 0
    assert x.shape == (n, 351 - gap)
    h = repaired(x)
    # Fixed training mean avoids division by zero for inactive meters.
    scale = historical[j]
    y = h / scale[:, None]
    lag = {}
    for i in [1, 2, 3, 4, 5, 6, 7]:
        ix = 351 - 48 * i + np.arange(48)
        ix[ix >= h.shape[1]] -= 48
        assert (ix < h.shape[1]).all() and (ix >= 0).all()
        lag[i] = y[:, ix]
    z = np.stack([lag[i] for i in range(2, 7)])
    v = np.arange(48)
    calendar = dates.dayofweek.to_numpy()
    idx = np.broadcast_to(v, (n, 48))
    f = np.stack(
        np.broadcast_arrays(
            idx,
            calendar[:, None],
            (calendar >= 5)[:, None],
            j[:, None],
            lag[1],
            lag[2],
            lag[3],
            lag[7],
            z.mean(0),
            z.std(0),
            y[:, -1:],
            y[:, -8:].mean(1, keepdims=True),
            y[:, -48:].mean(1, keepdims=True),
            y[:, -48:].std(1, keepdims=True),
            y.min(1, keepdims=True),
            y.max(1, keepdims=True),
            y[:, -48:].mean(1, keepdims=True) - y[:, -96:-48].mean(1, keepdims=True),
        ),
        axis=-1,
    ).astype("f")
    X = np.column_stack(
        [y[:, 303:], y[:, 255:303], y[:, 15:63], np.eye(7)[calendar], y[:, -1], y.min(1), y.max(1)]
    )
    return f, X, lag[7], scale


def run(src, d):
    from threadpoolctl import threadpool_limits

    dates, y, g, active, first = panel(src)
    boundary = dates.get_loc(first)
    valid_day = np.stack([valid(v, active) for v in y.transpose(1, 0, 2)], axis=1)
    t, j = np.where(valid_day)
    sel = (t >= max(14, boundary - 337)) & (t < boundary - 1)
    t, j = t[sel], j[sel]
    assert t.max() + 1 < d["day"].min()
    issues = t[:, None] * 48 + np.arange(-351, 0)
    h = y.transpose(1, 0, 2).reshape(len(g), -1)[j[:, None], issues]
    fit = t < boundary - 57
    assert min(t[~fit]) > max(t[fit])
    historical = np.nanmean(y[: boundary - 57], axis=(0, 2))
    assert np.all(historical > 0)
    z = y[t, j].astype(float)
    print(
        src,
        dates[d["day"]].min(),
        dates[d["day"]].max(),
        len(g),
        fit.sum(),
        (~fit).sum(),
        flush=True,
    )
    output = {m: [] for m in ["seasonal_naive", "seasonal_calibrated", "lightgbm", "lear"]}
    for org in ORIGINS:
        started = time.monotonic()
        x, gap = context(d, org)
        F, L, weekly, scale = pack(h[:, : 351 - gap], dates[t], j, org, historical)
        A, B, weekly_test, test_scale = pack(x, dates[d["day"]], d["j"], org, historical)
        target = z / scale[:, None]

        def record(key, base, cal=None, target=target, test_scale=test_scale):
            q = base[:, :, None] * test_scale[:, None, None]
            if cal is not None:
                adjusted = calibration(cal, target[~fit], j[~fit], len(g))
                q = q + adjusted[d["j"]] * test_scale[:, None, None]
            else:
                q = np.repeat(q, 9, axis=2)
            output[key].append(crps(np.maximum(q, 0.0), d))

        record("seasonal_naive", weekly_test)
        record("seasonal_calibrated", weekly_test, weekly[~fit])
        # Slot-specific LASSO with lagged profiles and weekday effects.
        scaler = StandardScaler().fit(L[fit])
        learn = scaler.transform(L[fit])
        test = scaler.transform(np.vstack([L[~fit], B]))
        est = np.empty((len(test), 48))
        with threadpool_limits(limits=1):
            for i in range(48):
                reg = Lasso(alpha=0.003, max_iter=4000, tol=0.001, precompute=True)
                reg.fit(learn, target[fit, i])
                est[:, i] = reg.predict(test)
        record("lear", est[-len(B) :], est[: -len(B)])
        print(src, org, "linear", round(time.monotonic() - started, 1), flush=True)
        model = LGBMRegressor(
            n_estimators=100,
            learning_rate=0.07,
            num_leaves=31,
            min_child_samples=80,
            n_jobs=1,
            random_state=368,
            verbosity=-1,
            objective="regression_l1",
            force_col_wise=True,
        )
        model.fit(F[fit].reshape(-1, F.shape[-1]), target[fit].ravel(), categorical_feature=[1, 3])
        test = np.vstack([F[~fit], A])
        est = model.booster_.predict(test.reshape(-1, F.shape[-1]), num_threads=1).reshape(
            len(test), 48
        )
        record("lightgbm", est[-len(B) :], est[: -len(B)])
        print(src, org, "tree", round(time.monotonic() - started, 1), flush=True)
    return {k: np.column_stack(v) for k, v in output.items()}


if __name__ == "__main__":
    vals = {s: run(s, cases(s)) for s in CONFIGS}
    for model in vals[CONFIGS[0]]:
        save(model, {s: v[model] for s, v in vals.items()})
