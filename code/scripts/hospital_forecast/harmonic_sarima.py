"""Log-scale harmonic weekly regression with per-site daily SARIMA(1,0,1)(0,1,1)[48] errors."""

import numpy as np
import pandas as pd
from classical import seasonal, val_score
from design import DATES, load, positions
from numba import njit
from scipy.optimize import minimize
from windows import save_predictions

from sense_energy.experiments.sarima import fourier_week


@njit
def innovations(delta, valid, p):
    e = np.zeros(len(delta))
    for t in range(49, len(e)):
        if valid[t]:
            e[t] = (
                delta[t]
                - p[0] * delta[t - 1]
                - p[1] * e[t - 1]
                - p[2] * e[t - 48]
                - p[1] * p[2] * e[t - 49]
            )
    return e


def run(study):
    out, k, a = load(study)
    test = k[k.split.isin(["validation", "test"])]
    ix, mask = positions(test)
    forecasts = np.empty(mask.shape)
    tr_start, tr_end = DATES[study][:2]
    dates = pd.to_datetime(a["utc"], unit="ns", utc=True).tz_convert("Europe/London")
    d = dates.tz_localize(None).normalize()
    train = (d >= tr_start) & (d <= tr_end)
    fourier = np.column_stack([np.ones(len(d)), fourier_week(48 * dates.dayofweek + a["slot"], 3)])
    fits = []
    for j in np.unique(test.j):
        raw = a["y"][:, j]
        valid = np.isfinite(raw)
        floor = max(0.001, 0.01 * np.nanmedian(raw[train]))
        ly = np.log(np.maximum(a["hist"][:, j], floor))
        coef = np.linalg.lstsq(fourier[train & valid], ly[train & valid], rcond=None)[0]
        trend = fourier @ coef
        rem = ly - trend
        delta = np.zeros(len(d))
        delta[48:] = rem[48:] - rem[:-48]
        good = valid & np.roll(valid, 48) & np.roll(valid, 49) & np.roll(valid, 1)
        good[:49] = False
        td, tg = delta[train], good[train].copy()
        tg[:49] = False

        def loss(p, delta_train, valid_train):
            e = innovations(delta_train, valid_train, p)
            return np.mean(np.square(e[valid_train]))

        fit = minimize(
            loss, [0.5, 0.0, -0.5], args=(td, tg), method="L-BFGS-B", bounds=[(-0.97, 0.97)] * 3
        )
        p = fit.x
        fits.append((j, *p, bool(fit.success), fit.fun))
        e = innovations(delta, good, p)
        subset = test.j.to_numpy() == j
        last = test.loc[subset, "last"].to_numpy()
        h = int((ix[subset, -1] - last).max())
        path = np.empty((len(last), h))
        z = delta[last]
        for s in range(1, h + 1):
            z = p[0] * z
            if s == 1:
                z += p[1] * e[last]
            if s <= 48:
                z += p[2] * e[last + s - 48]
            if s <= 49:
                z += p[1] * p[2] * e[last + s - 49]
            path[:, s - 1] = z + (rem[last + s - 48] if s <= 48 else path[:, s - 49])
        forecast_rem = np.take_along_axis(path, ix[subset] - last[:, None] - 1, axis=1)
        forecasts[subset] = np.exp(forecast_rem + trend[ix[subset]])
    is_test = test.split.eq("test").to_numpy()
    save_predictions(out, "harmonic_sarima", forecasts[is_test])
    v = test[~is_test]
    pd.Series(
        {
            "harmonic_sarima": val_score(forecasts[~is_test], v, a),
            "last_week": val_score(seasonal(v, a), v, a),
        },
        name="validation_equal_site_nmae",
    ).to_csv(out / "fixed_baseline_validation.csv")
    pd.DataFrame(
        fits, columns=["site_index", "ar1", "ma1", "seasonal_ma", "optimizer_converged", "fit_mse"]
    ).to_csv(out / "sarima_fits.csv", index=False)

    # A second seasonal EMA adapts to a level change since the preceding week.
    def adjusted(frame, half):
        base = seasonal(frame, a, half)
        pos = frame["last"].to_numpy()[:, None] + np.arange(-47, 1)
        series = frame.j.to_numpy()[:, None]
        level = a["hist"][pos, series].mean(axis=1)
        old = a["hist"][pos - 336, series].mean(axis=1)
        ratio = np.clip(level / np.maximum(old, 0.1), 0.5, 2)
        return base * ratio[:, None]

    val = k[k.split.eq("validation")]
    losses = {h: val_score(adjusted(val, h), val, a) for h in [0.5, 1, 2, 4, 8]}
    chosen = min(losses, key=losses.get)
    save_predictions(out, "ema_level", adjusted(test[is_test], chosen))
    pd.Series(losses, name="validation_equal_site_nmae").rename_axis("half_life_weeks").to_csv(
        out / "ema_level_validation.csv"
    )
    print(study, len(fits), sum(f[-2] for f in fits), chosen, flush=True)


if __name__ == "__main__":
    for study in DATES:
        run(study)
