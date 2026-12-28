"""Chronological direct quantile LightGBM forecasts of a daily electricity peak.

Only earlier complete targets enter estimation. Past predictor histories use the
same causal gap filling as the half-hourly benchmark up to 16:30 local time.
"""

import argparse
import json
import warnings
from datetime import timedelta

import lightgbm as lgb
import numpy as np
import pandas as pd
from common_direct import HERE, LEVELS, V2, panel


def build(c):
    with np.load(V2 / "panel.npz") as z:
        y = z["y"].astype(float)
        hist = z["hist"].astype(float)
        holiday = z["holiday"][::48]
    with np.load(V2 / "inputs/temperature_cases_d01.npz") as z:
        for k in ("day", "first", "last", "j"):
            assert np.array_equal(c[k], z[k])
        temp = z["future"].astype(float)
        past_t = z["pre7_mean"].astype(float)
        prev_t = z["past"].reshape(-1, 48, 77).mean(1, dtype=float)
    return extract(c, y, hist, holiday, temp, past_t, prev_t)


def extract(c, y, hist, holiday, temp, past_t, prev_t):
    """Construct the predictors and the outcome from the aligned arrays."""
    s = c.j.to_numpy()
    d = c.d.to_numpy()
    last = c["last"].to_numpy()
    assert np.all((d - 1) * 48 + 32 == last)
    # No predictor uses values after the last interval on the issue day.
    recent = hist[last[:, None] - np.arange(335, -1, -1), s[:, None]]
    den = np.maximum(recent.mean(1), 0.1)
    peak = hist.reshape(-1, 48, 77).max(1)
    means = hist.reshape(-1, 48, 77).mean(1)
    truepeak = y.reshape(-1, 48, 77).max(1)[d, s]
    assert np.all(np.isfinite(truepeak) == c.observed.eq(48))
    first = np.argmax(np.isfinite(y), axis=0) // 48
    wd = c.weekday.to_numpy()
    day = (c.day.dt.dayofyear.to_numpy() - 1) / 365.25
    assert np.array_equal(c.holiday, holiday[d])
    x = {
        "site": s,
        "dow": wd,
        "weekend": (wd >= 5).astype(float),
        "holiday": holiday[d],
        "yesterday_holiday": holiday[d - 1],
        "holiday_week_ago": holiday[d - 7],
        "season_sin": np.sin(2 * np.pi * day),
        "season_cos": np.cos(2 * np.pi * day),
        "weekly_log": np.log(den),
        "current": recent[:, -1] / den,
        "prior_6h": recent[:, -12:].mean(1) / den,
        "missing_7d": np.isnan(y[last[:, None] - np.arange(336), s[:, None]]).mean(1),
    }
    for nm, sl in [
        ("issue", slice(-33, None)),
        ("issue_am", slice(-17, -9)),
        ("issue_pm", slice(-9, None)),
        ("issue_night", slice(-33, -21)),
        ("week", slice(None)),
    ]:
        a = recent[:, sl] / den[:, None]
        for stat, fn in [("mean", np.mean), ("max", np.max), ("min", np.min), ("std", np.std)]:
            x[nm + "_" + stat] = fn(a, axis=1)
    # Compare today's partial record with the same hours a week earlier.
    prev = hist[last[:, None] - 336 - np.arange(32, -1, -1), s[:, None]]
    x["issue_minus_week_mean"] = (recent[:, -33:].mean(1) - prev.mean(1)) / den
    x["issue_minus_week_max"] = (recent[:, -33:].max(1) - prev.max(1)) / den
    for lag in (2, 3, 4, 5, 6, 7, 8, 14, 21, 28, 364):
        old = d - lag
        valid = old >= first[s]
        x[f"peak_{lag}"] = np.where(valid, peak[old, s] / den, np.nan)
        x[f"load_{lag}"] = np.where(valid, means[old, s] / den, np.nan)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        for kind, index, windows in [
            ("weekday", 7 * np.arange(1, 53), (4, 8, 52)),
            ("recent", np.arange(2, 58), (7, 28, 56)),
        ]:
            old = d[:, None] - index
            v = old >= first[s, None]
            arr = np.where(v, peak[old, s[:, None]] / den[:, None], np.nan)
            previous_mean = np.where(v, means[old, s[:, None]] / den[:, None], np.nan)
            for k in windows:
                part = arr[:, :k]
                x[f"{kind}_med_{k}"] = np.nanmedian(part, axis=1)
                x[f"{kind}_std_{k}"] = np.nanstd(part, axis=1)
                x[f"{kind}_mean_{k}"] = np.nanmean(previous_mean[:, :k], axis=1)
                if kind == "weekday" and k in (4, 8):
                    x[f"{kind}_min_{k}"] = np.nanmin(part, axis=1)
                    x[f"{kind}_max_{k}"] = np.nanmax(part, axis=1)
    # Prior ordinary weekday, weekend and holiday profile of the site.
    r = d[:, None] - np.arange(2, 58)
    pastpeak = peak[r, s[:, None]] / den[:, None]
    weekend = (wd[:, None] - np.arange(2, 58)) % 7 >= 5
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        wk = np.nanmedian(np.where(weekend, np.nan, pastpeak), 1)
        we = np.nanmedian(np.where(weekend, pastpeak, np.nan), 1)
    x["wk_med"] = wk
    x["we_med"] = we
    x["wk_minus_we"] = wk - we
    x["workload"] = np.where((wd >= 5) | c.holiday, we, wk)
    hdates = np.flatnonzero(holiday)
    hrs = np.searchsorted(hdates, d - 1, side="left")[:, None] - np.arange(1, 9)
    h = hdates[np.maximum(hrs, 0)]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        x["holiday_peak"] = np.nanmedian(
            np.where(
                (h >= first[s, None]) & (hrs >= 0), peak[h, s[:, None]] / den[:, None], np.nan
            ),
            axis=1,
        )
    avg = temp.mean(1)
    x.update(
        {
            "temp_min": temp.min(1),
            "temp_max": temp.max(1),
            "temp_mean": avg,
            "temp_am": temp[:, 16:24].mean(1),
            "temp_pm": temp[:, 24:36].mean(1),
            "past_temp": past_t,
            "temp_diff": avg - past_t,
            "temp_vs_week": avg - prev_t[d - 7, s],
            "temp_heat": np.maximum(15.5 - temp, 0).mean(1),
            "temp_cool": np.maximum(temp - 18, 0).mean(1),
        }
    )
    # A site-specific historical slope proxy for heat and cold, using only
    # matching shifts of seven days, ending two days before the target.
    dates = d[:, None] - np.arange(2, 142)
    temp0 = prev_t[dates, s[:, None]]
    temp1 = prev_t[dates - 7, s[:, None]]
    peak_diff = (peak[dates, s[:, None]] - peak[dates - 7, s[:, None]]) / den[:, None]
    for label, sign, cut in [("heating", -1, 15.5), ("cooling", 1, 18.0)]:
        diff = np.maximum(0, (temp0 - cut) * sign) - np.maximum(0, (temp1 - cut) * sign)
        diff = np.where(
            (dates - 7 >= first[s, None])
            & ~holiday[dates].astype(bool)
            & ~holiday[dates - 7].astype(bool),
            diff,
            0,
        )
        beta = (diff * peak_diff).sum(1) / ((diff**2).sum(1) + 100.0)
        x[label + "_slope"] = beta
        x[label + "_adjust"] = beta * (
            np.maximum(0, (avg - cut) * sign) - np.maximum(0, (prev_t[d - 7, s] - cut) * sign)
        )
    return pd.DataFrame(x).astype("float32"), truepeak / den, den


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--serial-refit",
        action="store_true",
        help="Also refit the model serially. Use parallel_refit.py by default.",
    )
    args = parser.parse_args()
    c, test, sub = panel()
    X, y, scale = build(c)
    use = c.eligible & ~c.clock_change & c.observed.eq(48) & c.usable
    train = (use & c.split.eq("train")).to_numpy()
    val = (use & c.split.eq("validation")).to_numpy()
    assert c.loc[train, "day"].max() + timedelta(days=1) <= c.loc[val, "issue"].min()
    assert c.loc[val, "day"].max() + timedelta(days=1) <= c.loc[c.split.eq("test"), "issue"].min()
    print(X.shape, train.sum(), val.sum(), flush=True)
    params = dict(
        objective="quantile",
        metric="quantile",
        learning_rate=0.05,
        num_leaves=31,
        min_data_in_leaf=80,
        feature_fraction=0.9,
        verbosity=-1,
        seed=413,
        deterministic=True,
        force_col_wise=True,
        num_threads=3,
    )
    # Residuals relative to the median of the four same weekdays.
    anchor = X.weekday_med_4.fillna(X.workload).fillna(1).to_numpy()
    target = y - anchor
    assert np.isfinite(target[use]).all()

    def data(mask, ref=None):
        return lgb.Dataset(
            X[mask], label=target[mask], categorical_feature=["site", "dow"], reference=ref
        )

    training = data(train)
    validation = data(val, training)
    steps = []
    first = []
    for p in LEVELS:
        model = lgb.train(
            {**params, "alpha": p},
            training,
            1200,
            valid_sets=[validation],
            callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        steps.append(int(model.best_iteration))
        first.append(model.predict(X.loc[sub.source], num_threads=3))
        print("quantile", p, "trees", steps[-1], flush=True)

    def save(name, prediction):
        idx = sub.source.to_numpy()
        pred = np.maximum(0, np.sort((prediction + anchor[idx, None]) * scale[idx, None], axis=1))
        assert np.isfinite(pred).all()
        np.savez(
            HERE / (name + ".npz"), case_index=sub.index.to_numpy(), quantiles=pred, levels=LEVELS
        )

    save("direct_lightgbm", np.stack(first, axis=1))
    (HERE / "validation.json").write_text(
        json.dumps(dict(levels=LEVELS, iterations=steps), indent=2)
    )
    if not args.serial_refit:
        return
    records = []
    refit = np.full((len(sub), len(LEVELS)), np.nan)
    for block in np.unique(sub.slotday // 28):
        first_target = pd.Timestamp("2025-06-01") + timedelta(days=28 * int(block))
        issue = first_target - timedelta(hours=7, minutes=30)
        keep = use & (c.day + timedelta(days=1) <= issue)
        training = data(keep)
        take = sub.slotday // 28 == block
        xx = X.loc[sub.source[take]]
        assert (sub.issue[take] >= issue).all() and (c.day[keep].max() + timedelta(days=1) <= issue)
        for k, p in enumerate(LEVELS):
            model = lgb.train({**params, "alpha": p}, training, steps[k])
            refit[take, k] = model.predict(xx, num_threads=3)
        records.append(
            dict(
                block=int(block),
                fitted=int(keep.sum()),
                forecast=int(take.sum()),
                issue=str(issue),
                latest_target=str(c.day[keep].max()),
            )
        )
        print(records[-1], flush=True)
    save("direct_lightgbm_refit_serial", refit)
    (HERE / "fitting_serial.json").write_text(
        json.dumps(
            dict(
                params=params,
                features=X.columns.tolist(),
                levels=LEVELS,
                train=int(train.sum()),
                validation=int(val.sum()),
                iterations=steps,
                refits=records,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
