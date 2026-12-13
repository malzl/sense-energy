"""Issue-time seasonal and direct quantile tree benchmarks for a fixed hospital target day."""

import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from classical import sarima, val_score
from design import DATES, TZ, load, positions
from horizon_design import LEADS, at_lead
from scipy.interpolate import interp1d
from spatial import LEVELS
from windows import CAL, save_predictions

TRAINED_LEVELS = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
SEED = 413
TRAIN_LIMIT = 250_000


def manifest(study, keys, arrays, lead, out):
    if study == "main":
        # Expand pre-test dates to the fixed roster before checking availability at this origin.
        # This avoids using the old D-1 eligibility decision for a D-7/D-14 training example.
        sites = pd.read_csv(out / "roster.csv")[["site"]].reset_index(names="j")
        days = keys.loc[keys.split.ne("test"), ["split", "day", "first", "n"]].drop_duplicates()
        source = pd.concat(
            [days.merge(sites, how="cross"), keys[keys.split.eq("test")]], ignore_index=True
        )
    else:
        source = keys
    frame = at_lead(source, arrays, lead)
    val_issue = frame.loc[frame.split.eq("validation"), "issue"].min()
    test_issue = frame.loc[frame.split.eq("test"), "issue"].min()
    closes = (frame.day + pd.Timedelta(days=1)).dt.tz_localize(TZ)
    train = frame.split.eq("train") & frame.eligible & (closes <= val_issue)
    validation = frame.split.eq("validation") & frame.eligible & (closes <= test_issue)
    kept = frame[train | validation | frame.split.eq("test")].reset_index(drop=True)
    assert closes[train].max() <= val_issue and closes[validation].max() <= test_issue
    assert np.array_equal(
        kept.loc[kept.split.eq("test"), ["day", "site"]].values,
        keys.loc[keys.split.eq("test"), ["day", "site"]].values,
    )
    return kept


def seasonal_indices(t, last, period):
    # The most recent homologous target interval which had finished by issue time.
    return t - ((t - last + period - 1) // period) * period


def weekly_history(keys, a, weeks):
    t, _ = positions(keys)
    last = keys["last"].to_numpy()[:, None]
    lag = seasonal_indices(t, last, 336)
    if lag.min() < 336 * (weeks - 1) or np.any(lag > last):
        raise ValueError("Weekly reference outside available meter history")
    j = keys.j.to_numpy()[:, None]
    return np.stack([a["hist"][lag - i * 336, j] for i in range(weeks)], axis=-1)


def issue_scale(k, a):
    recent = a["hist"][k["last"].to_numpy()[:, None] + np.arange(-335, 1), k.j.to_numpy()[:, None]]
    return np.maximum(recent.mean(axis=1), 0.1)


def empirical_intervals(val, test, a, val_points, points):
    # Conditional validation residual spread in units of the preceding week's site load.
    tv, valid = positions(val)
    y = a["y"][tv, val.j.to_numpy()[:, None]]
    residual = (y - val_points) / issue_scale(val, a)[:, None]
    valid &= np.isfinite(residual)
    blocks = a["slot"][tv] // 12
    j = val.j.to_numpy()[:, None]
    tt, _ = positions(test)
    bt = a["slot"][tt] // 12
    shifts = np.empty((*points.shape, len(LEVELS)), dtype="float32")
    for band in range(4):
        national = residual[valid & (blocks == band)]
        if len(national) == 0:
            raise ValueError("No validation residuals for clock band")
        for site in test.j.unique():
            local = residual[valid & (blocks == band) & (j == site)]
            q = np.quantile(local if len(local) >= 64 else national, LEVELS)
            shifts[(test.j.to_numpy()[:, None] == site) & (bt == band)] = q - q[6]
    return points[:, :, None] + shifts * issue_scale(test, a)[:, None, None]


def fit_classical(study, frame, a, destination):
    val = frame[frame.split.eq("validation")]
    test = frame[frame.split.eq("test")]
    hv = weekly_history(val, a, 12)
    ht = weekly_history(test, a, 12)
    save_predictions(
        destination, "weekly_analog", np.moveaxis(np.quantile(ht, LEVELS, axis=-1), 0, -1)
    )
    save_predictions(
        destination,
        "weekly_persistence",
        empirical_intervals(val, test, a, hv[:, :, 0], ht[:, :, 0]),
    )
    rows = []

    def record(name, candidates):
        options = []
        for config, val_prediction, predict in candidates:
            error = val_score(val_prediction, val, a)
            options.append((error, config, val_prediction, predict))
            rows.append({"model": name, "configuration": config, "validation_site_nmae": error})
        _, chosen, valp, test_function = min(options, key=lambda o: o[0])
        save_predictions(
            destination, name, empirical_intervals(val, test, a, valp, test_function())
        )
        return chosen

    def ema_candidates():
        for half in [0.5, 1, 2, 4, 8]:
            weights = 2 ** (-np.arange(8) / half)
            weights /= weights.sum()
            yield half, hv[:, :, :8] @ weights, lambda weights=weights: ht[:, :, :8] @ weights

    ema = record("seasonal_ema", ema_candidates())
    train = frame[frame.split.eq("train")]
    start = DATES[study][0]
    end = train.day.max()

    def sarima_candidates():
        for period in [48, 336]:
            yield (
                period,
                sarima(val, a, period, start, end),
                lambda period=period: sarima(test, a, period, start, end),
            )

    period = record("seasonal_sarima", sarima_candidates())
    pd.DataFrame(rows).to_csv(destination / "classical_validation.csv", index=False)
    print(study, destination.name, "classical", ema, period, flush=True)


def features(frame, a):
    t, valid = positions(frame)
    last = frame["last"].to_numpy()[:, None]
    j = frame.j.to_numpy()[:, None]
    hist = a["hist"]
    recent = hist[last + np.arange(-335, 1), j]
    scale = np.maximum(recent.mean(axis=1, keepdims=True), 0.1)

    def broad(x):
        return np.broadcast_to(x, t.shape).ravel()

    f = {
        "lead_halfhours": (t - last - 1).ravel(),
        "last_reading": broad(recent[:, -1:] / scale),
        "mean_last_6h": broad(recent[:, -12:].mean(axis=1, keepdims=True) / scale),
        "mean_last_day": broad(recent[:, -48:].mean(axis=1, keepdims=True) / scale),
        "log_weekly_level": broad(np.log1p(scale)),
    }
    for period, n in [(48, 2), (336, 4)]:
        newest = seasonal_indices(t, last, period)
        for i in range(n):
            lag = newest - i * period
            assert np.all(lag <= last) and lag.min() >= 0
            f[f"available_lag_{period}_{i}"] = (hist[lag, j] / scale).ravel()
    f = pd.DataFrame(f, dtype="float32")
    base = list(f)
    for i, field in enumerate(CAL):
        f[field] = a["calendar"][t, i].ravel()
    return f, base, broad(scale), a["y"][t, j].ravel(), valid.ravel()


def mobility_features(frame, lead):
    from traffic_webtris import JOIN, public_daily
    from updated_mobility import source

    visits, _, _, crosswalk = source()
    visits = visits[crosswalk.to_numpy()].set_axis(crosswalk.index, axis=1)
    counters = (
        pd.read_parquet(JOIN, columns=["site_code", "detector_id"]).dropna().drop_duplicates()
    )
    counters = counters.loc[counters.site_code.isin(frame.site)]
    if not counters.site_code.is_unique:
        raise ValueError("Multiple road counters per site")
    usual = {}
    for site, detector in counters.itertuples(index=False):
        # This series takes the median of 9–16 prior same weekdays (at least four 100%-quality days).
        usual[site] = public_daily(str(detector)).set_index("day").historical_vehicles
    roads = pd.DataFrame(usual)
    last_day = frame.day - pd.Timedelta(days=lead + 1)
    last_weekday = frame.day - pd.Timedelta(weeks=lead // 7 + 1)
    issue_day = frame.issue.dt.tz_localize(None).dt.normalize()
    assert (last_day < issue_day).all() and (last_weekday < issue_day).all()
    assert (last_weekday.dt.dayofweek == frame.day.dt.dayofweek).all()

    def get(panel, days):
        keys = pd.MultiIndex.from_arrays([days, frame.site])
        values = panel.rename_axis(index="day", columns="site").stack().reindex(keys)
        return np.log1p(values.to_numpy(dtype="float32"))

    return pd.DataFrame(
        {
            "visits_last_complete_day": get(visits, last_day),
            "visits_last_matching_weekday": get(visits, last_weekday),
            "historical_road_flow": get(roads, last_weekday),
        },
        index=frame.index,
    )


def fit_quantiles(x, scale, y, valid, frame, threads):
    """Fit the benchmark quantile grid with the same rows, scale and stopping rule in every arm."""
    s = np.repeat(frame.split.to_numpy(), 50)
    ok = valid & np.isfinite(y)
    train = np.flatnonzero((s == "train") & ok)
    # A common deterministic draw controls resources & uses the same rows in every feature arm.
    used = (
        np.sort(np.random.default_rng(SEED).choice(train, TRAIN_LIMIT, replace=False))
        if len(train) > TRAIN_LIMIT
        else train
    )
    val = (s == "validation") & ok
    test = s == "test"
    xt = x.iloc[used]
    yt = y[used] / scale[used]
    xv = x.loc[val]
    yv = y[val] / scale[val]
    xf = x.loc[test]
    predicted = []
    fit = []
    for alpha in TRAINED_LEVELS:
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=275,
            num_leaves=31,
            min_child_samples=60,
            max_bin=127,
            learning_rate=0.06,
            random_state=SEED,
            n_jobs=threads,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        model.fit(
            xt,
            yt,
            eval_set=[(xv, yv)],
            eval_metric="quantile",
            callbacks=[lgb.early_stopping(22, verbose=False)],
        )
        predicted.append(model.predict(xf) * scale[test])
        fit.append((alpha, model.best_iteration_, model.best_score_["valid_0"]["quantile"]))
    quantiles = np.sort(np.stack(predicted, axis=-1), axis=-1)
    grid = interp1d(TRAINED_LEVELS, quantiles, axis=-1, assume_sorted=True)(LEVELS)
    result = {
        "train_rows_eligible": len(train),
        "train_rows_used": len(used),
        "validation_rows": int(val.sum()),
        "validation_grid": fit,
        "train_label_last": str(frame.loc[frame.split.eq("train"), "day"].max()),
        "validation_first_issue": str(frame.loc[frame.split.eq("validation"), "issue"].min()),
        "validation_label_last": str(frame.loc[frame.split.eq("validation"), "day"].max()),
        "test_first_issue": str(frame.loc[frame.split.eq("test"), "issue"].min()),
    }
    return np.maximum(grid, 0).astype("float32").reshape(-1, 50, len(LEVELS)), result


def fit_trees(study, frame, a, lead, destination, stage, threads):
    x, base, scale, y, valid = features(frame, a)
    coverage = {}
    if stage == "weather":
        from horizon_weather import temperature

        temp = temperature(frame, a, lead)
        assert temp.shape == (len(frame), 50)
        x["issued_temperature"] = temp.ravel()
        x["heating_degree"] = np.maximum(15.5 - temp, 0).ravel()
        x["cooling_degree"] = np.maximum(temp - 18.0, 0).ravel()
    if stage == "mobility":
        extra = mobility_features(frame, lead)
        for col in extra:
            x[col] = np.repeat(extra[col].to_numpy(), 50)
        coverage = extra.notna().groupby(frame.split).mean().to_dict()
    if stage == "load":
        x = x[base]
    grid, result = fit_quantiles(x, scale, y, valid, frame, threads)
    name = "lgb_q_" + stage
    save_predictions(destination, name, grid)
    result["model"] = name
    if coverage:
        result["fraction_site_days_with_feature"] = coverage
    (destination / (name + "_fit.json")).write_text(json.dumps(result, indent=2, default=float))
    print(study, destination.name, name, result["train_rows_used"], flush=True)


def run(study, lead, stages, threads):
    out, k, a = load(study)
    frame = manifest(study, k, a, lead, out)
    destination = out / "horizons" / f"d{lead:02d}"
    destination.mkdir(parents=True, exist_ok=True)
    for stage in stages:
        if stage == "classical":
            fit_classical(study, frame, a, destination)
        elif stage == "weather" and lead > 2:
            continue
        elif stage != "mobility" or study == "mobility":
            fit_trees(study, frame, a, lead, destination, stage, threads)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", choices=["main", "mobility"], nargs="+", default=list(DATES))
    ap.add_argument("--lead", type=int, choices=LEADS, nargs="+", default=LEADS)
    ap.add_argument(
        "--stage",
        choices=["classical", "load", "calendar", "weather", "mobility"],
        nargs="+",
        default=["classical", "load", "calendar", "weather", "mobility"],
    )
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    for cohort in args.study:
        for days_ahead in args.lead:
            run(cohort, days_ahead, args.stage, args.threads)
