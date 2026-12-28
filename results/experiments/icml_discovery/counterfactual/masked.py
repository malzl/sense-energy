"""Forecast masked SENSE daylight imports on held-out calendar blocks.
Raw locations and predictions remain in memory. All written statistics are aggregates.
"""

import holidays
import numpy as np
import pandas as pd
from annual import HERE, INTERIM_DIR, code, fund
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sense_energy.config import GEO_DIR, PROCESSED_DIR

NBOOT = 3999


def load():
    from annual import read

    raw = pd.read_parquet(PROCESSED_DIR / "elec/site/wide_raw.parquet") * 2
    g = (
        pd.read_parquet(GEO_DIR / "sites_geo.parquet")
        .drop_duplicates("site_code")
        .set_index("site_code")
        .reindex(raw.columns)
    )
    pc = g.postcode.map(code)
    award = fund(True)
    g["listed"] = pc.isin({x for t, x in award})
    g["matched"] = [(code(t), c) in award for t, c in zip(g.organisation_name, pc, strict=True)]
    g["trust"] = g.organisation_name.map(code)
    g["acute"] = g.organisation_type.str.contains("acute", case=False, na=False)
    g["chp"] = g.fossil_fuel_led_chp_units_operated_on_site.fillna(0) > 0
    # A stricter placebo cohort requires three years of recorded zero solar
    # generation and no positive CHP report. Used for evaluation only.
    g["no_solar"] = ~g.chp
    for yr in (23, 24, 25):
        e = read(yr).set_index("site_code").reindex(g.index)
        g["no_solar"] &= (
            (e.solar_generated_kwh == 0) & (e.postcode == pc) & (e.chp_units.fillna(0) == 0)
        )
    local = pd.to_datetime(raw.index, utc=True).tz_convert("Europe/London").tz_localize(None)

    def hours(start, end):
        ix = (local.hour >= start) & (local.hour < end)
        y = raw[ix].groupby(local[ix].normalize())
        return y.mean().where(y.count() == 2 * (end - start))

    z = {
        key: hours(*interval).stack()
        for key, interval in [("day", (10, 16)), ("night", (0, 4)), ("late", (22, 24))]
    }
    frame = pd.DataFrame(z).rename_axis(["date", "site_code"]).reset_index()
    w = pd.read_parquet(INTERIM_DIR / "weather_daily.parquet")
    prev = w[["site_code", "date", "solar_kwh_m2"]].rename(columns={"solar_kwh_m2": "previous_sun"})
    prev["date"] = prev["date"].to_numpy(dtype="datetime64[ns]") + np.timedelta64(1, "D")
    w = w.merge(prev, on=["site_code", "date"], how="left", validate="one_to_one")
    out = frame.merge(w, on=["site_code", "date"], validate="one_to_one")
    holiday = pd.to_datetime(list(holidays.UK(subdiv="ENG", years=range(2022, 2027))))
    out["holiday"] = out.date.isin(holiday) | ((out.date.dt.month == 12) & (out.date.dt.day >= 24))
    out["dow"] = out.date.dt.dayofweek.where(~out.holiday, 7)
    out["trend"] = out.date.dt.dayofyear
    for v in range(1, 4):
        out[f"sin{v}"] = np.sin(out.trend * 2 * v * np.pi / 365.25)
        out[f"cos{v}"] = np.cos(out.trend * 2 * v * np.pi / 365.25)
    for w in range(8):
        out[f"d{w}"] = (out.dow == w).astype(float)
    features = [f"d{w}" for w in range(8)] + [
        f"{p}{v}" for p in ["sin", "cos"] for v in range(1, 4)
    ]
    features += [
        "solar_kwh_m2",
        "precip_mm",
        "t_min",
        "t_mean",
        "t_max",
        "wind_mean",
        "hdd_15_5",
        "cdd_18",
        "cdd_22",
        "rh_mean",
    ]
    out = out.dropna(subset=["day", "night", "late", "previous_sun"] + features)
    out = out[(out.day > 0) & (out.night > 0) & (out.late > 0)]
    return out, g, features


def ridge_predict(x, y, z):
    return make_pipeline(StandardScaler(), Ridge(alpha=15)).fit(x, y).predict(z)


def boosted(x, y, z):
    m = LGBMRegressor(
        n_estimators=100,
        learning_rate=0.05,
        num_leaves=9,
        max_depth=5,
        min_child_samples=15,
        reg_lambda=2,
        n_jobs=1,
        verbosity=-1,
        random_state=33,
    )
    return m.fit(x, y).predict(z)


def forecast(out, g, features):
    results = []
    for yr, cut in [(2024, 2024), (2026, 2025)]:
        for i, d in out.groupby("site_code"):
            d = d.sort_values("date")
            tr = d[(d.date >= pd.Timestamp("2023-01-01")) & (d.date < pd.Timestamp(cut, 3, 1))]
            te = d[(d.date >= pd.Timestamp(yr, 3, 1)) & (d.date <= pd.Timestamp(yr, 5, 8))]
            if len(tr) < 270 or len(te) < 45 or (tr.date.dt.month.isin([3, 4, 5])).sum() < 45:
                continue
            scale = tr.day.median()
            assert tr.date.max() < te.date.min()
            x, z = tr[features].to_numpy(), te[features].to_numpy()
            y = tr.day.to_numpy() / scale
            rn = tr.night.to_numpy() / scale
            tn = te.night.to_numpy() / scale
            late = tr.late.to_numpy() / scale
            pred = {}
            # Model functions get only training outcomes, contemporaneous weather
            # and, where specified, the same night's readings before 04:00.
            spring = tr[tr.date.dt.month.isin([3, 4, 5])]
            pred["weekday"] = (
                te.dow.map(spring.groupby("dow").day.median())
                .fillna(spring.day.median())
                .to_numpy()
                / scale
            )
            pred["weather ridge"] = ridge_predict(x, y, z)
            pred["weather trees"] = boosted(x, y, z)
            # Same-day comparators. No daylight outcome from the test window
            # or other time of the intervention year is used to fit these models.
            ratio = (spring.day / spring.night).groupby(spring.dow).median()
            pred["weekday ratio"] = (
                tn * te.dow.map(ratio).fillna((spring.day / spring.night).median()).to_numpy()
            )
            shift = (spring.day - spring.night).groupby(spring.dow).median()
            pred["weekday shift"] = (
                tn
                + te.dow.map(shift).fillna((spring.day - spring.night).median()).to_numpy() / scale
            )
            # Estimate conditional median on the log scale as a robustness check
            # against errors in small baseloads and abrupt changes of scale.
            pred["night log ridge"] = np.exp(
                ridge_predict(
                    np.column_stack([x, np.log(rn)]), np.log(y), np.column_stack([z, np.log(tn)])
                )
            )
            # Change only the measured overnight control after pre-period fitting.
            # The synthetic control offset depends on the PREVIOUS day's insolation.
            contaminated = np.maximum(0, tn - 0.02 * te.previous_sun.to_numpy())
            pred["contaminated ridge"] = ridge_predict(
                np.column_stack([x, rn]), y, np.column_stack([z, contaminated])
            )
            pred["night ridge"] = ridge_predict(
                np.column_stack([x, rn]), y, np.column_stack([z, tn])
            )
            pred["night trees"] = boosted(np.column_stack([x, rn]), y, np.column_stack([z, tn]))
            # Orthogonal contrast. Estimate the variation in daytime minus night
            # imports on pre-programme data only; add the measured night back.
            pred["night difference"] = tn + ridge_predict(x, y - rn, z)
            pred["night only"] = ridge_predict(x, rn, z)
            pred["late only"] = ridge_predict(x, late, z)
            t = pd.DataFrame(
                {
                    "date": te.date.to_numpy(),
                    "year": yr,
                    "i": i,
                    "trust": g.loc[i, "trust"],
                    "listed": g.loc[i, "listed"],
                    "exact": g.loc[i, "matched"],
                    "chp": g.loc[i, "chp"],
                    "no_solar": g.loc[i, "no_solar"],
                    "acute": g.loc[i, "acute"],
                    "sun": te.solar_kwh_m2.to_numpy(),
                }
            )
            # Set aside all masked outcomes until each forecast is fixed.
            true = te.day.to_numpy() / scale
            for k, v in pred.items():
                target = (
                    tn
                    if k == "night only"
                    else te.late.to_numpy() / scale
                    if k == "late only"
                    else true
                )
                t[k] = 100 * (target - v)
            t["actual"] = 100 * true
            results.append(t)
    return pd.concat(results, ignore_index=True)


def summaries(df):
    # A site gets equal weight regardless of the number of complete target days.
    # Trust and week multipliers are shared by all observations in a block.
    target = [
        "weekday",
        "weather ridge",
        "weather trees",
        "night ridge",
        "night trees",
        "night difference",
        "weekday shift",
        "weekday ratio",
        "night log ridge",
    ]
    cuts = ["all", "no CHP", "stable zero solar"]
    models = target + ["night only", "late only"]
    records = []
    perf = []
    signals = []
    contamination = []
    for yr, frame in df.groupby("year"):
        for sub in cuts:
            z = (
                frame
                if sub == "all"
                else (
                    frame[~frame.chp] if sub == "no CHP" else frame[frame.no_solar & ~frame.listed]
                )
            )
            meta = z.drop_duplicates("i").set_index("i")
            rng = np.random.default_rng(20261216)
            trust, levels = pd.factorize(meta.trust)
            tm = np.vstack([np.ones(len(levels)), rng.exponential(size=(NBOOT, len(levels)))])[
                :, trust
            ]
            wk = (z.date - pd.Timestamp(yr, 3, 1)).dt.days // 7
            gw = np.vstack([np.ones(wk.max() + 1), rng.exponential(size=(NBOOT, wk.max() + 1))])

            def resample(v, z=z, meta=meta, wk=wk, gw=gw):
                # Aggregate within site and seven-day block then resample.
                block = (
                    pd.Series(v, index=z.index)
                    .groupby([z.i, wk])
                    .sum()
                    .unstack()
                    .reindex(meta.index)
                    .fillna(0.0)
                )
                return gw @ block.to_numpy().T

            n = resample(np.ones(len(z)))

            def avg(q, mask, tm=tm):
                return (tm[:, mask] * q[:, mask]).sum(1) / tm[:, mask].sum(1)

            def vals(q, key=""):
                low, high = np.quantile(q[1:], [0.025, 0.975])
                return {key + "estimate": q[0], key + "low": low, key + "high": high}

            placebo = ~meta.listed.to_numpy()
            ref = resample(z["weather trees"].abs()) / n
            benchmark = resample(z["night ridge"].abs()) / n
            sunlight = resample(z.sun) / n
            sunvar = resample(z.sun**2) / n - sunlight**2
            # Simulate known metered solar offsets on unlisted sites. A synthetic
            # system removes 2% of pre-period daytime power per unit irradiance.
            offset = np.minimum(z.actual.to_numpy(), 2 * z.sun.to_numpy())
            reduction = resample(offset) / n
            for method in models:
                err = resample(z[method]) / n
                slope = (resample(z[method] * z.sun) / n - err * sunlight) / sunvar
                for rule in ("name and postcode", "postcode only"):
                    listed = (
                        meta.exact.to_numpy()
                        if rule == "name and postcode"
                        else meta.listed.to_numpy()
                    )
                    if not listed.any():
                        continue
                    records.append(
                        dict(
                            window=yr,
                            sample=sub,
                            assignment=rule,
                            method=method,
                            treated=int(listed.sum()),
                            control=int(placebo.sum()),
                            treated_trusts=meta.trust[listed].nunique(),
                            controls_trusts=meta.trust[placebo].nunique(),
                            n_t=int(n[0, listed].sum()),
                            n_c=int(n[0, placebo].sum()),
                            raw_t=avg(err, listed)[0],
                            raw_c=avg(err, placebo)[0],
                            **vals(avg(err, listed) - avg(err, placebo), "mean_"),
                            **vals(avg(slope, listed) - avg(slope, placebo), "slope_"),
                        )
                    )
                if method in target:
                    mae = resample(z[method].abs()) / n
                    perf.append(
                        dict(
                            window=yr,
                            sample=sub,
                            method=method,
                            sites=int(placebo.sum()),
                            days=int(n[0, placebo].sum()),
                            trusts=meta.trust[placebo].nunique(),
                            **vals(avg(mae, placebo), "mae_"),
                            **vals(avg(mae - ref, placebo), "delta_vs_trees_"),
                            **vals(avg(mae - benchmark, placebo), "delta_vs_night_ridge_"),
                            median_mae=np.median(mae[0, placebo]),
                            **vals(avg(np.abs(err), placebo), "abs_mean_bias_"),
                            **vals(avg(np.abs(slope), placebo), "abs_slope_bias_"),
                        )
                    )
                    # Calculate false detections in units of irradiance response.
                    # Respect the lower bound of zero imports.
                    s_aug = (
                        resample((z[method] - offset) * z.sun) / n - (err - reduction) * sunlight
                    ) / sunvar
                    signals.append(
                        dict(
                            window=yr,
                            sample=sub,
                            method=method,
                            **vals(avg(-slope, placebo), "observed_response_"),
                            **vals(avg((slope < -1.0) * 100.0, placebo), "unmodified_flag_"),
                            **vals(avg((s_aug < -1.0) * 100.0, placebo), "injected_detection_"),
                            **vals(avg(slope - s_aug, placebo), "injected_strength_"),
                        )
                    )
            clean = resample(z["night ridge"]) / n
            adverse = resample(z["contaminated ridge"]) / n
            bias = avg(adverse - clean, placebo)
            if sub == "all":
                contamination.append(
                    dict(
                        window=yr,
                        sites=int(placebo.sum()),
                        days=int(n[0, placebo].sum()),
                        **vals(avg(reduction, placebo), "true_"),
                        **vals(avg(reduction - clean, placebo), "unchanged_night_"),
                        **vals(avg(reduction - adverse, placebo), "altered_night_"),
                        **vals(-bias, "change_in_estimate_"),
                    )
                )
    for name, rows in [
        ("control_contamination", contamination),
        ("meter_contrasts", records),
        ("masked_forecasts", perf),
        ("injected_offsets", signals),
    ]:
        out = pd.DataFrame(rows)
        out.to_csv(HERE / (name + ".csv"), index=False, float_format="%.7g")
        print(name)
        print(len(out), "aggregate rows", flush=True)


def calibration(df):
    # Train thresholds solely on earlier unlisted sites outside the target trust.
    methods = [
        "weather trees",
        "night trees",
        "night ridge",
        "night log ridge",
        "weekday ratio",
        "weekday shift",
        "night difference",
        "weather ridge",
        "weekday",
    ]
    rows = []
    pool = df[~df.listed].copy()
    y = pool["actual"].to_numpy()
    pool["offset"] = np.minimum(y, 2 * pool.sun)
    for k in ["all", "no CHP", "stable zero solar"]:
        u = pool if k == "all" else (pool[~pool.chp] if k == "no CHP" else pool[pool.no_solar])
        g = u.groupby(["i", "trust", "year"])
        z = u.sun - g.sun.transform("mean")
        denom = (z * z).groupby([u.i, u.trust, u.year]).sum()

        # Positive slope of predicted minus observed corresponds to a reduction.
        def slope(e, z=z, u=u, denom=denom):
            return (z * e).groupby([u.i, u.trust, u.year]).sum() / denom

        v = slope(u.offset)
        for method in methods:
            s = slope(-u[method])
            train = s.xs(2024, level="year")
            test = s.xs(2026, level="year")
            cut = np.array(
                [
                    np.quantile(
                        train[train.index.get_level_values(1) != trust], 0.95, method="higher"
                    )
                    for i, trust in test.index
                ]
            )
            signal = test.to_numpy() + v.xs(2026, level="year").to_numpy()
            rows.append(
                dict(
                    group=k,
                    method=method,
                    train_sites=len(train),
                    test_sites=len(test),
                    median_cutoff=np.median(cut),
                    untouched_flag_pct=100 * np.mean(test.to_numpy() > cut),
                    injected_flag_pct=100 * np.mean(signal > cut),
                    abs_slope_error=np.mean(np.abs(test)),
                )
            )
    pd.DataFrame(rows).to_csv(HERE / "calibration.csv", index=False, float_format="%.7g")


def standardized(df):
    # Exploratory alternative: quantify slope uncertainty by omitting one week
    # at a time, then transfer cutoffs from a previous spring. No trial labels
    # are used to pick thresholds or estimate the denominator.
    methods = [
        "weather trees",
        "night trees",
        "night ridge",
        "night log ridge",
        "weekday ratio",
        "weekday shift",
        "night difference",
        "weather ridge",
        "weekday",
    ]
    rows = []
    for (_, _, yr), d in df[~df.listed].groupby(["i", "trust", "year"]):
        # Negative response slope of observed minus predicted daylight imports.
        # Injection changes daylight readings only and therefore the outcome
        # and the slope uncertainty as well.
        w = ((d.date - pd.Timestamp(yr, 3, 1)).dt.days // 7).to_numpy()
        x = d.sun.to_numpy()
        y = -d[methods].to_numpy()
        yt = y + np.minimum(d.actual.to_numpy(), 2 * x)[:, None]
        yy = np.column_stack([y, yt])

        def fit_slope(x, y):
            z = x - x.mean()
            return (z @ y) / (z @ z)

        beta = fit_slope(x, yy)
        rep = np.array([fit_slope(x[w != j], yy[w != j]) for j in np.unique(w)])
        se = np.maximum(rep.std(axis=0) * np.sqrt(len(rep) - 1), 1e-8)
        m = len(methods)
        for k, method in enumerate(methods):
            rows.append(
                dict(
                    year=yr,
                    trust=d.trust.iloc[0],
                    chp=d.chp.iloc[0],
                    stable=d.no_solar.iloc[0],
                    method=method,
                    raw=beta[k],
                    inj=beta[k + m],
                    score=beta[k] / se[k],
                    dose_score=beta[k + m] / se[k + m],
                )
            )
    res = pd.DataFrame(rows)
    out = []
    for cohort, u in [
        ("all", res),
        ("no CHP", res[~res.chp]),
        ("stable zero solar", res[res.stable]),
    ]:
        for method, d in u.groupby("method"):
            train = d[d.year == 2024]
            test = d[d.year == 2026]
            for label, control, inj in [
                ("unscaled", "raw", "inj"),
                ("week jackknife", "score", "dose_score"),
            ]:
                cut = np.array(
                    [
                        np.quantile(train.loc[train.trust != trust, control], 0.95, method="higher")
                        for trust in test.trust
                    ]
                )
                y = test[control].to_numpy()
                z = test[inj].to_numpy()
                # Probability of ranking a site with an injected offset above
                # an unmodified site belonging to a different trust.
                different = test.trust.to_numpy()[:, None] != test.trust.to_numpy()[None, :]
                auc = np.mean(((z[:, None] > y) + (z[:, None] == y) * 0.5)[different])
                out.append(
                    dict(
                        sample=cohort,
                        method=method,
                        score=label,
                        n_train=len(train),
                        n_test=len(test),
                        n_control_flag=int((y > cut).sum()),
                        n_injected_flag=int((z > cut).sum()),
                        auc=auc,
                    )
                )
    table = pd.DataFrame(out)
    ref = pd.read_csv(HERE / "calibration.csv")
    check = table[table.score == "unscaled"].merge(
        ref, left_on=["sample", "method"], right_on=["group", "method"], validate="one_to_one"
    )
    assert len(check) == len(ref) == 3 * len(methods)
    np.testing.assert_allclose(
        100 * check.n_control_flag / check.n_test, check.untouched_flag_pct, atol=0.00005
    )
    np.testing.assert_allclose(
        100 * check.n_injected_flag / check.n_test, check.injected_flag_pct, atol=0.00005
    )
    table.to_csv(HERE / "standardized.csv", index=False, float_format="%.7g")


if __name__ == "__main__":
    df = forecast(*load())
    print("Eligible site-days", len(df), flush=True)
    df = df.reset_index(drop=True)
    summaries(df)
    calibration(df)
    standardized(df)
