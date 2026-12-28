"""2024 visits, demand and local weather. Only aggregate outputs are saved.
Run from the root with OPENBLAS_NUM_THREADS=1 .venv/bin/python -B code/scripts/hospital_profiles/visit_weather.py.
"""

import numpy as np
import pandas as pd
from activity_matched import match, observations
from cohort import DATA, OUT, cohort
from linked import ATTRIBUTION, source
from scipy.stats import t as student
from statsmodels.stats.multitest import multipletests

DEST = OUT / "visitation"
PRIV = OUT / "rolling/private"
SEED = 20261213
SLOTS = [f"h{i:02d}" for i in range(48)]
MEASURES = [
    "visits",
    "relative_visits",
    "imports",
    "night",
    "daytime",
    "afternoon",
    "evening",
    "hour_sd",
    "day_night",
    "amp",
]
GROUPS = ["all", "acute", "other_inpatient", "other_clinical", "mental_health"]
WEATHER_COLS = [
    "t_mean",
    "t_min",
    "rh_mean",
    "solar_kwh_m2",
    "precip_mm",
    "snow_mm_we",
    "wind_mean",
]


def save(rows, name):
    x = pd.DataFrame(rows)
    x["attribution"] = ATTRIBUTION
    x.to_csv(DEST / f"{name}.csv", index=False, float_format="%.8g")


def read():
    f = observations()
    d, r, y, h, cc = cohort()
    rr = r.loc[r.site.isin(f.site)].reset_index(drop=True)
    assert np.array_equal(rr.site.iloc[f.j], f.site)
    di = d.get_indexer(f.day)
    ii = rr.j.to_numpy()[f.j]
    yy = y[di, :, ii]
    np.testing.assert_allclose(yy.sum(1), f.imports)
    assert (~cc[di]).all() and (f.holiday == h[di]).all()
    counts, _, _, unique = source()
    link = unique.loc[rr.site].to_numpy()
    np.testing.assert_allclose(counts[link].to_numpy()[f.day.dt.dayofyear - 1, f.j], f.visits)
    fixed = counts.drop(columns=link).dropna(axis=1)
    assert fixed.shape == (366, 500)
    f["relative_visits"] = f.visits / f.day.map(fixed.sum(axis=1))
    f["night"] = yy[:, :10].sum(1)
    f["daytime"] = yy[:, 16:36].sum(1)
    f["afternoon"] = yy[:, 28:36].sum(1)
    f["evening"] = yy[:, 36:].sum(1)
    f = pd.concat([f, pd.DataFrame(yy, columns=SLOTS)], axis=1)
    f["group"] = np.select(
        [r.acute.to_numpy()[ii], r.inpatient.to_numpy()[ii]],
        ["acute", "other_inpatient"],
        "other_clinical",
    )
    f["mental_health"] = r.site_use_type.str.startswith("Mental Health").to_numpy()[ii]
    assert set(f.loc[f.mental_health, "group"]) == {"other_inpatient"}
    f["block"] = ((f.day - pd.Timestamp("2024-01-01")).dt.days // 14).astype(int)
    f["chp"] = r.chp.to_numpy()[ii]
    with np.load(PRIV / "main.npz") as b:
        np.testing.assert_array_equal(pd.to_datetime(b["wall"][::48]), d)
        f["floor_area"] = b["area"][ii]
    with np.load(PRIV / "local.npz") as archive:
        for k in archive.files:
            f[k] = archive[k][di, ii].astype(float)
    cal = pd.date_range("2023-12-29", "2025-01-03")
    w = pd.read_parquet(
        DATA / "interim/weather_daily.parquet",
        columns=["date", "site_code", "n_hours", *WEATHER_COLS],
        filters=[
            ("date", ">=", cal[0]),
            ("date", "<=", cal[-1]),
            ("site_code", "in", rr.site.tolist()),
        ],
    )
    w = w.set_index(["site_code", "date"], verify_integrity=True).sort_index()
    assert len(w) == len(cal) * 23 and w.notna().all().all()
    assert (w.precip_mm - w.snow_mm_we).min() >= -0.01
    w["rain"] = (w.precip_mm - w.snow_mm_we).clip(lower=0)
    # Check snowfall and total accumulation against the hourly archive including
    # the Jan 1 00:00 endpoint. Each field covers the hour ending at the timestamp.
    ht = pd.read_parquet(
        DATA / "interim/weather_reanalysis.parquet",
        columns=["datetime", "site_code", "sf", "tp", "member"],
        filters=[("site_code", "in", rr.site.tolist()), ("member", "=", 0)],
    )
    ht["date"] = (
        (ht.datetime - np.timedelta64(3600, "s"))
        .dt.tz_convert("Europe/London")
        .dt.tz_localize(None)
        .dt.normalize()
    )
    ht = ht[ht.date.dt.year == 2024]
    assert not ht.duplicated(["site_code", "datetime"]).any()
    assert ht[["sf", "tp"]].notna().all().all()
    check = ht.groupby(["site_code", "date"])[["sf", "tp"]].sum() * 1000
    assert len(check) == 366 * 23
    np.testing.assert_allclose(
        check, w.loc[check.index, ["snow_mm_we", "precip_mm"]], rtol=2e-6, atol=2e-6
    )
    for lag in [-1, 0, 1, 2, 3]:
        ix = pd.MultiIndex.from_arrays([f.site, f.day - np.timedelta64(lag * 86400, "s")])
        part = w.reindex(ix).reset_index(drop=True)
        if lag == 0:
            assert part.n_hours.eq(24).all()
            np.testing.assert_allclose(f.t_mean, part.t_mean)
            f["t_min"] = part.t_min
            f["rain"] = part.rain
        for k, x in {
            "wet": part.precip_mm >= 1,
            "rain10": part.rain >= 10,
            "snow1": part.snow_mm_we >= 1,
            "snow05": part.snow_mm_we >= 0.5,
            "snow2": part.snow_mm_we >= 2,
            "freeze": part.t_min < 0,
            "freeze_wet": (part.t_min < 0) & (part.precip_mm >= 1),
            "cold5": part.t_mean <= 5,
            "warm18": part.t_mean >= 18,
            "humid90": part.rh_mean >= 90,
            "wind6": part.wind_mean >= 6,
            "dark1": part.solar_kwh_m2 < 1,
        }.items():
            f[f"{k}_{lag}"] = x
    # All non-holidays. No site contributes a singleton site × month × weekday cell.
    f = match(f[~f.holiday]).reset_index(drop=True)
    assert len(f) == 7666
    f["cell"] = f.groupby(["j", "month", "weekday"]).ngroup()
    # Centred outcomes expressed in points of the site's typical matched day.
    # All 48 slots use the same site-specific denominator, not their slot mean.
    f[MEASURES[:7]] = 100 * f[MEASURES[:7]] / f.groupby("j")[MEASURES[:7]].transform("mean")
    f[SLOTS] = (
        100 * f[SLOTS] / f.groupby("j")[SLOTS].transform("mean").mean(axis=1).to_numpy()[:, None]
    )
    np.testing.assert_allclose(f[SLOTS].mean(axis=1), f.imports)
    f["hour_sd"] = f[SLOTS].std(axis=1)
    f["day_night"] = f[SLOTS[16:36]].mean(axis=1) - f[SLOTS[:10]].mean(axis=1)
    f["amp"] = f[SLOTS].max(axis=1) - f[SLOTS].min(axis=1)
    return f


def by_group(f):
    for name in GROUPS:
        yield (
            name,
            f
            if name == "all"
            else f[f.mental_health if name == "mental_health" else f.group == name],
        )


def evidence(g):
    return dict(
        sites=g.j.nunique(),
        trusts=g.trust.nunique(),
        dates=g.day.nunique(),
        site_days=len(g),
        months=g.month.nunique(),
        blocks=g.block.nunique(),
    )


def cell_contrasts(f, exp, lag=0):
    """Select days by exposure only. Mean within each side; all eligible cells have equal weight per site."""
    by = f.groupby("cell")
    if exp == "busy":
        a = f.visits == by.visits.transform("max")
        b = f.visits == by.visits.transform("min")
        valid = ~(a & b)
        a, b = a & valid, b & valid
    else:
        a = f[f"{exp}_{lag}"]
        b = ~a
    terms = MEASURES + SLOTS
    valid_cells = np.intersect1d(f.cell[a], f.cell[b])
    a = f[a & f.cell.isin(valid_cells)]
    b = f[b & f.cell.isin(valid_cells)]
    plus = a.groupby("cell")[terms].mean()
    minus = b.groupby("cell")[terms].mean()
    ix = a.groupby("cell")[["j", "month", "trust", "group", "mental_health"]].first()
    return a, b, ix.join(plus - minus), plus, minus


def contrasts(f):
    lagrows = []
    profiles = []
    for exp in [
        "busy",
        "cold5",
        "warm18",
        "rain10",
        "wet",
        "freeze",
        "freeze_wet",
        "snow1",
        "snow05",
        "snow2",
        "wind6",
        "dark1",
        "humid90",
    ]:
        for lag in (
            [-1, 0, 1, 2, 3]
            if exp
            in [
                "rain10",
                "wet",
                "snow1",
                "freeze",
                "freeze_wet",
                "cold5",
                "warm18",
                "snow05",
                "snow2",
            ]
            else [0]
        ):
            a, b, delta, hi, lo = cell_contrasts(f, exp, lag)
            for name, g in by_group(delta):
                if g.j.nunique() < 4:
                    continue
                if name != "all" and (exp in ["snow05", "snow2"] or lag < 0):
                    continue
                affected = a[a.cell.isin(g.index)]
                ref = b[b.cell.isin(g.index)]
                m = g.groupby("j")[MEASURES + SLOTS].mean()
                lead = dict(
                    event=exp,
                    lag_days=lag,
                    service=name,
                    **evidence(affected),
                    cells=len(g),
                    reference_days=len(ref),
                )
                omit = np.array(
                    [
                        g[g.month != k].groupby("j")[MEASURES].mean().mean().to_numpy()
                        for k in g.month.unique()
                    ]
                )
                for col, out in enumerate(MEASURES):
                    vals = m[out]
                    lagrows.append(
                        dict(
                            **lead,
                            metric=out,
                            difference=vals.mean(),
                            median=vals.median(),
                            p25=vals.quantile(0.25),
                            p75=vals.quantile(0.75),
                            higher=(vals > 0).sum(),
                            omit_month_min=omit[:, col].min(),
                            omit_month_max=omit[:, col].max(),
                            excluded_november=g[g.month != 11].groupby("j")[out].mean().mean(),
                        )
                    )
                if lag == 0 or (exp in ["snow1", "rain10"] and lag > 0):
                    x, y = [
                        z.loc[g.index, SLOTS].groupby(g.j).mean().mean().to_numpy()
                        for z in [hi, lo]
                    ]
                    assert np.isclose((x - y).mean(), m.imports.mean())
                    q1, mid, q3 = np.quantile(m[SLOTS].to_numpy(), [0.25, 0.5, 0.75], axis=0)
                    for h in range(48):
                        profiles.append(
                            dict(
                                **lead,
                                slot=h,
                                local_time=f"{h // 2:02d}:{30 * (h % 2):02d}",
                                exposed=x[h],
                                reference=y[h],
                                difference=x[h] - y[h],
                                paired_median=mid[h],
                                paired_q25=q1[h],
                                paired_q75=q3[h],
                            )
                        )
    save(lagrows, "matched_contrasts")
    save(profiles, "matched_profiles")


def controls(g, detail=True):
    t = g.t_mean.to_numpy()
    cols = np.column_stack(
        [t, t**2, np.maximum(0, t - 18), g.solar_kwh_m2, g.wind_mean, g.rh_mean, g.log_rain]
    )
    if detail:
        cols = np.column_stack([cols, g.snow_mm_we])
    return cols


def demean(z, cells):
    x = pd.DataFrame(z)
    return (x - x.groupby(np.asarray(cells)).transform("mean")).to_numpy()


def residual(z, x):
    return z - x @ np.linalg.lstsq(x, z, rcond=1e-10)[0]


def context(f):
    # Residualise *both* series separately within each site, respecting calendar cells.
    cross = []
    profiles = []
    weatherlinks = []
    f = f.copy()
    for name, q in by_group(f):
        for subset, g0 in [
            ("all", q),
            ("weekday", q[q.weekday < 5]),
            ("weekend", q[q.weekday >= 5]),
        ]:
            for adjust in ["raw", "calendar", "weather", "area_adjusted"]:
                data = []
                for _, g in g0.groupby("j"):
                    z = g[
                        [
                            "relative_visits" if adjust == "area_adjusted" else "visits",
                            "imports",
                            *SLOTS,
                        ]
                    ].to_numpy()
                    z = z - z.mean(0) if adjust == "raw" else demean(z, g.cell)
                    if adjust in ("weather", "area_adjusted"):
                        z = residual(z, demean(controls(g), g.cell))
                    x = z[:, 0]
                    y = z[:, 1:]
                    r = np.corrcoef(x, y[:, 0])[0, 1]
                    b = x @ y / (x @ x) * 10
                    assert np.isclose(b[1:].mean(), b[0])
                    data.append([r, *b])
                a = np.array(data)
                lead = dict(service=name, subset=subset, adjustment=adjust, **evidence(g0))
                cross.append(
                    dict(
                        **lead,
                        mean_r=a[:, 0].mean(),
                        median_r=np.median(a[:, 0]),
                        positive=(a[:, 0] > 0).sum(),
                        slope_per_10pp=a[:, 1].mean(),
                        higher=(a[:, 1] > 0).sum(),
                    )
                )
                if subset == "all":
                    for h, z in enumerate(a[:, 2:].mean(0)):
                        profiles.append(
                            dict(
                                **lead,
                                slot=h,
                                local_time=f"{h // 2:02d}:{30 * (h % 2):02d}",
                                slope_per_10pp=z,
                            )
                        )
        # Each local context term compared on matched days, before and after the other weather terms.
        for term in [
            "t_mean",
            "rain",
            "snow_mm_we",
            "precip_mm",
            "solar_kwh_m2",
            "rh_mean",
            "wind_mean",
            "vehicles",
            "pm25",
            "pm10",
            "o3",
            "no2",
            "so2",
            "co",
            "grass",
            "birch",
            "occupied_fraction",
            "available",
        ]:
            keep = q[np.isfinite(q[term])]
            keep = keep[keep.groupby("cell").j.transform("size") >= 2]
            vals = []
            for _, g in keep.groupby("j"):
                if len(g) < 40:
                    continue
                x = demean(g[[term]], g.cell)[:, 0]
                if x.std() < 1e-7:
                    continue
                Y = demean(g[["visits", "imports"]], g.cell)
                if term in [
                    "vehicles",
                    "pm25",
                    "pm10",
                    "o3",
                    "no2",
                    "so2",
                    "co",
                    "grass",
                    "birch",
                    "occupied_fraction",
                    "available",
                ]:
                    z = residual(np.column_stack([x, Y]), demean(controls(g), g.cell))
                    x, Y = z[:, 0], z[:, 1:]
                if x.std() < 1e-7:
                    continue
                vals.append(
                    [
                        g.trust.iloc[0],
                        len(g),
                        *np.corrcoef(np.column_stack([x, Y]), rowvar=False)[0, 1:],
                    ]
                )
            t = pd.DataFrame(vals, columns=["trust", "days", "r_visits", "r_imports"])
            if len(t) < 4:
                continue
            weatherlinks.append(
                dict(
                    service=name,
                    term=term,
                    sites=len(t),
                    trusts=t.trust.nunique(),
                    site_days=t.days.sum(),
                    r_visits=t.r_visits.mean(),
                    r_imports=t.r_imports.mean(),
                    sites_visits_higher=(t.r_visits > 0).sum(),
                )
            )
    save(cross, "correlations")
    save(profiles, "profile_slopes")
    save(weatherlinks, "covariate_links")


def matched_uncertainty(f):
    """Fixed sample, paired month resampling. Adjust a site's complete weather model per draw."""
    from unittest.mock import patch

    import activity_matched as am
    from activity_matched import correlations, statistics

    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(12, [1 / 12] * 12, size=3999)
    rows = []
    for spec in ["raw", "weekday", "calendar", "calendar_weather", "with_snow", "relative_visits"]:
        use = f.copy()
        if spec == "relative_visits":
            use.visits = use.relative_visits
        names = am.WEATHER + (["snow_mm_we"] if spec in ["with_snow", "relative_visits"] else [])
        adjust = "calendar_weather" if spec in ["with_snow", "relative_visits"] else spec
        with patch.object(am, "WEATHER", names):
            g, obs = statistics(use, adjust, "levels")
        check = correlations(g, np.ones((1, 12)))[0]
        np.testing.assert_allclose(obs, check, atol=1e-8)
        draws = np.concatenate([correlations(g, x) for x in np.array_split(weights, 16)])
        if spec in ["raw", "weekday", "calendar", "calendar_weather"]:
            old = pd.read_csv(OUT / "activity_matched.csv")
            expected = old.query(
                "sample=='Matched' and transform=='levels' and adjustment==@spec"
            ).mean_r.item()
            np.testing.assert_allclose(obs.mean(), expected, atol=1e-7)
        for group, sub in by_group(f):
            ids = np.unique(sub.j)
            a = obs[ids]
            b = draws[:, ids].mean(1)
            assert np.isfinite(b).mean() > 0.99
            lo, hi = np.nanquantile(b, [0.025, 0.975])
            rows.append(
                dict(
                    service=group,
                    adjustment=spec,
                    **evidence(sub),
                    r=a.mean(),
                    positive=(a > 0).sum(),
                    month_low=lo,
                    month_high=hi,
                    month_draws=np.isfinite(b).sum(),
                )
            )
    save(rows, "correlation_intervals")


def distributed(f):
    """Estimate leads/lags together. Positive lags are after exposure. Shared fortnight sandwich.
    Sites contribute equal total weight. Refit after omitting November and check common measurement changes.
    """
    rows = []
    outcomes = ["visits", "relative_visits", "imports", "daytime", "afternoon"]
    for group, g in by_group(f):
        for subset in ["all", "no_november", "weekday", "weekend"]:
            if group != "all" and subset != "all":
                continue
            u = {
                "all": g,
                "no_november": g[g.month != 11],
                "weekday": g[g.weekday < 5],
                "weekend": g[g.weekday >= 5],
            }[subset]
            for design, events in [
                ("rain_snow", ["rain10", "snow1"]),
                ("temperature", ["cold5", "warm18"]),
                ("freeze", ["freeze", "freeze_wet"]),
            ]:
                lags = list(range(-1, 4))
                vars = [f"{e}_{lag}" for e in events for lag in lags]
                parts = []
                for _, v in u.groupby("j"):
                    z = demean(v[vars + outcomes].to_numpy(float), v.cell)
                    c = controls(v, False)
                    if design == "temperature":
                        c = c[:, 3:]
                    elif design == "rain_snow":
                        c = c[:, :6]
                    if design != "rain_snow":
                        c = np.c_[c, v.snow_mm_we]
                    x = residual(z, demean(c, v.cell))
                    parts.append(x / np.sqrt(len(v)))
                a = np.concatenate(parts)
                k = len(vars)
                design_x = a[:, :k]
                if np.linalg.matrix_rank(design_x) < k:
                    continue
                indices = np.concatenate([v.index for _, v in u.groupby("j")])
                order = f.loc[indices]
                blocks = np.unique(order.block)
                for extra in [False, True]:
                    if extra and (subset != "all" or group != "all"):
                        continue
                    # Allow an independent slope for visits at each site when conditioning.
                    X = (
                        design_x
                        if not extra
                        else np.column_stack(
                            [design_x, pd.get_dummies(order.j).to_numpy() * a[:, k, None]]
                        )
                    )
                    Y = a[:, k + 2 :] if extra else a[:, k:]
                    b = np.linalg.lstsq(X, Y, rcond=1e-10)[0]
                    e = Y - X @ b
                    influence = np.linalg.pinv(X)[:k]
                    contrib = np.stack(
                        [influence[:, order.block == j] @ e[order.block == j] for j in blocks]
                    )
                    se = np.sqrt((contrib**2).sum(0) * len(blocks) / (len(blocks) - 1))
                    q = student.ppf(0.975, len(blocks) - 1)
                    for i, (exposure, lag) in enumerate(
                        [(exp, lag) for exp in events for lag in lags]
                    ):
                        evt = order[order[vars[i]]]
                        for r, y in enumerate(outcomes[2:] if extra else outcomes):
                            # Intervals are unreliable with few distinct weather events.
                            enough = evt.block.nunique() >= 8 and u.trust.nunique() >= 3
                            rows.append(
                                dict(
                                    service=group,
                                    sample=subset,
                                    design=design,
                                    condition_visits=extra,
                                    event=exposure,
                                    lag_days=lag,
                                    outcome=y,
                                    **evidence(u),
                                    event_dates=evt.day.nunique(),
                                    event_blocks=evt.block.nunique(),
                                    event_days=len(evt),
                                    coefficient=b[i, r],
                                    low=b[i, r] - q * se[i, r] if enough else np.nan,
                                    high=b[i, r] + q * se[i, r] if enough else np.nan,
                                    p_approx=2
                                    * student.sf(abs(b[i, r] / se[i, r]), len(blocks) - 1)
                                    if enough
                                    else np.nan,
                                )
                            )
    out = pd.DataFrame(rows)
    pick = (
        (out.service == "all")
        & (out["sample"] == "all")
        & ~out.condition_visits
        & out.outcome.isin(["visits", "imports"])
        & out.p_approx.notna()
    )
    out.loc[pick, "p_holm"] = multipletests(out.loc[pick, "p_approx"], method="holm")[1]
    save(out, "adjusted_lags")


def profile_checks(f):
    """Jointly control site calendar and weather. Estimate site slopes, combine with equal weight.
    Use common exponential month weights. Joint band covers the half-hour grid within a service group.
    """
    q = f.copy()
    rows = []
    periods = []
    rng = np.random.default_rng(SEED)
    weights = rng.exponential(size=(3999, 12))
    for subset, v in [
        ("all", q),
        ("weekday", q[q.weekday < 5]),
        ("weekend", q[q.weekday >= 5]),
        ("no_december", q[q.month != 12]),
        ("relative_visits", q),
    ]:
        key = "relative_visits" if subset == "relative_visits" else "visits"
        fields = [key, *MEASURES[2:], *SLOTS]
        n = 8
        month_g = np.zeros((23, 12, n + len(fields), n + len(fields)))
        for j, g in v.groupby("j"):
            z = demean(np.column_stack([controls(g), g[fields]]), g.cell)
            for i in np.unique(g.month):
                p = z[g.month == i]
                month_g[j, i - 1] = p.T @ p

        def beta(w, month_g=month_g, n=n):
            # For each site solve the regression of visit count on the weather terms
            # then project each outcome on the resulting residual.
            a = np.einsum("wm,smij->wsij", w, month_g[:, :, : n + 1, :], optimize=True)
            b = np.linalg.pinv(a[:, :, :n, :n], hermitian=True, rcond=1e-11) @ a[:, :, :n, n, None]
            cross = a[:, :, n, n:] - np.einsum("wsi,wsij->wsj", b[..., 0], a[:, :, :n, n:])
            return 10 * cross[:, :, 1:] / cross[:, :, :1]

        point = beta(np.ones((1, 12)))[0]
        boot = np.concatenate([beta(b) for b in np.array_split(weights, 40)])
        assert np.isfinite(boot).all()
        np.testing.assert_allclose(point[:, 0], point[:, -48:].mean(1), atol=1e-8)
        for j, g in v.groupby("j"):
            c = demean(controls(g), g.cell)
            check = residual(demean(g[fields], g.cell), c)
            x = check[:, 0]
            np.testing.assert_allclose(
                point[j], 10 * (x @ check[:, 1:]) / (x @ x), rtol=1e-5, atol=1e-6
            )
        groups = list(by_group(v))
        if subset == "all":
            meta = v.drop_duplicates("j")
            cut = meta.loc[meta.floor_area > 0, "floor_area"].median()
            groups.extend(
                [
                    ("smaller_area", v[(v.floor_area > 0) & (v.floor_area <= cut)]),
                    ("larger_area", v[v.floor_area > cut]),
                    ("chp_reported", v[v.chp]),
                    ("none_or_unknown", v[~v.chp]),
                ]
            )
        for name, g in groups:
            js = np.unique(g.j)
            if len(js) < 4:
                continue
            theta = point[js].mean(0)
            estimates = boot[:, js].mean(1)
            lo, hi = np.quantile(estimates, [0.025, 0.975], axis=0)
            base = dict(service=name, sample=subset, **evidence(g))
            for k, metric in enumerate(fields[1:-48]):
                periods.append(
                    dict(
                        **base,
                        metric=metric,
                        per_10pp=theta[k],
                        low=lo[k],
                        high=hi[k],
                        median=np.median(point[js, k]),
                        higher=(point[js, k] > 0).sum(),
                    )
                )
            err = estimates[:, -48:] - theta[-48:]
            band = np.quantile(abs(err).max(1), 0.95)
            for k in range(48):
                rows.append(
                    dict(
                        **base,
                        slot=k,
                        local_time=f"{k // 2:02d}:{30 * (k % 2):02d}",
                        per_10pp=theta[k - 48],
                        low=lo[k - 48],
                        high=hi[k - 48],
                        sim_low=theta[k - 48] - band,
                        sim_high=theta[k - 48] + band,
                    )
                )
    save(rows, "adjusted_half_hours")
    save(periods, "adjusted_periods")


def weather_strata(f):
    rows = []
    for group, g in by_group(f):
        for code in ["rain10", "wet", "cold5", "warm18", "freeze", "snow1", "humid90"]:
            for lag in [0, 1, 2, 3] if code in ["rain10", "snow1"] else [0]:
                col = f"{code}_{lag}"
                for j, u in g.groupby("j"):
                    # Residualise both variables before grouping to compare demand and visits in context.
                    x = demean(u[["visits", "imports", "daytime"]], u.cell)
                    z = residual(x, demean(controls(u), u.cell))
                    for state in [0, 1]:
                        a = z[u[col].eq(state).to_numpy()]
                        if len(a) < 10:
                            continue
                        rows.append(
                            dict(
                                group=group,
                                event=code,
                                lag_days=lag,
                                state=state,
                                trust=u.trust.iloc[0],
                                j=j,
                                n=len(a),
                                r=np.corrcoef(a[:, 0], a[:, 1])[0, 1],
                                r_daytime=np.corrcoef(a[:, 0], a[:, 2])[0, 1],
                            )
                        )
    rows = pd.DataFrame(rows)
    keys = ["group", "event", "lag_days"]
    matched = rows[rows.groupby([*keys, "j"]).state.transform("size") == 2]
    summary = (
        matched.groupby(keys + ["state"])
        .agg(
            sites=("j", "nunique"),
            trusts=("trust", "nunique"),
            days=("n", "sum"),
            r=("r", "mean"),
            r_daytime=("r_daytime", "mean"),
        )
        .reset_index()
    )
    save(summary[summary.sites >= 4], "weather_strata")


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    f = read()
    contrasts(f)
    context(f)
    matched_uncertainty(f)
    distributed(f)
    profile_checks(f)
    weather_strata(f)
