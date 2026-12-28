"""Spatial description of the Fig. 2 panel. No forecasts, filling or private exports.

Run with one BLAS thread. Coordinates, site records and pair rows stay in memory.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from estate import DEST, INTERIM, PANEL, load_eric, roster
from scipy.stats import spearmanr

OUT = DEST / "geography"
BANDS = ["southern", "middle", "northern"]
DISTANCES = ["0-50", "50-100", "100-150", "150-200", "200+"]
MET = ["hdd_15_5", "cdd_18", "solar_kwh_m2", "wind_mean", "rh_mean", "precip_mm"]
NAMES = ["weekday_kw", "overnight_pct", "weekend_drop_pct", "winter_excess_pct", "morning_peak_pct"]
N = 3999
SEED = 22122026


def write(name, rows):
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False, float_format="%.9g")


def panel():
    r = roster().sort_values("j")
    np.testing.assert_array_equal(r.j, np.arange(77))
    _, eric = load_eric("2023_24", r)
    r["floor"] = eric.gia_m2.where(eric.gia_m2 > 0).astype(float)
    r["generation"] = np.sign(eric.chp_units.astype(float)).fillna(-1)
    r["trust_id"] = pd.factorize(r.trust.str.strip())[0]
    geo = pd.read_parquet(INTERIM.parent / "geo/sites_geo.parquet").drop_duplicates("site_code")
    r[["lat", "lon"]] = (
        geo.set_index("site_code").loc[r.index, ["latitude", "longitude"]].to_numpy(float)
    )
    assert np.isfinite(r[["lat", "lon"]]).all().all()
    r["band"] = pd.qcut(r.lat, 3, labels=BANDS)
    with np.load(PANEL / "panel.npz") as a:
        d = pd.DatetimeIndex(a["day"][::48])
        keep = (
            (d >= "2023-06-01")
            & (d < "2025-06-01")
            & ~a["clock_change"][::48]
            & (a["holiday"][::48] == 0)
        )
        dates = d[keep]
        y = a["y"].reshape(len(d), 48, len(r))[keep].transpose(0, 2, 1).astype(float)
    y[~np.isfinite(y).all(2)] = np.nan
    assert (
        len(dates),
        np.isfinite(y[dates.weekday < 5, :, 0]).sum(),
        np.isfinite(y[:, :, 0]).sum(),
    ) == (711, 37097, 51714)
    assert r.trust_id.nunique() == 18 and r.floor.notna().sum() == 62
    w = pd.read_parquet(
        INTERIM / "weather_daily.parquet", filters=[("site_code", "in", r.index.tolist())]
    )
    idx = pd.MultiIndex.from_product([dates, r.index])
    w = w.set_index(["date", "site_code"], verify_integrity=True).loc[idx]
    assert w.n_hours.eq(24).all() and np.isfinite(w[MET]).all().all()
    met = w[MET].to_numpy(float, copy=True).reshape(len(dates), len(r), -1)
    met[:, :, -1] = np.log1p(met[:, :, -1])
    for key in ["t_mean", *MET]:
        r[key] = w[key].to_numpy().reshape(len(dates), len(r)).mean(0)
    return r, dates, y, met


def cerra(dates, r, met):
    """Replace temperature and humidity with higher-resolution CERRA inputs."""
    w = pd.read_parquet(
        INTERIM / "cerra_sites.parquet", filters=[("site_code", "in", r.index.tolist())]
    )
    x = w.assign(
        date=w.datetime.dt.tz_convert("Europe/London").dt.tz_localize(None).dt.normalize(),
        heat=(15.5 - w.t2m).clip(lower=0),
        cool=(w.t2m - 18).clip(lower=0),
    )
    group = x.groupby(["date", "site_code"])
    idx = pd.MultiIndex.from_product([dates, r.index])
    assert group[["heat", "cool", "rh2m"]].count().loc[idx].eq(8).all().all()
    out = met.copy()
    out[:, :, [0, 1, 4]] = (
        group[["heat", "cool", "rh2m"]].mean().loc[idx].to_numpy().reshape(len(dates), len(r), 3)
    )
    return out


def calendar(dates):
    return np.column_stack(
        [
            pd.get_dummies(dates.to_period("M"), dtype=float),
            pd.get_dummies(dates.weekday, drop_first=True, dtype=float),
        ]
    )


def standardise(dates, y, met):
    """Keep the original days, replacing only local differences in weather on each date."""
    peak = y == y.max(2, keepdims=True)
    am = peak[:, :, 16:24].sum(2) / np.maximum(peak.sum(2), 1)
    z = np.concatenate([y, am[:, :, None]], axis=2)
    z[np.isnan(y[:, :, 0])] = np.nan
    out = z.copy()
    cal = calendar(dates)
    delta = met.mean(1, keepdims=True) - met
    for j in range(y.shape[1]):
        k = np.isfinite(y[:, j, 0])
        x = np.column_stack([cal[k][:, cal[k].any(0)], met[k, j]])
        beta, _, rank, _ = np.linalg.lstsq(x, z[k, j], rcond=None)
        assert rank == x.shape[1]
        out[k, j] += delta[k, j] @ beta[-met.shape[2] :]
    return z, out


def metrics(dates, z):
    y = z[:, :, :48]
    wk = dates.weekday < 5

    def avg(use):
        return np.nanmean(y[use], axis=0)

    a, b = avg(wk), avg(~wk)
    day = a[:, 16:36].mean(1)
    winter = avg(wk & dates.month.isin([12, 1, 2])).mean(1)
    summer = avg(wk & dates.month.isin([6, 7, 8])).mean(1)
    m = np.column_stack(
        [
            2 * a.mean(1),
            100 * a[:, :10].mean(1) / day,
            100 * (1 - b[:, 16:36].mean(1) / day),
            100 * (winter / summer - 1),
            100 * np.nanmean(z[wk, :, 48], axis=0),
        ]
    )
    p = 100 * np.column_stack([a, b]) / a.mean(1, keepdims=True)
    assert (m[:, 0] > 0).all() and (winter > 0).all() and (summer > 0).all()
    np.testing.assert_allclose(p[:, :48].mean(1), 100)
    return m, p


def anomalies(dates, y, met):
    """Within-site daily deviations. Use weekdays alone for co-movement."""
    cal = calendar(dates)
    out = {}
    for name, n in [("calendar", 0), ("temperature", 2), ("weather", 6)]:
        e = np.full_like(y, np.nan)
        for j in range(y.shape[1]):
            k = np.isfinite(y[:, j])
            x = np.column_stack([cal[k], met[k, j, :n]])
            b = np.linalg.lstsq(x, y[k, j], rcond=None)[0]
            e[k, j] = y[k, j] - x @ b
            assert np.abs(e[k, j].mean()) < 1.0e-6
        out[name] = e
    return out


def pairs(r):
    i, j = np.triu_indices(len(r), 1)
    t, g = r.trust_id.to_numpy(), r.group.to_numpy()
    keep = (g[i] == g[j]) & (t[i] != t[j])
    i, j = i[keep], j[keep]
    assert len(i) == 992
    lat, lon = np.radians(r[["lat", "lon"]].to_numpy()).T
    h = (
        np.sin((lat[i] - lat[j]) / 2) ** 2
        + np.cos(lat[i]) * np.cos(lat[j]) * np.sin((lon[i] - lon[j]) / 2) ** 2
    )
    distance = 12742 * np.arcsin(np.sqrt(h))
    return i, j, distance


def daily_corr(dates, y, met, i, j, exclude_break=False):
    wk = dates.weekday < 5
    if exclude_break:
        wk &= ~(((dates.month == 12) & (dates.day >= 20)) | ((dates.month == 1) & (dates.day <= 5)))
    e = anomalies(dates[wk], y[wk].sum(2), met[wk])
    out = {}
    for name, x in e.items():
        obs = np.isfinite(x).astype(float)
        n = obs.T @ obs
        out[name] = pd.DataFrame(x).corr().to_numpy()[i, j]
        assert np.isfinite(out[name]).all()
    return out, n[i, j]


def draws(r):
    # Positive weights keep sparse service by latitude cells in every replication.
    t = r.trust_id.to_numpy()
    a = np.random.default_rng(SEED).exponential(size=(N, 1 + t.max()))
    return np.vstack([np.ones(len(r)), a[:, t], 1 - np.eye(1 + t.max())[:, t]])


def summary(z):
    lo, hi = np.percentile(z[1 : N + 1], [2.5, 97.5])
    return dict(
        estimate=z[0], lo95=lo, hi95=hi, omit_min=z[N + 1 :].min(), omit_max=z[N + 1 :].max()
    )


def service_weights(r, band, draw, adjust):
    if not adjust:
        b = draw[:, band]
        return b / b.sum(1, keepdims=True)
    b = np.zeros((len(draw), band.sum()))
    for group in r.group.unique():
        sel = (r.group == group).to_numpy()
        cell = sel[band]
        b[:, cell] = service_weights(r, band & sel, draw, False) * sel.mean()
    np.testing.assert_allclose(b.sum(1), 1)
    return b


def responses(d, y, w):
    # Complete ordinary weekdays. Same covariates as the co-movement analysis.
    wk = d.weekday < 5
    results = []
    x = calendar(d[wk])
    for j in range(y.shape[1]):
        total = y[wk, j].sum(1)
        k = np.isfinite(total)
        design = np.column_stack([x[k], w[wk, j][k]])
        response = 100 * total[k] / total[k].mean()
        b = np.linalg.lstsq(design, response, rcond=None)[0][-6:]
        results.append(b[:2])
    return np.array(results)


def band_tables(r, d, y, w, raw, std, draw):
    bands, profiles, counts = [], [], []
    environment = ["t_mean", *MET, "heating_slope", "cooling_slope"]
    env = np.column_stack([r[environment[:-2]], responses(d, y, w)])
    for name in BANDS:
        q = (r.band == name).to_numpy()
        sub = r[q]
        counts.append(
            dict(
                band=name,
                sites=q.sum(),
                trusts=sub.trust.nunique(),
                acute=sub.acute.sum(),
                other_inpatient=sub.group.eq("other_inpatient").sum(),
                other_clinical=sub.group.eq("other_clinical").sum(),
                known_area=sub.floor.notna().sum(),
                weekday_days=np.isfinite(y[d.weekday < 5, :, 0][:, q]).sum(),
                weekend_days=np.isfinite(y[d.weekday >= 5, :, 0][:, q]).sum(),
            )
        )
        for stage, (m, p) in [
            ("observed", raw),
            ("common_weather", std),
            ("common_weather_service", std),
        ]:
            weights = service_weights(r, q, draw[: N + 1], stage == "common_weather_service")
            values = m
            names = NAMES
            if stage == "observed":
                values = np.column_stack([m, env])
                names = NAMES + environment
            for source, x, keys in [(bands, values, names), (profiles, p, list(range(96)))]:
                avg = weights @ x[q]
                limits = np.percentile(avg[1:], [2.5, 97.5], axis=0)
                spread = np.percentile(x[q], [25, 50, 75], axis=0)
                for k, key in enumerate(keys):
                    entry = dict(
                        band=name, stage=stage, mean=avg[0, k], lo95=limits[0, k], hi95=limits[1, k]
                    )
                    if stage != "common_weather_service":
                        entry.update(q25=spread[0, k], median=spread[1, k], q75=spread[2, k])
                    if source is profiles:
                        entry.update(day="weekday" if key < 48 else "weekend", slot=key % 48)
                    else:
                        entry.update(metric=key)
                    source.append(entry)
    write("coverage", counts)
    write("bands", bands)
    write("profiles", profiles)
    return env, environment


def slopes(lat, controls, values, weights):
    """Weighted partial slopes. Re-estimate controls for every trust draw."""
    x = controls
    assert np.linalg.matrix_rank(np.column_stack([lat, x])) == x.shape[1] + 1
    wx = weights[:, :, None] * x
    b = np.linalg.pinv(x.T @ wx, hermitian=True) @ (wx.transpose(0, 2, 1) @ lat[:, None])
    v = lat - (x @ b)[:, :, 0]
    z = (v * weights) @ values / (weights * v**2).sum(1, keepdims=True)
    np.testing.assert_allclose(
        z[0], np.linalg.lstsq(np.column_stack([lat, x]), values, rcond=None)[0][0], atol=1.0e-7
    )
    return z


def gradients(r, d, y, raw, std, alt, env, names, draw):
    allsites = np.ones(len(r), bool)
    floor = r.floor.notna().to_numpy()
    substantial = np.isfinite(y[(d.weekday < 5) & d.month.isin([6, 7, 8]), :, 0]).sum(0) >= 60
    full = np.ones((len(r), 1))
    service = pd.get_dummies(r.group, dtype=float).to_numpy()
    estate = np.column_stack([service, np.log(r.floor / 1000), r.generation == 1, r.generation < 0])
    rows = []
    for stage, q, x, m in [
        ("weather_and_responses", allsites, full, env),
        ("observed", allsites, full, raw[0]),
        ("service", allsites, service, raw[0]),
        ("common_weather", allsites, full, std[0]),
        ("common_weather_service", allsites, service, std[0]),
        ("also_longitude", allsites, np.column_stack([service, r.lon]), std[0]),
        ("cerra_service", allsites, service, alt[0]),
        ("summer_support", substantial, service, std[0]),
        ("area_subset_observed", floor, full, raw[0]),
        ("area_subset_weather_service", floor, service, std[0]),
        ("area_subset_weather_service_estate", floor, estate, std[0]),
    ]:
        v = m[q].copy()
        environment = stage == "weather_and_responses"
        if not environment:
            v[:, 0] = np.log(v[:, 0])
            v[:, 3] = np.log1p(v[:, 3] / 100)
        lat = r.lat.to_numpy()[q]
        b = slopes(lat, x[q], v, draw[:, q])
        for k, key in enumerate(names if environment else NAMES):
            relative = not environment and k in [0, 3]
            z = 100 * np.expm1(b[:, k]) if relative else b[:, k]
            rows.append(
                dict(
                    stage=stage,
                    metric=key,
                    sites=q.sum(),
                    trusts=r.trust[q].nunique(),
                    unit="relative_pct" if relative else "per_degree_in_metric_units",
                    **summary(z),
                    rho_unadjusted=spearmanr(lat, v[:, k]).statistic,
                )
            )
    write("gradients", rows)


def heterogeneity(r, raw, std, draw):
    # Between-group / total sum of squares around the panel-wide curve, over all 48 slots.
    rows = []
    for stage, (_, profile) in [("observed", raw), ("common_weather", std)]:
        for day, p in [("weekday", profile[:, :48]), ("weekend", profile[:, 48:])]:
            for group in ["band", "group", "region", "trust_id"]:
                w = draw / draw.sum(1, keepdims=True)
                ss = w @ (p**2).sum(1) - ((w @ p) ** 2).sum(1)
                resid = np.zeros(len(ss))
                for label in r[group].unique():
                    sel = (r[group] == label).to_numpy()
                    mass = w[:, sel].sum(1)
                    resid += w[:, sel] @ (p[sel] ** 2).sum(1) - ((w[:, sel] @ p[sel]) ** 2).sum(
                        1
                    ) / np.where(mass > 0, mass, 1)
                ratio = 100 * (1 - resid / ss)
                assert np.all((ratio >= 0) & (ratio <= 100))
                rows.append(
                    dict(
                        stage=stage,
                        day=day,
                        group=group,
                        levels=r[group].nunique(),
                        within_pct=100 - ratio[0],
                        **summary(ratio),
                    )
                )
    write("variation", rows)


def compare_bands(r, raw, std, alt, env, names, draw, common):
    """Difference of the same two site means in every draw, allowing shared trusts."""
    band = [(r.band == k).to_numpy() for k in [BANDS[0], BANDS[-1]]]
    rows = []
    for name, m, keys in [
        ("weather_and_responses", env, names),
        ("observed", raw[0], NAMES),
        ("common_weather", std[0], NAMES),
        ("common_service", raw[0], NAMES),
        ("common_weather_service", std[0], NAMES),
        ("cerra_service", alt[0], NAMES),
        *common,
    ]:
        diff = []
        # Omit-trust cells without any site cannot support the service-standardised mean.
        for sel in band:
            poststrat = name.endswith("service")
            keep = np.ones(len(draw), bool)
            if poststrat:
                for g in r.group.unique():
                    keep &= draw[:, sel & (r.group == g).to_numpy()].sum(1) > 0
            assert keep[: N + 1].all()
            x = np.full((len(draw), m.shape[1]), np.nan)
            x[keep] = service_weights(r, sel, draw[keep], poststrat) @ m[sel]
            diff.append(x)
        delta = diff[1] - diff[0]
        for k, key in enumerate(keys):
            ok = np.isfinite(delta[:, k])
            rows.append(
                dict(
                    stage=name,
                    metric=key,
                    south=diff[0][0, k],
                    north=diff[1][0, k],
                    valid_omissions=ok.sum() - N - 1,
                    **summary(delta[ok, k]),
                )
            )
    write("north_minus_south", rows)
    return pd.DataFrame(rows)


def distance_tables(r, d, y, w, cw, raw, std, draw):
    i, j, dist = pairs(r)
    tr = r.trust_id.to_numpy()
    group = r.group.to_numpy()[i]
    bins = np.digitize(dist, [50, 100, 150, 200])
    main, overlap = daily_corr(d, y, w, i, j)
    scores = {**main, "weather_change": main["weather"] - main["calendar"]}
    days = {key: overlap for key in scores}
    scores["cerra_weather"] = daily_corr(d, y, cw, i, j)[0]["weather"]
    days["cerra_weather"] = overlap
    check, n = daily_corr(d, y, w, i, j, exclude_break=True)
    scores.update({"no_holidays_" + k: v for k, v in check.items() if k != "temperature"})
    days.update({"no_holidays_" + k: n for k in check})
    for name, keep in [("year1", d < "2024-06-01"), ("year2", d >= "2024-06-01")]:
        yr, n = daily_corr(d[keep], y[keep], w[keep], i, j)
        scores.update({name + "_" + k: v for k, v in yr.items() if k != "temperature"})
        days.update({name + "_" + k: n for k in yr})
    # Temperature is a gridded field. Its spatial dependence partly reflects shared cells.
    x = pd.read_parquet(INTERIM / "weather_daily.parquet", columns=["site_code", "date", "t_mean"])
    temp = (
        x.pivot(index="date", columns="site_code", values="t_mean").loc[d, r.index].to_numpy(float)
    )
    wk = d.weekday < 5
    cal = calendar(d[wk])
    t = temp[wk] - cal @ np.linalg.lstsq(cal, temp[wk], rcond=None)[0]
    scores["air_temperature"] = np.corrcoef(t.T)[i, j]
    days["air_temperature"] = np.full(len(i), wk.sum())
    for stage, (_, profile) in [("observed", raw), ("common_weather", std)]:
        for day, p in [("weekday", profile[:, :48]), ("weekend", profile[:, 48:])]:
            scores[stage + "_" + day + "_rms"] = np.sqrt(np.mean((p[i] - p[j]) ** 2, axis=1))
    # Trust product weights, aggregating the pairs without treating them as independent.
    weights = draw[:, i] * draw[:, j]
    out, contrasts = [], []
    for adjust in [False, True]:
        locations = []
        for k, label in enumerate(DISTANCES):
            sel = bins == k
            a = weights[:, sel].copy()
            if adjust:
                if k not in [0, 4]:
                    continue
                for g in np.unique(group):
                    match = group[sel] == g
                    mass = a[:, match].sum(1)
                    assert (mass[: N + 1] > 0).all()
                    a[:, match] *= (np.mean(group == g) / np.where(mass > 0, mass, np.nan))[:, None]
            else:
                a /= a.sum(1, keepdims=True)
            np.testing.assert_allclose(a[: N + 1].sum(1), 1)
            ids = np.unique(np.r_[i[sel], j[sel]])
            tp = np.unique(np.sort(np.stack([tr[i[sel]], tr[j[sel]]], axis=1)), axis=0)
            z = a @ np.column_stack(list(scores.values()))[sel]
            locations.append(z)
            for key, v in zip(scores, z.T, strict=True):
                ok = np.isfinite(v)
                out.append(
                    dict(
                        km=label,
                        metric=key,
                        common_service=adjust,
                        pairs=sel.sum(),
                        sites=len(ids),
                        trusts=len(np.unique(tr[ids])),
                        trust_pairs=len(tp),
                        min_days=days[key][sel].min() if key in days else None,
                        max_days=days[key][sel].max() if key in days else None,
                        valid_omissions=ok.sum() - N - 1,
                        **summary(v[ok]),
                    )
                )
        for key, v in zip(scores, (locations[0] - locations[-1]).T, strict=True):
            ok = np.isfinite(v)
            contrasts.append(
                dict(
                    metric=key,
                    common_service=adjust,
                    valid_omissions=ok.sum() - N - 1,
                    **summary(v[ok]),
                )
            )
    write("distance", out)
    write("near_minus_far", contrasts)


def geography_checks(r, d, y, observed, standardised):
    """Check support on the same calendar days and in broad NHS regions."""
    wk = d.weekday < 5
    same = wk & np.isfinite(y[:, :, 0]).all(1)
    assert same.sum() == 60
    common = []
    for z, label in [(observed, "observed"), (standardised, "weather_service")]:
        level = 2 * z[same, :, :48].mean(axis=(0, 2))
        peak = 100 * z[same, :, 48].mean(axis=0)
        common.append(
            ("matched_dates_" + label, np.column_stack([level, peak]), [NAMES[0], NAMES[4]])
        )
    west = r.region.str.startswith("NORTH WEST")
    south = r.region.str.startswith(("LONDON", "SOUTH EAST", "SOUTH WEST"))
    assert west.sum() == 10 and south.sum() == 14
    rows = []
    for name, q in [
        ("North West", west),
        ("Midlands", r.region.str.startswith("MIDLANDS")),
        ("East of England", r.region.str.startswith("EAST OF ENGLAND")),
        ("London and South East and South West", south),
    ]:
        for stage, z in [("observed", observed), ("common_weather", standardised)]:
            m, _ = metrics(d, z)
            rows.append(
                dict(
                    region=name,
                    stage=stage,
                    sites=q.sum(),
                    trusts=r.trust[q].nunique(),
                    acute=r.acute[q].sum(),
                    other_inpatient=r.group[q].eq("other_inpatient").sum(),
                    other_clinical=r.group[q].eq("other_clinical").sum(),
                    mean_temperature_c=r.t_mean[q].mean(),
                    **dict(zip(NAMES, m[q].mean(0), strict=True)),
                )
            )
    write("regions", rows)
    return common


def seasonal(r, d, observed, standardised, draw):
    """Optional figure series with fixed membership across all twelve calendar months."""
    wk = d.weekday < 5
    counts = np.stack(
        [np.isfinite(observed[wk & (d.month == m), :, 0]).sum(0) for m in range(1, 13)]
    )
    balanced = counts.min(0) >= 10
    weather = pd.read_parquet(
        INTERIM / "weather_daily.parquet", columns=["site_code", "date", "t_mean"]
    )
    temp = (
        weather.pivot(index="date", columns="site_code", values="t_mean")
        .loc[d, r.index]
        .to_numpy(float)
    )
    rows = []
    for band in BANDS:
        q = balanced & (r.band == band).to_numpy()
        a = service_weights(r, q, draw[: N + 1], False)
        for key, z in [
            ("temperature_c", temp),
            ("weekday_pct", observed[:, :, :48].mean(2)),
            ("common_weather_pct", standardised[:, :, :48].mean(2)),
        ]:
            value = z[:, q]
            if key != "temperature_c":
                value = 100 * value / np.nanmean(value[wk], axis=0)
            for m in range(1, 13):
                sel = wk & (d.month == m)
                site = np.nanmean(value[sel], axis=0)
                assert np.isfinite(site).all()
                avg = a @ site
                q25, median, q75 = np.percentile(site, [25, 50, 75])
                lo, hi = np.percentile(avg[1:], [2.5, 97.5])
                rows.append(
                    dict(
                        band=band,
                        sites=q.sum(),
                        trusts=r.trust[q].nunique(),
                        month=m,
                        metric=key,
                        mean=avg[0],
                        lo95=lo,
                        hi95=hi,
                        q25=q25,
                        median=median,
                        q75=q75,
                    )
                )
    write("monthly", rows)


def supplementary(df):
    records = df.loc[
        df.metric.isin(
            NAMES
            + ["t_mean", "wind_mean", "precip_mm", "solar_kwh_m2", "rh_mean", "hdd_15_5", "cdd_18"]
        )
    ].copy()
    records = records.rename(
        columns={
            "estimate": "north_minus_south",
            "south": "southern_mean",
            "north": "northern_mean",
        }
    )
    records["stage"] = records.stage.replace({"weather_and_responses": "observed"})
    records["unit"] = records.metric.map(
        {
            "t_mean": "deg C",
            "wind_mean": "m/s",
            "precip_mm": "mm/day",
            "solar_kwh_m2": "kWh/m2/day",
            "hdd_15_5": "degree days per day",
            "cdd_18": "degree days per day",
            "weekday_kw": "kW",
        }
    ).fillna("percent (differences in percentage points)")
    np.testing.assert_allclose(
        records.northern_mean - records.southern_mean, records.north_minus_south
    )
    assert not records.duplicated(["metric", "stage"]).any()
    records.to_csv(DEST / "revision/supplementary_data_4.csv", index=False, float_format="%.8g")


def main():
    r, d, y, w = panel()
    cw = cerra(d, r, w)
    draw = draws(r)
    observed, standardised = standardise(d, y, w)
    raw, std = [metrics(d, z) for z in [observed, standardised]]
    alt = metrics(d, standardise(d, y, cw)[1])
    env, names = band_tables(r, d, y, w, raw, std, draw)
    common = geography_checks(r, d, y, observed, standardised)
    results = compare_bands(r, raw, std, alt, env, names, draw, common)
    gradients(r, d, y, raw, std, alt, env, names, draw)
    heterogeneity(r, raw, std, draw)
    seasonal(r, d, observed, standardised, draw)
    distance_tables(r, d, y, w, cw, raw, std, draw)
    supplementary(results)
    print("Geography: 77 sites, 18 trusts, 37,097 complete weekdays and 14,617 weekend site-days.")


if __name__ == "__main__":
    main()
