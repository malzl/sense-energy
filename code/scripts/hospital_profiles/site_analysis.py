"""Group sites on pre-test information, then describe their use, predictions and errors."""

import numpy as np
import pandas as pd
from cohort import DATA, OUT, PANEL, cohort
from common import LEVELS, load_cases
from lag_forecast import native, score_shift
from threadpoolctl import threadpool_limits

DEST = OUT / "sites"
MODELS = [
    "weekly_persistence",
    "weekly_analogue",
    "climatology",
    "sarima",
    "lear",
    "kde_holiday",
    "chronos2_c8192_none",
    "lgb_long",
    "large_c32768_none",
    "large_c32768_flag",
]
TEMP = "large_c32768_temp"
NATIVE = "large_c32768_temp_103"
PARTITIONS = [
    "service",
    "area",
    "chp",
    "rain_climate",
    "humidity",
    "temperature",
    "wind",
    "sunlight",
    "cluster",
    "forecast_width",
    "difficulty",
]
SIGNS = [
    "crps",
    "mae",
    "bias",
    "coverage",
    "width",
    "crps_kwh",
    "mae_kw",
    "actual_kw",
    "predicted_kw",
]
FAMILIES = ["Acute", "Other inpatient", "Other clinical"]


def weather(r, d):
    fields = ["precip_mm", "snow_mm_we", "rh_mean", "t_mean", "solar_kwh_m2", "wind_mean"]
    v = pd.read_parquet(
        DATA / "interim/weather_daily.parquet", columns=["site_code", "date", *fields]
    )
    v = v[v.site_code.isin(r.site)].set_index(["date", "site_code"])
    v = v.reindex(pd.MultiIndex.from_product([d, r.site]))
    assert np.isfinite(v.to_numpy()).all()
    z = {k: v[k].to_numpy(dtype=float).reshape(len(d), len(r)) for k in fields}
    z["rain"] = (z["precip_mm"] - z["snow_mm_we"]).clip(min=0)
    return z


def strata():
    d, r, y, h, cc = cohort()
    v = r[["j", "trust", "scale_kwh"]].copy()
    v["trust"] = v.trust.str.strip()
    v["service"] = np.select([r.acute, r.inpatient], FAMILIES[:2], default=FAMILIES[2])
    e = pd.read_parquet(DATA / "interim/eric_2023_24_site.parquet")
    e = e[e.site_code.isin(r.site)].set_index("site_code", verify_integrity=True).reindex(r.site)
    v["floor_m2"] = e.gia_m2.where(e.gia_m2 > 0).to_numpy()
    v["chp"] = np.select(
        [e.chp_units.gt(0), e.chp_units.eq(0)],
        ["Reported units", "Reported zero"],
        default="Unknown",
    )
    assert v.floor_m2.count() == 62 and v.chp.eq("Unknown").sum() == 20
    # Two full years ending before the first held-out issue (16:30 on 31 May).
    hist = (d >= "2023-05-31") & (d < "2025-05-31")
    assert hist.sum() == 731
    w = weather(r, d)
    for name, key in [
        ("temperature_c", "t_mean"),
        ("humidity_pct", "rh_mean"),
        ("wind_ms", "wind_mean"),
        ("solar_kwh_m2", "solar_kwh_m2"),
    ]:
        v[name] = w[key][hist].mean(0)
    v["rain_mm_y"] = w["rain"][hist].sum(0) / 2
    v["wet_days_y"] = (w["rain"][hist] >= 10).sum(0) / 2
    v["snow_days_y"] = (w["snow_mm_we"][hist] >= 1).sum(0) / 2
    complete = np.isfinite(y).all(1) & ~cc[:, None]
    total = np.where(complete, y.sum(1), np.nan)
    daily = np.where(complete, y[:, 16:36, :].mean(1), np.nan)
    wd = hist & ~h & (d.weekday < 5)
    v["import_kw"] = 2 * np.nanmean(y[hist & ~cc], axis=(0, 1))
    v["weekend_drop_pct"] = 100 * (
        1 - np.nanmean(daily[hist & (d.weekday >= 5)], 0) / np.nanmean(daily[wd], 0)
    )
    v["weekday_cv"] = 100 * np.nanstd(total[wd], 0) / np.nanmean(total[wd], 0)
    v["coverage_pct"] = 100 * complete[hist & ~cc].mean(0)
    mx = y.max(1)
    v["load_factor"] = 100 * np.nanmean(total[wd] / (48 * mx[wd]), 0)
    for name, field in [
        ("area", "floor_m2"),
        ("rain_climate", "rain_mm_y"),
        ("humidity", "humidity_pct"),
        ("temperature", "temperature_c"),
        ("wind", "wind_ms"),
        ("sunlight", "solar_kwh_m2"),
    ]:
        # Keep identical values together at tertile boundaries.
        x = v[field]
        a, b = x.quantile([1 / 3, 2 / 3])
        v[name] = np.select(
            [x <= a, x <= b, x > b], ["Lower", "Middle", "Upper"], default="Missing"
        )
    return d, r, y, h, cc, v, w


def attach_groups(v):
    from site_clusters import load_clusters
    from site_difficulty import load_difficulty

    for data, col in [(load_clusters(), "cluster"), (load_difficulty(), "difficulty")]:
        assert len(data) == 77 and data.j.tolist() == list(range(77)) and data[col].notna().all()
        v[col] = data[col].astype(str).to_numpy()
    # Group on prior forecasts alone. Use all 48 predicted intervals per eligible
    # date, even if some or all of the subsequent meter readings were missing.
    c = pd.read_parquet(PANEL / "inputs/confirm.parquet")
    assert c.eligible.all() and c.lead.eq(1).all()
    select = c.day.between("2024-06-01", "2025-05-30") & ~c.clock_change
    q = np.load(PANEL / "forecasts/confirm_d01/large_c32768_flag.npy", mmap_mode="r")
    assert q.shape == (len(c), 48, len(LEVELS)) and LEVELS[1] == 0.1 and LEVELS[-2] == 0.9
    widths = (q[select, :, -2] - q[select, :, 1]).mean(axis=1, dtype=float)
    assert np.isfinite(widths).all() and (widths >= 0).all()
    mean = pd.Series(widths, index=c.j[select]).groupby(level=0).mean()
    v["earlier_width"] = 100 * mean / v.scale_kwh
    v["forecast_width"] = pd.qcut(
        v.earlier_width, 3, labels=["Narrower", "Intermediate", "Wider"]
    ).astype(str)
    return v


def cases(lead):
    f = load_cases(lead)
    alltest = f[f.split.eq("test") & f.eligible].reset_index(drop=True)
    return alltest, alltest[(alltest.observed > 0) & ~alltest.clock_change].copy()


def per_case(lead, d, r, y, w):
    full, c = cases(lead)
    ids = c.j.to_numpy()
    day = d.get_indexer(c.day)
    obs = y[day, :, ids]
    valid = np.isfinite(obs)
    scale = r.scale_kwh.to_numpy()[ids]
    n = valid.sum(1)
    np.testing.assert_array_equal(n, c.observed.to_numpy())
    base = c[["j", "day", "holiday", "weekday"]].reset_index(drop=True)
    base["n"] = n
    base["actual_kw"] = 2 * np.nansum(obs, 1) / n
    base["rain"] = w["rain"][day, ids]
    base["yesterday"] = w["rain"][day - 1, ids]
    base["rh"] = w["rh_mean"][day, ids]
    base["t"] = w["t_mean"][day, ids]
    results = {}
    for model in MODELS + ([TEMP, "lgb_long_temp", NATIVE] if lead == 1 else []):
        if model == NATIVE:
            q, levels = native(full, c)
        else:
            path = PANEL / f"forecasts/d{lead:02d}/{model}.npy"
            if not path.exists():
                continue
            q = np.load(path, mmap_mode="r")[c.index].astype(float)
            levels = LEVELS
        loc, mid, hi = np.searchsorted(levels, [0.1, 0.5, 0.9])
        np.testing.assert_allclose(levels[[loc, mid, hi]], [0.1, 0.5, 0.9])
        assert np.isfinite(q).all() and (np.diff(q, axis=2) >= 0).all()
        pred = q[:, :, mid]
        err = pred - obs
        z = base.copy()
        crps = score_shift(obs, q, levels, np.zeros_like(obs), np.ones_like(obs))
        z["crps_kwh"] = crps.sum(1) / n
        z["crps"] = 100 * z.crps_kwh / scale
        z["predicted_kw"] = 2 * np.sum(pred * valid, 1) / n
        z["mae_kw"] = 2 * np.nansum(abs(err), 1) / n
        z["mae"] = 50 * z.mae_kw / scale
        z["bias"] = 100 * np.nansum(err, 1) / scale / n
        z["coverage"] = 100 * ((obs >= q[:, :, loc]) & (obs <= q[:, :, hi])).sum(1) / n
        z["width"] = 100 * ((q[:, :, hi] - q[:, :, loc]) * valid).sum(1) / scale / n
        z["peak_error_kw"] = np.where(n == 48, 2 * (pred.max(1) - obs.max(1)), np.nan)
        results[model] = z
    return results


def average(z):
    den = z.groupby("j").n.sum()
    out = z[SIGNS].mul(z.n, axis=0).groupby(z.j).sum().div(den, axis=0)
    out["slots"] = den
    out["days"] = z.groupby("j").size()
    out["peak_bias_kw"] = z.groupby("j").peak_error_kw.mean()
    return out


def subsets(v):
    yield "all", "All", v
    for name in PARTITIONS:
        for label, group in v.groupby(name, observed=True):
            yield name, label, group


def overview(v):
    context = []
    columns = [
        "floor_m2",
        "import_kw",
        "rain_mm_y",
        "wet_days_y",
        "snow_days_y",
        "temperature_c",
        "humidity_pct",
        "wind_ms",
        "solar_kwh_m2",
        "weekend_drop_pct",
        "weekday_cv",
        "load_factor",
        "coverage_pct",
        "earlier_width",
    ]
    for axis, label, s in subsets(v):
        context.append(
            dict(
                dimension=axis,
                category=label,
                sites=len(s),
                trusts=s.trust.nunique(),
                acute=s.service.eq("Acute").sum(),
                other_inpatient=s.service.eq("Other inpatient").sum(),
                other_clinical=s.service.eq("Other clinical").sum(),
                chp_units=s.chp.eq("Reported units").sum(),
                chp_unknown=s.chp.eq("Unknown").sum(),
                area_known=s.floor_m2.count(),
                **{
                    f"{k}_{j}": getattr(s[k], j)() if s[k].notna().any() else np.nan
                    for k in columns
                    for j in ["min", "median", "max"]
                },
            )
        )
    pd.DataFrame(context).to_csv(DEST / "attributes.csv", index=False, float_format="%.8g")


def grouped(v, scores, lead, period="all"):
    rows = []
    for axis, label, s in subsets(v):
        for model, x in scores.items():
            f = x.loc[x.index.intersection(s.index)]
            if not len(f):
                continue
            rows.append(
                dict(
                    dimension=axis,
                    category=label,
                    model=model,
                    lead=lead,
                    period=period,
                    sites=len(f),
                    trusts=v.trust.loc[f.index].nunique(),
                    days=f.days.sum(),
                    slots=f.slots.sum(),
                    **{k: f[k].mean() for k in [*SIGNS, "peak_bias_kw"]},
                    median_crps=f.crps.median(),
                    p25=f.crps.quantile(0.25),
                    p75=f.crps.quantile(0.75),
                )
            )
    return rows


def robust(v, scores):
    rows = []
    for model, z in scores.items():
        a = v.join(z)
        a["log2floor"] = np.log2(a.floor_m2)
        a["rain_100mm"] = a.rain_mm_y / 100
        for key in [
            "log2floor",
            "rain_100mm",
            "humidity_pct",
            "weekend_drop_pct",
            "weekday_cv",
            "import_kw",
            "earlier_width",
        ]:
            for outcome in ["crps", "crps_kwh", "mae", "coverage", "bias"]:
                sub = a.dropna(subset=[key, outcome])
                x = sub[key].to_numpy()
                y = sub[outcome].to_numpy()
                rho = sub[key].corr(sub[outcome], method="spearman")
                for adj, controls in [
                    ("unadjusted", []),
                    ("service and CHP", ["service", "chp"]),
                    ("service, CHP and trust", ["service", "chp", "trust"]),
                ]:
                    design = np.ones((len(sub), 1))
                    if controls:
                        design = np.column_stack(
                            [design, pd.get_dummies(sub[controls], drop_first=True, dtype=float)]
                        )

                    def fit(rows, x=x, y=y, design=design):
                        features = design[rows]
                        data = np.column_stack([x[rows], y[rows]])
                        residual = data - features @ np.linalg.lstsq(features, data, rcond=1e-10)[0]
                        rx, ry = residual.T
                        if rx @ rx < 1e-8:
                            return np.nan
                        return rx @ ry / (rx @ rx)

                    est = fit(slice(None))
                    loo = [fit(sub.trust.ne(t).to_numpy()) for t in sub.trust.unique()]
                    rows.append(
                        dict(
                            model=model,
                            predictor=key,
                            outcome=outcome,
                            adjustment=adj,
                            sites=len(sub),
                            trusts=sub.trust.nunique(),
                            unique_x=len(np.unique(x)),
                            rho_unadjusted=rho,
                            coefficient=est,
                            omit_trust_min=np.nanmin(loo),
                            omit_trust_max=np.nanmax(loo),
                        )
                    )
    pd.DataFrame(rows).to_csv(DEST / "gradients.csv", index=False, float_format="%.8g")


def weather_comparison(v, z):
    # Matched within-site contrast over nonholiday complete days in the same year/month and weekday.
    keep = z[(z.n == 48) & ~z.holiday].copy()
    keep["yearmonth"] = keep.day.dt.to_period("M")
    keep["actual_pct"] = 50 * keep.actual_kw / v.scale_kwh.to_numpy()[keep.j]
    keep["prediction_pct"] = 50 * keep.predicted_kw / v.scale_kwh.to_numpy()[keep.j]
    outcomes = ["actual_pct", "prediction_pct", "crps", "bias", "mae", "coverage", "width"]
    rows = []
    for key, exposure in [
        ("rain", keep.rain >= 10),
        ("previous_rain", keep.yesterday >= 10),
        ("humidity", keep.rh >= 90),
        ("temperature_high", keep.t >= 18),
    ]:
        by = ["j", "yearmonth", "weekday"]
        g = keep.assign(exposed=exposure).groupby(by + ["exposed"], observed=True)
        wide = g[outcomes].mean().unstack()
        change = (wide.xs(True, axis=1, level=1) - wide.xs(False, axis=1, level=1)).dropna()
        count = g.size().unstack().reindex(change.index)
        paired = (
            change.mul(count[True], axis=0)
            .groupby("j")
            .sum()
            .div(count[True].groupby("j").sum(), axis=0)
        )
        for axis, label, s in subsets(v):
            matched = paired.index.intersection(s.index)
            t = paired.loc[matched]
            if len(t) < 3:
                continue
            trust = v.trust.loc[matched]
            trimmed = [t[trust != k].crps.mean() for k in trust.unique()]
            rows.append(
                dict(
                    dimension=axis,
                    category=label,
                    event=key,
                    sites=len(t),
                    trusts=trust.nunique(),
                    exposed_days=count[True].groupby("j").sum().loc[matched].sum(),
                    control_days=count[False].groupby("j").sum().loc[matched].sum(),
                    **t.mean().to_dict(),
                    median_crps=t.crps.median(),
                    median_actual_pct=t.actual_pct.median(),
                    median_prediction_pct=t.prediction_pct.median(),
                    median_bias=t.bias.median(),
                    sites_worse=(t.crps > 0).sum(),
                    omit_trust_min=min(trimmed),
                    omit_trust_max=max(trimmed),
                )
            )
    pd.DataFrame(rows).to_csv(DEST / "matched_weather.csv", index=False, float_format="%.8g")


def contrasts(v, results):
    out = []
    base = results[TEMP]
    segments = {
        "all": np.ones(len(base), bool),
        "bank holiday": base.holiday,
        "weekend": base.weekday.ge(5),
        "weekday": base.weekday.lt(5) & ~base.holiday,
        "heavy rain": base.rain.ge(10),
        "after heavy rain": base.yesterday.ge(10),
    }
    for lhs, rhs in [
        (TEMP, "large_c32768_flag"),
        ("large_c32768_flag", "large_c32768_none"),
        ("lgb_long_temp", "lgb_long"),
        (TEMP, "lgb_long_temp"),
    ]:
        for segment, take in segments.items():
            a, b = [average(results[arm][take]) for arm in [lhs, rhs]]
            diff = a.crps - b.crps
            for axis, label, s in subsets(v):
                idx = diff.index.intersection(s.index)
                if len(idx) < 3:
                    continue
                change = diff.loc[idx]
                trust = s.trust.loc[idx]
                drop = [change[trust != t].mean() for t in trust.unique()]
                out.append(
                    dict(
                        dimension=axis,
                        category=label,
                        subset=segment,
                        model=lhs,
                        reference=rhs,
                        sites=len(idx),
                        trusts=trust.nunique(),
                        slots=a.slots.loc[idx].sum(),
                        crps=a.crps.loc[idx].mean(),
                        reference_crps=b.crps.loc[idx].mean(),
                        delta=change.mean(),
                        median_delta=change.median(),
                        sites_improved=change.lt(0).sum(),
                        omit_trust_min=min(drop),
                        omit_trust_max=max(drop),
                    )
                )
    pd.DataFrame(out).to_csv(DEST / "gains.csv", index=False, float_format="%.8g")


def export(v, scores):
    # Unlabelled points for internal plotting. No roster index, postcode or trust.
    f = v[
        [
            "service",
            "floor_m2",
            "chp",
            "area",
            "rain_climate",
            "cluster",
            "forecast_width",
            "earlier_width",
            "difficulty",
        ]
    ].copy()
    for col in ["crps", "crps_kwh", "mae", "mae_kw", "coverage", "width", "bias"]:
        f[col] = scores[NATIVE][col]
    f["temperature_gain"] = scores["large_c32768_flag"].crps - scores[TEMP].crps
    f["weekend_drop_pct"] = v.weekend_drop_pct
    f["rain_mm_y"] = v.rain_mm_y.round(0)
    f.sample(frac=1, random_state=413).to_csv(
        DEST / "internal_points.csv", index=False, float_format="%.7g"
    )
    cross = []
    dimensions = ["area", "service", "rain_climate", "cluster", "forecast_width", "difficulty"]
    for name in dimensions:
        for other in ["chp", *dimensions]:
            if name == other:
                continue
            for (g1, g2), sub in f.groupby([name, other]):
                cross.append(
                    dict(
                        first=name,
                        first_group=g1,
                        second=other,
                        second_group=g2,
                        sites=len(sub),
                        crps=sub.crps.mean() if len(sub) >= 5 else np.nan,
                        median_crps=sub.crps.median() if len(sub) >= 5 else np.nan,
                        mae=sub.mae.mean() if len(sub) >= 5 else np.nan,
                    )
                )
    pd.DataFrame(cross).to_csv(DEST / "cross.csv", index=False, float_format="%.8g")


def run():
    DEST.mkdir(parents=True, exist_ok=True)
    d, r, y, h, cc, v, w = strata()
    v = attach_groups(v)
    overview(v)
    benchmark = []
    days = []
    for lead in [1, 2, 7]:
        data = per_case(lead, d, r, y, w)
        scores = {model: average(z) for model, z in data.items()}
        assert all(len(a) == 77 for a in scores.values())
        benchmark.extend(grouped(v, scores, lead))
        if lead == 1:
            np.testing.assert_allclose(scores[NATIVE].crps.mean(), 7.92726817, atol=1e-6)
            export(v, scores)
            weather_comparison(v, data[NATIVE])
            contrasts(v, data)
            for k, name in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]):
                day = {
                    m: average(data[m].loc[(data[m].weekday == k) & ~data[m].holiday])
                    for m in [NATIVE, "lgb_long_temp", "weekly_analogue"]
                }
                days.extend(grouped(v, day, lead, name))
            days.extend(
                grouped(
                    v,
                    {
                        m: average(data[m].loc[data[m].holiday])
                        for m in [NATIVE, "lgb_long_temp", "weekly_analogue"]
                    },
                    lead,
                    "Bank holiday",
                )
            )
            robust(
                v,
                {
                    m: scores[m]
                    for m in [NATIVE, "large_c32768_flag", "lgb_long_temp", "weekly_analogue"]
                },
            )
    bench = pd.DataFrame(benchmark)
    ref = pd.read_csv(PANEL / "scores/scores.csv")
    match = bench[bench.dimension == "all"].merge(ref, on=["lead", "model"])
    np.testing.assert_allclose(match.crps_x, match.crps_y, rtol=1e-6)
    print("Reproduced aggregate CRPS for", len(match), "archived models and leads")
    bench.to_csv(DEST / "scores.csv", index=False, float_format="%.9g")
    pd.DataFrame(days).to_csv(DEST / "weekday.csv", index=False, float_format="%.9g")
    print(
        bench.query("model==@NATIVE")[
            ["dimension", "category", "sites", "crps", "median_crps", "mae", "coverage", "mae_kw"]
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
