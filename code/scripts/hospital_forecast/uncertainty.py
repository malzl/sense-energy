"""Common-support marginal CRPS, interval reliability and signed-error diagnostics."""

import sys

import numpy as np
import pandas as pd
from design import DATES, load, positions
from hierarchy_errors import summarize
from spatial import LEVELS, geography

from sense_energy.analysis.special_days import special_calendar
from sense_energy.config import DATA_DIR
from sense_energy.data.strikes import strike_days

SPATIAL = [
    "gnn_self",
    "gnn_geo",
    "gnn_correlation",
    "gnn_shuffled",
    "weekly_analog",
    "lgb_quantile",
    "bayes_temporal",
    "bayes_spatial",
    "diffusion_self",
    "diffusion_geo",
    "diffusion_correlation",
    "diffusion_shuffled",
    "resp_calendar_weather",
    "resp_availability",
    "resp_national",
    "resp_regional",
    "resp_wave",
]
PAIRS = [
    ("gnn_geo", "gnn_self"),
    ("gnn_correlation", "gnn_self"),
    ("gnn_shuffled", "gnn_self"),
    ("gnn_geo", "gnn_shuffled"),
    ("gnn_correlation", "gnn_shuffled"),
    ("lgb_quantile", "chronos2_load"),
    ("weekly_analog", "chronos2_load"),
    ("bayes_spatial", "bayes_temporal"),
    ("diffusion_geo", "diffusion_self"),
    ("diffusion_correlation", "diffusion_self"),
    ("diffusion_shuffled", "diffusion_self"),
    ("diffusion_geo", "diffusion_shuffled"),
    ("diffusion_correlation", "diffusion_shuffled"),
    ("resp_wave", "resp_regional"),
    ("resp_wave", "resp_calendar_weather"),
    ("resp_regional", "resp_national"),
    ("resp_regional", "resp_availability"),
    ("resp_national", "resp_availability"),
    ("resp_national", "resp_calendar_weather"),
    ("resp_regional", "resp_calendar_weather"),
    ("chronos2_load", "ema"),
    ("chronos2_load", "lgb_weather"),
    ("chronos2_load", "sarima"),
    ("t0gamma_load", "chronos2_load"),
    ("timestral_load", "chronos2_load"),
    ("tiny_weather", "chronos2_load"),
    ("diffusion_correlation", "chronos2_load"),
]


def crps(y, q, levels=LEVELS):
    """Exact CRPS of the specified piecewise-linear quantile function with constant tails."""
    if np.any(np.diff(q, axis=1) < -1e-6):
        raise ValueError("Crossed quantiles")
    total = y.astype(float) / 2
    for i, (lo, hi) in enumerate(zip(np.r_[0, levels], np.r_[levels, 1], strict=True)):
        start = q[:, max(0, i - 1)].astype(float)
        end = q[:, min(i, q.shape[1] - 1)].astype(float)
        width = hi - lo
        rise = end - start
        positive = np.where(
            start >= y,
            (start + end) / 2 - y,
            np.where(end <= y, 0, (end - y) ** 2 / (2 * np.where(rise > 0, rise, 1))),
        )
        total += width * (positive - start * (lo + width / 2) - rise * (lo / 2 + width / 3))
    return np.maximum(2 * total, 0)


def input_rows(study):
    out, k, a = load(study)
    test = k[k.split.eq("test")].reset_index(drop=True)
    t, valid = positions(test)
    raw = a["y"][t, test.j.to_numpy()[:, None]]
    valid &= np.isfinite(raw)
    f = pd.read_parquet(out / "forecasts.parquet")
    models = list(f.columns[8:])
    np.testing.assert_array_equal(raw[valid], f.actual)
    np.testing.assert_array_equal(
        np.broadcast_to(test.site.to_numpy()[:, None], t.shape)[valid], f.site
    )
    assert np.array_equal(
        a["utc"][t[valid]], f.target_utc.to_numpy(dtype="datetime64[ns]").astype("int64")
    )
    for m in SPATIAL:
        pred = np.load(out / (m + ".npy"))
        if pred.shape != raw.shape or not np.isfinite(pred).all():
            raise ValueError(m)
        f[m] = pred[valid]
    models += SPATIAL
    meta = pd.read_csv(out / "roster.csv").set_index("site")
    dates = (
        pd.to_datetime(a["utc"], unit="ns", utc=True)
        .tz_convert("Europe/London")
        .tz_localize(None)
        .normalize()
    )
    trained = (dates >= DATES[study][0]) & (dates <= DATES[study][1])
    site_scale = pd.Series(np.nanmean(a["y"][trained], axis=0), index=meta.index)
    f["scale"] = f.site.map(site_scale)
    assert (f.scale > 0).all()
    f["j"] = f.site.map(pd.Series(np.arange(len(meta)), index=meta.index))
    f["band"] = np.digitize(f.lead_hours, [12, 18, 24, 30])
    f["plant"] = f.site.map(meta.plant)
    f["inpatient"] = f.site.map(meta.inpatient)
    f = f.merge(
        test[["site", "day", "holiday", "heatwave", "cold_spell", "log_visits"]],
        on=["site", "day"],
        validate="many_to_one",
        sort=False,
    )
    wx = pd.read_parquet(DATA_DIR / "interim/weather_daily.parquet").rename(
        columns={"site_code": "site", "date": "day"}
    )
    wxtrain = wx[wx.day.between(*DATES[study][:2])]
    for c in ["wind_max", "precip_mm", "solar_kwh_m2", "t_mean", "t_max"]:
        if c in ["t_mean", "t_max"]:
            continue
        thresholds = wxtrain.groupby("site")[c].quantile(0.1 if c == "solar_kwh_m2" else 0.9)
        cutoff = wx.site.map(thresholds)
        wx[c + "_extreme"] = wx[c] < cutoff if c == "solar_kwh_m2" else wx[c] > cutoff
    f = f.merge(
        wx[
            [
                "site",
                "day",
                "t_mean",
                "t_max",
                "wind_max_extreme",
                "precip_mm_extreme",
                "solar_kwh_m2_extreme",
            ]
        ],
        on=["day", "site"],
        how="left",
        validate="many_to_one",
        sort=False,
    )
    special = special_calendar(str(f.day.min().date()), str(f.day.max().date())).set_index("day")
    f["special"] = f.day.map(special.kind)
    f["strike"] = f.day.isin(strike_days().date)
    for name, file, column in [
        ("price", "prices_elexon_mid", "price_gbp_mwh"),
        ("system_load", "national_demand_halfhourly", "nd"),
    ]:
        d = pd.read_parquet(DATA_DIR / ("interim/" + file + ".parquet"))
        if name == "price":
            d = d[d.provider.eq("APXMIDP")]
        d = d.set_index("datetime")[column].sort_index()
        assert d.index.is_unique
        fit = d[
            (d.index >= pd.Timestamp(DATES[study][0], tz="Europe/London"))
            & (d.index < pd.Timestamp(DATES[study][1], tz="Europe/London") + pd.Timedelta(days=1))
        ]
        observed = f.target_utc.map(d)
        f["high_" + name] = observed > fit.quantile(0.9)
        if name == "price":
            f["negative_price"] = observed < 0
    f["high_visits"] = f.log_visits.gt(
        f.site.map(k[k.split.eq("train")].groupby("site").log_visits.quantile(0.9))
    )
    f["high_load"] = f.actual.gt(
        f.site.map(pd.Series(np.nanquantile(a["y"][trained], 0.9, axis=0), index=meta.index))
    )
    if (out / "surveillance_issues.parquet").exists():
        s = pd.read_parquet(out / "surveillance_issues.parquet")
        f = f.merge(
            s[s.split.eq("test")][["site", "day", "regional_flu", "national_flu"]],
            on=["site", "day"],
            validate="many_to_one",
            sort=False,
        )
        seasonal = s[s.split.eq("train")].drop_duplicates(["site", "day"])
        f["high_flu"] = f.regional_flu.gt(
            f.site.map(seasonal.groupby("site").regional_flu.quantile(0.9))
        )
    return out, models, f, valid


def groups(f, study):
    s = f.scheduled.to_numpy()
    groups = {"scheduled": s}
    for b, label in enumerate(["7–<12h", "12–<18h", "18–<24h", "24–<30h", "30h+"]):
        groups[label] = s & f.band.eq(b)
    for label, months in {
        "winter": [12, 1, 2],
        "spring": [3, 4, 5],
        "summer": [6, 7, 8],
        "autumn": [9, 10, 11],
    }.items():
        groups[label] = s & f.day.dt.month.isin(months)
    groups["weekend"] = s & (f.day.dt.dayofweek >= 5)
    groups["weekday"] = s & (f.day.dt.dayofweek < 5)
    for label, flag in [
        ("strong wind", "wind_max_extreme"),
        ("heavy rainfall", "precip_mm_extreme"),
        ("low solar", "solar_kwh_m2_extreme"),
        ("high wholesale price", "high_price"),
        ("negative wholesale price", "negative_price"),
        ("high national demand", "high_system_load"),
        ("high site import", "high_load"),
        ("high regional flu positivity", "high_flu"),
    ]:
        groups[label] = s & f[flag].fillna(False)
    groups["regional flu available"] = s & f.regional_flu.notna()
    groups["national flu available"] = s & f.national_flu.notna()
    groups["inpatient"] = s & f.inpatient
    for plant in f.plant.unique():
        groups[plant] = s & f.plant.eq(plant)
    if study == "mobility":
        groups["high footfall"] = s & f.high_visits
    events = {
        "bank holiday": f.holiday,
        "heatwave": f.heatwave,
        "cold spell": f.cold_spell,
        "at least 28°C": f.t_max.ge(28),
        "mean at most 2°C": f.t_mean.le(2),
        "doctor strike": f.strike,
        "Christmas period": f.special.eq("Christmas period"),
        "holiday-adjacent working day": f.special.isin(
            ["day before a bank holiday", "day after a bank holiday"]
        ),
    }
    for label, flag in events.items():
        groups[label] = s & flag
        groups[label + " (event sample)"] = flag
    return {name: np.flatnonzero(g) for name, g in groups.items() if np.any(g)}


def calibration_grid(f, point, cal, mask):
    """Frozen additive empirical residual grid by site and lead, with band-pooled sparse fallback."""
    c = f.loc[cal, ["site", "band", "scale"]].copy()
    c["error"] = ((f.actual - point) / f.scale)[cal]
    by_site = c.groupby(["site", "band"]).error
    q = by_site.quantile(LEVELS).unstack()
    q.loc[by_site.count() < 24] = np.nan
    dest = f.loc[mask, ["site", "band"]]
    selected = q.reindex(pd.MultiIndex.from_frame(dest)).to_numpy()
    fallback = c.groupby("band").error.quantile(LEVELS).unstack().reindex(dest.band).to_numpy()
    if not np.isfinite(fallback).all():
        raise ValueError("Missing calibration band")
    return np.maximum(
        point[mask, None]
        + np.where(np.isnan(selected), fallback, selected) * f.scale.to_numpy()[mask, None],
        0,
    )


def prob_stats(q, y):
    result = {"crps": crps(y, q)}
    for pct, lo, hi in [(50, 0.25, 0.75), (80, 0.1, 0.9), (90, 0.05, 0.95)]:
        a = q[:, np.flatnonzero(lo == LEVELS)[0]]
        b = q[:, np.flatnonzero(hi == LEVELS)[0]]
        result[f"coverage{pct}"] = ((a <= y) & (y <= b)).astype(float)
        result[f"width{pct}"] = b - a
        result[f"below{pct}"] = (y < a).astype(float)
        result[f"above{pct}"] = (y > b).astype(float)
    return result


def compare(f, detail, metrics, regimes, models):
    names = PAIRS + [
        (m, "chronos2_load")
        for m in models
        if m not in {a for a, b in PAIRS if b == "chronos2_load"} | {"chronos2_load"}
    ]
    y = f.actual.to_numpy(float)
    j = f.j.to_numpy()
    rows = []
    for group, ind in regimes.items():
        sub = f.iloc[ind]
        blocks = (sub.day - sub.day.min()).dt.days.to_numpy() // 14
        ub, bi = np.unique(blocks, return_inverse=True)
        nj = j.max() + 1
        cell = bi * nj + j[ind]

        shape = (len(ub), nj)

        def tab(v, cell=cell, shape=shape):
            return np.bincount(cell, weights=v, minlength=shape[0] * shape[1]).reshape(shape)

        den = tab(y[ind])
        n = len(ub)
        counts = (
            np.random.default_rng(413).multinomial(n, np.full(n, 1 / n), size=499)
            if n >= 4
            else None
        )
        for model, ref in dict.fromkeys(names):
            if model not in metrics or ref not in metrics:
                continue
            gain = metrics[model][ind] - metrics[ref][ind]
            diff = tab(gain)
            active = den.sum(axis=0) > 0
            est = 100 * np.mean(diff.sum(axis=0)[active] / den.sum(axis=0)[active])
            ci = [np.nan, np.nan]
            if counts is not None:
                sampled_y = counts @ den
                ratios = np.divide(
                    counts @ diff,
                    sampled_y,
                    out=np.full_like(sampled_y, np.nan),
                    where=sampled_y > 0,
                )
                ci = np.quantile(100 * np.nanmean(ratios, axis=1), [0.025, 0.975])
            rows.append(
                dict(
                    group=group,
                    measure=detail,
                    model=model,
                    reference=ref,
                    blocks=n,
                    dates=sub.day.nunique(),
                    rows=len(ind),
                    change_pp=est,
                    lo=ci[0],
                    hi=ci[1],
                    wins_pct=100 * np.mean(gain < 0),
                    median_delta_kwh=np.median(gain),
                    delta_p10_kwh=np.quantile(gain, 0.1),
                    delta_p90_kwh=np.quantile(gain, 0.9),
                )
            )
    return rows


def run(study):
    out, models, f, valid = input_rows(study)
    summarize(study, out, f, models)
    regs = groups(f, study)
    scheduled = regs["scheduled"]
    scale = f.scale.to_numpy()
    y = f.actual.to_numpy(float)
    j = f.j.to_numpy()
    dates = f.day.to_numpy()
    trusts = f.trust.to_numpy()
    err = {m: f[m].to_numpy(dtype=float) - y for m in models}
    abs_err = {m: np.abs(e) for m, e in err.items()}
    concentration = []
    residual = []
    prob = []
    site_probability = []
    calibration = []
    pair = []
    sig = sorted(f.loc[f.scheduled, "day"].unique())
    cutoff = pd.Timestamp(sig[11]) + pd.Timedelta(days=1)
    # First 12 scheduled dates calibrate. Every evaluation issue follows their final observation.
    cal = f.scheduled & f.day.lt(cutoff)
    later = f.issue.dt.tz_convert("Europe/London").dt.tz_localize(None).ge(cutoff).to_numpy()
    assert f.loc[cal, "target_utc"].max() < f.loc[later, "issue"].min()
    info = {}
    for group, ix in regs.items():
        info[group] = dict(
            group=group,
            rows=len(ix),
            dates=len(np.unique(dates[ix])),
            sites=len(np.unique(j[ix])),
            trusts=len(pd.unique(trusts[ix])),
        )
    for model in models:
        e = err[model]
        ae = abs_err[model]
        total = ae[scheduled].sum()
        for group, ix in regs.items():
            r = e[ix]
            az = ae[ix]
            normalized = 100 * r / scale[ix]
            sq = np.quantile(normalized, [0.05, 0.25, 0.5, 0.75, 0.95])
            qa = np.quantile(np.abs(normalized), [0.5, 0.9, 0.95, 0.99])
            site = np.bincount(j[ix], weights=y[ix])
            active = site > 0
            normalized_mae = 100 * np.mean(np.bincount(j[ix], weights=az)[active] / site[active])
            scheduled_group = "(event sample)" not in group
            residual.append(
                dict(
                    model=model,
                    **info[group],
                    site_nmae=normalized_mae,
                    bias_kwh=r.mean(),
                    mae_kwh=az.mean(),
                    under_pct=100 * np.mean(r < 0),
                    over_pct=100 * np.mean(r > 0),
                    p05_pct=sq[0],
                    p25_pct=sq[1],
                    p50_pct=sq[2],
                    p75_pct=sq[3],
                    p95_pct=sq[4],
                    abs_p50_pct=qa[0],
                    abs_p90_pct=qa[1],
                    abs_p95_pct=qa[2],
                    abs_p99_pct=qa[3],
                    exposure_pct=100 * len(ix) / len(scheduled) if scheduled_group else np.nan,
                    abs_loss_share_pct=100 * az.sum() / total if scheduled_group else np.nan,
                )
            )
        for unit, loss in [
            ("half-hours", ae[scheduled]),
            ("sites", np.bincount(j[scheduled], weights=ae[scheduled])),
            ("dates", pd.Series(ae[scheduled]).groupby(dates[scheduled]).sum().to_numpy()),
        ]:
            a = np.sort(loss)[::-1]
            for fraction in [0.01, 0.05, 0.10]:
                count = int(np.ceil(len(a) * fraction))
                concentration.append(
                    dict(
                        model=model,
                        unit=unit,
                        units=len(a),
                        top_fraction=fraction,
                        count=count,
                        absolute_kwh_share_pct=100 * a[:count].sum() / total,
                    )
                )
    pair += compare(f, "absolute error", abs_err, regs, models)
    for method in ["native", "frozen residuals"]:
        metrics = {}
        for m in models:
            if method == "native":
                file = out / "distributions" / (m + ".npy")
                if not file.exists():
                    continue
                q = np.load(file)[valid]
                if not np.isfinite(q).all() or q.shape != (len(f), len(LEVELS)):
                    raise ValueError(m)
                mask = np.ones(len(f), bool)
            else:
                mask = later
                q = calibration_grid(f, f[m].to_numpy(), cal, mask)
            yt = y[mask]
            scores = prob_stats(q, yt)
            relative = np.full(len(f), -1)
            relative[mask] = np.arange(mask.sum())
            loss = np.full(len(f), np.nan)
            loss[mask] = scores["crps"]
            metrics[m] = loss
            for group, ix in regs.items():
                samples = [("full", ix)] if method == "native" else []
                samples.append(("after calibration", ix[later[ix]]))
                for sample, source in samples:
                    if not len(source):
                        continue
                    dst = relative[source]
                    row = dict(
                        model=m,
                        distribution=method,
                        sample=sample,
                        group=group,
                        rows=len(source),
                        dates=len(np.unique(dates[source])),
                        sites=len(np.unique(j[source])),
                    )
                    den = np.bincount(j[source], weights=y[source])
                    active = den > 0
                    row["site_ncrps"] = 100 * np.mean(
                        np.bincount(j[source], weights=scores["crps"][dst])[active] / den[active]
                    )
                    for name, v in scores.items():
                        row[name] = v[dst].mean() * (
                            100 if name.startswith(("coverage", "below", "above")) else 1
                        )
                    prob.append(row)
                    if group == "scheduled":
                        site_metrics = (
                            pd.DataFrame(
                                {
                                    "site": f.site.to_numpy()[source],
                                    "actual": y[source],
                                    "crps": scores["crps"][dst],
                                    "coverage80": scores["coverage80"][dst] * 100,
                                    "width80": scores["width80"][dst],
                                    "coverage90": scores["coverage90"][dst] * 100,
                                    "rows": 1,
                                }
                            )
                            .groupby("site")
                            .agg(
                                {
                                    "actual": "mean",
                                    "crps": "mean",
                                    "coverage80": "mean",
                                    "width80": "mean",
                                    "coverage90": "mean",
                                    "rows": "sum",
                                }
                            )
                            .reset_index()
                        )
                        site_metrics["site_ncrps"] = 100 * site_metrics.crps / site_metrics.actual
                        site_probability.append(
                            site_metrics.assign(model=m, distribution=method, sample=sample)
                        )
                        labels = (
                            (dates[source] - dates[source].min()) / np.timedelta64(1, "D")
                        ).astype(int) // 14
                        _, block = np.unique(labels, return_inverse=True)
                        n = block.max() + 1
                        if n >= 4:
                            counts = np.random.default_rng(413).multinomial(
                                n, np.full(n, 1 / n), size=499
                            )
                            covered = np.bincount(block, weights=scores["coverage80"][dst])
                            row["coverage80_lo"], row["coverage80_hi"] = np.quantile(
                                100 * (counts @ covered) / (counts @ np.bincount(block)),
                                [0.025, 0.975],
                            )
                        for idx, level in enumerate(LEVELS):
                            calibration.append(
                                dict(
                                    model=m,
                                    distribution=method,
                                    sample=sample,
                                    nominal=level,
                                    observed=np.mean(yt[dst] <= q[dst, idx]),
                                    rows=len(dst),
                                )
                            )
        pr = {
            g: ix[later[ix]] if method != "native" else ix
            for g, ix in regs.items()
            if g == "scheduled" or g.endswith("(event sample)")
        }
        pair += compare(
            f, "CRPS, " + method, metrics, {g: ix for g, ix in pr.items() if len(ix)}, models
        )
    for name, rows in [
        ("residuals", residual),
        ("concentration", concentration),
        ("probability", prob),
        ("quantile_calibration", calibration),
        ("extended_pairs", pair),
    ]:
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)
    pd.concat(site_probability, ignore_index=True).to_csv(out / "site_probability.csv", index=False)
    # Does the same half-hour tend to surprise nearby sites in the same direction?
    dist, geo = geography(out)
    dependence = []
    for m in [
        "ema",
        "lgb_weather",
        "chronos2_load",
        "diffusion_self",
        "diffusion_geo",
        "diffusion_correlation",
    ]:
        v = f.loc[f.scheduled, ["target_utc", "site"]].assign(error=(err[m] / scale)[scheduled])
        wide = v.pivot(index="target_utc", columns="site", values="error").reindex(
            columns=geo.index
        )
        corr = wide.corr(min_periods=96).to_numpy()
        left, right = np.triu_indices(len(dist), 1)
        for label, lo, hi in [("<25 km", 0, 25), ("25–100 km", 25, 100), ("100+ km", 100, np.inf)]:
            use = (
                (dist[left, right] >= lo)
                & (dist[left, right] < hi)
                & np.isfinite(corr[left, right])
            )
            dependence.append(
                dict(
                    model=m,
                    range=label,
                    pairs=int(use.sum()),
                    median_simultaneous_error_correlation=np.median(corr[left[use], right[use]]),
                )
            )
    pd.DataFrame(dependence).to_csv(out / "spatial_residuals.csv", index=False)
    print(study, len(models), len(residual), len(prob), cutoff, flush=True)


if __name__ == "__main__":
    for study in sys.argv[1:] or DATES:
        run(study)
