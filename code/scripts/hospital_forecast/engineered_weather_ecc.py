"""Reorder ten Chronos load quantiles with identified issued weather members and a learned load response."""

import argparse
import zlib
from datetime import timedelta

import numpy as np
import pandas as pd
from copula import error_ranks, grids, groups, independent_paths, order, pack
from copula_scores import score_day
from design import DATES, positions
from engineered_calibration import inputs, site_scales, spread, train_history
from engineered_calibration_joint import TRUST_METRICS
from engineered_weather import HOUR, K_VALUES, interpolation, member_archive, pools
from horizon_comparisons import intervals, paired
from horizon_design import TZ, path_for
from horizon_joint import eligibility

SIZE = 10
WEATHER = ["effective_heating", "effective_cooling", "temperature_change_6h"]


def chosen_locations(keys, audit):
    # Some earlier archived calibration dates were embargoed in the original weather fit.
    # Take the last decision actually available for that site; default to its attached cell.
    left = keys[["site", "day"]].copy()
    left["row"] = np.arange(len(left))
    decisions = pd.merge_asof(
        left.sort_values("day"),
        audit[["site", "day", "chosen_cells"]].sort_values("day"),
        on="day",
        by="site",
        direction="backward",
    ).sort_values("row")
    mapped = decisions.chosen_cells.fillna(1).map({k: i for i, k in enumerate(K_VALUES)})
    return mapped.to_numpy(int)


def thermal(keys, a, curves, days, choice):
    ix, _ = positions(keys)
    run = pd.DatetimeIndex(keys.day - timedelta(days=1)).tz_localize("UTC")
    di = days.get_indexer(run)
    assert (di >= 0).all() and (keys.issue.dt.tz_convert("UTC") - run >= timedelta(hours=8)).all()
    hours = (a["utc"][ix] - run.as_unit("ns").asi8[:, None]) / HOUR
    site = keys.j.to_numpy()
    temp = interpolation(curves, di, site, choice, hours)
    t6 = interpolation(curves, di, site, choice, hours - 6)
    t12 = interpolation(curves, di, site, choice, hours - 12)
    effective = (temp + 2 * t6 + t12) / 4
    members = (
        np.stack(
            [np.maximum(15.5 - effective, 0), np.maximum(effective - 18, 0), temp - t6], axis=-1
        )
        / 5
    )
    if not np.isfinite(members).all():
        raise ValueError("Missing perturbed ensemble member on a retained issue")
    return members, temp


def control(keys, a, input_grid, scale):
    ix, _ = positions(keys)
    clock = a["slot"][ix] * (2 * np.pi / 48)
    year = keys.day.dt.dayofyear.to_numpy()[:, None] * (2 * np.pi / 365.25)
    off = ((keys.day.dt.dayofweek >= 5) | keys.holiday).to_numpy()[:, None]
    return np.stack(
        np.broadcast_arrays(
            np.ones_like(clock),
            input_grid[..., 6] / scale[keys.j.to_numpy(), None] - 1,
            np.sin(clock),
            np.cos(clock),
            np.sin(2 * clock),
            np.cos(2 * clock),
            np.sin(year),
            np.cos(year),
            off,
        ),
        axis=-1,
    )


def ridge(x, y, prior):
    # Fixed penalty per observation. Give the intercept a separate near-zero penalty.
    penalty = np.full(x.shape[-1], len(x) * 0.02)
    penalty[0] = 1e-7 * len(x)
    return np.linalg.solve(x.T @ x + np.diag(penalty), x.T @ y + penalty * prior)


def fit_response(keys, hist, members, a, scale, use_weather):
    x = control(keys, a, hist["q"], scale)
    if use_weather:
        x = np.concatenate([x, members.mean(axis=2)], axis=-1)
    target = (hist["y"] - hist["q"][..., 6]) / scale[keys.j.to_numpy(), None]
    available = np.isfinite(target)
    pool = ridge(x[available], target[available], np.zeros(x.shape[-1]))
    params = np.tile(pool, (len(scale), 1))
    js = keys.j.to_numpy()
    for j in np.unique(js):
        ix = js == j
        good = available[ix]
        nd = good.any(axis=1).sum()
        if nd >= 8:
            w = nd / (nd + 14)
            params[j] = w * ridge(x[ix][good], target[ix][good], pool) + (1 - w) * pool
    return params


def response(keys, a, q, members, scale, params, weather):
    j = keys.j.to_numpy()
    x = control(keys, a, q, scale)
    fixed = np.einsum("ntf,nf->nt", x, params[j, : x.shape[-1]])
    if weather:
        delta = np.einsum("ntmf,nf->ntm", members, params[j, -len(WEATHER) :])
    else:
        delta = np.zeros((*fixed.shape, 1))
    return (fixed + delta.mean(axis=2)) * scale[j, None], (
        delta - delta.mean(axis=2, keepdims=True)
    ) * scale[j, None, None]


def point_scores(y, median, j):
    valid = np.isfinite(y)
    e = median[valid] - y[valid]
    js = np.broadcast_to(j[:, None], y.shape)[valid]
    den = np.bincount(js, weights=y[valid])
    ok = den > 0
    return dict(
        site_nmae=100 * (np.bincount(js, weights=abs(e))[ok] / den[ok]).mean(),
        rmse_kwh=np.sqrt((e**2).mean()),
        slots=int(valid.sum()),
        dates_with_site=np.sum(valid.any(axis=1)),
    )


def pack_values(keys, values, days, n_sites):
    keep = keys.n.eq(48).to_numpy()
    result = np.full((len(days), 48, n_sites, *values.shape[2:]), np.nan, dtype="float32")
    idx = days.get_indexer(keys.day[keep])
    assert (idx >= 0).all()
    result[idx, :, keys.j.to_numpy()[keep]] = values[keep, :48]
    return result


def estimate_fields(study, out, a, test, hist, hmask, cutoff, roster, curves, archive):
    keep = eligibility(test, a) & test.scheduled.to_numpy()
    test = test.loc[keep].reset_index(drop=True)
    hkeys = hist.loc[hmask].reset_index(drop=True)
    qh = np.load(path_for(out, "chronos2_load", 1, history=True))[hmask]
    qt = np.load(path_for(out, "chronos2_load", 1))[keep]
    data = inputs(hkeys, qh, a)
    hd, yh, hq = pack(hkeys, qh, a)
    td, yt, tq = pack(test, qt, a)
    hd, td = pd.DatetimeIndex(hd), pd.DatetimeIndex(td)
    audit = pd.read_csv(out / "engineering/wx_locations.csv", parse_dates=["day"])
    vstart = np.unique(hkeys.day)[hkeys.day.nunique() * 2 // 3]
    hold = pd.Timestamp(vstart) - timedelta(days=14) + timedelta(hours=16, minutes=30)
    train = ((hkeys.day + timedelta(days=1)).dt.tz_localize(TZ) <= hold.tz_localize(TZ)).to_numpy()
    val = hkeys.day.ge(vstart).to_numpy()
    js = len(roster)
    sub = {k: v[train] for k, v in data.items()}
    calib_scale = site_scales(sub, js)
    fit_scale = site_scales(data, js)
    fields = {}
    validation = []
    slopes = []
    for name in ["nearest", "located"]:
        hc = chosen_locations(hkeys, audit) if name == "located" else np.zeros(len(hkeys), int)
        tc = chosen_locations(test, audit) if name == "located" else np.zeros(len(test), int)
        hm, _ = thermal(hkeys, a, curves, archive, hc)
        tm, temperature = thermal(test, a, curves, archive, tc)
        for weather in (False, True):
            vs = fit_response(hkeys[train], sub, hm[train], a, calib_scale, weather)
            location, _ = response(hkeys[val], a, qh[val], hm[val], calib_scale, vs, weather)
            validation.append(
                dict(
                    study=study,
                    location=name,
                    weather_terms=weather,
                    fit_end=hkeys.day[train].max(),
                    first_validation_issue=hold.tz_localize(TZ),
                    last_validation_day=hkeys.day[val].max(),
                    validation_dates=hkeys.day[val].nunique(),
                    **point_scores(
                        data["y"][val], qh[val, ..., 6] + location, hkeys.j.to_numpy()[val]
                    ),
                )
            )
        coeff = fit_response(hkeys, data, hm, a, fit_scale, True)
        for idx, r in roster.iterrows():
            slopes.append(
                dict(
                    site=r.site,
                    location=name,
                    **dict(zip(WEATHER, coeff[idx, -3:] * fit_scale[idx] / 5, strict=True)),
                    historical_days=np.sum((hkeys.j == idx) & np.isfinite(data["y"]).any(axis=1)),
                    history_last_target=hkeys.day.max(),
                    first_test_issue=cutoff,
                )
            )
        centre, _ = response(hkeys, a, qh, hm, fit_scale, coeff, True)
        _, delta = response(test, a, qt, tm, fit_scale, coeff, True)
        dh = spread(qh, 0.01 * fit_scale[hkeys.j.to_numpy(), None])
        dt = spread(qt, 0.01 * fit_scale[test.j.to_numpy(), None])
        residual = (data["y"] - qh[..., 6] - centre) / dh
        fields[name] = dict(
            anomalies=pack_values(test, delta / dt[..., None], td, js),
            temperature=pack_values(test, temperature, td, js),
            residual=pack_values(hkeys, residual, hd, js),
        )
    return hd, td, yh, hq, yt, tq, fields, pd.DataFrame(validation), pd.DataFrame(slopes)


def day_ranks(historical, calibrated, temp, nearest, located, seed):
    # Same ten historical donors and member-wise ties for all paired historical/hybrid paths.
    rng = np.random.default_rng(seed)
    jitter = rng.uniform(-1e-8, 1e-8, (SIZE, *temp.shape[:2]))
    choose = rng.choice(len(historical), SIZE, replace=len(historical) < SIZE)
    ranks = {"iid": order(rng.normal(size=jitter.shape))}
    ranks["historical"] = order(historical[choose] + jitter)
    ranks["direct_temperature"] = order(np.moveaxis(temp, -1, 0) + jitter)
    ranks["nearest_response"] = order(np.moveaxis(nearest, -1, 0) + jitter)
    weather = np.moveaxis(located, -1, 0)
    ranks["located_response"] = order(weather + jitter)
    ranks["located_time"] = independent_paths(ranks["located_response"], rng)
    residual = calibrated[choose]
    ranks["adjusted_residual"] = order(residual + jitter)
    ranks["hybrid"] = order(residual + weather + jitter)
    return ranks


def run(study, archive, geo, raw):
    out, a, test, hist, hmask, cutoff = train_history(study)
    dest = out / "engineering"
    roster = pd.read_csv(out / "roster.csv")
    curves, _ = pools(roster.site, geo, raw)
    hd, td, yh, hq, y, q, fields, validation, slopes = estimate_fields(
        study, out, a, test, hist, hmask, cutoff, roster, curves, archive
    )
    ix = pd.to_datetime(a["utc"], unit="ns", utc=True).tz_convert(TZ).tz_localize(None).normalize()
    trained = (ix >= DATES[study][0]) & (ix <= DATES[study][1])
    scale = np.nanmean(a["y"][trained], axis=0, dtype="float64")
    z = error_ranks(yh, hq, scale)
    rows, support = [], []
    for pool, name, js in groups(roster, yh):
        if pool != "trust":
            continue
        donors = np.isfinite(yh[:, :, js]).all(axis=(1, 2))
        if donors.sum() < 8:
            continue
        days = np.flatnonzero(np.isfinite(y[:, :, js]).all(axis=(1, 2)))
        prior = z[donors][:, :, js]
        adjusted = fields["located"]["residual"][donors][:, :, js]
        assert np.isfinite(adjusted).all()
        for t in days:
            date = td[t]
            seed = [413, zlib.crc32(name.encode()), date.toordinal()]
            local = fields["nearest"]["anomalies"][t][:, js]
            loc = fields["located"]["anomalies"][t][:, js]
            temp = fields["nearest"]["temperature"][t][:, js]
            ranks = day_ranks(prior, adjusted, temp, local, loc, seed)
            grid = grids(q[t][:, js], SIZE)
            relative = np.std(loc, axis=-1, ddof=1)
            support.append(
                dict(
                    group=name,
                    day=date,
                    sites=len(js),
                    donors=donors.sum(),
                    last_donor_day=hd[donors].max(),
                    first_test_issue=cutoff,
                    median_weather_load_sd_ratio=np.median(relative),
                    p90_weather_load_sd_ratio=np.quantile(relative, 0.9),
                    zero_spread_fraction=np.mean(relative < 1e-8),
                    median_member_temperature_sd=np.median(temp.std(axis=-1, ddof=1)),
                )
            )
            for m, r in ranks.items():
                samples = np.take_along_axis(grid, r, axis=0)
                if not rows:
                    np.testing.assert_array_equal(np.sort(samples, axis=0), grid)
                rows.append(
                    dict(
                        group=name,
                        day=date,
                        sites=len(js),
                        method=m,
                        **score_day(samples, y[t][:, js], scale[js]),
                    )
                )
    daily = pd.DataFrame(rows)
    sm = (
        daily.groupby(["method", "group"])[TRUST_METRICS]
        .mean()
        .groupby("method")
        .mean()
        .reset_index()
    )
    sm["trusts"] = daily.group.nunique()
    sm["trust_days"] = len(support)
    sm["dates"] = daily.day.nunique()
    sm["members"] = SIZE
    for m in ["aggregate_coverage80", "peak_coverage80"]:
        sm[m] *= 100
    contrasts = []
    methods = daily.method.unique()
    for method in methods:
        refs = ["historical"] if method != "historical" else ["iid"]
        if method == "located_response":
            refs += ["nearest_response", "located_time", "direct_temperature"]
        if method == "hybrid":
            refs += ["adjusted_residual", "located_response"]
        for ref in refs:
            dif = paired(
                daily[daily.method == method],
                daily[daily.method == ref],
                TRUST_METRICS,
                ["aggregate_mean_kwh", "peak_actual_kwh", "site_scale_sum_kwh", "sites"],
            )
            contrasts.append(
                intervals(dif, pd.Timestamp(DATES[study][4]), 14, True, "paired_14d").assign(
                    method=method, reference=ref
                )
            )
    for name, frame in [
        ("trust", sm),
        ("paired", pd.concat(contrasts, ignore_index=True)),
        ("support", pd.DataFrame(support)),
        ("response", validation),
        ("slopes", slopes),
    ]:
        path = dest / f"ecc_{name}.csv"
        tmp = path.with_suffix(".tmp")
        frame.to_csv(tmp, index=False)
        tmp.replace(path)
    print(study, len(rows), "ten-member trust scenarios complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", choices=list(DATES), nargs="+")
    args = parser.parse_args()
    archive, _, geo, raw = member_archive()
    for name in args.studies:
        run(name, archive, geo, raw)
