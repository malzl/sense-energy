"""Describe day-ahead forecast errors by earlier air quality and by matched high days.

The public entry point is run(d, r, fields, unique=None). All input values are
issued forecasts in µg/m³. No pollutant, threshold or tier enters the frozen model.
"""

import numpy as np
import pandas as pd
from cohort import OUT, PANEL, cohort
from lag_forecast import native, score_shift
from scipy.stats import spearmanr
from site_analysis import NATIVE, cases
from site_clusters import LABELS, load_clusters
from threadpoolctl import threadpool_limits

DEST = OUT / "air"
SPECIES = ("pm25", "pm10", "no2", "o3", "so2", "co")
SCORES = ("crps", "mae", "bias", "coverage80", "width80", "crps_kwh", "mae_kwh")
SERVICES = ("acute", "other_inpatient", "other_clinical")
SHAPES = ("weak_lower", "weak_higher", "strong_lower", "strong_higher")
TIERS = ("lower", "middle", "upper")
START, END = "2024-06-01", "2025-05-30"
DRAWS = 1999


def frozen(d, r):
    """One row per scored site-day, averaging original half hours only."""
    full, c = cases(1)
    i, j = d.get_indexer(c.day), c.j.to_numpy()
    assert (i >= 0).all() and c.issue.eq(c.day - pd.Timedelta(minutes=450)).all()
    np.testing.assert_array_equal(r.site.to_numpy()[j], c.site)
    np.testing.assert_array_equal(i * 48, c["first"])
    with np.load(PANEL / "panel.npz") as a:
        np.testing.assert_array_equal(pd.to_datetime(a["day"][::48]), d)
        obs = a["y"].reshape(len(d), 48, len(r))[i, :, j].astype(float)
    valid = np.isfinite(obs)
    n = valid.sum(1)
    np.testing.assert_array_equal(n, c.observed)
    q, levels = native(full, c)
    assert q.shape == (25206, 48, 103) and n.sum() == 1199016
    assert np.isfinite(q).all() and (np.diff(q, axis=-1) >= 0).all()
    lo, point, hi = [q[:, :, k].astype(float) for k in (11, 51, -12)]
    scale = r.scale_kwh.to_numpy()[j]
    loss = score_shift(obs, q, levels, np.zeros_like(obs), np.ones_like(obs))
    f = c[["j", "day", "weekday", "holiday"]].reset_index(drop=True)
    f["i"], f["n"] = i, n
    f["month"] = f.day.dt.to_period("M")
    f["crps_kwh"] = loss.sum(1) / n
    f["mae_kwh"] = np.nansum(abs(point - obs), 1) / n
    f["crps"] = 100 * f.crps_kwh / scale
    f["mae"] = 100 * f.mae_kwh / scale
    f["bias"] = 100 * np.nansum(point - obs, 1) / (n * scale)
    f["coverage80"] = 100 * ((lo <= obs) & (obs <= hi)).sum(1) / n
    f["width80"] = 100 * ((hi - lo) * valid).sum(1) / (n * scale)
    with np.load(PANEL / "inputs/temperature_test_d01.npz") as z:
        for key in ("day", "j"):
            np.testing.assert_array_equal(z[key], full[key].to_numpy())
        f["temp"] = z["issued_mean"][c.index]
        np.testing.assert_allclose(f.temp, z["future"][c.index, -48:].mean(1), atol=1e-5)
    assert f.temp.notna().all() and (n == 48).sum() == 23467
    return f


def site_table(f, r, cells):
    """Check all test-day scores against the existing full-quantile site study."""
    weight = f.groupby("j").n.sum()
    data = f[list(SCORES)].mul(f.n, axis=0).groupby(f.j).sum().div(weight, axis=0)
    reference = OUT / "sites/scores.csv"
    if reference.is_file():
        archived = pd.read_csv(reference)
        row = archived.query("dimension=='all' and period=='all' and lead==1 and model==@NATIVE")
        for key, col in zip(
            SCORES[:6], ["crps", "mae", "bias", "coverage", "width", "crps_kwh"], strict=True
        ):
            np.testing.assert_allclose(data[key].mean(), row[col].item(), rtol=1e-6)
    np.testing.assert_array_equal(data.index, r.j)
    data["slots"], data["days"] = weight, f.groupby("j").size()
    data["cell"] = cells
    data["trust"] = r.trust.str.strip().to_numpy()
    data["service"] = np.select([r.acute, r.inpatient], SERVICES[:2], default=SERVICES[2])
    cluster = load_clusters()
    np.testing.assert_array_equal(cluster.j, r.j)
    data["cluster"] = cluster.cluster.map(dict(zip(LABELS, SHAPES, strict=True))).to_numpy()
    assert not data.isna().any().any()
    return data


def prepare(d, r, fields, unique):
    """Use a common historical calendar, independently of any meter coverage."""
    x = np.stack([np.asarray(fields[k], float) for k in SPECIES])
    assert x.shape == (len(SPECIES), len(d), len(r))
    valid = np.isfinite(x).all(axis=(0, 2))
    before = (d >= START) & (d <= END) & valid
    if before.sum() < 30:
        raise ValueError("Insufficient common earlier CAMS dates for site tiers")
    # All sites assigned to one CAMS cell have identical historical series.
    history = x[:, before, :].reshape(-1, len(r)).T
    _, inferred, cell = np.unique(history, axis=0, return_index=True, return_inverse=True)
    unique = inferred if unique is None else np.asarray(unique, int)
    np.testing.assert_array_equal(np.sort(cell[unique]), np.arange(len(inferred)))
    np.testing.assert_array_equal(x[:, valid], x[:, valid][:, :, inferred[cell]])
    return valid, before, cell, unique


def tiers(name, site, mean, thresholds):
    lo, hi = np.quantile(mean, [1 / 3, 2 / 3])
    tier = np.select([mean <= lo, mean <= hi], TIERS[:2], default=TIERS[2])
    records, contrasts = [], []
    table = site.assign(tier=tier, historical=mean, threshold=thresholds)
    for label in TIERS:
        v = table[table.tier == label]
        if v.empty:
            continue
        records.append(
            dict(
                species=name,
                tier=label,
                sites=len(v),
                cells=v.cell.nunique(),
                trusts=v.trust.nunique(),
                days=v.days.sum(),
                slots=v.slots.sum(),
                mean_min=v.historical.min(),
                mean_median=v.historical.median(),
                mean_max=v.historical.max(),
                site_p90_median=v.threshold.median(),
                **{group: (v.service == group).sum() for group in SERVICES},
                **{group: (v.cluster == group).sum() for group in SHAPES},
                **v[list(SCORES)].mean().to_dict(),
            )
        )
    if not ((tier == "upper").any() and (tier == "lower").any()):
        return records, contrasts

    def compare(v):
        x = v[v.tier == "upper"]
        z = v[v.tier == "lower"]
        if not len(x) or not len(z):
            return None
        return (x[list(SCORES)].mean() - z[list(SCORES)].mean()).to_numpy()

    ref = compare(table)
    leave = [compare(table[table.trust != trust]) for trust in table.trust.unique()]
    leave = np.stack([row for row in leave if row is not None])
    by_cell = table.groupby(["tier", "cell"], as_index=False)[list(SCORES)].mean()
    balanced = compare(by_cell)
    for k, outcome in enumerate(SCORES):
        contrasts.append(
            dict(
                species=name,
                metric=outcome,
                upper_minus_lower=ref[k],
                cell_weighted_difference=balanced[k],
                omit_trust_min=leave[:, k].min(),
                omit_trust_max=leave[:, k].max(),
                spearman=spearmanr(mean, site[outcome]).statistic,
            )
        )
    return records, contrasts


def paired_days(f, value, threshold, weather):
    """Compare every high event with the mean of all its distinct eligible controls."""
    data = f.copy()
    data["score"] = value[data.i, data.j]
    data["high"] = data.score > threshold[data.j]
    if weather:
        data = data[~data.holiday]
    keys = ["j", "month", "weekday"]
    keys_only = data[keys].assign(row=data.index)
    pairs = keys_only[data.high].merge(keys_only[~data.high], on=keys, suffixes=("_h", "_l"))
    if weather:
        gap = data.loc[pairs.row_h, "temp"].to_numpy() - data.loc[pairs.row_l, "temp"].to_numpy()
        pairs = pairs[abs(gap) <= 2]
    assert not pairs.duplicated(["row_h", "row_l"]).any()
    if pairs.empty:
        return None
    columns = [*SCORES, "temp", "score"]
    control = data.loc[pairs.row_l, columns].groupby(pairs.row_h.to_numpy()).mean()
    events = data.loc[control.index]
    assert events.high.all() and not data.loc[pairs.row_l, "high"].any()
    assert events.score.gt(control.score).all()
    summary = dict(
        eligible_days=len(data),
        high_days=data.high.sum(),
        matched_high_days=len(events),
        matched_high_dates=events.day.nunique(),
        unique_lower_days=pairs.row_l.nunique(),
        matched_pairs=len(pairs),
        matched_months=events.month.nunique(),
    )
    return events, control, summary


def robustness(site, diff):
    """Vary the weight of shared cells, omit trusts and months and bootstrap trusts."""
    per_site = diff.groupby("j")[list(SCORES)].mean()
    site = site.loc[per_site.index]
    values = per_site.to_numpy()
    cells = per_site.groupby(site.cell).mean().mean().to_numpy()
    _, trust = np.unique(site.trust, return_inverse=True)
    nt = int(trust.max()) + 1
    if nt < 2:
        return None
    by_trust = per_site.groupby(trust).mean().to_numpy()
    nt_sites = np.bincount(trust)[:, None]
    omit = (values.sum(0) - nt_sites * by_trust) / (len(values) - nt_sites)
    draws = np.random.default_rng(413).multinomial(nt, np.full(nt, 1 / nt), size=DRAWS)
    boot = (draws @ (nt_sites * by_trust)) / (draws @ nt_sites)
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    months = []
    for month in diff.month.unique():
        other = diff[diff.month != month].groupby("j")[list(SCORES)].mean()
        if len(other):
            months.append(other.mean().to_numpy())
    return dict(
        sites_higher=(values > 0).sum(0),
        trusts_higher=(by_trust > 0).sum(0),
        cell_weighted_difference=cells,
        trust_weighted_difference=by_trust.mean(0),
        omit_trust_min=omit.min(0),
        omit_trust_max=omit.max(0),
        omit_month_min=np.min(months, axis=0) if months else np.full(len(SCORES), np.nan),
        omit_month_max=np.max(months, axis=0) if months else np.full(len(SCORES), np.nan),
        trust_95_low=lo,
        trust_95_high=hi,
    )


def matched(name, label, site, f, series, before, weather=False):
    p90 = np.quantile(series[before], 0.90, axis=0)
    selected = paired_days(f, series, p90, weather)
    if selected is None:
        return []
    events, control, sizes = selected
    high = events.groupby("j").mean(numeric_only=True)
    low = control.groupby(events.j).mean()
    diff = (events[list(SCORES)] - control[list(SCORES)]).assign(j=events.j, month=events.month)
    effect = robustness(site, diff)
    if effect is None:
        return []
    cohort = site.loc[high.index]
    records = []
    for k, outcome in enumerate(SCORES):
        records.append(
            dict(
                species=name,
                exposure=label,
                metric=outcome,
                sites=len(high),
                trusts=cohort.trust.nunique(),
                cells=cohort.cell.nunique(),
                **sizes,
                p90_median=np.median(p90),
                high_concentration=high.score.mean(),
                lower_concentration=low.score.mean(),
                temperature_difference_c=(high.temp - low.temp).mean(),
                high=high[outcome].mean(),
                lower=low[outcome].mean(),
                high_minus_lower=(high[outcome] - low[outcome]).mean(),
                **{key: vals[k] for key, vals in effect.items()},
            )
        )
    return records


def analyse(d, r, fields, unique=None):
    valid, before, cell, unique = prepare(d, r, fields, unique)
    f = frozen(d, r)
    site = site_table(f, r, cell)
    full = f[valid[f.i] & f.n.eq(48)].copy()
    tiers_out, contrasts, matches = [], [], []
    for name in SPECIES:
        x = np.asarray(fields[name], float)
        mean = x[before].mean(0)
        thresholds = np.quantile(x[before], 0.9, axis=0)
        records, deltas = tiers(name, site, mean, thresholds)
        tiers_out.extend(records)
        contrasts.extend(deltas)
        shared = np.broadcast_to(x[:, unique].mean(1, keepdims=True), x.shape)
        prior = np.full_like(x, np.nan)
        prior[3:] = (x[:-3] + x[1:-2] + x[2:-1]) / 3
        for label, series in (
            ("local", x),
            ("local_weather", x),
            ("prior_1_3", prior),
            ("prior_1_3_weather", prior),
            ("area", shared),
            ("local_minus_area", x - shared),
        ):
            supported = np.isfinite(series).all(1)
            comparable = full.loc[supported[full.i]]
            if (before & supported).any() and len(comparable):
                matches.extend(
                    matched(
                        name,
                        label,
                        site,
                        comparable,
                        series,
                        before & supported,
                        weather=label.endswith("_weather"),
                    )
                )
    if not matches:
        raise ValueError("No complete later site-days with a matched high and lower forecast")
    audit = dict(
        sites=len(r),
        cells=len(unique),
        model=NATIVE,
        levels=103,
        historical_first=d[before].min().date(),
        historical_last=d[before].max().date(),
        historical_dates=before.sum(),
        historical_possible=((d >= START) & (d <= END)).sum(),
        tier_test_dates=f.day.nunique(),
        tier_test_days=len(f),
        tier_test_slots=f.n.sum(),
        match_first=full.day.min().date(),
        match_last=full.day.max().date(),
        match_test_dates=full.day.nunique(),
        match_complete_days=len(full),
        all_complete_days=f.n.eq(48).sum(),
        draws=DRAWS,
    )
    return dict(
        group_support=pd.DataFrame([audit]),
        groups=pd.DataFrame(tiers_out),
        group_contrasts=pd.DataFrame(contrasts),
        group_matched=pd.DataFrame(matches),
    )


def run(d, r, fields, unique=None):
    with threadpool_limits(limits=1):
        tables = analyse(d, r, fields, unique)
    DEST.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(DEST / f"{name}.csv", index=False, float_format="%.9g")
    return tables


if __name__ == "__main__":
    from air import read

    d, r, *_ = cohort()
    fields, _, unique = read(d, r)
    run(d, r, fields, unique)
