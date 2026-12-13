"""Audit forecast cutoffs, labels, uncertainty and sensitivity using the NHS benchmark archives."""

import argparse
import json

import numpy as np
import pandas as pd
from meter_replay import original_readings
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from sense_energy.analysis import flexibility as flex
from sense_energy.config import DATA_DIR, INTERIM_DIR, PROCESSED_DIR, REPORTS_DIR, load_config
from sense_energy.data.processed import impute_series
from sense_energy.experiments import poc

OUT = REPORTS_DIR / "forecast_audit"
FAMILIES = ["chronos2", "t0gamma", "timestral"]
KEY = ["origin", "target", "site_code"]


def archive(panel, origins):
    blocks, bands = [], []
    y = panel.y_raw.loc[panel.index[np.concatenate([o.target_pos for o in origins])], panel.sites]
    truth = y.rename_axis(index="target", columns="site_code").stack().rename("y")
    for family in FAMILIES:
        for arm, folder, file in [
            ("base", "poc", f"forecasts_{family}_ifs"),
            ("degrees", "thermal_weather", family),
        ]:
            f = (
                pd.read_parquet(REPORTS_DIR / folder / (file + ".parquet"))
                .set_index(KEY)
                .sort_index()
            )
            if blocks and not blocks[-1].index.equals(f.index):
                raise ValueError(f"Unmatched archive in {family}/{arm}")
            blocks.append(f.point.rename(f"{family}_{arm}"))
            qcols = [c for c in f if c.startswith("q")]
            z = f.join(truth).dropna(subset=["y", *qcols])
            valid = z.y >= 0
            z = z.loc[valid]
            inside = z.y.between(z.q10, z.q90)
            days = inside.groupby(["origin", "site_code"]).agg(["size", "sum"])
            complete = days[days["size"] == 48]
            bands.append(
                dict(
                    family=family,
                    arm=arm,
                    rows=len(f),
                    scored=len(z),
                    crossings=int((np.diff(z[qcols].to_numpy(), axis=1) < 0).any(axis=1).sum()),
                    slots_in80_pct=100 * inside.mean(),
                    complete_days=len(complete),
                    complete_days_in80_pct=100 * (complete["sum"] == 48).mean(),
                )
            )
    pd.DataFrame(bands).to_csv(OUT / "intervals.csv", index=False)
    return pd.concat(blocks, axis=1).join(truth)


def contrasts(f, panel, replay, prefix=""):
    f = f.dropna()
    f = f[f.y >= 0]
    dates = (
        pd.DatetimeIndex(f.index.get_level_values("origin").unique())
        .sort_values()
        .tz_convert("Europe/London")
        .tz_localize(None)
        .normalize()
    )
    assert (np.diff(dates.to_numpy()) == np.timedelta64(5, "D")).all()
    scored = f.y.groupby("site_code").sum()
    sites = [s for s in panel.sites if scored.get(s, 0) > 0]

    def daily(v):
        return (
            v.groupby(["origin", "site_code"])
            .sum()
            .unstack()
            .reindex(columns=sites)
            .fillna(0)
            .to_numpy("float64")
        )

    den = daily(f.y)
    trust_numbers = pd.Categorical(panel.site_meta.loc[sites, "trust_id"]).codes
    trusts = int(trust_numbers.max() + 1)
    n = len(dates)

    def weights(block, draws):
        rng = np.random.default_rng(20261128)
        starts = rng.integers(n, size=(draws, (n + block - 1) // block))
        days = ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
        dw = np.array([np.bincount(d, minlength=n) for d in days])
        tw = rng.multinomial(trusts, np.repeat(1 / trusts, trusts), size=draws)[:, trust_numbers]
        return dw, tw, dw @ den

    samples = {block: weights(block, 5000) for block in [3, 6, 12]}
    comparisons = [(s + "_degrees", s + "_base") for s in FAMILIES]
    if replay:
        comparisons += [
            ("strict_degrees", "strict_base"),
            ("strict_zeros", "strict_base"),
            ("strict_degrees", "strict_zeros"),
            ("strict_base", "chronos2_base"),
            ("strict_degrees", "chronos2_degrees"),
        ]
        for name in ["t0gamma", "timestral"]:
            if "strict_" + name + "_base" in f:
                comparisons.extend(
                    [
                        ("strict_" + name + "_degrees", "strict_" + name + "_base"),
                        ("strict_" + name + "_base", name + "_base"),
                    ]
                )
    rows = []
    sensitivity = []
    for a, b in comparisons:
        ea, eb = (daily((f[c] - f.y).abs()) for c in (a, b))
        diff = ea - eb
        site_delta = 100 * diff.sum(axis=0) / den.sum(axis=0)
        for block, (dw, tw, daily_den) in samples.items():
            random_delta = np.divide(
                100 * (dw @ diff), daily_den, where=daily_den > 0, out=np.zeros_like(daily_den)
            )
            sim = (random_delta * tw).sum(axis=1) / ((daily_den > 0) * tw).sum(axis=1)
            low, high = np.quantile(sim, [0.025, 0.975])
            sensitivity.append(
                dict(
                    arm=a,
                    reference=b,
                    block_origins=block,
                    change_pp=site_delta.mean(),
                    lo=low,
                    hi=high,
                )
            )
            if block == 6:
                lo, hi = low, high
        rows.append(
            dict(
                arm=a,
                reference=b,
                nmae_pct=np.mean(100 * ea.sum(axis=0) / den.sum(axis=0)),
                reference_nmae_pct=np.mean(100 * eb.sum(axis=0) / den.sum(axis=0)),
                change_pp=site_delta.mean(),
                both_lo=lo,
                both_hi=hi,
                mean_absolute_forecast_change_pct=(
                    100 * daily((f[a] - f[b]).abs()).sum(axis=0) / den.sum(axis=0)
                ).mean(),
                point_forecasts_differ_pct=100 * f[a].ne(f[b]).mean(),
                sites=len(sites),
                origins=n,
                trusts=trusts,
                scored_slots=len(f),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / (prefix + "paired_error.csv"), index=False)
    pd.DataFrame(sensitivity).to_csv(OUT / (prefix + "block_sensitivity.csv"), index=False)


def issue_inputs(panel, origins, cfg):
    sites = panel.sites
    ctx = cfg["context_periods"]
    rows = []
    for o in origins:
        stop = o.origin_pos + 1
        imp = panel.y_imp[sites].iloc[stop - ctx : stop]
        raw = panel.y_raw[sites].iloc[stop - ctx : stop]
        added = imp.notna() & raw.isna()
        rows.append(
            dict(
                origin=o.origin_time,
                target_day=str(o.target_day),
                sites=len(sites),
                target_slots=len(o.target_pos),
                unfinished_raw=int(raw.iloc[-1].notna().sum()),
                unfinished_processed=int(imp.iloc[-1].notna().sum()),
                contexts_with_knn_fill=int(added.any().sum()),
                filled_context_cells=int(added.sum().sum()),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "cutoff.csv", index=False)
    neso = pd.read_parquet(INTERIM_DIR / "neso_covariates_halfhourly.parquet").set_index("datetime")
    blocks = []
    for o in origins:
        steps = panel.index[o.origin_pos + 1 : o.target_pos[-1] + 1]
        blocks.append(
            neso.reindex(steps).assign(
                gate=o.origin_time, target_day=steps.isin(panel.index[o.target_pos])
            )
        )
    data = pd.concat(blocks)
    rows = []
    for group, g in data.groupby("target_day"):
        for field in [
            "nd_forecast_da_published_at",
            "embedded_forecast_da_issued_at",
            "nd_forecast_1d_issued_at",
        ]:
            d = (g[field] - g.gate).dt.total_seconds() / 3600
            rows.append(
                dict(
                    section="target day" if group else "bridge to midnight",
                    field=field,
                    periods=len(d),
                    missing=int(d.isna().sum()),
                    after_gate=int((d > 0).sum()),
                    latest_hours_relative_to_gate=d.max(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "publication_times.csv", index=False)
    cols = ["site_code", "date", "t_max"]
    s = pd.read_parquet(INTERIM_DIR / "weather_daily_isd.parquet", columns=cols)
    e = pd.read_parquet(INTERIM_DIR / "weather_daily.parquet", columns=cols)
    w = s.merge(e, on=cols[:2], suffixes=("_station", "_era"))
    w = w[w.site_code.isin(sites) & w.date.dt.month.between(5, 9)].copy()
    w["bias"] = w.t_max_station - w.t_max_era
    by_site = w.groupby("site_code").bias.mean().rename("all")
    pre = w[w.date <= cfg["train_end"]].groupby("site_code").bias.mean().rename("train_only")
    pd.concat([by_site, pre], axis=1).to_csv(OUT / "station_bias.csv")
    return {
        "station_posttrain_site_days": int(w[w.date > cfg["train_end"]].bias.notna().sum()),
        "station_last_day": str(w.date.max().date()),
    }


def label_quality(panel, origins):
    raw = panel.y_raw[panel.sites]
    strict, estimated, interpolated, _ = original_readings(DATA_DIR, raw)
    pos = np.concatenate([o.target_pos for o in origins])
    observed = raw.notna().to_numpy()[pos]
    flagged = (estimated[pos] | interpolated[pos]) & observed
    clean = (
        pd.DataFrame(np.isfinite(strict[pos]), index=panel.index[pos], columns=panel.sites)
        .rename_axis(index="target", columns="site_code")
        .stack()
        .rename("no_estimated_or_interpolated")
    )
    return clean, {
        "benchmark_targets": int(observed.sum()),
        "interim_interpolated_targets": int((observed & interpolated[pos]).sum()),
        "supplier_estimated_targets": int((observed & estimated[pos]).sum()),
        "distinct_flagged": int(flagged.sum()),
        "sites_with_flagged_targets": int(flagged.any(axis=0).sum()),
    }


def geography(panel, cfg):
    from sense_energy.experiments.hierarchy import group_of

    means = panel.y_imp[panel.sites].mean()
    pre = panel.y_imp.loc[: cfg["train_end"], panel.sites].mean()
    rows = []
    for level in ["trust", "region", "total"]:
        group = group_of(panel.site_meta, level)
        for unit, names in group.groupby(group).groups.items():
            a, b = means.loc[names], pre.loc[names]
            delta = a / a.sum() - b / b.sum()
            rows.append(
                dict(
                    level=level,
                    group=unit,
                    sites=len(names),
                    max_member_weight_change_pp=100 * delta.abs().max(),
                    reallocated_weight_pct=50 * delta.abs().sum(),
                    different_largest_member=a.idxmax() != b.idxmax(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "geographic_weights.csv", index=False)


def imputation_probe(origins, cfg, sites):
    meter = PROCESSED_DIR / "elec/meter"
    idx = pd.read_parquet(meter / "series_index.parquet")
    idx = idx[idx.site_code.isin(sites) & (idx.coverage_in_grid >= 0.10) & ~idx.imputed_heavily]
    raw = pd.read_parquet(meter / "wide_raw.parquet", columns=idx.series_id.tolist())
    imp = pd.read_parquet(meter / "wide_imputed.parquet", columns=idx.series_id.tolist())
    meter_sites = idx.set_index("series_id").site_code
    missing = raw.isna() & imp.notna()
    ic = load_config("code/configs/processed.yaml")["imputation"]
    rows = []
    for o in origins:
        end = raw.index.searchsorted(o.origin_time)
        # Probe only prefixes with at least one KNN-filled value, within 2 days of cutoff.
        window = missing.iloc[end - 96 : end]
        for m in window.columns[window.any()]:
            # 60 prior UTC days exceed the +/-56-day donor radius. Keep original day alignment.
            start = max(0, (end // 48 - 60) * 48)
            corrected, _, _ = impute_series(raw[m].iloc[start:end], ic)
            keys = window.index[window[m]]
            before, after = imp.loc[keys, m].to_numpy(), corrected.loc[keys].to_numpy()
            diff = ~np.isclose(before, after, atol=1e-5, rtol=1e-5)
            rows.append(
                dict(
                    origin=o.origin_time,
                    site=meter_sites.loc[m],
                    slots=len(keys),
                    changed=int(diff.sum()),
                    now_missing=int(np.isnan(after).sum()),
                )
            )
    pd.DataFrame(rows, columns=["origin", "site", "slots", "changed", "now_missing"]).to_csv(
        OUT / "imputation_prefixes.csv", index=False
    )


def ensemble_transform(panel, origins):
    """Compare order of averaging on archived Celsius temperature knots, before any half-hour interpolation."""
    import pyarrow.dataset as ds

    dates = pd.DatetimeIndex([pd.Timestamp(o.target_day) for o in origins])
    run = (dates - pd.Timedelta(days=1)).tz_localize("UTC")
    rows = []
    for ym, runs in pd.Series(run).groupby(run.strftime("%Y-%m")):
        file = INTERIM_DIR / "forecast_ifs_ens" / f"{ym}.parquet"
        if not file.exists():
            continue
        filt = ds.field("run_time").isin(runs) & ds.field("site_code").isin(panel.sites)
        d = (
            ds.dataset(file)
            .to_table(columns=["site_code", "run_time", "valid_time", "t2m", "member"], filter=filt)
            .to_pandas()
        )
        local_day = d.valid_time.dt.tz_convert("Europe/London").dt.tz_localize(None).dt.normalize()
        target_day = d.run_time.dt.tz_localize(None).dt.normalize() + pd.Timedelta(days=1)
        d = d[local_day.eq(target_day)].dropna(subset=["t2m"]).copy()
        d["c"] = d.t2m.astype("float64") - 273.15
        keys = ["site_code", "run_time", "valid_time"]
        for term, base, sign in [("heating", 15.5, -1), ("cooling", 18, 1)]:
            d["hinge"] = np.maximum(sign * (d.c - base), 0)
            g = d.groupby(keys, observed=True).agg(
                members=("member", "nunique"), c=("c", "mean"), expected=("hinge", "mean")
            )
            g = g[g.members.eq(51)].copy()
            g["gap"] = g.expected - np.maximum(sign * (g.c - base), 0)
            rows.append(g.assign(term=term).reset_index())
    g = pd.concat(rows)
    summary = []
    for term, z in g.groupby("term"):
        summary.append(
            dict(
                term=term,
                site_knots=len(z),
                sites=z.site_code.nunique(),
                origins=z.run_time.nunique(),
                gap_gt_0_01c_pct=100 * (z.gap > 0.01).mean(),
                mean_gap_c=z.gap.mean(),
                max_gap_c=z.gap.max(),
                p95_gap_c=z.gap.quantile(0.95),
            )
        )
    pd.DataFrame(summary).to_csv(OUT / "ensemble_hinges.csv", index=False)


def constrained_value(price, a, b):
    n = len(price)
    identity = np.eye(n)
    zero = np.zeros((n, n))
    # A mode bit per interval makes charging and discharging mutually exclusive.
    matrices = np.vstack(
        [
            np.column_stack([a, np.zeros((len(b), n))]),
            np.block([identity, zero, -identity]),
            np.block([zero, identity, identity]),
            np.r_[a[n - 1], np.zeros(n)][None, :],
        ]
    )
    upper = np.r_[b, np.zeros(n), np.ones(n), 0.0]
    lower = np.r_[np.full(len(upper) - 1, -np.inf), 0.0]
    res = milp(
        c=np.r_[price, -price, np.zeros(n)] * 0.5 / 100,
        bounds=Bounds(0, np.ones(3 * n)),
        integrality=np.r_[np.zeros(2 * n), np.ones(n)],
        constraints=LinearConstraint(matrices, lower, upper),
        options={"mip_rel_gap": 1e-9},
    )
    if not res.success:
        raise ValueError(res.message)
    return -res.fun


def battery():
    # Rebuild the exact LP, exposing the gross charge/discharge hidden by its net-only return.
    rates = pd.read_parquet(INTERIM_DIR / "prices_agile.parquet")
    region = sorted(rates.region.unique())[0]
    g = rates[rates.region == region].set_index("datetime").sort_index().rate_exc_vat
    mask = g.index.tz_convert("Europe/London").year == 2025
    rows = []
    for d, p in g[mask].groupby(g[mask].index.tz_convert("Europe/London").date):
        if len(p) not in [46, 48, 50] or p.isna().any():
            continue
        a, b = flex._lp_matrices(len(p))
        c = np.r_[p, -p] * 0.5 / 100
        result = linprog(c, A_ub=a, b_ub=b, bounds=(0.0, 1.0), method="highs")
        assert result.success
        ch, dis = np.split(result.x, 2)
        simultaneous = (ch > 1e-7) & (dis > 1e-7)
        end = 0.5 * (flex.ROUND_TRIP * ch - dis).sum()
        fixed = (
            constrained_value(p.to_numpy(), a, b)
            if simultaneous.any() or end > 1e-7
            else -result.fun
        )
        assert fixed <= -result.fun + 1e-6
        rows.append(
            dict(
                day=d,
                region=region,
                archive_gbp_per_kw=-result.fun,
                feasible_gbp_per_kw=fixed,
                slots=len(p),
                negative=int((p < 0).sum()),
                simultaneous=int(simultaneous.sum()),
                soc_at_end_kwh_per_kw=end,
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "agile_arbitrage.csv", index=False)


def check_calibration(panel):
    from sense_energy.analysis import forecast_range as fr

    f = pd.read_parquet(REPORTS_DIR / "forecast_anatomy" / "forecasts_record_ifs.parquet")
    cube = fr.cube(f, panel)
    valid = np.isfinite(cube["y"])
    valid[: fr.WARM_UP] = False
    rows = []
    for method in fr.METHODS:
        lo, hi = fr.bounds(cube, method)
        ok = valid & np.isfinite(lo) & np.isfinite(hi)
        rows.append(
            dict(
                method=method,
                slots=ok.sum(),
                inverted=((lo > hi) & ok).sum(),
                lower_above_median=((lo > cube["q50"]) & ok).sum(),
                upper_below_median=((hi < cube["q50"]) & ok).sum(),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "calibrated_bounds.csv", index=False)


def decision_metrics(f, panel, cfg, clean):
    from sense_energy.analysis.trust_transfer import score_transfer

    def wide(values):
        return 2 * values.droplevel("origin").unstack("site_code").reindex(columns=panel.sites)

    load = wide(f.y)
    # Same hardware as the published thermal experiment, also when comparing label masks.
    hardware = 0.4 * panel.y_raw.loc[: cfg["train_end"], panel.sites].mean()
    preds = {name: wide(f[name]) for name in f if name != "y"}
    rows = []
    for tag, actual in [
        ("archived", load),
        ("original readings", load.where(clean.unstack().reindex_like(load))),
    ]:
        stats = score_transfer(actual, preds, panel.site_meta.trust_id, {}, hardware, split=tag)[
            "summary"
        ]
        rows.append(stats[stats.scope.eq("all")])
    pd.concat(rows).to_csv(OUT / "decision_metrics.csv", index=False)


def main(replay):
    OUT.mkdir(exist_ok=True)
    cfg = load_config("code/configs/experiments/poc.yaml")
    panel = poc.load_panel(cfg)
    origins = poc.make_origins(
        panel, cfg, cfg["test_start"], cfg["test_end"], cfg["origin_stride_days"]
    )
    f = archive(panel, origins)
    if replay:
        strict = (
            pd.read_parquet(OUT / "completed_interval_chronos.parquet")
            .pivot(index=KEY, columns="arm", values="point")
            .add_prefix("strict_")
        )
        if not strict.index.equals(f.index):
            raise ValueError("Replay keys differ")
        f = f.join(strict)
        for name in ["timestral", "t0gamma"]:
            other = OUT / f"completed_interval_{name}.parquet"
            strict = pd.read_parquet(other).pivot(index=KEY, columns="arm", values="point")
            if not strict.index.equals(f.index):
                raise ValueError(f"Unmatched {name} replay")
            f = f.join(strict.add_prefix("strict_" + name + "_"))
    contrasts(f, panel, replay)
    geography(panel, cfg)
    details = issue_inputs(panel, origins, cfg)
    clean, counts = label_quality(panel, origins)
    if replay:
        decision_metrics(f, panel, cfg, clean)
    obs = f.join(clean).dropna()
    if replay:
        contrasts(
            obs[obs.no_estimated_or_interpolated].drop(columns="no_estimated_or_interpolated"),
            panel,
            True,
            "original_labels_",
        )
    scores = []
    original_sites = (
        obs.loc[obs.no_estimated_or_interpolated].index.get_level_values("site_code").unique()
    )
    for only, sub in [
        ("archived", obs),
        (
            "archived labels on original-reading sites",
            obs[obs.index.get_level_values("site_code").isin(original_sites)],
        ),
        ("exclude flagged labels", obs[obs.no_estimated_or_interpolated]),
    ]:
        for arm in [s for s in f if s != "y"]:
            se = (sub[arm] - sub.y).abs().groupby("site_code").sum() / sub.y.groupby(
                "site_code"
            ).sum()
            scores.append(
                dict(
                    arm=arm,
                    labels=only,
                    site_nmae_pct=100 * se.mean(),
                    slots=len(sub),
                    sites=int(se.notna().sum()),
                )
            )
    pd.DataFrame(scores).to_csv(OUT / "label_sensitivity.csv", index=False)
    details.update(counts)
    imputation_probe(origins, cfg, panel.sites)
    check_calibration(panel)
    battery()
    ensemble_transform(panel, origins)
    (OUT / "inputs.json").write_text(json.dumps(details, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-replay", action="store_true")
    main(parser.parse_args().with_replay)
