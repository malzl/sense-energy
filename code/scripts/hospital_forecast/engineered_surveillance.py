"""Release-vintage respiratory features for a chronological hospital electricity forecast.

Each forecast uses only earlier UKHSA publications. Positivity percentages refer to
reported tests; the auxiliary model forecasts this measured series. Use --fit-only
to run leads independently, then --score-only to combine on common site support.
"""

import argparse
import json

import numpy as np
import pandas as pd
from design import DATES, load
from horizon_baselines import features, fit_quantiles, manifest
from horizon_design import LEADS, TZ
from horizon_weather import temperature
from scipy.special import expit
from surveillance import ARCHIVE, VIRUSES
from windows import save_predictions

from sense_energy.config import DATA_DIR

AREAS = {
    "North West": "North of England",
    "North East": "North of England",
    "Yorkshire and The Humber": "North of England",
    "East Midlands": "Midlands and East of England",
    "West Midlands": "Midlands and East of England",
    "East of England": "Midlands and East of England",
    "South East": "South of England",
    "South West": "South of England",
    "London": "London",
}
ARMS = (
    "resp_season_area",
    "resp_control",
    "resp_raw",
    "resp_transformed",
    "resp_projected",
    "resp_projection_only",
)
COMPONENTS = ("resp_annual_only", "resp_area_only")


def release_states(records):
    """Build snapshots in availability order; revisions replace only already-published weeks."""
    observed = {}
    snapshots = []
    for available, new in records.groupby("available", sort=True):
        observed.update(dict(zip(new.week_start, new.positivity, strict=True)))
        weeks = sorted(observed)
        latest = weeks[-1]
        date = np.array(weeks, dtype="datetime64[D]")
        relative = (date - np.datetime64(latest.date())).astype(int)
        values = np.array([observed[w] for w in weeks])
        row = dict(
            available=available,
            week_start=latest,
            raw=values[-1],
            lag1=observed.get(latest - pd.Timedelta(weeks=1), np.nan),
            lag4=observed.get(latest - pd.Timedelta(weeks=4), np.nan),
        )
        # Compare with actual releases near this week of year one or two years earlier.
        season = (np.abs(relative + 364) <= 21) | (np.abs(relative + 728) <= 21)
        row["season_anomaly"] = (
            values[-1] - np.median(values[season]) if season.sum() >= 3 else np.nan
        )
        # A local linear smoother on the empirical log odds of positivity with trailing six-week support.
        # Ridge shrinks the slope to zero for sparse weeks. The outward trend is damped below.
        recent = relative >= -42
        row.update(loglevel=np.nan, slope=np.nan, innovation=np.nan)
        if recent.sum() >= 3:
            t = relative[recent] / 7
            weight = np.exp(relative[recent] / 21)
            design = np.column_stack([np.ones(len(t)), t])
            log_y = np.log((values[recent] + 0.5) / (100.5 - values[recent]))
            gram = design.T @ (design * weight[:, None]) + np.diag([0.0, 1.0])
            level, slope = np.linalg.solve(gram, design.T @ (weight * log_y))
            row.update(loglevel=level, slope=slope, innovation=log_y[-1] - level)
        snapshots.append(row)
    states = pd.DataFrame(snapshots)
    assert (states.week_start + pd.Timedelta(days=6) < states.available).all()
    return states


def issue_features(frame, lead, table):
    """Return one row per original forecast issue-site, and first-stage verification keys."""
    geo = pd.read_parquet(DATA_DIR / "geo/sites_geo.parquet").set_index("site_code")
    issue = frame.issue.dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    keys = pd.DataFrame(
        {"area": frame.site.map(geo.region_ons).map(AREAS).fillna("Unknown"), "issue": issue}
    )
    pairs = keys.drop_duplicates().reset_index(drop=True)
    pairs["day"] = pairs.issue + pd.Timedelta(days=lead)
    pairs["week"] = pairs.day - pd.to_timedelta(pairs.day.dt.dayofweek, unit="D")
    look = {}
    auxiliary = []
    for (region, virus), series in table.groupby(["region", "virus"]):
        states = release_states(series)
        first = (
            series.sort_values("available").drop_duplicates("week_start").set_index("week_start")
        )
        # Work once per unique issue date in this region and archive.
        use = pairs if region == "England" else pairs[pairs.area.eq(region)]
        use = use[["issue", "day", "week"]].drop_duplicates().sort_values("issue")
        if use.empty:
            continue
        matched = pd.merge_asof(use, states, left_on="issue", right_on="available")
        age = (matched.issue - matched.week_start).dt.days
        fresh = age.between(0, 27)
        if not (matched.loc[fresh, "available"] <= matched.loc[fresh, "issue"]).all():
            raise ValueError("A future surveillance release entered a feature")
        fields = matched[["raw", "lag1", "lag4", "season_anomaly", "slope", "innovation"]].where(
            fresh
        )
        fields["age"] = age.where(fresh)
        extrapolate = (matched.week - matched.week_start).dt.days / 7
        # Integrated exp(-t/2) limits the accumulated slope to two weeks of linear growth.
        trend = 2 * (-np.expm1(-extrapolate / 2))
        projection = np.clip(101 * expit(matched.loglevel + trend * matched.slope) - 0.5, 0, 100)
        fields["projected"] = projection.where(fresh)
        fields.index = matched.issue
        look[region, virus] = fields
        verify = pd.DataFrame(
            {
                "day": matched.day,
                "issue": matched.issue,
                "week": matched.week,
                "last_week": matched.week_start,
                "available": matched.available,
                "verification_available": matched.week.map(first.available),
                "actual": matched.week.map(first.positivity),
                "current": fields.raw.to_numpy(),
                "projected": fields.projected.to_numpy(),
                "region": region,
                "virus": virus,
            }
        )
        if (verify.verification_available <= verify.issue).any():
            raise ValueError("A forecast verifying week was already public")
        auxiliary.append(verify)
    base = {}
    raw, transformed, projected = {}, {}, {}
    stamp = pairs.day.dt.dayofyear.to_numpy() / 365.25
    for harmonic in (1, 2):
        angle = 2 * np.pi * harmonic * stamp
        base[f"year_sin{harmonic}"] = np.sin(angle)
        base[f"year_cos{harmonic}"] = np.cos(angle)
    for i, area in enumerate(sorted(set(AREAS.values()))):
        base[f"reporting_region_{i}"] = pairs.area.eq(area).to_numpy(float)
    for virus in VIRUSES:
        for location in ("national", "regional"):
            name = virus + "_" + location
            national = look["England", virus]
            if location == "national":
                d = national.reindex(pairs.issue).reset_index(drop=True)
            else:
                d = pd.DataFrame(np.nan, index=pairs.index, columns=national.columns)
                for region, indices in pairs.groupby("area").groups.items():
                    if (region, virus) in look:
                        d.loc[indices] = (
                            look[region, virus].reindex(pairs.issue.iloc[indices]).to_numpy()
                        )
            raw[name + "_current"] = d.raw
            # Hold publication and missingness patterns fixed across all four fitted arms.
            base[name + "_age"] = d.age
            for field in ("lag1", "lag4", "season_anomaly", "slope"):
                base[name + "_" + field + "_present"] = d[field].notna()
            for field in ("lag1", "lag4", "season_anomaly", "slope", "innovation"):
                transformed[name + "_" + field] = d[field]
            projected[name + "_projection"] = d.projected
        transformed[virus + "_region_minus_england"] = (
            raw[virus + "_regional_current"] - raw[virus + "_national_current"]
        )
    block = pd.DataFrame({**base, **raw, **transformed, **projected}, dtype="float32")
    index = pd.MultiIndex.from_frame(keys[["area", "issue"]])
    block.index = pd.MultiIndex.from_frame(pairs[["area", "issue"]])
    aligned = block.reindex(index).set_axis(frame.index)
    return (
        aligned,
        (list(base), list(raw), list(transformed), list(projected)),
        pd.concat(auxiliary, ignore_index=True),
    )


def fit(study, lead, threads, arms):
    out, k, a = load(study)
    destination = out / "engineering" / f"d{lead:02d}"
    destination.mkdir(parents=True, exist_ok=True)
    frame = manifest(study, k, a, lead, out)
    x, _, scale, y, valid = features(frame, a)
    if lead in (1, 2):
        temp = temperature(frame, a, lead).ravel()
        x["issued_temperature"] = temp
        x["heating_degree"] = np.maximum(15.5 - temp, 0)
        x["cooling_degree"] = np.maximum(temp - 18.0, 0)
    v = pd.read_parquet(ARCHIVE / "vintages.parquet")
    f, stages, aux = issue_features(frame, lead, v)
    # Isolate regular calendar season and static geography from publication timing.
    location_season = [c for c in stages[0] if c.startswith(("year_", "reporting_region_"))]
    control, raw, transformed, projections = stages
    combined = {
        "resp_season_area": location_season,
        "resp_annual_only": [c for c in location_season if c.startswith("year_")],
        "resp_area_only": [c for c in location_season if c.startswith("reporting_region_")],
        "resp_control": control,
        "resp_raw": control + raw,
        "resp_transformed": control + raw + transformed,
        "resp_projected": control + raw + transformed + projections,
        "resp_projection_only": control + projections,
    }
    # This gate uses only the training subset. A constant training feature cannot help a tree.
    base = list(x)
    new = pd.DataFrame(np.repeat(f.to_numpy(), 50, axis=0), columns=f.columns)
    x = pd.concat([x, new], axis=1)
    varying = f.loc[frame.split.eq("train")].nunique(dropna=False).gt(1)
    for arm in arms:
        cols = base + [c for c in combined[arm] if varying[c]]
        q, metadata = fit_quantiles(x[cols], scale, y, valid, frame, threads)
        save_predictions(destination, arm, q)
        metadata["features"] = cols.copy()
        (destination / (arm + "_fit.json")).write_text(
            json.dumps(metadata, default=float, indent=2)
        )
        print(study, lead, arm, len(cols), flush=True)
    if set(arms).issubset(COMPONENTS):
        return
    # Auxiliary verification avoids overweighting a region simply because it has more hospitals.
    schedule = frame[frame.scheduled.eq(True) & frame.split.eq("test")].day.unique()
    aux = aux[aux.day.isin(schedule)].dropna(subset=["current", "projected", "actual"])
    aux["persistence_absolute_error"] = (aux.current - aux.actual).abs()
    aux["projection_absolute_error"] = (aux.projected - aux.actual).abs()
    aux["location"] = np.where(aux.region.eq("England"), "national", "regional")
    rows = []
    for (location, virus), group in aux.groupby(["location", "virus"]):
        rows.append(
            dict(
                lead=lead,
                location=location,
                virus=virus,
                forecasts=len(group),
                target_weeks=group.week.nunique(),
                forecast_days=group.day.nunique(),
                regions=group.region.nunique(),
                persistence_mae_pp=group.persistence_absolute_error.mean(),
                projection_mae_pp=group.projection_absolute_error.mean(),
            )
        )
    pd.DataFrame(rows).to_csv(destination / "resp_projection_validation.csv", index=False)
    coverage = []
    for split in ("train", "validation", "test"):
        mask = frame.split.eq(split)
        if split == "test":
            mask &= frame.scheduled.eq(True)
        for group, columns in zip(("levels", "transforms", "projections"), stages[1:], strict=True):
            for col in columns:
                covered = mask & f[col].notna()
                coverage.append(
                    dict(
                        lead=lead,
                        split=split,
                        stage=group,
                        feature=col,
                        site_days=int(mask.sum()),
                        available_site_days=int(covered.sum()),
                        available_pct=100 * covered.sum() / mask.sum(),
                        dates=int(frame.loc[mask, "day"].nunique()),
                        dates_with_data=int(frame.loc[covered, "day"].nunique()),
                    )
                )
    pd.DataFrame(coverage).to_csv(destination / "resp_feature_coverage.csv", index=False)


def activity_groups(frame, test, series):
    # Take the percentile over distinct training issue dates, giving every forecast date equal weight.
    states = release_states(series)
    dates = frame.issue.dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    days = pd.DataFrame({"issue": dates.unique()}).sort_values("issue")
    v = pd.merge_asof(days, states, left_on="issue", right_on="available").set_index("issue")
    fresh = (v.index.to_series() - v.week_start).dt.days.between(0, 27)
    raw = v.raw.where(fresh)
    upper = raw.reindex(dates[frame.split.eq("train")].unique()).quantile(0.8)
    observed = raw.reindex(dates[frame.split.eq("test")]).to_numpy()
    return {
        "published national influenza": test.scheduled & np.isfinite(observed),
        "high published national influenza": test.scheduled & (observed >= upper),
        "December to February": test.scheduled & test.day.dt.month.isin([12, 1, 2]),
    }, upper


def projection_contrasts(trace):
    """Resample jointly across regions using four-week blocks of outcome weeks."""
    scored = trace.dropna(subset=["actual", "projected", "current"]).copy()
    scored["location"] = np.where(scored.region.eq("England"), "national", "regional")
    scored["difference"] = abs(scored.projected - scored.actual) - abs(
        scored.current - scored.actual
    )
    anchor = trace.week.min()
    scored["block"] = (scored.week - anchor).dt.days // 28
    rows = []
    for (lead, location, virus), z in scored.groupby(["lead", "location", "virus"]):
        cells = z.groupby("block").difference.agg(["sum", "count"])
        n = len(cells)
        bounds = [np.nan, np.nan]
        if n >= 4:
            draws = np.random.default_rng(413).multinomial(n, np.full(n, 1 / n), size=999)
            estimates = (draws @ cells["sum"].to_numpy()) / (draws @ cells["count"].to_numpy())
            bounds = np.quantile(estimates, [0.025, 0.975])
        rows.append(
            dict(
                lead=lead,
                location=location,
                virus=virus,
                forecasts=len(z),
                regions=z.region.nunique(),
                target_weeks=z.week.nunique(),
                issue_days=z.issue.nunique(),
                blocks=n,
                block_days=28,
                change_mae_pp=z.difference.mean(),
                lo=bounds[0],
                hi=bounds[1],
            )
        )
    return pd.DataFrame(rows)


def score(study, leads):
    from engineered_scores import SitePanel

    out, k, a = load(study)
    destination = out / "engineering"
    test = k[k.split.eq("test")].reset_index(drop=True)
    panel = SitePanel(test, a)
    reports = pd.read_parquet(ARCHIVE / "vintages.parquet")
    flu = reports.query("region=='England' and virus=='flu'")
    inpatient = test.site.map(pd.read_csv(out / "roster.csv").set_index("site").inpatient)
    if inpatient.isna().any():
        raise ValueError("An electricity site is missing from the clinical roster")
    summaries, contrasts, regimes, regime_paired, sites = [], [], [], [], []
    traces = []
    vintage_support = []
    for h in leads:
        folder = destination / f"d{h:02d}"
        ref_name = "lgb_q_weather" if h in (1, 2) else "lgb_q_calendar"
        archive = out / "horizons" / f"d{h:02d}" / (ref_name + ".npy")
        grids = {ref_name: archive, **{arm: folder / (arm + ".npy") for arm in ARMS}}
        frame = manifest(study, k, a, h, out)
        selection, threshold = activity_groups(frame, test, flu)
        selection["inpatient sites"] = test.scheduled & inpatient
        selection["other clinical sites"] = test.scheduled & ~inpatient
        _, _, trace = issue_features(frame, h, reports)
        release_days = frame[["day", "split", "scheduled"]].drop_duplicates("day")
        trace = trace.merge(release_days, on="day", validate="many_to_one")
        trace = trace[trace.split.ne("test") | trace.scheduled.eq(True)].copy()
        traces.append(
            trace[trace.split.eq("test")].drop(columns=["split", "scheduled"]).assign(lead=h)
        )
        for (split, region, virus), part in trace.groupby(["split", "region", "virus"]):
            observed = part[part.current.notna()]
            ages = (observed.issue - observed.last_week).dt.days
            vintage_support.append(
                dict(
                    lead=h,
                    split=split,
                    region=region,
                    virus=virus,
                    target_dates=len(part),
                    dates_with_current=len(observed),
                    report_weeks=observed.last_week.nunique(),
                    distinct_releases=observed.available.nunique(),
                    median_age_since_week_start_days=ages.median(),
                )
            )

        panels = {
            "scheduled": panel,
            **{name: SitePanel(test, a, selection=z) for name, z in selection.items() if z.any()},
        }
        for group, subset in panels.items():
            blocks = {}
            for arm, path in grids.items():
                summary, blocks[arm] = subset.evaluate(np.load(path, mmap_mode="r"))
                if group == "scheduled":
                    summaries.append(dict(lead=h, model=arm, **summary))
                    denominator = subset.total.sum(0)
                    n = subset.n.sum(0)
                    for i in np.flatnonzero(subset.active):
                        site_scores = {
                            metric: 100 * blocks[arm][metric][:, i].sum() / denominator[i]
                            for metric in ("site_ncrps", "site_nmae", "site_bias")
                        }
                        sites.append(
                            dict(
                                lead=h,
                                model=arm,
                                site=subset.names[i],
                                readings=int(n[i]),
                                coverage80=100 * blocks[arm]["coverage80"][:, i].sum() / n[i],
                                **site_scores,
                            )
                        )
                else:
                    regimes.append(
                        dict(lead=h, group=group, model=arm, flu_threshold_pct=threshold, **summary)
                    )
            previous = ref_name
            for arm in ARMS:
                for ref in dict.fromkeys((previous, "resp_control", "resp_raw", ref_name)):
                    if ref == arm or (ref in ARMS and ARMS.index(ref) > ARMS.index(arm)):
                        continue
                    for entry in subset.compare(blocks[arm], blocks[ref]):
                        record = dict(lead=h, model=arm, reference=ref, **entry)
                        if group == "scheduled":
                            contrasts.append(record)
                        else:
                            regime_paired.append(dict(group=group, **record))
                previous = arm
    for name, rows in [
        ("resp_scores", summaries),
        ("resp_paired", contrasts),
        ("resp_regimes", regimes),
        ("resp_regime_paired", regime_paired),
        ("resp_by_site", sites),
        ("resp_vintage_support", vintage_support),
    ]:
        pd.DataFrame(rows).to_csv(destination / (name + ".csv"), index=False)
    trace = pd.concat(traces, ignore_index=True)
    trace.to_csv(destination / "resp_projection_trace.csv", index=False)
    projection_contrasts(trace).to_csv(destination / "resp_projection_paired.csv", index=False)
    for stem in ("resp_feature_coverage", "resp_projection_validation"):
        pd.concat(
            [pd.read_csv(destination / f"d{h:02d}" / (stem + ".csv")) for h in leads],
            ignore_index=True,
        ).to_csv(destination / (stem + ".csv"), index=False)


def structural_components(study):
    """Post hoc D14 contrasts dissect the annual-season and reporting-region control."""
    from engineered_scores import SitePanel

    out, k, a = load(study)
    test = k[k.split.eq("test")].reset_index(drop=True)
    panel = SitePanel(test, a)
    folder = out / "engineering"
    qpaths = {m: folder / "d14" / (m + ".npy") for m in [*COMPONENTS, "resp_season_area"]}
    qpaths["lgb_q_calendar"] = out / "horizons/d14/lgb_q_calendar.npy"
    estimates = []
    paired = []
    blocks = {}
    for m, path in qpaths.items():
        score, b = panel.evaluate(np.load(path, mmap_mode="r"))
        estimates.append(dict(lead=14, model=m, **score))
        blocks[m] = b
    for m, ref in [(m, "lgb_q_calendar") for m in [*COMPONENTS, "resp_season_area"]] + [
        ("resp_season_area", m) for m in COMPONENTS
    ]:
        paired.extend(
            dict(lead=14, model=m, reference=ref, **r)
            for r in panel.compare(blocks[m], blocks[ref])
        )
    pd.DataFrame(estimates).to_csv(folder / "resp_components_scores.csv", index=False)
    pd.DataFrame(paired).to_csv(folder / "resp_components_paired.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studies", choices=list(DATES), nargs="+", default=list(DATES))
    parser.add_argument("--leads", type=int, choices=LEADS, nargs="+", default=LEADS)
    parser.add_argument("--threads", type=int, default=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fit-only", action="store_true")
    mode.add_argument("--score-only", action="store_true")
    parser.add_argument("--fit-arms", choices=(*ARMS, *COMPONENTS), nargs="+")
    args = parser.parse_args()
    for study in args.studies:
        if not args.score_only:
            for lead in args.leads:
                fit(
                    study,
                    lead,
                    args.threads,
                    args.fit_arms or ((*ARMS, *COMPONENTS) if lead == 14 else ARMS),
                )
        if not args.fit_only:
            score(study, args.leads)
            if 14 in args.leads:
                structural_components(study)
