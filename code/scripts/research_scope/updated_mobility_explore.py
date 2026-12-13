"""Describe the expanded delivery, cluster venues and estimate matched weather-event responses."""

import argparse
import json
from zipfile import ZipFile

import geopandas as gp
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import BallTree
from sklearn.preprocessing import StandardScaler
from updated_mobility import DATA_DIR, DATES, OUT, ZIP, source, table

from sense_energy.analysis.weather_events import heat_thresholds, site_events
from sense_energy.data.strikes import strike_days
from sense_energy.experiments.features import _holiday_set


def clusters(x, label, scale=True):
    x = x.dropna()
    a = StandardScaler().fit_transform(x) if scale else x.to_numpy()
    rows = []
    candidates = {}
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=20, random_state=20261126).fit(a)
        score = silhouette_score(
            a, km.labels_, sample_size=min(1600, len(x)), random_state=20261126
        )
        candidates[k] = km.labels_
        rows.append(dict(analysis=label, k=k, silhouette=score))
    best = max(rows, key=lambda r: r["silhouette"])
    groups = pd.Series(candidates[best["k"]], index=x.index, name="cluster")
    cent = x.groupby(groups).median()
    cent.insert(0, "venues", groups.value_counts())
    cent.to_csv(OUT / f"clusters_{label}.csv")
    return rows, groups


def summarize_events(obs):
    out = []
    rng = np.random.default_rng(20261126)
    draws = (rng.integers(len(DATES), size=(2000, 27))[:, :, None] + np.arange(14)).reshape(
        2000, -1
    )[:, : len(DATES)] % len(DATES)
    for keys, g in obs.groupby(["cohort", "outcome", "kind", "stage"]):
        d = g.groupby("day").log_ratio.agg(["sum", "count"]).reindex(DATES).fillna(0)
        num = d["sum"].to_numpy()[draws].sum(1)
        den = d["count"].to_numpy()[draws].sum(1)
        boot = np.expm1(num[den > 0] / den[den > 0]) * 100
        out.append(
            dict(
                zip(["cohort", "outcome", "kind", "stage"], keys, strict=True),
                sites=g.fid.nunique(),
                site_days=len(g),
                calendar_days=g.day.nunique(),
                spells=g[["fid", "start"]].drop_duplicates().shape[0],
                change_pct=np.expm1(g.log_ratio.mean()) * 100,
                lo=np.quantile(boot, 0.025),
                hi=np.quantile(boot, 0.975),
            )
        )
    return pd.DataFrame(out)


def main(heat_offset=0.0, event_type=None, time_windows=False):
    v, mvp, join, matched = source()
    stable = v.loc[:, v.count() >= 330]
    eda = dict(
        site_days=int(v.count().sum()),
        recorded_visits=int(v.sum().sum()),
        site_median_daily_visits=stable.median().median(),
        weekend_to_weekday_median=(
            stable.loc[DATES.dayofweek >= 5].mean() / stable.loc[DATES.dayofweek < 5].mean()
        ).median(),
        stable_sites=stable.shape[1],
        q10_median=stable.median().quantile(0.1),
        q90_median=stable.median().quantile(0.9),
    )
    monthly = stable.groupby(DATES.month).mean().div(stable.mean(), axis=1)
    monthly.median(axis=1).rename("median_ratio_to_site_year").to_csv(
        OUT / "monthly_visitation.csv"
    )
    weekday = stable.groupby(DATES.dayofweek).mean().div(stable.mean(), axis=1).T
    weekday.columns = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
    rows, behavior = clusters(weekday, "weekday", False)
    with ZipFile(ZIP) as z:
        for sector in ["nhs", "unis"]:
            fs = [
                table(z, f"ec_{sector}_{t}").set_index("fid").add_prefix(t + "_")
                for t in ["agebands", "styles", "income"]
                + (["travel_distance"] if sector == "nhs" else [])
            ]
            x = pd.concat(fs, axis=1).dropna()
            rs, prof = clusters(x, sector + "_profile")
            rows.extend(rs)
            if sector == "nhs":
                b = pd.concat([behavior, prof], axis=1, join="inner")
                eda["behavior_profile_adjusted_rand"] = adjusted_rand_score(
                    b.iloc[:, 0], b.iloc[:, 1]
                )
    pd.DataFrame(rows).to_csv(OUT / "cluster_selection.csv", index=False)
    # For the national weather extension, only assign a weather proxy within 25 km.
    g = gp.read_file("zip://" + str(ZIP) + "!nhs_polygons_2026_04_04.gpkg")
    with ZipFile(ZIP) as z:
        g = g.merge(
            table(z, "ec_nhs_ids"),
            left_on="MERGED_POLY_ID",
            right_on="merged_poly_id",
            validate="one_to_one",
        )
    pt = g.to_crs(27700).geometry.representative_point().to_crs(4326)
    geo = pd.read_parquet(DATA_DIR / "geo/sites_geo.parquet").set_index("site_code")
    weather = pd.read_parquet(DATA_DIR / "interim/weather_daily.parquet")
    weather = weather[weather.date.dt.year == 2024]
    stations = geo.loc[geo.index.intersection(weather.site_code.unique())].dropna(
        subset=["latitude", "longitude"]
    )
    dist, ind = BallTree(np.radians(stations[["latitude", "longitude"]]), metric="haversine").query(
        np.radians(np.c_[pt.y, pt.x])
    )
    proxies = pd.DataFrame(
        dict(fid=g.fid, site=stations.index.to_numpy()[ind[:, 0]], km=dist[:, 0] * 6371)
    )
    proxy = proxies[proxies.km <= 25].set_index("fid").site.to_dict()
    eda["national_weather_proxy_sites"] = len(proxy)
    th = heat_thresholds()
    ev = site_events(weather, th, heat_offset=heat_offset).rename(columns={"type": "kind"})
    print("events", ev.columns.tolist(), flush=True)
    day = pd.read_parquet(DATA_DIR / "processed/elec/site/wide_raw.parquet") * 2
    local = day.index.tz_convert("Europe/London").tz_localize(None).normalize()
    cnt = day.groupby(local).count()
    power = day.groupby(local).mean().where(cnt >= 44).reindex(DATES)
    peak = day.groupby(local).max().where(cnt >= 44).reindex(DATES)
    windows = {}
    if time_windows:
        hour = day.index.tz_convert("Europe/London").hour
        for label, mask in [
            ("night_00_06_kw", hour < 6),
            ("day_08_18_kw", (hour >= 8) & (hour < 18)),
        ]:
            frame = day.loc[mask]
            groups = frame.groupby(local[mask])
            complete = groups.count().eq(groups.size(), axis=0)
            windows[label] = groups.mean().where(complete).reindex(DATES)
    hol = DATES.isin(pd.DatetimeIndex(sorted(_holiday_set([2024]))))
    obs = []
    sensitivity = []
    action = DATES.isin(strike_days().date)
    christmas = ((DATES.month == 12) & (DATES.day >= 24)) | ((DATES.month == 1) & (DATES.day <= 1))
    for cohort, maps in [
        ("nearby_weather", proxy),
        ("meter_match", {int(fid): s for s, fid in matched.items() if s in power}),
    ]:
        if time_windows and cohort != "meter_match":
            continue
        for fid, s in maps.items():
            targets = {"visits": v[fid]}
            if cohort == "meter_match":
                targets.update(mean_kw=power[s], peak_kw=peak[s])
            if time_windows:
                targets = {label: w[s] for label, w in windows.items()}
            events = ev[
                ev.site_code.eq(s)
                & ev.kind.isin([event_type] if event_type else ["heatwave", "cold spell"])
            ]
            blocked = np.zeros(len(DATES), bool)
            for e in events.itertuples():
                blocked |= (e.start - pd.Timedelta(days=3) <= DATES) & (
                    e.end + pd.Timedelta(days=3) >= DATES
                )
            for e in events.itertuples():
                spell = (e.start <= DATES) & (e.end >= DATES)
                stages = {
                    "pre_1_to_3": (e.start - pd.Timedelta(days=3) <= DATES) & (e.start > DATES),
                    "during": spell,
                    "after_1_to_3": (e.end < DATES) & (e.end + pd.Timedelta(days=3) >= DATES),
                }
                for stage, mask in stages.items():
                    for i in np.flatnonzero(mask):
                        ctrl = (
                            (abs((DATES - DATES[i]).days) <= 28)
                            & (DATES.dayofweek == DATES[i].dayofweek)
                            & (hol == hol[i])
                            & ~blocked
                        )
                        for outcome, y in targets.items():
                            actual = y.iloc[i]
                            sample = y[ctrl & (y > 0)]
                            if len(sample) < 2 or pd.isna(actual) or actual <= 0:
                                continue
                            if not action[i] and not christmas[i]:
                                clean_sample = y[ctrl & ~action & ~christmas & (y > 0)]
                                if len(clean_sample) >= 2:
                                    sensitivity.append(
                                        dict(
                                            cohort=cohort,
                                            fid=fid,
                                            day=DATES[i],
                                            start=e.start,
                                            stage=stage,
                                            kind=e.kind,
                                            outcome=outcome,
                                            log_ratio=np.log(actual / clean_sample.median()),
                                        )
                                    )
                            obs.append(
                                dict(
                                    cohort=cohort,
                                    fid=fid,
                                    day=DATES[i],
                                    start=e.start,
                                    stage=stage,
                                    kind=e.kind,
                                    outcome=outcome,
                                    log_ratio=np.log(actual / sample.median()),
                                )
                            )
    records = pd.DataFrame(obs)
    if time_windows:
        summarize_events(records).to_csv(OUT / "event_time_of_day.csv", index=False)
        return
    if event_type:
        label = event_type.replace(" ", "_")
        if not records.empty:
            summarize_events(records).to_csv(OUT / f"event_{label}.csv", index=False)
        else:
            pd.DataFrame(
                columns=[
                    "cohort",
                    "outcome",
                    "kind",
                    "stage",
                    "sites",
                    "site_days",
                    "calendar_days",
                    "spells",
                    "change_pct",
                    "lo",
                    "hi",
                ]
            ).to_csv(OUT / f"event_{label}.csv", index=False)
        return
    if heat_offset:
        summarize_events(records.query('kind == "heatwave"')).to_csv(
            OUT / "event_heat_minus_one_degree.csv", index=False
        )
        return
    by_cluster = records[records.outcome.eq("visits") & records.stage.eq("during")].copy()
    by_cluster["cluster"] = by_cluster.fid.map(behavior)
    by_cluster = by_cluster.dropna(subset=["cluster"])
    by_cluster["cohort"] = (
        by_cluster.cohort + "_weekday_cluster_" + by_cluster.cluster.astype(int).astype(str)
    )
    summarize_events(by_cluster).to_csv(OUT / "event_weekday_clusters.csv", index=False)
    summarize_events(pd.DataFrame(sensitivity)).to_csv(
        OUT / "event_no_strikes_christmas.csv", index=False
    )
    events_out = summarize_events(records)
    events_out.to_csv(OUT / "event_response.csv", index=False)
    (OUT / "eda.json").write_text(json.dumps(eda, indent=2, default=float))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--heat-minus-one-degree", action="store_true")
    parser.add_argument("--event-type", choices=["high wind", "heavy rain", "snow"])
    parser.add_argument("--time-windows", action="store_true")
    args = parser.parse_args()
    main(float(args.heat_minus_one_degree), args.event_type, args.time_windows)
