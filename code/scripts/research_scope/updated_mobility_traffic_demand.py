"""Fuse archived issued weather, mobility and road traffic on matched hospital days."""

import json

import mobility_origin_forecast as wx_source
import numpy as np
import pandas as pd
from mobility_overlap_footfall import visit_lags
from traffic_webtris import JOIN, public_daily
from updated_mobility import DATA_DIR, DATES, OUT, calendar, evaluate, ridge, source


def main():
    v, _, _, matched = source()
    eligible = pd.read_csv(OUT / "elasticities.csv").site_code.unique()
    links = pd.read_parquet(JOIN).dropna(subset=["detector_id"])
    links = (
        links.loc[links.site_code.isin(eligible), ["site_code", "detector_id", "distance_km"]]
        .drop_duplicates()
        .set_index("site_code")
        .sort_index()
    )
    assert links.index.is_unique and links.distance_km.le(5).all()
    sites = list(links.index)
    wx_source.DATES = DATES[DATES >= "2024-03-01"]
    weather = {
        k: d.set_axis(sites, axis=1)
        for k, d in wx_source.daily_weather(pd.DataFrame({"site_code": sites})).items()
    }
    raw = pd.read_parquet(DATA_DIR / "processed/elec/site/wide_raw.parquet", columns=sites)
    days = raw.index.tz_convert("Europe/London").tz_localize(None).normalize()
    g = raw.groupby(days)
    expected = pd.Series(
        [
            (d + pd.DateOffset(days=1)).tz_localize("Europe/London")
            - d.tz_localize("Europe/London")
            for d in DATES
        ],
        index=DATES,
    ) / pd.Timedelta(minutes=30)
    valid = g.count().eq(expected, axis=0) & g.min().ge(0) & g.sum().gt(0)
    outcomes = {
        "daily_kwh": g.sum().where(valid).reindex(DATES),
        "peak_kw": (2 * g.max()).where(valid).reindex(DATES),
    }
    visits_hat = pd.concat(
        [
            pd.read_parquet(p, columns=["id", "day", "m_base"])
            for p in (OUT / "visit_models/t0gamma").glob("*.parquet")
        ]
    ).pivot(index="day", columns="id", values="m_base")
    flow = {}
    for counter in links.detector_id.unique():
        flow[counter] = (
            public_daily(str(counter))
            .set_index("day")[["vehicles", "historical_vehicles"]]
            .reindex(DATES)
        )
    for experiment in ("lagged_visits", "forecast_visits", "forecast_visits_recent_traffic"):
        results = []
        for s in sites:
            visits = v[matched[s]]
            road = flow[links.loc[s, "detector_id"]]
            traffic = np.log1p(road.historical_vehicles).rename("usual_log_traffic").to_frame()
            if experiment == "forecast_visits_recent_traffic":
                traffic["recent_log_traffic"] = np.log1p(road.vehicles.shift(2))
            for target, panel in outcomes.items():
                y = panel[s]
                history = calendar().join(visit_lags(y))
                base = history.assign(temp=weather["temperature"][s], rain=weather["rain"][s])
                base = base.assign(
                    heating=(14 - base.temp).clip(lower=0), cooling=(base.temp - 20).clip(lower=0)
                )
                mobility = (
                    visit_lags(visits).add_prefix("vis_")
                    if experiment == "lagged_visits"
                    else visits_hat[matched[s]].rename("forecast_visits")
                )
                arms = {
                    "base": base,
                    "history_calendar": history,
                    "mobility": base.join(mobility),
                    "traffic": base.join(traffic),
                    "combined": base.join(mobility).join(traffic),
                }
                results.extend(ridge(y, arms, s, target))
        r = pd.concat(results, ignore_index=True)
        name = "fusion_" + experiment
        evaluate([r], name)
        for ref, added in [("mobility", "traffic_added"), ("traffic", "mobility_added")]:
            pair = r[["day", "id", "actual", "target", "m_" + ref, "m_combined"]].rename(
                columns={"m_" + ref: "m_base"}
            )
            evaluate([pair], name + "_" + added)
        coverage = (
            r.groupby("target")
            .agg(
                sites=("id", "nunique"),
                first=("day", "min"),
                last=("day", "max"),
                site_days=("id", "size"),
            )
            .astype(str)
            .to_dict("index")
        )
        (OUT / (name + "_coverage.json")).write_text(json.dumps(coverage, indent=2))
    print(
        "Hospitals, distinct counters, median and max km:",
        len(links),
        links.detector_id.nunique(),
        links.distance_km.median(),
        links.distance_km.max(),
    )


if __name__ == "__main__":
    main()
