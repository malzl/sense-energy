"""Build the 2024 daily import replay. Local time, D-1 16:30 issue, completed days through D-2."""

import mobility_origin_forecast as issued
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from traffic_webtris import JOIN, public_daily
from updated_mobility import DATES, OUT, calendar, source

from sense_energy.config import DATA_DIR
from sense_energy.experiments.forecast_probe import predict
from sense_energy.experiments.trust_transfer_models import _checkpoint
from sense_energy.features.thermal import join_daily

DEST = OUT / "demand_hierarchy"
ERIC = DATA_DIR / "external/eric_2022_23/site.csv"
GROUPS = {
    "General acute hospital": "Acute",
    "Specialist hospital (acute only)": "Acute",
    "Mental Health (including Specialist services)": "Mental health / learning disability",
    "Mental Health and Learning Disabilities": "Mental health / learning disability",
    "Learning Disabilities": "Mental health / learning disability",
    "Community hospital (with inpatient beds)": "Community",
    "Other inpatient": "Other / mixed inpatient",
    "Mixed service hospital": "Other / mixed inpatient",
}


def estate():
    raw = pd.read_csv(ERIC, encoding="latin1", low_memory=False).set_index("Site Code")
    assert raw.index.is_unique
    out = pd.DataFrame({"type": raw["Site Type"], "region": raw["Commissioning Region"]})
    for target, col in [
        ("area", "Gross internal floor area (m²)"),
        ("volume", "Site heated volume (m³)"),
        ("chp", "Fossil-fuel led CHP units operated on site (No.)"),
        ("led", "LED lighting coverage (%)"),
    ]:
        x = pd.to_numeric(raw[col].astype(str).str.replace(",", ""), errors="coerce")
        out[target] = x.where(x.gt(0) if target in ("area", "volume") else x.ge(0))
    out["hospital_type"] = out.type.map(GROUPS)
    return out


def freeze_roster(raw):
    local = raw.resample("D")
    n = local.size()
    y = local.sum().where(local.count().eq(n, axis=0) & local.min().ge(0) & local.sum().gt(0))
    y.index = y.index.tz_localize(None)
    pre = y.loc["2024-01":"2024-03"]
    sites = pre.count().loc[lambda x: x >= 60].index
    pre = pre[sites]
    reg = pd.read_parquet(DATA_DIR / "processed/elec/site/series_index.parquet").set_index(
        "series_id"
    )
    meta = reg.loc[sites, ["trust_id"]].join(estate())
    meta["scale"] = pre.median()
    # Cluster load shapes before evaluation. Weekends and overnight baseload separate profiles.
    weekend = pre.loc[pre.index.dayofweek >= 5].mean() / pre.loc[pre.index.dayofweek < 5].mean()
    hh = raw.loc["2024-01":"2024-03", sites]
    valid = pre.reindex(hh.index.tz_localize(None).normalize()).notna().to_numpy()
    hh = hh.where(valid)
    profile = hh.groupby(hh.index.hour).mean()
    night = profile.loc[0:4].mean() / profile.loc[9:16].mean()
    features = pd.DataFrame({"weekend_ratio": weekend, "night_ratio": night})
    labels = KMeans(n_clusters=3, n_init=30, random_state=27).fit_predict(features.rank(pct=True))
    centers = features.groupby(labels).mean().sort_values("night_ratio")
    names = dict(
        zip(
            centers.index,
            ["Lowest night/day", "Intermediate night/day", "Highest night/day"],
            strict=True,
        )
    )
    meta["cluster"] = pd.Series(labels, index=sites).map(names)
    return y[sites], meta.join(features)


def chronos_daily(y, dates):
    contexts, keys = [], []
    for day in dates:
        history = y.loc[day - pd.Timedelta(days=43) : day - pd.Timedelta(days=2)]
        assert len(history) == 42
        keep = history.count() >= 21
        contexts.extend(history.loc[:, keep].T.to_numpy("float32"))
        keys.extend((day, s) for s in y.columns[keep])
    pipe = _checkpoint("cuda", 4)
    q, _ = predict(pipe, np.asarray(contexts), 2, [0.5], batch_size=256)
    f = pd.Series(
        q[:, 1, 0], index=pd.MultiIndex.from_tuples(keys, names=["day", "site"]), name="chronos"
    )
    assert np.isfinite(f).all()
    return f.clip(lower=0.01)


def build():
    DEST.mkdir(parents=True, exist_ok=True)
    raw = pd.read_parquet(DATA_DIR / "processed/elec/site/wide_raw.parquet").tz_convert(
        "Europe/London"
    )
    y, meta = freeze_roster(raw)
    dates = DATES[DATES >= "2024-04-01"]
    fc = chronos_daily(y, dates)

    def long(x, name):
        return x.rename_axis(index="day", columns="site").stack().rename(name)

    frame = fc.to_frame().join(long(y, "actual")).join(meta, on="site")
    frame = frame.join(calendar(), on="day")
    for name, v in {
        "lag2": y.shift(2),
        "lag7": y.shift(7),
        "week_load": y.shift(2).rolling(7, min_periods=4).mean(),
    }.items():
        frame = frame.join(long(v, "raw_lag"))
        frame[name] = np.log(frame.pop("raw_lag") / frame.scale)
    frame["log_level"] = np.log(frame.scale)
    frame["fc_relative"] = np.log(frame.chronos / frame.scale)
    issued.DATES = dates
    wx = issued.daily_weather(pd.DataFrame({"site_code": y.columns}, index=y.columns))
    for name, x in wx.items():
        frame = frame.join(long(x, name))
    frame["cold_fc"] = (12 - frame.temperature).clip(lower=0)
    frame["hot_fc"] = (frame.temperature - 18).clip(lower=0)
    visits, _, _, matches = source()
    v = visits[matches.to_numpy()].set_axis(matches.index, axis=1)
    for name, x in {"log_visits": v, "visit_lag": v.shift(2), "visit_week": v.shift(7)}.items():
        frame = frame.join(long(np.log1p(x), name))
    # Generate visit forecasts from past rows for every eligible issue, including days
    # where the eventual target count is absent from the mobility archive.
    frame = frame.join(np.log1p(chronos_daily(v, dates)).rename("visit_forecast"))
    roads = pd.read_parquet(JOIN, columns=["site_code", "detector_id"]).dropna().drop_duplicates()
    assert roads.site_code.is_unique
    for col in ["usual_flow", "recent_flow", "log_flow"]:
        frame[col] = np.nan
    for site, counter in roads.itertuples(index=False):
        if site not in y:
            continue
        r = public_daily(str(counter)).set_index("day")
        f = np.log1p(
            pd.DataFrame(
                {
                    "usual_flow": r.historical_vehicles,
                    "recent_flow": r.vehicles.shift(2),
                    "log_flow": r.vehicles,
                }
            )
        )
        ix = frame.index.get_level_values("site") == site
        frame.loc[ix, f.columns] = f.reindex(frame.index.get_level_values("day")[ix]).to_numpy()
    obs = (
        pd.read_parquet(DATA_DIR / "interim/weather_daily.parquet")
        .rename(columns={"date": "day", "site_code": "site"})
        .set_index(["day", "site"])
    )
    frame = frame.join(obs[["t_mean", "t_min", "t_max", "precip_mm"]])
    frame["cold"] = (12 - frame.t_mean).clip(lower=0)
    frame["hot"] = (frame.t_mean - 18).clip(lower=0)
    ev = pd.read_csv(OUT.parent / "weather_events/site_events.csv", parse_dates=["start", "end"])
    for typ, col in [("heatwave", "heatwave"), ("cold spell", "cold_spell")]:
        frame[col] = False
        for e in ev.loc[ev.type.eq(typ) & (ev.start.dt.year == 2024)].itertuples():
            ix = (
                (frame.index.get_level_values("site") == e.site_code)
                & (frame.index.get_level_values("day") >= e.start)
                & (frame.index.get_level_values("day") <= e.end)
            )
            frame.loc[ix, col] = True
    frame = join_daily(frame.reset_index(), "issued", if_available=True)
    join_daily(frame, "observed", if_available=True).to_parquet(DEST / "panel.parquet", index=False)
    meta.rename_axis("site").to_csv(DEST / "roster.csv")
    print(len(meta), len(frame), flush=True)


if __name__ == "__main__":
    build()
