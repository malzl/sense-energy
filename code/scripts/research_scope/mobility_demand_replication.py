"""Test a 2024-selected load-shape rule in 2025 using frozen calibration models."""

import mobility_origin_forecast as issued
import numpy as np
import pandas as pd
from mobility_demand_learners import ARMS, model
from mobility_demand_panel import DATA_DIR, DEST, chronos_daily, freeze_roster

from sense_energy.experiments.features import _holiday_set
from sense_energy.features.thermal import join_daily


def run():
    hist = pd.read_parquet(DEST / "panel.parquet").dropna(subset=["actual"])
    # By the first 2025 issue date only completed days through 30 December can enter training or selection.
    hist = hist[hist.day <= "2024-12-30"]
    decisions = (
        pd.read_parquet(DEST / "forecasts.parquet")
        .query("day<='2024-12-30'")
        .dropna(subset=["hospital_type"])
    )
    loss = (decisions.estate - decisions.actual).abs() - (
        decisions.chronos - decisions.actual
    ).abs()
    choice = (
        decisions.assign(loss=loss)
        .groupby(["cluster", "site"])[["loss", "actual"]]
        .sum()
        .eval("loss / actual")
        .groupby("cluster")
        .mean()
        < 0
    )
    dates = pd.date_range("2025-01-01", "2025-12-31")
    raw = pd.read_parquet(DATA_DIR / "processed/elec/site/wide_raw.parquet").tz_convert(
        "Europe/London"
    )
    y, meta = freeze_roster(raw)
    q = chronos_daily(y, dates).to_frame().join(meta, on="site")

    def long(a):
        return a.rename_axis(index="day", columns="site").stack()

    q = q.join(long(y).rename("actual"))
    for name, x in {
        "lag2": y.shift(2),
        "lag7": y.shift(7),
        "week_load": y.shift(2).rolling(7, min_periods=4).mean(),
    }.items():
        q[name] = np.log(long(x).reindex(q.index) / q.scale)
    q["fc_relative"] = np.log(q.chronos / q.scale)
    q["log_level"] = np.log(q.scale)
    day = q.index.get_level_values("day")
    for i in range(7):
        q[f"dow_{i}"] = (day.dayofweek == i).astype(float)
    q["sin"] = np.sin(2 * np.pi * day.dayofyear / 365.25)
    q["cos"] = np.cos(2 * np.pi * day.dayofyear / 365.25)
    q["holiday"] = day.isin(pd.to_datetime(sorted(_holiday_set([2025])))).astype(float)
    q["christmas"] = ((day.month == 12) & (day.day >= 24)).astype(float)
    issued.DATES = dates
    for name, x in issued.daily_weather(
        pd.DataFrame({"site_code": y.columns}, index=y.columns)
    ).items():
        q[name] = long(x).reindex(q.index)
    q["cold_fc"] = (12 - q.temperature).clip(lower=0)
    q["hot_fc"] = (q.temperature - 18).clip(lower=0)
    for arm in ("history", "temp_only", "rain_only", "weather", "estate"):
        model_ = model().fit(hist[ARMS[arm]], np.log(hist.actual / hist.chronos))
        q[arm] = q.chronos * np.exp(model_.predict(q[ARMS[arm]]))
    q["by_cluster"] = q.estate.where(q.cluster.map(choice), q.chronos)
    choice.rename("use_estate").to_csv(DEST / "rule_selected_2024.csv")
    q = q.dropna(subset=["actual", "hospital_type"]).reset_index()
    join_daily(q, "issued", if_available=True).to_parquet(
        DEST / "replication_2025.parquet", index=False
    )
    score(q)


def score(q):
    dates = pd.date_range("2025-01-01", "2025-12-31")
    flagged = q.temperature.ge(18) | q.temperature.le(2)
    q["issued_extreme"] = q.weather.where(flagged, q.chronos)
    ev = pd.read_csv(
        DEST.parent.parent / "weather_events/site_events.csv", parse_dates=["start", "end"]
    )
    for typ, col in [("heatwave", "heatwave"), ("cold spell", "cold_spell")]:
        q[col] = False
        for e in ev.loc[
            ev.type.eq(typ) & (ev.end >= dates[0]) & (ev.start <= dates[-1])
        ].itertuples():
            q.loc[q.site.eq(e.site_code) & q.day.between(e.start, e.end), col] = True
    rng = np.random.default_rng(20261127)
    ix = (rng.integers(len(dates), size=(1000, 27))[:, :, None] + np.arange(14)).reshape(1000, -1)[
        :, : len(dates)
    ] % len(dates)
    w = np.vstack(
        [np.ones(len(dates)), np.array([np.bincount(i, minlength=len(dates)) for i in ix])]
    )
    rows = []
    for group, b in [
        ("Inpatient hospitals", q),
        ("Issued hot or cold", q[flagged]),
        *list(q.groupby("cluster")),
        ("Heatwave", q[q.heatwave]),
        ("Cold spell", q[q.cold_spell]),
    ]:
        if b.empty:
            continue

        def wide(col, b=b):
            return b.pivot(index="day", columns="site", values=col).reindex(dates)

        truth = wide("actual")
        den = w @ truth.fillna(0).to_numpy()
        errors = {}
        for arm in (
            "chronos",
            "history",
            "temp_only",
            "rain_only",
            "weather",
            "estate",
            "by_cluster",
            "issued_extreme",
        ):
            tot = w @ (wide(arm) - truth).abs().fillna(0).to_numpy()
            each = np.divide(tot, den, out=np.zeros_like(tot), where=den > 0)
            errors[arm] = 100 * each.sum(axis=1) / np.maximum((den > 0).sum(axis=1), 1)
        for arm, ref in [
            ("chronos", "chronos"),
            ("history", "chronos"),
            ("weather", "history"),
            ("temp_only", "history"),
            ("rain_only", "history"),
            ("weather", "rain_only"),
            ("weather", "temp_only"),
            ("estate", "weather"),
            ("estate", "chronos"),
            ("by_cluster", "chronos"),
            ("issued_extreme", "chronos"),
        ]:
            delta = errors[arm] - errors[ref]
            lo, hi = (
                (np.nan, np.nan)
                if group in ("Heatwave", "Cold spell")
                else np.quantile(delta[1:], [0.025, 0.975])
            )
            rows.append(
                dict(
                    group=group,
                    arm=arm,
                    reference=ref,
                    sites=b.site.nunique(),
                    days=b.day.nunique(),
                    site_days=len(b),
                    nmae=errors[arm][0],
                    delta_pp=delta[0],
                    lo=lo,
                    hi=hi,
                )
            )
    pd.DataFrame(rows).to_csv(DEST / "replication_2025_scores.csv", index=False)


if __name__ == "__main__":
    run()
