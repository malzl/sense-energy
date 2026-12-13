"""Walk-forward residual forecasts and orthogonal exposure-response diagnostics."""

import numpy as np
import pandas as pd
from mobility_demand_panel import DEST
from sklearn.ensemble import HistGradientBoostingRegressor

HISTORY = [
    "fc_relative",
    "log_level",
    "lag2",
    "lag7",
    "week_load",
    "night_ratio",
    "weekend_ratio",
    *[f"dow_{i}" for i in range(7)],
    "sin",
    "cos",
    "holiday",
    "christmas",
]
WEATHER = ["temperature", "cold_fc", "hot_fc", "rain"]
BUILD = ["area", "volume", "led", "chp"]
VISITS = ["visit_lag", "visit_week"]
ROAD = ["usual_flow"]
ARMS = {
    "history": HISTORY,
    "temp_only": HISTORY + ["temperature", "hot_fc", "cold_fc"],
    "rain_only": HISTORY + ["rain"],
    "weather": HISTORY + WEATHER,
    "estate": HISTORY + WEATHER + BUILD,
    "visits": HISTORY + WEATHER + BUILD + VISITS,
    "roads": HISTORY + WEATHER + BUILD + ROAD,
    "forecast_visits": HISTORY + WEATHER + BUILD + VISITS + ROAD + ["visit_forecast"],
    "full": HISTORY + WEATHER + BUILD + VISITS + ROAD,
    "without_buildings": HISTORY + WEATHER + VISITS + ROAD,
}
# Shared observed weather controls for activity, including precipitation. In the temperature
# analysis the degree terms are joint exposures; issued temperatures are excluded from controls.
EXPOSURES = {
    "temperature": (["cold", "hot"], HISTORY + BUILD + ["precip_mm"]),
    "visitation": (["log_visits"], HISTORY + BUILD + ["t_mean", "t_max", "precip_mm", *VISITS]),
    "traffic": (
        ["log_flow"],
        HISTORY + BUILD + ["t_mean", "t_max", "precip_mm", "usual_flow", "recent_flow"],
    ),
}


def model():
    return HistGradientBoostingRegressor(
        max_iter=80,
        learning_rate=0.065,
        max_leaf_nodes=12,
        min_samples_leaf=40,
        l2_regularization=8,
        early_stopping=False,
        random_state=27,
    )


def run():
    p = pd.read_parquet(DEST / "panel.parquet").dropna(subset=["actual"]).copy()
    p["residual"] = np.log(p.actual / p.chronos)
    scores = []
    residuals = []
    for date in pd.date_range("2024-07-01", "2024-12-01", freq="MS"):
        train = p[p.day <= date - pd.Timedelta(days=2)]
        test = p[p.day.between(date, date + pd.offsets.MonthEnd(0))]
        assert train.day.max() < test.day.min() - pd.Timedelta(days=1)
        pred = test.copy()
        for name, features in ARMS.items():
            m = model().fit(train[features], train.residual)
            pred[name] = test.chronos * np.exp(m.predict(test[features]))
        scores.append(pred)
        for exposure, (ts, features) in EXPOSURES.items():
            train_ok = train.dropna(subset=ts)
            test_ok = test.dropna(subset=ts)
            if len(train_ok) < 100 or test_ok.empty:
                continue
            rr = test_ok[
                ["day", "site", "hospital_type", "trust_id", "cluster", "actual", "scale", *ts]
            ].copy()
            rr["exposure"] = exposure
            for col in ["residual", *ts]:
                m = model().fit(train_ok[features], train_ok[col])
                rr["r_" + col] = test_ok[col] - m.predict(test_ok[features])
            residuals.append(rr)
    f = pd.concat(scores, ignore_index=True)
    assert not f.duplicated(["site", "day"]).any() and np.isfinite(f[list(ARMS)]).all().all()
    f.to_parquet(DEST / "forecasts.parquet", index=False)
    pd.concat(residuals, ignore_index=True).to_parquet(DEST / "orthogonal.parquet", index=False)


if __name__ == "__main__":
    run()
