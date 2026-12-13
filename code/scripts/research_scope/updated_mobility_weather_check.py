"""Forward ridge sensitivity using the archived day-ahead local IFS control weather."""

import mobility_origin_forecast as original
import pandas as pd
from mobility_overlap_footfall import visit_lags
from updated_mobility import DATA_DIR, DATES, OUT, calendar, evaluate, ridge, source


def main():
    v, mvp, _, matched = source()
    sites = sorted(pd.read_csv(OUT / "elasticities.csv").site_code.unique())
    original.DATES = DATES[DATES >= "2024-03-01"]
    raw = original.daily_weather(pd.DataFrame({"site_code": sites}))
    wx = {k: d.set_axis(sites, axis=1) for k, d in raw.items()}
    a = pd.read_parquet(DATA_DIR / "processed/elec/site/wide_raw.parquet", columns=sites) * 2
    days = a.index.tz_convert("Europe/London").tz_localize(None).normalize()
    gr = a.groupby(days)
    ok = gr.count() >= 44
    outcomes = {
        "kw": gr.mean().where(ok).reindex(DATES),
        "peak_kw": gr.max().where(ok).reindex(DATES),
    }
    preds = []
    for site in sites:
        vis = v[matched[site]]
        for target, series in outcomes.items():
            y = series[site].where(series[site] > 0)
            x = calendar().join(visit_lags(y))
            x["temp"] = wx["temperature"][site]
            x["heating"] = (14 - x.temp).clip(lower=0)
            x["cooling"] = (x.temp - 20).clip(lower=0)
            x["rain"] = wx["rain"][site]
            features = {
                "base": x,
                "visit_lags": x.join(visit_lags(vis).add_prefix("v_")),
                "visit_today": x.assign(v=vis),
                "university_today": x.assign(v=mvp.university),
            }
            preds.extend(ridge(y, features, site, target))
    evaluate(preds, "electricity_issued_weather")


if __name__ == "__main__":
    main()
