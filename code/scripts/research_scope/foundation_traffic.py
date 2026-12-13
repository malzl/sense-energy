"""Score the fixed DfT, WebTRIS and collision matches against a replacement forecast archive."""

import argparse
import json

import numpy as np
import pandas as pd
import traffic_collision_forecasts as collisions
import traffic_count_forecasts as counts
import traffic_webtris_signal as webtris

from sense_energy.config import DATA_DIR, INTERIM_DIR, LOCAL_TZ, REPORTS_DIR

OUT = REPORTS_DIR / "foundation_comparison"


def run(model, weather):
    name = f"{model}_{weather}"
    archive = OUT / f"record_{name}.parquet"
    points = pd.read_parquet(archive, columns=["site_code", "target", "point"])
    if points.duplicated(["site_code", "target"]).any() or not np.isfinite(points.point).all():
        raise ValueError("Duplicate or nonfinite forecasts")
    raw = points.set_index(["target", "site_code"]).point
    result = {"forecast": name}
    hours = pd.read_parquet(INTERIM_DIR / "traffic_count_forecast_hours.parquet")
    start = hours.day + pd.to_timedelta(hours.hour, unit="h")
    target = start.dt.tz_localize(LOCAL_TZ).dt.tz_convert("UTC")
    hours["forecast_kwh"] = sum(
        raw.reindex(
            pd.MultiIndex.from_arrays([target + pd.Timedelta(minutes=m), hours.site_code])
        ).to_numpy()
        for m in (0, 30)
    )
    if hours.forecast_kwh.isna().any():
        raise ValueError("Missing DfT forecast hours")
    result["dft"] = {
        r: {
            yr: counts.evaluate(hours[hours.distance_m.le(r)], yr, reference=name)
            for yr in (2024, 2025)
        }
        for r in (1000, 2000)
    }
    panel = pd.read_parquet(INTERIM_DIR / "traffic_webtris_forecast_days.parquet")
    regular = panel.actual_kwh.notna()
    points["day"] = points.target.dt.tz_convert(LOCAL_TZ).dt.tz_localize(None).dt.normalize()
    sums = points.groupby(["site_code", "day"]).point.agg(["sum", "count"])
    joined = sums.reindex(pd.MultiIndex.from_frame(panel[["site_code", "day"]])).reset_index(
        drop=True
    )
    if not joined.loc[regular, "count"].eq(48).all():
        raise ValueError("Incomplete matched traffic day")
    panel["forecast_kwh"] = joined["sum"].where(regular)
    scored = []
    for site, group in panel.dropna(subset=["detector_id"]).groupby("site_code"):
        forecasts = webtris.replay(group)
        if not forecasts.empty:
            scored.append(forecasts.assign(site_code=site))
    scored = pd.concat(scored).rename_axis("day").reset_index()
    primary = scored[scored.groupby("site_code").day.transform("count") >= 60]
    result["webtris"] = {
        "sites": primary.site_code.nunique(),
        "site_days": len(primary),
        **webtris.paired_scores(primary),
    }
    (OUT / f"traffic_{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    collisions.main(
        DATA_DIR / "external/dft/stats19",
        INTERIM_DIR / f"traffic_collision_{name}.parquet",
        OUT / f"collisions_{name}.json",
        archive,
        f"{model} ({weather})",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["timestral", "t0gamma"])
    p.add_argument("weather", choices=["none", "ifs"])
    args = p.parse_args()
    run(args.model, args.weather)
