"""Repeat the frozen 2024 visitor-origin experiment with zero-shot day and half-hour targets."""

import json
import sys

import mobility_origin_forecast as orig
import mobility_origin_peaks as peaks
import numpy as np
import pandas as pd
from fm_worker import load_new_model, run_new_model

from sense_energy.config import DATA_DIR, LOCAL_TZ, REPORTS_DIR
from sense_energy.data.mobility import ATTRIBUTION
from sense_energy.experiments.trust_transfer_data import load_transfer_panel


def windows(y, features, ends, length, h):
    offset = np.arange(-length + 1, h + 1)
    grid = ends[:, None] + offset
    if grid.min() < 0 or grid.max() >= len(y):
        raise ValueError("Insufficient history or horizon")
    ctx = y[grid[:, :length]].astype("float32")
    # Earlier missing forecast features persist from their last available issue.
    cov = features.ffill().to_numpy(dtype="float32")[grid].transpose(0, 2, 1)
    mu = np.nanmean(cov[:, :, :length], axis=2, keepdims=True)
    sd = np.nanstd(cov[:, :, :length], axis=2, keepdims=True)
    return ctx, np.nan_to_num((cov - mu) / np.where(sd > 1e-6, sd, 1))


def run(model_name):
    model = load_new_model(model_name)
    cells, cell_by_site, weights, _ = orig.spatial_weights(DATA_DIR.parents[1] / "mobility2.zip")
    weather = orig.daily_weather(cells)
    actual = load_transfer_panel().actual[orig.SITES]
    daily = orig.daily_import(actual)
    curves = []
    forecasts = []
    for site in orig.SITES:
        design, groups, _ = orig.designs(site, daily, weather, weights[site], cell_by_site[site])
        series = daily[site].reindex(orig.DATES)
        test = (orig.DATES >= orig.TEST_START) & design.notna().all(axis=1) & series.notna()
        dates = orig.DATES[test]
        part = pd.DataFrame({"site": site, "actual": series[test]}, index=dates)
        for method, cols in groups.items():
            ctx, cov = windows(series.to_numpy(), design[cols], np.flatnonzero(test) - 2, 84, 2)
            q, _ = run_new_model(model_name, ctx, 2, cov, 32, [0.5], model)
            part[method] = q[:, -1, 0]
        part["training_days"] = 0
        forecasts.append(part)
        hz = 2 * actual[site]
        local_days = hz.index.tz_convert(LOCAL_TZ).tz_localize(None).normalize()
        # Issue at the end of D−2, as for daily totals. Infer both D−1 and D.
        by_day = pd.Series(np.arange(len(hz)), index=local_days).groupby(level=0).indices
        for size in (46, 48, 50):
            selected = [d for d in dates if len(by_day[d]) == size]
            if not selected:
                continue
            pairs = [(d, by_day[d - pd.DateOffset(days=1)][0] - 1, by_day[d]) for d in selected]
            # The day preceding the target can also change length.
            for h in sorted({p[-1][-1] - p[1] for p in pairs}):
                rows = [p for p in pairs if p[-1][-1] - p[1] == h]
                predictions = {}
                ends = np.array([r[1] for r in rows])
                for method in peaks.METHODS:
                    feats = design[groups[method]].reindex(local_days)
                    for start in range(0, len(rows), 32):
                        ctx, cov = windows(hz.to_numpy(), feats, ends[start : start + 32], 672, h)
                        q, _ = run_new_model(model_name, ctx, h, cov, 8, [0.5], model)
                        predictions.setdefault(method, []).extend(q[:, -size:, 0])
                for i, (d, _, pos) in enumerate(rows):
                    curves.append(
                        {
                            "site": site,
                            "day": d,
                            "slots": size,
                            "actual": hz.iloc[pos].to_numpy(),
                            **{m: np.maximum(0, v[i]) for m, v in predictions.items()},
                        }
                    )
    stop = pd.Timestamp("2024-12-31 16:30", tz=LOCAL_TZ)
    power = (
        2
        * peaks.BATTERY_SHARE
        * actual.loc[(actual.index >= stop - pd.DateOffset(weeks=2)) & (actual.index < stop)].mean()
    )
    scores = orig.score(pd.concat(forecasts), list(groups))
    del scores["first_fold_training_days_by_site"]
    result = {
        "model": model_name,
        "daily_history_days": 84,
        "curve_history_half_hours": 672,
        "latest_meter_day": "D-2",
        "forecast_source": orig.FORECAST_SOURCE,
        "attribution": ATTRIBUTION,
        "daily": scores,
        "curves": peaks.summarize(peaks.daily_scores(pd.DataFrame(curves), power)),
    }
    path = REPORTS_DIR / "foundation_comparison" / f"{model_name}_visitor_origins.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(model_name, scores["contrasts"]["mobility_minus_site_weather"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
