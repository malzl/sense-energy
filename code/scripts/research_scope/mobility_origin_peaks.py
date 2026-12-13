"""Score individual site peak and battery decisions with and without origin-weighted weather.

Run from the repository root with the project Python. Uses the same local inputs and test
eligibility as mobility_origin_forecast.py. Only aggregate outcomes are exported.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from mobility_origin_forecast import (
    ALPHA,
    BLOCK,
    BOOTSTRAPS,
    DATES,
    FORECAST_SOURCE,
    SEED,
    SITES,
    TEST_START,
    daily_import,
    daily_weather,
    designs,
    spatial_weights,
)
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sense_energy.analysis.flexibility import (
    BATTERY_SHARE,
    DURATION_H,
    plan_threshold,
    realised_peak,
)
from sense_energy.config import DATA_DIR, LOCAL_TZ, REPORTS_DIR
from sense_energy.data.mobility import ATTRIBUTION
from sense_energy.experiments.trust_transfer_data import load_transfer_panel

METHODS = ("site_weather", "mobility")


def issue_curves(half_hour_kwh, daily, weather, cell_by_site, weights):
    kw = 2 * half_hour_kwh[SITES].tz_convert(LOCAL_TZ)
    wall_clock = kw.index.hour * 2 + kw.index.minute // 30
    local_day = kw.index.tz_localize(None).normalize()
    groups_by_day = pd.Series(np.arange(len(kw)), index=local_day).groupby(level=0).indices
    curves = []
    for site in SITES:
        # Summarise past observations at the same wall-clock time. The fallback across four
        # previous weeks handles missing days and the nonexistent slots in spring.
        shape = (
            kw[site].groupby([local_day, wall_clock]).mean().unstack().reindex(columns=range(48))
        )
        shape = shape.where(daily[site].notna(), axis=0)
        ref = pd.concat([shape.shift(7 * lag) for lag in (1, 2, 3, 4)]).groupby(level=0).median()
        x, groups, _ = designs(site, daily, weather, weights[site], cell_by_site[site])
        ref = ref.reindex(DATES)
        matched = x.notna().all(axis=1) & daily[site].reindex(DATES).notna()
        if (matched & ref.isna().any(axis=1)).any():
            raise ValueError("An eligible issue lacks its trailing same-weekday profile")
        residual = shape.reindex(DATES) - ref
        for month in DATES[DATES >= TEST_START].to_period("M").unique():
            last_train_day = month.start_time - pd.DateOffset(days=2)
            train = matched & (last_train_day >= DATES) & x.hours.eq(24)
            test = matched & (DATES >= TEST_START) & (DATES.to_period("M") == month)
            if not test.any():
                continue
            predictions = {}
            for method in METHODS:
                model = make_pipeline(StandardScaler(), Ridge(alpha=ALPHA))
                model.fit(x.loc[train, groups[method]], residual.loc[train])
                adjustment = model.predict(x.loc[test, groups[method]])
                predictions[method] = np.maximum(0, ref.loc[test].to_numpy() + adjustment)
            for row, day in enumerate(DATES[test]):
                idx = groups_by_day[day]
                slots = wall_clock[idx]
                actual = kw[site].iloc[idx].to_numpy()
                if not np.isfinite(actual).all() or len(idx) != int(2 * x.loc[day, "hours"]):
                    raise ValueError("Incomplete civil day in matched scoring")
                curves.append(
                    {
                        "day": day,
                        "site": site,
                        "slots": len(idx),
                        "actual": actual,
                        **{m: predictions[m][row, slots] for m in METHODS},
                    }
                )
    return pd.DataFrame(curves)


def daily_scores(curves, power):
    records = []
    for _, group in curves.groupby("slots"):
        actual = np.stack(group.actual)
        p = group.site.map(power).to_numpy()
        e = DURATION_H * p
        peak = actual.max(axis=1)
        true_max = actual == peak[:, None]
        flat = true_max.all(axis=1)
        perfect = peak - plan_threshold(actual, p, e)
        for method in METHODS:
            pred = np.stack(group[method])
            # Earliest tied predicted maximum; shortest elapsed time to any tied actual maximum.
            slot = np.argmax(pred, axis=1)
            elapsed = 0.5 * np.abs(slot[:, None] - np.arange(pred.shape[1]))
            timing = np.where(true_max, elapsed, np.inf).min(axis=1)
            timing[flat] = np.nan
            cap = plan_threshold(pred, p, e)
            cut = peak - realised_peak(cap, actual, p, e)
            if np.any(cut > perfect + 1e-5):
                raise ValueError("Simulated cut exceeds attainable cut")
            records.append(
                pd.DataFrame(
                    {
                        "day": group.day,
                        "site": group.site,
                        "method": method,
                        "slots": group.slots,
                        "actual_tied": true_max.sum(axis=1) > 1,
                        "peak_kw": peak,
                        "peak_error_kw": np.abs(peak - pred.max(axis=1)),
                        "timing_hours": timing,
                        "timing_count": np.isfinite(timing).astype(int),
                        "cut_kw": cut,
                        "perfect_kw": perfect,
                        "actual_kw_sum": actual.sum(axis=1),
                        "abs_error_kw_sum": np.abs(pred - actual).sum(axis=1),
                    }
                )
            )
    return pd.concat(records, ignore_index=True)


def summarize(scores):
    dates = DATES[DATES >= TEST_START]
    rng = np.random.default_rng(SEED)
    block_starts = rng.integers(len(dates), size=(BOOTSTRAPS, (len(dates) + BLOCK - 1) // BLOCK))
    draws = ((block_starts[:, :, None] + np.arange(BLOCK)) % len(dates)).reshape(BOOTSTRAPS, -1)[
        :, : len(dates)
    ]
    metric_specs = (
        ("peak_size_nmae_pct", "peak_error_kw", "peak_kw", 100),
        ("peak_timing_mae_hours", "timing_hours", "timing_count", 1),
        ("half_hour_nmae_pct", "abs_error_kw_sum", "actual_kw_sum", 100),
        ("battery_cut_captured_pct", "cut_kw", "perfect_kw", 100),
    )
    totals, by_site = {}, {}
    for name, numerator, denominator, scale in metric_specs:
        paired, points = {}, {}
        by_site[name] = {}
        for method in METHODS:
            sub = scores[scores.method.eq(method)]

            n, d = (
                sub.pivot(index="day", columns="site", values=column)
                .reindex(index=dates, columns=SITES)
                .fillna(0)
                .to_numpy()
                for column in (numerator, denominator)
            )
            site_value = scale * n.sum(axis=0) / d.sum(axis=0)
            by_site[name][method] = dict(zip(SITES, site_value, strict=True))
            ns, ds = n[draws].sum(axis=1), d[draws].sum(axis=1)
            if name == "battery_cut_captured_pct":
                # Aggregate total kW shaved relative to the sum of attainable kW reductions.
                points[method] = scale * n.sum() / d.sum()
                paired[method] = scale * ns.sum(axis=1) / ds.sum(axis=1)
            else:
                points[method] = site_value.mean()
                paired[method] = (scale * ns / ds).mean(axis=1)
        delta = paired["mobility"] - paired["site_weather"]
        totals[name] = {
            **points,
            "mobility_minus_site": points["mobility"] - points["site_weather"],
            "paired_date_block_95": np.quantile(delta, [0.025, 0.975]).tolist(),
        }
    ref = scores[scores.method.eq("site_weather")]
    attainable = ref.groupby("site").perfect_kw.sum()
    return {
        "sites": len(SITES),
        "dates": ref.day.nunique(),
        "site_days": len(ref),
        "half_hours": int(ref.slots.sum()),
        "site_days_by_day_length": ref.slots.value_counts()
        .reindex([46, 48, 50], fill_value=0)
        .to_dict(),
        "site_days_by_hospital": ref.site.value_counts().to_dict(),
        "timing_site_days": int(ref.timing_count.sum()),
        "days_with_tied_actual_peak": int(ref.actual_tied.sum()),
        "battery_attainable_kw_share_pct_by_site": (100 * attainable / attainable.sum()).to_dict(),
        "metrics": totals,
        "site_metrics": by_site,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DATA_DIR.parents[1] / "mobility2.zip")
    parser.add_argument("--output", type=Path, default=REPORTS_DIR / "mobility2/peaks.json")
    args = parser.parse_args()
    cells, cell_by_site, weights, _ = spatial_weights(args.archive)
    weather = daily_weather(cells)
    actual = load_transfer_panel().actual[SITES]
    daily = daily_import(actual)
    curves = issue_curves(actual, daily, weather, cell_by_site, weights)
    stop = pd.Timestamp("2024-12-31 16:30", tz=LOCAL_TZ)
    start = stop - pd.DateOffset(weeks=2)
    power = 2 * BATTERY_SHARE * actual.loc[(actual.index >= start) & (actual.index < stop)].mean()
    result = {
        "design": "Secondary post-2024 individual hospital half-hour forecasts. Same expanding monthly fits, as-issued weather, calendar and meter lags, annual origin weights and case selection as forecast.json. One site-specific ridge, alpha 10, fits a distinct correction for each of the 48 local half-hours to the historical median at that clock time on the last four matching weekdays. Training uses complete regular days, target outcomes through D−2. Site-only uses local IFS control temperature and rain. Mobility additionally uses daily visit-weighted origin temperature and rain deviations; coefficients can change predicted shape, peak time and level.",
        "dst_and_ties": "Evaluate every actual chronological half-hour of each 46/48/50-slot civil day. Skip nonexistent clock slots in spring and issue the same forecast for repeated clock slots in autumn. Timing is elapsed hours between the earliest predicted maximum and the nearest tied observed maximum. Flat observed days count for magnitude and battery only.",
        "battery": "Separate simulated site batteries, fixed at 20% of site mean power during the fortnight ending 2024-12-31 16:30 London; two hours of storage and 85% round-trip efficiency, initially full each day. Forecast plans an import ceiling, controller responds to actual import. Report total kW cut divided by total attainable kW cut with perfect knowledge of that day.",
        "scoring": "Site-normalized absolute peak magnitude error, timing MAE and half-hour nMAE are averaged equally across hospitals; battery is weighted by attainable kW. Intervals resample 14-calendar-day circular blocks synchronously across hospitals 2000 times. Differences are mobility minus site-only; negative favours mobility for errors, positive for battery.",
        **summarize(daily_scores(curves, power)),
        "attribution": ATTRIBUTION,
        "forecast_source": FORECAST_SOURCE,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
