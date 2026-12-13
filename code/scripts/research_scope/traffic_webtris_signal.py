"""Out-of-sample test of strategic-road traffic in the daily NHS import forecast."""

import json

import holidays
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from traffic_webtris import JOIN

from sense_energy.config import INTERIM_DIR, REPORTS_DIR

START, END = pd.Timestamp("2025-01-01"), pd.Timestamp("2026-05-08")
CALIBRATIONS = ("calibrated", "past_traffic", "observed_traffic")
METHODS = ("archived", *CALIBRATIONS, "direct_past", "direct_observed")
BLOCK, DRAWS = 14, 2000


def replay(rows):
    d = rows.set_index("day").sort_index().asfreq("D")
    day = d.index
    holiday = holidays.UK(subdiv="ENG", years=range(2024, 2027))
    phase = 2 * np.pi * day.dayofyear / 365.25
    x = pd.DataFrame(
        {
            "forecast": d.forecast_kwh,
            "sin_year": np.sin(phase),
            "cos_year": np.cos(phase),
            "holiday": [int(t.date() in holiday) for t in day],
            "christmas": ((day.month == 12) & (day.day >= 24)).astype(int),
        },
        index=day,
    )
    for i in range(1, 7):
        x[f"weekday_{i}"] = (day.weekday == i).astype(float)
    correction = d.actual_kwh - d.forecast_kwh
    x["recent_bias"] = correction.shift(2).rolling(7, min_periods=4).median()
    base = list(x.columns)
    x["past_log_flow"] = np.log1p(d.historical_vehicles)
    x["observed_minus_past"] = np.log1p(d.vehicles) - x.past_log_flow
    cols = [base, base + ["past_log_flow"], base + ["past_log_flow", "observed_minus_past"]]
    valid = correction.notna() & x.notna().all(axis=1)
    # Include sites based on pre-test data only; keep all of their matched test dates.
    if (valid & (day <= START - pd.DateOffset(days=63))).sum() < 90:
        return pd.DataFrame()
    out = []
    for first in pd.date_range(START, END, freq="MS"):
        train = valid & (day <= first - pd.DateOffset(days=63))
        test = valid & (day >= first) & (day < first + pd.offsets.MonthBegin()) & (day <= END)
        if not test.any():
            continue
        result = pd.DataFrame({"actual": d.actual_kwh[test], "archived": d.forecast_kwh[test]})
        for name, inputs in zip(CALIBRATIONS, cols, strict=True):
            model = make_pipeline(StandardScaler(), Ridge(alpha=10))
            model.fit(x.loc[train, inputs], correction[train])
            result[name] = np.maximum(0, result.archived + model.predict(x.loc[test, inputs]))
        # A traffic-only update returns the archived forecast when traffic is typical.
        # This tests whether the general recalibration obscures any independent benefit.
        usual = x.loc[train, "past_log_flow"].groupby(day[train].weekday).median()
        past_deviation = x.past_log_flow - pd.Series(day.weekday, index=day).map(usual)
        for name, deviation in [
            ("direct_past", past_deviation),
            ("direct_observed", x.observed_minus_past),
        ]:
            if deviation[test].isna().any():
                raise ValueError("No training reference for one of the test weekdays")
            model = make_pipeline(
                StandardScaler(with_mean=False), Ridge(alpha=10, fit_intercept=False)
            )
            model.fit(deviation[train].to_frame(), correction[train])
            result[name] = np.maximum(
                0, result.archived + model.predict(deviation[test].to_frame())
            )
        out.append(result)
    return pd.concat(out) if out else pd.DataFrame()


def paired_scores(f):
    day = pd.date_range(START, END)
    actual = f.pivot(index="day", columns="site_code", values="actual").reindex(day).fillna(0)
    # Use the same blocks across every site to preserve regional and network-wide shocks.
    rng = np.random.default_rng(20261126)
    starts = rng.integers(len(day), size=(DRAWS, (len(day) + BLOCK - 1) // BLOCK))
    draws = ((starts[:, :, None] + np.arange(BLOCK)) % len(day)).reshape(DRAWS, -1)[:, : len(day)]
    weights = np.stack([np.bincount(row, minlength=len(day)) for row in draws]).astype(float)
    den = weights @ actual.to_numpy()
    supported = (den > 0).all(axis=1)
    den = den[supported]
    weights = weights[supported]
    if len(den) < DRAWS * 0.95:
        raise ValueError("Insufficient block resamples retain the evaluation cohort")
    scores, samples = {}, {}
    for name in METHODS:
        estimate = f.pivot(index="day", columns="site_code", values=name).reindex(day).fillna(0)
        err = (estimate - actual).abs()
        scores[name] = 100 * (err.sum() / actual.sum()).mean()
        samples[name] = (100 * (weights @ err.to_numpy()) / den).mean(axis=1)
    contrasts = {}
    for modeled, ref in [
        ("direct_past", "archived"),
        ("direct_observed", "archived"),
        ("past_traffic", "calibrated"),
        ("observed_traffic", "past_traffic"),
        ("observed_traffic", "calibrated"),
    ]:
        contrasts[f"{modeled}_minus_{ref}"] = {
            "difference_pp": scores[modeled] - scores[ref],
            "ci95_pp": np.quantile(samples[modeled] - samples[ref], [0.025, 0.975]).tolist(),
        }
    return {
        "equal_site_nmae_pct": scores,
        "paired_contrasts": contrasts,
        "valid_bootstrap_draws": len(weights),
    }


def main():
    panel = pd.read_parquet(JOIN)
    forecast_sites = panel.site_code.nunique()
    matches = panel.dropna(subset=["detector_id"]).drop_duplicates("site_code")
    runs = []
    for site, rows in panel.dropna(subset=["detector_id"]).groupby("site_code"):
        f = replay(rows)
        if not f.empty:
            runs.append(f.assign(site_code=site))
    scored = pd.concat(runs).rename_axis("day").reset_index()
    out = REPORTS_DIR / "traffic_forecasts"
    out.mkdir(parents=True, exist_ok=True)
    scored["primary_coverage"] = scored.groupby("site_code").day.transform("count") >= 60
    scored.to_parquet(INTERIM_DIR / "traffic_webtris_calibrated_predictions.parquet", index=False)
    all_scores = {
        name: 100
        * (
            (scored[name] - scored.actual).abs().groupby(scored.site_code).sum()
            / scored.groupby("site_code").actual.sum()
        ).mean()
        for name in METHODS
    }
    all_days, all_sites = len(scored), scored.site_code.nunique()
    scored = scored[scored.primary_coverage]
    test = panel[panel.day.between(START, END) & panel.actual_kwh.notna()]
    result = {
        "source": "National Highways WebTRIS. Daily total for a single directional detector from monthly reports. Daily quality reported as 100% required. Traffic release is usually one month in arrears.",
        "source_links": [
            "https://webtris.highwaysengland.co.uk/api/swagger/ui/index",
            "https://webtris.highwaysengland.co.uk/Home/Faqs",
        ],
        "matching": "Nearest registry counter within 5 km with >=95% quality in January 2024. Fixed for testing; contemporary registry snapshot; proximity is not a route or hospital arrival measure.",
        "method": "Archived Chronos-2 forecast with IFS and known-ahead covariates summed to daily import. Site-specific monthly standardised ridge corrections, fixed alpha 10. Baseline forecast level, calendar, season and median meter residual through D-2; add expected log traffic from matching weekdays 9–16 weeks earlier (at least four); finally add observed target-day log flow minus expected, retrospectively. All models share training/scoring dates and training gap of 63 days. Original publication vintages unavailable.",
        "direct_update": "Single ridge slope through the origin, applied to the unchanged archived forecast. Direct past uses historical log flow relative to the fold training median for that weekday. Direct observed uses target-day log flow minus its historical expected value.",
        "score": "Equal-site normalized absolute error of daily total, percent. Paired 95% percentile intervals from 2,000 14-day circular block draws synchronised across sites. Requires at least 90 pre-test training days and 60 scored test days per site. Conditional on days with reported high-quality current and historical traffic. All-sites sensitivity relaxes the 60-test-day requirement.",
        "test_period": [str(START.date()), str(END.date())],
        "forecast_sites": forecast_sites,
        "sites_with_qualified_detector": len(matches),
        "distinct_mapped_detectors": int(matches.detector_id.nunique()),
        "median_mapped_distance_km": float(matches.distance_km.median()),
        "test_forecast_site_days": len(test),
        "test_forecast_site_days_at_matched_sites": int(test.detector_id.notna().sum()),
        "test_site_days_with_current_quality_100_flow": int(test.vehicles.notna().sum()),
        "all_available_sensitivity": {
            "sites": int(all_sites),
            "site_days": all_days,
            "equal_site_nmae_pct": all_scores,
        },
        "scored_sites": int(scored.site_code.nunique()),
        "scored_detectors": int(
            matches[matches.site_code.isin(scored.site_code)].detector_id.nunique()
        ),
        "scored_site_days": len(scored),
        "scored_dates": int(scored.day.nunique()),
        **paired_scores(scored),
    }
    (out / "webtris.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["scored_sites"], result["scored_site_days"], result["paired_contrasts"])


if __name__ == "__main__":
    main()
