"""Compare historical battery ceilings with forecast-based ceilings at equal history budgets."""

import json
from datetime import timedelta

import numpy as np
import pandas as pd

from sense_energy.analysis.flexibility import (
    BATTERY_SHARE,
    DURATION_H,
    plan_threshold,
    realised_peak,
)
from sense_energy.config import LOCAL_TZ
from sense_energy.experiments.trust_transfer import OUTPUT, schedule
from sense_energy.experiments.trust_transfer_data import WINDOWS, load_transfer_panel


def complete_day_ceilings(kw, power, first, last):
    """Compute the achievable ceiling for every fully observed past civil day, per site."""
    dates = pd.date_range(first, last, freq="D")
    starts = dates.tz_localize(LOCAL_TZ)
    stops = (dates + pd.DateOffset(days=1)).tz_localize(LOCAL_TZ)
    begin, end = kw.index.searchsorted(starts), kw.index.searchsorted(stops)
    day_lengths = end - begin
    values = kw.to_numpy()
    ceilings = np.full((len(dates), len(power)), np.nan)
    for length in np.unique(day_lengths):
        indices = np.flatnonzero(day_lengths == length)
        rows = begin[indices, None] + np.arange(length)
        loads = values[rows].transpose(0, 2, 1)
        day, site = np.where(np.isfinite(loads).all(axis=2))
        if len(day):
            ceilings[indices[day], site] = plan_threshold(
                loads[day, site], power[site], power[site] * DURATION_H
            )
    return pd.DataFrame(ceilings, index=dates, columns=kw.columns)


def historical_cap(history, ceilings, target):
    """Use completed days wholly inside the allowed window. Fall back when meters have gaps."""
    start, stop = (
        history.index[0].tz_convert(LOCAL_TZ),
        (history.index[-1] + timedelta(minutes=30)).tz_convert(LOCAL_TZ),
    )
    # The 16:30 onset day and the unfinished 16:30 issue day are partial.
    past = ceilings.loc[
        (ceilings.index > start.tz_localize(None).normalize())
        & (ceilings.index < stop.tz_localize(None).normalize())
    ]
    matched = past.loc[past.index.dayofweek == target.dayofweek].median()
    other = past.median()
    threshold = matched.fillna(other)
    fallback = threshold.isna()
    if fallback.any():
        threshold = threshold.fillna(history.loc[:, fallback].quantile(0.95))
    return threshold, matched.isna(), fallback


def difference_interval(cases, group):
    grouped = cases.groupby(group, sort=True)[["advantage", "perfect_cut_kw"]].sum().to_numpy()
    n = len(grouped)
    rng = np.random.default_rng(101)
    if group == "trust":
        idx = rng.integers(n, size=(2000, n))
    else:
        # Circular moving blocks of six consecutive sampled origins = about 30 calendar days.
        starts = rng.integers(n, size=(2000, (n + 5) // 6))
        idx = ((starts[:, :, None] + np.arange(6)) % n).reshape(len(starts), -1)[:, :n]
    totals = grouped[idx].sum(axis=1)
    return np.quantile(100 * totals[:, 0] / totals[:, 1], [0.025, 0.975]).tolist()


def evaluate(kw, origins, power, ceilings, reference, weeks, model_name="chronos"):
    if reference.duplicated(["day", "site"]).any():
        raise ValueError("Duplicate site-day in the reference policy")
    cases = []
    for origin in origins:
        day = origin.target_day
        rows = reference.loc[reference.day.eq(day)].copy()
        sites = kw.columns.get_indexer(rows.site)
        if (sites < 0).any():
            raise ValueError("Unknown site in saved scores")
        hist = kw.iloc[origin.history_start[weeks] : origin.history_stop]
        cap, no_weekday, no_full_day = historical_cap(hist, ceilings, day)
        y = kw.iloc[origin.target_pos, sites].to_numpy().T
        theta = cap.iloc[sites].to_numpy()
        if not (np.isfinite(theta).all() and np.isfinite(y).all()):
            raise ValueError("Every reference case must have the new policy and a complete target")
        p = power[sites]
        rows["historical_cut"] = y.max(axis=1) - realised_peak(theta, y, p, DURATION_H * p)
        np.testing.assert_allclose(rows.uncontrolled_peak_kw, y.max(axis=1))
        if (rows.historical_cut > rows.perfect_cut_kw + 1e-5).any():
            raise ValueError("Historical policy exceeded perfect foresight")
        rows["no_weekday"] = no_weekday.iloc[sites].to_numpy()
        rows["no_full_day"] = no_full_day.iloc[sites].to_numpy()
        cases.append(rows)
    cases = pd.concat(cases, ignore_index=True)
    cases["advantage"] = cases.achieved_cut_kw - cases.historical_cut
    denominator = cases.perfect_cut_kw.sum()
    trust_totals = cases.groupby("trust")[["advantage", "perfect_cut_kw"]].sum()
    trust_gains = 100 * trust_totals.advantage / trust_totals.perfect_cut_kw
    bins = [-np.inf, 0, 5, 10, 15, 20, np.inf]
    counts, _ = np.histogram(trust_gains, bins)
    site_cuts = cases.groupby("site").perfect_cut_kw.sum().sort_values(ascending=False)
    return {
        "site_days": len(cases),
        "sites": cases.site.nunique(),
        "trusts": cases.trust.nunique(),
        "origins": cases.day.nunique(),
        "history_weeks": weeks,
        "used_all_weekdays_fallback": int((cases.no_weekday & ~cases.no_full_day).sum()),
        "used_half_hour_quantile_fallback": int(cases.no_full_day.sum()),
        "historical_capture_pct": 100 * cases.historical_cut.sum() / denominator,
        f"{model_name}_capture_pct": 100 * cases.achieved_cut_kw.sum() / denominator,
        f"difference_pp_{model_name}_minus_historical": 100 * cases.advantage.sum() / denominator,
        "trust_bootstrap_95_pp": difference_interval(cases, "trust"),
        "date_block_bootstrap_95_pp": difference_interval(cases, "day"),
        "historical_share_of_raw_peaks_cut_pct": 100
        * cases.historical_cut.sum()
        / cases.uncontrolled_peak_kw.sum(),
        f"{model_name}_share_of_raw_peaks_cut_pct": 100
        * cases.achieved_cut_kw.sum()
        / cases.uncontrolled_peak_kw.sum(),
        f"trusts_with_positive_{model_name}_advantage": int((trust_gains > 0).sum()),
        "median_trust_advantage_pp": float(trust_gains.median()),
        "trust_advantage_bins_pp": dict(
            zip(
                ["<0", "0 to <5", "5 to <10", "10 to <15", "15 to <20", ">=20"],
                counts.tolist(),
                strict=True,
            )
        ),
        "share_of_attainable_cut_pct_by_largest_sites": {
            str(n): float(100 * site_cuts.iloc[:n].sum() / denominator)
            for n in (5, 10, 20, 40, 80, len(site_cuts))
            if n <= len(site_cuts)
        },
    }


def main():
    panel = load_transfer_panel()
    origins = schedule(panel)["test"]
    kw = panel.actual * 2
    first = origins[0]
    power = BATTERY_SHARE * kw.iloc[first.history_start[2] : first.history_stop].mean().to_numpy()
    start = (
        kw.index[first.history_start[max(WINDOWS)]]
        .tz_convert(LOCAL_TZ)
        .tz_localize(None)
        .normalize()
    )
    ceilings = complete_day_ceilings(
        kw, power, start, origins[-1].target_day - pd.DateOffset(days=1)
    )
    battery = pd.read_csv(OUTPUT / "battery_days.csv", parse_dates=["day"])
    has_ifs = f"chronos_ifs_{WINDOWS[0]}w" in set(battery["method"])
    results = []
    for weeks in WINDOWS:
        reference = battery.loc[battery.method.eq(f"chronos_{weeks}w")]
        entry = evaluate(kw, origins, power, ceilings, reference, weeks, model_name="chronos")
        if has_ifs:
            ref_ifs = battery.loc[battery.method.eq(f"chronos_ifs_{weeks}w")]
            ifs_ev = evaluate(
                kw, origins, power, ceilings, ref_ifs, weeks, model_name="chronos_ifs"
            )
            entry["chronos_ifs_capture_pct"] = ifs_ev["chronos_ifs_capture_pct"]
            entry["difference_pp_chronos_ifs_minus_historical"] = ifs_ev[
                "difference_pp_chronos_ifs_minus_historical"
            ]
            entry["chronos_ifs_trust_bootstrap_95_pp"] = ifs_ev["trust_bootstrap_95_pp"]
            entry["chronos_ifs_date_block_bootstrap_95_pp"] = ifs_ev["date_block_bootstrap_95_pp"]
            entry["chronos_ifs_share_of_raw_peaks_cut_pct"] = ifs_ev[
                "chronos_ifs_share_of_raw_peaks_cut_pct"
            ]
            entry["trusts_with_positive_chronos_ifs_advantage"] = ifs_ev[
                "trusts_with_positive_chronos_ifs_advantage"
            ]
            entry["chronos_ifs_median_trust_advantage_pp"] = ifs_ev["median_trust_advantage_pp"]
            entry["chronos_ifs_trust_advantage_bins_pp"] = ifs_ev["trust_advantage_bins_pp"]
        results.append(entry)
    out_path = OUTPUT / "historical_battery_ceiling.json"
    out_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
