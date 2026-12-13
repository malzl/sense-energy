"""Replay the 69-origin electricity benchmark under stricter label and meter timing rules.

Run from the repository root with its virtual environment. By default this prints
an aggregate JSON report. Use --output PATH to retain it. Requires the local interim
meter series, processed electricity tables and original PoC forecasts and scores.
"""

import argparse
import json
import warnings
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds


def original_readings(data, raw):
    """Require a nonmissing original actual reading at every contributing meter."""
    sites = raw.columns
    meter_index = pd.read_parquet(data / "processed/elec/meter/series_index.parquet")
    meter_index = meter_index[meter_index.site_code.isin(sites)]
    active = meter_index.coverage_in_grid >= 0.10
    active |= ~active.groupby(meter_index.site_code).transform("any") & meter_index.n_observed.gt(0)
    members = meter_index[active]
    meter_raw = pd.read_parquet(
        data / "processed/elec/meter/wide_raw.parquet", columns=members.series_id.tolist()
    )
    for site, group in members.groupby("site_code"):
        totals = meter_raw[group.series_id].sum(axis=1, min_count=len(group))
        np.testing.assert_allclose(totals, raw[site], rtol=1e-11, equal_nan=True)

    source = ds.dataset(data / "interim/consumption_halfhourly.parquet", format="parquet")
    selected = ds.field("mpxn").isin(members.series_id.tolist()) & (
        ds.field("energy_type") == "elec"
    )
    quality = source.to_table(
        columns=["site_code", "datetime", "is_estimated", "is_interpolated"],
        filter=selected & (ds.field("is_estimated") | ds.field("is_interpolated")),
    ).to_pandas()
    keys = (raw.index.get_indexer(quality.datetime), sites.get_indexer(quality.site_code))
    assert np.all(keys[0] >= 0) and np.all(keys[1] >= 0)
    estimated = np.zeros(raw.shape, dtype=bool)
    interpolated = np.zeros(raw.shape, dtype=bool)
    np.logical_or.at(estimated, keys, quality.is_estimated)
    np.logical_or.at(interpolated, keys, quality.is_interpolated)
    strict = np.where(estimated | interpolated, np.nan, raw.to_numpy())
    return strict, estimated, interpolated, len(members)


def per_site(y, pred, mask):
    good = mask & np.isfinite(y) & np.isfinite(pred)
    demand = np.where(good, y, 0).sum(axis=0)
    error = np.where(good, abs(y - pred), 0).sum(axis=0)
    return 100 * np.divide(error, demand, out=np.full_like(demand, np.nan), where=demand > 0)


def site_summary(values, rng):
    finite = values[np.isfinite(values)]
    draws = rng.integers(0, len(finite), (4000, len(finite)))
    interval = np.percentile(finite[draws].mean(axis=1), [2.5, 97.5])
    return {"mean": float(finite.mean()), "95_site": interval.tolist(), "sites": len(finite)}


def score_saved(predictions, raw_y, original, published_table, rng):
    scores = {}
    for name, pred in predictions.items():
        broad = per_site(raw_y, pred, np.isfinite(raw_y))
        narrow = per_site(raw_y, pred, original)
        both = np.isfinite(broad) & np.isfinite(narrow)
        published = float(published_table.loc[name, "nmae"] * 100)
        np.testing.assert_allclose(np.nanmean(broad), published, rtol=1e-8)
        scores[name] = {
            "published_replication": published,
            "repo_style": site_summary(broad, rng),
            "same_sites_repo_style": site_summary(broad[both], rng),
            "strict": site_summary(narrow, rng),
            "strict_minus_repo_paired": site_summary(narrow[both] - broad[both], rng),
        }
    return scores


def context_exposure(grid, origins, stored, raw, strict, days):
    """The same timestamp convention as the original PoC, including its issue-time slot."""
    tally = []
    for issue in origins:
        end = grid.get_loc(issue) + 1
        span = slice(end - days * 48, end)
        available = np.isfinite(stored[span])
        flagged = available & ~np.isfinite(strict[span])
        added = available & ~np.isfinite(raw[span])
        changed = available & np.isfinite(raw[span]) & ~np.isclose(stored[span], raw[span])
        tally.append(
            pd.DataFrame(
                {
                    "available": available.sum(axis=0),
                    "flagged": flagged.sum(axis=0),
                    "added": added.sum(axis=0),
                    "changed": changed.sum(axis=0),
                }
            )
        )
    counts = pd.concat(tally)
    return {
        "site_origins": len(counts),
        "any_nonactual": int(counts.flagged.gt(0).sum()),
        "nonactual_share_nonmissing": float(counts.flagged.sum() / counts.available.sum()),
        "knn_only_share_nonmissing": float(counts.added.sum() / counts.available.sum()),
        "imputed_and_raw_differ_where_both_present": int(counts.changed.sum()),
    }


def seasonal_shape(history, time_indices):
    """Median of up to eight earlier observations at the same weekly UTC slot."""
    donors = np.stack([history[time_indices - 336 * i] for i in range(1, 9)])
    return np.nanmedian(donors, axis=0)


def delayed_profile(history, grid, origins, local_days, time_indices, delay):
    """Shift only the meter cutoff. Estimate the profile level from the last 48 finished slots."""
    forecasts = np.full((len(time_indices), history.shape[1]), np.nan)
    n_scaled = 0
    for issue in origins:
        target_date = issue.tz_convert("Europe/London").date() + timedelta(days=1)
        target_rows = np.flatnonzero(local_days == target_date)
        last = grid.get_loc(issue) - 2 * delay - 1
        recent = np.arange(last - 47, last + 1)
        assert (time_indices[target_rows] - 336 <= last).all() and recent.min() >= 8 * 336
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="All-NaN slice encountered", category=RuntimeWarning
            )
            template = seasonal_shape(history, time_indices[target_rows])
            expected = seasonal_shape(history, recent)
            valid = np.isfinite(history[recent]) & (expected > 0)
            ratio = np.divide(
                history[recent], expected, where=valid, out=np.full_like(expected, np.nan)
            )
            median_ratio = np.nanmedian(ratio, axis=0)
        supported = valid.sum(axis=0) >= 24
        forecasts[target_rows] = template * np.where(supported, median_ratio, 1)
        n_scaled += int(supported.sum())
    return forecasts, n_scaled


def block_interval(local_days, y, matched, delayed, immediate, rng):
    """Resample circular blocks of two consecutive forecast origins, keeping sites together."""
    labels, days = pd.factorize(local_days)
    n = len(days)
    energy = np.zeros((n, y.shape[1]))
    difference = np.zeros_like(energy)
    absolute_difference = np.abs(y - delayed) - np.abs(y - immediate)
    for i in range(n):
        mask = (labels == i)[:, None] & matched
        energy[i] = np.where(mask, y, 0).sum(axis=0)
        difference[i] = np.where(mask, absolute_difference, 0).sum(axis=0)
    starts = rng.integers(0, n, (4000, (n + 1) // 2))
    draws = np.stack([starts, (starts + 1) % n], axis=-1).reshape(4000, -1)[:, :n]
    estimates = []
    for batch in np.array_split(draws, 20):
        den = energy[batch].sum(axis=1)
        per = np.divide(
            100 * difference[batch].sum(axis=1), den, out=np.full_like(den, np.nan), where=den > 0
        )
        estimates.extend(np.nanmean(per, axis=1))
    return np.percentile(estimates, [2.5, 97.5]).tolist()


def latency_scores(histories, grid, origins, local_days, time_indices, strict_y, rng):
    forecasts, scaled = {}, {}
    matched = np.isfinite(strict_y)
    for name, history in histories.items():
        for delay in (0, 24, 48):
            pred, count = delayed_profile(history, grid, origins, local_days, time_indices, delay)
            forecasts[name, delay], scaled[name, delay] = pred, count
            matched &= np.isfinite(pred)
    out = {
        "matched_cells": int(matched.sum()),
        "matched_sites": int(matched.any(axis=0).sum()),
        "metric": "site-average normalised MAE, %; common eventual actual targets",
    }
    arms = {}
    for key, pred in forecasts.items():
        name, delay = key
        arms[key] = per_site(strict_y, pred, matched)
        out[f"{name}_{delay}h"] = {
            **site_summary(arms[key], rng),
            "site_origins_level_updated": scaled[key],
        }
    for name in histories:
        for delay in (24, 48):
            out[f"{name}_{delay}h_minus_0h"] = site_summary(arms[name, delay] - arms[name, 0], rng)
    out["strict_minus_stored_at_0h"] = site_summary(arms["strict", 0] - arms["stored", 0], rng)
    out["strict_24h_minus_0h"]["95_origin_pair_block"] = block_interval(
        local_days, strict_y, matched, forecasts["strict", 24], forecasts["strict", 0], rng
    )
    return out


def analyse(root):
    rng = np.random.default_rng(20261124)
    data = root / "code/data"
    processed = data / "processed/elec/site"
    report = root / "code/reports/poc"
    forecast = pd.read_parquet(
        report / "forecasts_chronos2_ifs.parquet",
        columns=["site_code", "origin", "target", "point"],
    )
    sites = sorted(forecast.site_code.unique())
    raw = pd.read_parquet(processed / "wide_raw.parquet", columns=sites)
    stored = pd.read_parquet(processed / "wide_imputed.parquet", columns=sites)
    assert raw.index.equals(stored.index)
    strict, estimated, interpolated, n_meters = original_readings(data, raw)
    origins = pd.DatetimeIndex(sorted(forecast.origin.unique()))
    targets = pd.DatetimeIndex(sorted(forecast.target.unique()))
    local_days = targets.tz_convert("Europe/London").date
    time_indices = raw.index.get_indexer(targets)
    assert (time_indices >= 0).all()
    matrix = forecast.pivot(index="target", columns="site_code", values="point").loc[targets, sites]
    assert np.isfinite(matrix.to_numpy()).all()
    baselines = pd.read_parquet(
        report / "forecasts_baselines.parquet", columns=["model", "site_code", "target", "point"]
    )
    naive = (
        baselines[baselines.model.eq("seasonal_naive")]
        .pivot(index="target", columns="site_code", values="point")
        .loc[targets, sites]
    )
    raw_y = raw.to_numpy()[time_indices]
    strict_y = strict[time_indices]
    present, original = np.isfinite(raw_y), np.isfinite(strict_y)
    summary = {
        "sites": len(sites),
        "origins": len(origins),
        "active_meters": n_meters,
        "start_target": str(min(local_days)),
        "end_target": str(max(local_days)),
        "published_observations": int(present.sum()),
        "eligible": int(present.size),
        "strict_observations": int(original.sum()),
        "estimated_in_scored": int((present & estimated[time_indices]).sum()),
        "interpolated_in_scored": int((present & interpolated[time_indices]).sum()),
        "restricted_sites_with_scored_rows": int(original.any(axis=0).sum()),
        "sites_with_any_flagged_target": int((present & ~original).any(axis=0).sum()),
    }
    pred = {"chronos2_ifs": matrix.to_numpy(), "seasonal_naive": naive.to_numpy()}
    published = pd.read_csv(report / "scores_pooled.csv").set_index("model")
    summary["stored_forecasts"] = score_saved(pred, raw_y, original, published, rng)
    fractions = original.sum(axis=0) / present.sum(axis=0)
    summary["scored_fraction_quantiles"] = dict(
        zip(("min", "q10", "median"), np.quantile(fractions, [0, 0.1, 0.5]).tolist(), strict=True)
    )
    for days in (1, 42):
        summary[f"context_{days}d"] = context_exposure(
            raw.index, origins, stored.to_numpy(), raw.to_numpy(), strict, days
        )
    summary["latency"] = latency_scores(
        {"strict": strict, "stored": stored.to_numpy()},
        raw.index,
        origins,
        local_days,
        time_indices,
        strict_y,
        rng,
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, help="Optional aggregate JSON output path.")
    args = parser.parse_args()
    result = json.dumps(analyse(args.repo_root), indent=2)
    if args.output:
        args.output.write_text(result + "\n")
    else:
        print(result)
