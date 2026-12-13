"""Verify Chronos-3 against Chronos-2 on the main five-lead hospital benchmark.

The default verifies Base and Chronos-2 with 672 historical readings. Pass
--full-context-leads to include completed Large or maximum-context archives at
the requested leads, with one result folder per lead. Point errors are the
reading minus the forecast median. For site-normalised metrics we give each
site equal weight. For alerts and timing we pool the eligible half-hours and
complete site-days, respectively. All
paired intervals resample the same non-overlapping 14-day calendar blocks for
both models and every site. Each statistic is recomputed in each draw.

High import exceeds the site's 90th percentile in the original training
readings. The Brier score averages squared errors in that event probability
on its 0–1 scale. For timing, the first-peak rule compares the first predicted
and observed maxima. The other rules count a hit when any tied pair is close
or average over all tied pairs. Paired changes are model minus reference.

Run with --context-summary to combine all five foundation models and lead
times in main/chronos3/large/context_summary.csv. This only reads completed
scores, paired block intervals and run records, and does not run inference.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from design import OUT
from engineered_scores import SitePanel
from horizon_design import LEADS, path_for
from spatial import LEVELS
from verification_examples import complete_peak_days, peak_errors, training_meter, warning_counts

C2 = "chronos2_load"
C3 = "chronos3_base_c672"
LARGE = "chronos3_large_c32768"


def load_packed(path, mask):
    with np.load(path) as archive:
        rows, forecast = archive["row"], archive["forecast"]
    shape = (*mask.shape, len(LEVELS))
    scored = np.flatnonzero(mask.any(axis=1))
    if (
        not np.issubdtype(rows.dtype, np.integer)
        or rows.ndim != 1
        or not np.array_equal(rows, np.unique(rows))
        or np.any((rows < 0) | (rows >= len(mask)))
        or not np.isin(scored, rows).all()
        or forecast.shape != (len(rows), *shape[1:])
    ):
        raise ValueError(f"{path} does not include every scored test origin in manifest order")
    grid = np.full(shape, np.nan, dtype=forecast.dtype)
    grid[rows] = forecast
    return grid


def large_grid(study, lead, mask):
    return load_packed(study / f"chronos3/large/d{lead:02d}/large_c32768.npz", mask)


def large_scores(study, leads=LEADS):
    scores = pd.concat(
        [pd.read_csv(study / f"chronos3/large/d{lead:02d}/scores.csv") for lead in leads],
        ignore_index=True,
    )
    long = scores.query("arm == 'large_c32768'")
    if (
        long.lead.tolist() != list(leads)
        or not long.rows.eq(239703).all()
        or not long.sites.eq(77).all()
        or not long.dates.eq(69).all()
    ):
        raise ValueError(
            "Large maximum-context scores must cover the common test sample at each lead."
        )
    return scores


def context_summary(study, leads=LEADS):
    """One fixed-checkpoint history comparison per model and lead on identical targets."""
    models = [
        ("Chronos-2", "chronos2_c672", "chronos2_c8192", 8192),
        ("Chronos-3 Base", "chronos3_c672", "chronos3_c32768", 32768),
        ("Chronos-3 Large", "large_c672", "large_c32768", 32768),
        ("Timestral", "timestral_c672", "timestral_c32768", 32768),
        ("T0-gamma", "t0gamma_c672", "t0gamma_all_history", None),
    ]
    rows = []
    for lead in leads:
        folder = study / f"chronos3/large/d{lead:02d}"
        rival = study / f"chronos3/rival_endpoints/d{lead:02d}"
        history = pd.read_csv(folder / "history_coverage.csv").set_index("context")
        scores, pairs = [], []
        for directory in (folder, rival):
            table = pd.read_csv(directory / "scores.csv").set_index("arm", verify_integrity=True)
            if not (
                table.lead.eq(lead)
                & table.rows.eq(239703)
                & table.dates.eq(69)
                & table.sites.eq(77)
            ).all():
                raise ValueError(f"Different verification support in {directory}")
            scores.append(table)
            pairs.append(
                pd.read_csv(directory / "paired.csv")
                .query("metric == 'site_ncrps'")
                .set_index(["model", "reference"], verify_integrity=True)
            )
        if "large_c32768" in scores[1].index:
            for metric in ("site_ncrps", "coverage80"):
                np.testing.assert_allclose(
                    scores[0].loc["large_c32768", metric], scores[1].loc["large_c32768", metric]
                )
        for model, short, long, window in models:
            is_rival = long in {"timestral_c32768", "t0gamma_all_history"}
            source = int(is_rival)
            a, b = scores[source].loc[short], scores[source].loc[long]
            pair = pairs[source].loc[(long, short)]
            np.testing.assert_allclose(pair.change, b.site_ncrps - a.site_ncrps, atol=1e-10)
            if (pair.lead, pair.blocks, pair.bootstrap_draws, pair.sites_evaluated, pair.dates) != (
                lead,
                25,
                999,
                77,
                69,
            ):
                raise ValueError(f"Different bootstrap support for {model} at lead {lead}")
            if is_rival:
                manifest = json.loads((rival / f"{long}.json").read_text())
                low, high = manifest["steps_min"], manifest["steps_max"]
                origins = manifest["origins"]
                original, slots = manifest["original_readings"], manifest["total_input_slots"]
                if manifest["lead"] != lead or (window and (low, high) != (window, window)):
                    raise ValueError(f"Different input window in {rival}/{long}.json")
            else:
                record = history.loc[window]
                low = high = window
                origins, original, slots = record.site_origins, record.original, record.slots
            if origins != 5038 or not (
                672 <= low <= slots / origins <= high and 0 < original <= slots
            ):
                raise ValueError(f"Invalid supplied input counts for {model} at lead {lead}")
            rows.append(
                dict(
                    model=model,
                    lead_days=lead,
                    short_input_slots=672,
                    long_input_policy="all available" if window is None else "maximum window",
                    long_input_slots_min=int(low),
                    long_input_slots_max=int(high),
                    long_original_readings_pct=100 * original / slots,
                    short_ncrps_pct=a.site_ncrps,
                    long_ncrps_pct=b.site_ncrps,
                    change_long_minus_short_pp=pair.change,
                    ci95_low_pp=pair.lo,
                    ci95_high_pp=pair.hi,
                    long_coverage80_pct=b.coverage80,
                    sites_with_lower_ncrps=int(pair.sites_with_lower_error),
                    scored_readings=int(b.rows),
                    sites=int(b.sites),
                    dates=int(b.dates),
                )
            )
    return pd.DataFrame(rows)


def probability_above(grid, threshold, levels=LEVELS):
    """P(Y > threshold) for the benchmark's linear quantile function and constant tails."""
    passed = (grid <= threshold[:, None]).sum(axis=1)
    below = passed == 0
    above = passed == len(levels)
    inside = ~(below | above)
    exceed = np.empty(len(grid), dtype=float)
    exceed[below] = 1
    exceed[above] = 0
    hi = passed[inside]
    ii = np.nonzero(inside)[0]
    left = grid[ii, hi - 1].astype(float)
    right = grid[ii, hi].astype(float)
    fraction = (threshold[inside] - left) / (right - left)
    exceed[inside] = 1 - (levels[hi - 1] + fraction * (levels[hi] - levels[hi - 1]))
    return exceed


def point_statistics(q, panel, draws):
    error = panel.y - q[:, 6]
    n = draws @ panel.n
    total = draws @ panel.total
    keep = (n > 0) & (total > 0)
    n, total = np.where(keep, n, np.nan), np.where(keep, total, np.nan)
    # Tail-frequency cutoffs are fixed by the same full-test site means as the briefing.
    mean = panel.total.sum(axis=0) / panel.n.sum(axis=0)
    normalised = 100 * error / mean[panel.site]
    rmse = np.sqrt((draws @ panel.collect(error**2)) / n)
    return {
        "bias_pct": 100 * ((draws @ panel.collect(error)) / total).mean(axis=1),
        "mae_pct": 100 * ((draws @ panel.collect(abs(error))) / total).mean(axis=1),
        "rmse_pct": 100 * (rmse * n / total).mean(axis=1),
        "under_by_over_25pct": 100 * ((draws @ panel.collect(normalised > 25)) / n).mean(axis=1),
        "over_by_over_25pct": 100 * ((draws @ panel.collect(normalised < -25)) / n).mean(axis=1),
    }


def event_statistics(q, y, threshold, block, draws):
    high = y > threshold
    counts = warning_counts(y, threshold, q)

    def by_block(x):
        return draws @ np.bincount(block, weights=x, minlength=draws.shape[1])

    n = by_block(np.ones(len(y)))
    p = probability_above(q, threshold)
    results = {"probability": {"brier": by_block((p - high) ** 2) / n}}
    for level, cutoff in [("median", 6), ("upper90", -2)]:
        alert = q[:, cutoff] > threshold
        hit = by_block(alert & high)
        missed = by_block(~alert & high)
        false = by_block(alert & ~high)
        results[level] = {
            "detection_pct": 100 * hit / (hit + missed),
            "false_share_of_warnings_pct": 100 * false / (hit + false),
            "false_positive_rate_pct": 100 * false / (n - hit - missed),
            "critical_success_index_pct": 100 * hit / (hit + missed + false),
        }
    return results, counts


def peak_statistics(grid, keep, sites, obs, block, draws):
    nsites = sites.max() + 1
    cells = block * nsites + sites

    def totals(x):
        n = draws.shape[1] * nsites
        return draws @ np.bincount(cells, weights=x, minlength=n).reshape(-1, nsites)

    median = grid[keep, :48, 6]
    error, first, nearest = peak_errors(obs, median)
    sampled_peak = totals(obs.max(axis=1))
    site_error = totals(error) / np.where(sampled_peak > 0, sampled_peak, np.nan)
    # A clock error in half-hours is discrete, so its median can be reconstructed
    # from 48 bins without materialising all resampled site-days.
    bin_id = block * 48 + (2 * first).astype(int)
    hist = draws @ np.bincount(bin_id, minlength=48 * draws.shape[1]).reshape(-1, 48)
    cum = np.cumsum(hist, axis=1)
    n = cum[:, -1]
    lower = (cum <= ((n - 1) // 2)[:, None]).sum(axis=1)
    upper = (cum <= (n // 2)[:, None]).sum(axis=1)
    nearest_hits = draws @ np.bincount(block, weights=nearest <= 1, minlength=draws.shape[1])
    predicted = median == median.max(axis=1, keepdims=True)
    observed = obs == obs.max(axis=1, keepdims=True)
    tied = predicted.sum(axis=1) > 1
    predicted_ties = draws @ np.bincount(block, weights=tied, minlength=draws.shape[1])
    # Fraction of equally likely pairs of tied maxima that are within two
    # half-hours. This avoids always choosing the closest tied pair.
    near_pairs = (observed & predicted).sum(axis=1)
    for lag in (1, 2):
        near_pairs += (observed[:, lag:] & predicted[:, :-lag]).sum(axis=1)
        near_pairs += (predicted[:, lag:] & observed[:, :-lag]).sum(axis=1)
    expected = near_pairs / (observed.sum(axis=1) * predicted.sum(axis=1))
    expected_hits = draws @ np.bincount(block, weights=expected, minlength=draws.shape[1])
    return {
        "height_mae_pct": 100 * site_error.mean(axis=1),
        "median_abs_timing_hours": (lower + upper) / 4,
        "first_within_one_hour_pct": 100 * cum[:, 2] / n,
        "any_tied_within_one_hour_pct": 100 * nearest_hits / n,
        "multiple_forecast_maxima_pct": 100 * predicted_ties / n,
        "uniform_ties_within_one_hour_pct": 100 * expected_hits / n,
    }


def forecast_archives(study, lead, mask, full_context):
    root = study / "chronos3"
    short = [(C2, 672, path_for(study, C2, lead)), (C3, 672, root / f"d{lead:02d}/base_c672.npy")]
    packed = []
    if full_context:
        candidates = [
            ("chronos2_c8192", 8192, root / f"context_full/d{lead:02d}/chronos2_c8192.npz"),
            ("chronos3_base_c32768", 32768, root / f"context_full/d{lead:02d}/chronos3_c32768.npz"),
            ("chronos3_large_c672", 672, root / f"large/d{lead:02d}/large_c672.npz"),
            (LARGE, 32768, root / f"large/d{lead:02d}/large_c32768.npz"),
        ]
        packed = [group for group in candidates if group[-1].is_file()]
        if not packed:
            raise FileNotFoundError(
                f"No Large or maximum-context forecast is available at lead {lead}"
            )

    shape = (*mask.shape, len(LEVELS))
    for model, context, path in short:
        grid = np.load(path, mmap_mode="r")
        if grid.shape != shape:
            raise ValueError(f"{path} does not match the test manifest")
        yield model, context, grid
    for model, context, path in packed:
        yield model, context, load_packed(path, mask)


def run(study, full_context_lead=None):
    test = pd.read_parquet(study / "issues.parquet").query("split == 'test'").reset_index(drop=True)
    with np.load(study / "panel.npz") as archive:
        a = {key: archive[key] for key in ["utc", "y"]}
    panel = SitePanel(test, a)
    _, train, _ = training_meter(a)
    row = np.where(panel.mask)[0]
    threshold = np.nanquantile(train, 0.9, axis=0)[test.j.to_numpy()[row]]
    block = panel.cell // panel.ns
    draws = np.vstack([np.ones(panel.nb, dtype=int), panel.draws])
    keep, sites, obs = complete_peak_days(test, a, panel)
    # Index the peak days by the occupied blocks of the common half-hour panel.
    origin = test.day.iloc[row].min()
    id_by_row = ((test.day - origin).dt.days // 14).to_numpy()
    occupied = np.unique(id_by_row[row])
    np.testing.assert_array_equal(np.searchsorted(occupied, id_by_row[row]), block)
    peak_block = np.searchsorted(occupied, id_by_row[keep])
    assert (len(panel.y), panel.ns, panel.dates, len(obs)) == (239703, 77, 69, 4720)
    score_archive = pd.read_csv(study / "chronos3/scores.csv").set_index(["model", "lead"])
    peak_archive = pd.read_csv(study / "classic_benchmark/peak_height_and_time.csv").set_index(
        "lead"
    )
    scores, pairs, alerts = [], [], []
    for lead in LEADS if full_context_lead is None else [full_context_lead]:
        previous = {}
        for model, context, grid in forecast_archives(
            study, lead, panel.mask, full_context_lead is not None
        ):
            q = grid[panel.mask]
            assert np.isfinite(q).all() and (np.diff(q, axis=1) >= 0).all()
            point = point_statistics(q, panel, draws)
            if (model, lead) in score_archive.index:
                orig = score_archive.loc[(model, lead)]
                np.testing.assert_allclose(
                    [point["bias_pct"][0], point["mae_pct"][0]], [-orig.site_bias, orig.site_nmae]
                )
            event, counts = event_statistics(q, panel.y, threshold, block, draws)
            alerts.extend(dict(lead=lead, model=model, **record) for record in counts)
            peak = peak_statistics(grid, keep, sites, obs, peak_block, draws)
            if model == C2:
                orig_peak = peak_archive.loc[lead]
                np.testing.assert_allclose(
                    [
                        peak[metric][0]
                        for metric in (
                            "height_mae_pct",
                            "median_abs_timing_hours",
                            "first_within_one_hour_pct",
                            "any_tied_within_one_hour_pct",
                        )
                    ],
                    [
                        orig_peak.peak_nmae,
                        orig_peak.median_abs_timing_hours,
                        orig_peak.first_peaks_within_1h_pct,
                        orig_peak.any_tied_peaks_within_1h_pct,
                    ],
                    rtol=2e-6,
                )
            metrics = {"point": point, "peak": peak, **event}
            for kind, group in metrics.items():
                support = dict(
                    readings=48 * len(obs) if kind == "peak" else len(panel.y),
                    sites=panel.ns,
                    dates=panel.dates,
                )
                if kind == "peak":
                    support["complete_site_days"] = len(obs)
                for metric, values in group.items():
                    key = dict(lead=lead, model=model, context=context, task=kind, metric=metric)
                    scores.append(dict(**key, **support, value=values[0]))
                    references = previous.setdefault((kind, metric), {})
                    for reference, ref_values in references.items():
                        delta = values - ref_values
                        boot = delta[1:][np.isfinite(delta[1:])]
                        lo, hi = np.quantile(boot, [0.025, 0.975])
                        pairs.append(
                            dict(
                                **key,
                                **support,
                                reference=reference,
                                change=delta[0],
                                lo=lo,
                                hi=hi,
                                blocks=panel.nb,
                                bootstrap_draws=len(boot),
                            )
                        )
                    references[model] = values

    dest = study / "chronos3/verification"
    if full_context_lead is not None:
        dest = dest / f"d{full_context_lead:02d}"
    dest.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest) as work:
        for name, records in [("scores", scores), ("paired", pairs), ("warning_counts", alerts)]:
            path = Path(work) / f"{name}.csv"
            pd.DataFrame(records).to_csv(path, index=False)
            path.replace(dest / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--full-context-leads", nargs="+", type=int, choices=LEADS)
    outputs.add_argument("--context-summary", action="store_true")
    args = parser.parse_args()
    if args.context_summary:
        summary = context_summary(OUT / "main")
        dest = OUT / "main/chronos3/large/context_summary.csv"
        with TemporaryDirectory(dir=dest.parent) as work:
            path = Path(work) / dest.name
            summary.to_csv(path, index=False, float_format="%.6f")
            path.replace(dest)
    else:
        for lead in args.full_context_leads or [None]:
            run(OUT / "main", lead)
