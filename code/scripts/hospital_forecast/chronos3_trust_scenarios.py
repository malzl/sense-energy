"""Verify day-ahead trust peaks from Chronos-3 site marginals on the published trust-days.

Run infer in the isolated Chronos-3 environment, and score in the study environment.
After the full Large day-ahead site replay, score-large swaps in its marginals and
holds the 64-member donor ranks, random seeds, and case roster fixed. The donor
model for both Chronos-3 checkpoints is the day-ahead Base forecast with 672 inputs.
All scores give each trust equal weight. The uncertainty calculation resamples
the same 14-day calendar blocks for all trusts and both sides of each comparison.
Run score-halfhours after the hierarchy has been scored to compare the thirteen
trust quantiles for individual half-hours under the same Large draws used for peaks.
"""

import argparse
import zlib

import numpy as np
import pandas as pd
from copula_dates import historical_issues
from horizon_design import LEADS, TZ, at_lead
from windows import LENGTH, OUT, save_predictions

STUDY = OUT / "main"
DEST = STUDY / "chronos3/verification"
HISTORY = DEST / "d01_history_c672.npy"
METHODS = ("iid", "empirical_time", "empirical")
METRICS = (
    "peak_ncrps",
    "peak_crps_kwh",
    "peak_coverage80",
    "peak_width80_kwh",
    "peak_timing_mae_h",
    "peak_timing_crps_h",
)


def infer():
    import torch
    from chronos import Chronos3Pipeline
    from chronos3_forecast import MODEL_ID, REVISION, forecast

    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("The Chronos-3 historical replay needs a visible GPU.")
    keys = historical_issues(pd.read_parquet(STUDY / "issues.parquet"))
    with np.load(STUDY / "panel.npz") as archive:
        arrays = {key: archive[key] for key in ("utc", "y", "hist")}
    model = Chronos3Pipeline.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        local_files_only=True,
        device_map="cuda:0",
        dtype=torch.bfloat16,
    )
    origins = at_lead(keys, arrays, 1)
    print(f"Forecasting {len(origins)} site-days at 672 context with {MODEL_ID}.", flush=True)
    prediction = forecast(model, origins, arrays, LENGTH, 64)
    DEST.mkdir(parents=True, exist_ok=True)
    save_predictions(DEST, HISTORY.stem, prediction)
    print(f"Saved {HISTORY.name}", flush=True)


def halfhour_scores(cases, actual, summed_quantiles):
    """Verify the trust marginals using the same thirteen levels and loss as the hierarchy."""
    from chronos3_hierarchy import DEST as hierarchy
    from chronos3_hierarchy import case_stats, paired_interval, summarize
    from chronos3_large_trust import DEST as output

    direct = np.load(output / "halfhour_quantiles.npy", mmap_mode="r")
    np.testing.assert_allclose(actual.max(axis=1), cases.peak_actual_kwh, atol=1e-8, rtol=0)
    stats = {
        method: case_stats(cases, "group", actual, grid[:, :, 6], grid)
        for method, grid in {"direct": direct, **summed_quantiles}.items()
    }
    summary = pd.DataFrame([summarize("trust", method, s) for method, s in stats.items()])
    direct_ref = pd.read_csv(hierarchy / "scores.csv").query(
        "lead == 1 and level == 'trust' and method == 'direct'"
    )
    assert len(direct_ref) == 1
    direct_stats = summary.loc[summary.method.eq("direct")]
    metrics = direct_stats.select_dtypes("number").columns
    np.testing.assert_allclose(direct_stats[metrics], direct_ref[metrics], rtol=1e-10)
    # Peak scores give every trust equal weight. Retain the same weighting for
    # the explicit half-hour versus peak coverage contrast as well as pooled coverage.
    by_trust = {
        method: frame.groupby("node")[["coverage80", "hours"]].sum()
        for method, frame in stats.items()
    }
    summary["coverage80_equal_trust"] = summary.method.map(
        {
            method: 100 * (table.coverage80 / table.hours).mean()
            for method, table in by_trust.items()
        }
    )
    comparisons = [
        ("shared_day_sites", "independent_site_paths"),
        ("shared_day_sites", "independent_sites_slots"),
        ("independent_site_paths", "independent_sites_slots"),
        ("shared_day_sites", "direct"),
        ("independent_site_paths", "direct"),
        ("independent_sites_slots", "direct"),
    ]
    diffs = pd.DataFrame(
        [paired_interval("trust", method, ref, stats, "ncrps") for method, ref in comparisons]
    )
    for name, table in [("halfhour_scenario_scores", summary), ("halfhour_scenario_paired", diffs)]:
        temp = output / f"{name}.tmp"
        table.assign(lead=1).to_csv(temp, index=False)
        temp.replace(output / f"{name}.csv")
    print(summary[["method", "ncrps", "coverage80", "width80_kwh"]].round(3).to_string(index=False))


def shared_scenarios(large, check_halfhours=False):
    from chronos3_peak import reference
    from copula import MEMBERS, Copulas, error_ranks, grids, pack
    from copula_scores import score_day
    from design import DATES
    from horizon_joint import eligibility

    reference_days = reference()
    keys = pd.read_parquet(STUDY / "issues.parquet")
    test = keys.loc[keys.split.eq("test")]
    history = historical_issues(keys)
    with np.load(STUDY / "panel.npz") as archive:
        arrays = {key: archive[key] for key in ("utc", "y")}
    cutoff = at_lead(test, arrays, max(LEADS)).issue.min()
    close = (history.day + pd.Timedelta(days=1)).dt.tz_localize(TZ)
    history_mask = (close <= cutoff).to_numpy() & eligibility(history, arrays)
    test_mask = test.scheduled.to_numpy() & eligibility(test, arrays)
    local = pd.to_datetime(arrays["utc"], unit="ns", utc=True).tz_convert(TZ)
    civil = local.tz_localize(None).normalize()
    train_start, train_end = DATES["main"][:2]
    scale = np.nanmean(
        arrays["y"][(civil >= train_start) & (civil <= train_end)], axis=0, dtype="float64"
    )

    hist_grid = np.load(HISTORY, mmap_mode="r")
    hdays, hy, hq = pack(history.loc[history_mask], hist_grid[history_mask], arrays)
    if large:
        with np.load(STUDY / "chronos3/large/d01/large_c32768.npz") as archive:
            np.testing.assert_array_equal(archive["row"], np.flatnonzero(test_mask))
            test_quantiles = archive["forecast"]
    else:
        test_quantiles = np.load(STUDY / "chronos3/d01/base_c672.npy", mmap_mode="r")[test_mask]
    days, y, q = pack(test.loc[test_mask], test_quantiles, arrays)
    usable_history = error_ranks(hy, hq, scale)
    roster = pd.read_csv(STUDY / "roster.csv")
    groups = roster.groupby("organisation_name").indices
    records = []
    model = "chronos3_large" if large else "chronos3"
    if large:
        ensemble = np.full((len(reference_days), MEMBERS, 48), np.nan, dtype="float32")
        # Preserve the order of the separately issued direct trust forecasts.
        index = pd.MultiIndex.from_frame(reference_days[["group", "day"]])
    if check_halfhours:
        from foundation import LEVELS

        assert large
        methods = {
            "iid": "independent_sites_slots",
            "empirical_time": "independent_site_paths",
            "empirical": "shared_day_sites",
        }
        quantiles = {
            name: np.full((len(reference_days), 48, len(LEVELS)), np.nan)
            for name in methods.values()
        }
        observed = np.full((len(reference_days), 48), np.nan)
    for group, group_days in reference_days.groupby("group"):
        sites = groups[group]
        donors = usable_history[:, :, sites]
        if np.isfinite(donors).all(axis=(1, 2)).sum() < 8:
            raise ValueError(f"Too few pre-test residual templates for {group}")
        copula = Copulas(donors)
        loc = pd.Index(days).get_indexer(group_days.day)
        if np.any(loc < 0):
            raise ValueError("Missing target days for study trust")
        for day_index in loc:
            date = pd.Timestamp(days[day_index])
            actual = y[day_index][:, sites]
            if large:
                row = index.get_loc((group, date))
                if check_halfhours:
                    observed[row] = actual.sum(axis=1, dtype=float)
            margin = grids(q[day_index][:, sites], MEMBERS)
            rng = np.random.default_rng([413, zlib.crc32(group.encode()), date.toordinal()])
            for method, ranks in copula.ranks(rng, MEMBERS):
                if method in METHODS:
                    draws = np.take_along_axis(margin, ranks, axis=0)
                    result = score_day(draws, actual, scale[sites])
                    if large and method == "empirical":
                        ensemble[row] = draws.sum(axis=2)
                    if check_halfhours and method in methods:
                        # The 64 equally weighted members represent midpoint probabilities.
                        # Permuting entire site trajectories isolates cross-site dependence.
                        quantiles[methods[method]][row] = np.quantile(
                            draws.sum(axis=2), LEVELS, axis=0, method="hazen"
                        ).T
                    records.append(
                        dict(
                            model=model,
                            method=method,
                            day=date,
                            group=group,
                            sites=len(sites),
                            **result,
                        )
                    )
    if large:
        from chronos3_large_trust import DEST as trust_directory

        assert np.isfinite(ensemble).all()
        cases = pd.read_parquet(trust_directory / "cases.parquet")
        cases["day"] = cases.day.dt.as_unit("ns")
        pd.testing.assert_index_equal(index, pd.MultiIndex.from_frame(cases[["group", "day"]]))
        temp = trust_directory / "shared_day_ensemble.tmp.npy"
        np.save(temp, ensemble)
        temp.replace(trust_directory / "shared_day_ensemble.npy")
        if check_halfhours:
            halfhour_scores(cases, observed, quantiles)
    return pd.DataFrame(records), hdays, cutoff


def score(large=False):
    from chronos3_peak import reference, scored_direct
    from design import DATES
    from horizon_comparisons import intervals, paired

    reference_days = reference()
    c3, hdays, cutoff = shared_scenarios(False)
    c2 = (
        pd.read_csv(STUDY / "horizons/trust_days.csv", parse_dates=["day"])
        .query("lead == 1 and pool == 'trust' and model == 'chronos2_load' and method in @METHODS")
        .assign(model="chronos2")
    )
    direct = scored_direct().assign(model="chronos3", method="direct_max")
    scores = pd.concat([c3, c2, direct], ignore_index=True)
    output = DEST
    if large:
        from chronos3_large_trust import DEST as output
        from chronos3_large_trust import SHORT, direct_cases

        large_scenarios, _, _ = shared_scenarios(True)
        large_direct = direct_cases().assign(model="chronos3_large", method="direct_max")
        scores = pd.concat([scores, large_scenarios, large_direct], ignore_index=True)
        if (SHORT / "fit.json").exists():
            short_direct = direct_cases(SHORT).assign(
                model="chronos3_large_c672", method="direct_max"
            )
            scores = pd.concat([scores, short_direct], ignore_index=True)
    summaries = []
    for (model, method), group in scores.groupby(["model", "method"], sort=False):
        diff = paired(
            group,
            reference_days,
            ["peak_ncrps"],
            ["peak_actual_kwh", "site_scale_sum_kwh", "sites"],
        )
        if len(diff) != 433 or len(group) != 433:
            raise ValueError("Incomplete trust-day comparison")
        means = group.groupby("group")[list(METRICS)].mean().mean()
        means["peak_coverage80"] *= 100
        coverage_interval = intervals(
            group.set_index(["group", "day"], verify_integrity=True)[["peak_coverage80"]],
            pd.Timestamp(DATES["main"][4]),
            14,
            True,
            "all_dates_14d",
        ).iloc[0]
        np.testing.assert_allclose(means["peak_coverage80"], coverage_interval.change)
        summaries.append(
            dict(
                model=model,
                method=method,
                trusts=group.group.nunique(),
                dates=group.day.nunique(),
                trust_days=len(group),
                coverage80_lo=coverage_interval.lo,
                coverage80_hi=coverage_interval.hi,
                calibration_last_date=pd.Timestamp(hdays.max()).date()
                if method in ("empirical", "empirical_time")
                else None,
                earliest_test_issue_across_leads=cutoff.isoformat(),
                dependence_template=(
                    "chronos3_base_c672" if model.startswith("chronos3") else "chronos2_c672"
                )
                if method in ("empirical", "empirical_time")
                else None,
                **means,
            )
        )

    grouped = scores.groupby(["model", "method"])
    comparisons = [(("chronos3", m), ("chronos2", m)) for m in METHODS]
    comparisons.extend(
        [
            (("chronos3", "empirical"), ("chronos3", "iid")),
            (("chronos3", "empirical"), ("chronos3", "empirical_time")),
            (("chronos3", "direct_max"), ("chronos3", "empirical")),
        ]
    )
    if large:
        comparisons.extend(
            [(("chronos3_large", m), ("chronos3", m)) for m in [*METHODS, "direct_max"]]
        )
        comparisons.extend(
            [
                (("chronos3_large", "empirical"), ("chronos3_large", "iid")),
                (("chronos3_large", "empirical"), ("chronos3_large", "empirical_time")),
                (("chronos3_large", "direct_max"), ("chronos3_large", "empirical")),
            ]
        )
    changes = []
    for left, right in comparisons:
        lhs, rhs = grouped.get_group(left), grouped.get_group(right)
        metrics = [name for name in METRICS if lhs[name].notna().all() and rhs[name].notna().all()]
        diff = paired(lhs, rhs, metrics, ["peak_actual_kwh", "sites", "site_scale_sum_kwh"])
        result = intervals(diff, pd.Timestamp(DATES["main"][4]), 14, True, "all_dates_14d")
        changes.append(
            result.assign(
                model=left[0], method=left[1], reference_model=right[0], reference_method=right[1]
            )
        )
    summary = pd.DataFrame(summaries)
    for name, table in [
        ("trust_scenario_scores", summary),
        ("trust_scenario_paired", pd.concat(changes, ignore_index=True)),
    ]:
        temp = output / f"{name}.tmp"
        table.to_csv(temp, index=False)
        temp.replace(output / f"{name}.csv")
    print(
        summary[
            [
                "model",
                "method",
                "peak_ncrps",
                "peak_coverage80",
                "peak_width80_kwh",
                "peak_timing_mae_h",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("infer", "score", "score-large", "score-halfhours"))
    stage = parser.parse_args().stage
    if stage == "infer":
        infer()
    elif stage == "score-halfhours":
        shared_scenarios(True, check_halfhours=True)
    else:
        score(large=stage == "score-large")
