"""Chronos-3 Large half-hour and native maximum forecasts on the matched trust panel.

Run infer in the pinned model environment for --context 32768 and --context 672;
use score in the study environment. Peak magnitude uses the native maximum head
over the 48 target slots. Point forecast timing uses the first maximum of the
separately issued half-hour medians. Each trust has equal weight in the summaries.
"""

import argparse
import json

import numpy as np
import pandas as pd
from chronos3_peak import inputs, reference
from windows import OUT

STUDY = OUT / "main"
DEST = STUDY / "chronos3/large_max_context/trust"
MODEL = "amazon/chronos-3-large"
REVISION = "7145d9f8c5e26d06b13dd03a26cb3276e22be9f6"
CONTEXT = 32768
SHORT = DEST / "c672"


def infer(batch_size, context, native=False):
    import torch
    from chronos import Chronos3Pipeline
    from foundation import LEVELS

    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("The maximum-context forecast requires a visible GPU.")
    model = Chronos3Pipeline.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, device_map="cuda:0", dtype=torch.bfloat16
    )
    if model.model_context_length != CONTEXT:
        raise ValueError(f"Unexpected checkpoint context: {model.model_context_length}")
    history, cases = inputs(reference(), context)
    folder = DEST if context == CONTEXT else SHORT
    levels = list(model.quantiles) if native else LEVELS
    if native:
        folder = folder / "native"
    print(f"Loaded {MODEL} and {len(cases)} complete {context}-step histories.", flush=True)
    curves = np.empty((len(cases), 48, len(levels)), dtype=np.float32)
    peaks = np.empty((len(cases), len(levels)), dtype=np.float32)
    for (start, stop), idx in cases.groupby(["start_step", "stop_step"]).indices.items():
        kwargs = dict(
            prediction_length=int(stop),
            quantile_levels=levels,
            context_length=context,
            batch_size=batch_size,
            cross_learning=False,
        )
        for offset in range(0, len(idx), batch_size):
            batch = idx[offset : offset + batch_size]
            with torch.inference_mode():
                quantiles, _ = model.predict_quantiles(history[batch, None, :], **kwargs)
                peak_quantiles, _ = model.predict_quantiles(
                    history[batch, None, :],
                    aggregation="max",
                    aggregation_indices=list(range(start, stop)),
                    **kwargs,
                )
            curves[batch] = torch.stack([x[0, start:stop] for x in quantiles]).float().cpu().numpy()
            peaks[batch] = torch.stack([x[0, 0] for x in peak_quantiles]).float().cpu().numpy()
    folder.mkdir(parents=True, exist_ok=True)
    for name, grid in [("halfhour_quantiles", curves), ("native_peak_quantiles", peaks)]:
        if not np.isfinite(grid).all():
            raise ValueError(f"Missing values in {name}")
        if native:
            np.save(folder / (name + "_raw.npy"), grid)
        temp = folder / (name + ".tmp.npy")
        np.save(temp, np.maximum(0, np.sort(grid, axis=-1)))
        temp.replace(folder / (name + ".npy"))
    temp = folder / "cases.tmp.parquet"
    cases.to_parquet(temp, index=False)
    temp.replace(folder / "cases.parquet")
    (folder / "fit.json").write_text(
        json.dumps(
            dict(
                checkpoint=MODEL,
                revision=REVISION,
                context=context,
                batch_size=batch_size,
                precision="bfloat16",
                cross_learning=False,
                sites="fixed trust benchmark roster",
                quantiles=levels,
                lead_days=1,
            ),
            indent=2,
        )
    )
    print(f"Saved half-hour and native maximum quantiles for {len(cases)} trust-days.", flush=True)


def direct_cases(folder=DEST):
    from chronos3_peak import LEVEL_COLUMNS, scored_direct

    cases = pd.read_parquet(folder / "cases.parquet")
    quantiles = np.load(folder / "native_peak_quantiles.npy")
    cases[LEVEL_COLUMNS] = quantiles
    return scored_direct(cases)


def point_curve_timing(folder, cases):
    """Time the first maximum of the half-hour medians, independently of the maximum head."""
    medians = np.load(folder / "halfhour_quantiles.npy", mmap_mode="r")[:, :, 6]
    with np.load(STUDY / "panel.npz") as archive:
        meter = archive["y"]
    roster = pd.read_csv(STUDY / "roster.csv").groupby("organisation_name").indices
    issues = pd.read_parquet(STUDY / "issues.parquet").query("split == 'test'")
    first_slots = issues[["day", "first"]].drop_duplicates().set_index("day", verify_integrity=True)
    observed_times = []
    for row in cases.itertuples(index=False):
        first = first_slots.loc[row.day, "first"]
        total = meter[first : first + 48, roster[row.group]].sum(axis=1, dtype=float)
        np.testing.assert_allclose(total.max(), row.peak_actual_kwh, rtol=0, atol=1e-8)
        observed_times.append(total.argmax())
    error = abs(medians.argmax(axis=1) - np.asarray(observed_times)) / 2
    return cases.assign(
        point_curve_timing_mae_h=error, point_curve_within_one_hour_pct=100 * (error <= 1)
    )


def context_support(cases):
    roster = pd.read_csv(STUDY / "roster.csv")
    keys = pd.read_parquet(STUDY / "issues.parquet").query("split == 'test'")
    by_day = keys[["day", "last"]].drop_duplicates().set_index("day", verify_integrity=True)
    with np.load(STUDY / "panel.npz") as archive:
        original = np.isfinite(archive["y"])
    row_stats = []
    for group, days in cases.groupby("group"):
        sites = roster.index[roster.organisation_name.eq(group)].to_numpy()
        stops = by_day.loc[days.day, "last"].to_numpy() + 1
        # Prefix sums give counts for the full input history, including any gaps.
        covered = original[:, sites]
        component_count = np.r_[0, np.cumsum(covered.sum(axis=1), dtype="int64")]
        complete_count = np.r_[0, np.cumsum(covered.all(axis=1), dtype="int64")]
        for context in (672, CONTEXT):
            starts = stops - context
            assert starts.min() >= 0
            row_stats.append(
                dict(
                    context=context,
                    trust_days=len(days),
                    trust_slots=context * len(days),
                    observed_trust_slots=(complete_count[stops] - complete_count[starts]).sum(),
                    component_slots=context * len(days) * len(sites),
                    observed_component_slots=(
                        component_count[stops] - component_count[starts]
                    ).sum(),
                )
            )
    support = pd.DataFrame(row_stats).groupby("context", as_index=False).sum()
    support["all_site_history_observed_pct"] = (
        100 * support.observed_trust_slots / support.trust_slots
    )
    support["original_site_readings_pct"] = (
        100 * support.observed_component_slots / support.component_slots
    )
    return support


def score():
    from chronos3_peak import METRICS, scored_direct
    from design import DATES
    from horizon_comparisons import intervals, paired

    arms = {
        "large_direct_c32768": point_curve_timing(DEST, direct_cases()),
        "base_direct_c672": scored_direct(),
        "chronos2_shared_c672": reference(),
    }
    if (SHORT / "fit.json").exists():
        arms["large_direct_c672"] = point_curve_timing(SHORT, direct_cases(SHORT))
    records, comparisons = [], []
    for model, frame in arms.items():
        metrics = [*METRICS, *[name for name in frame if name.startswith("point_curve_")]]
        means = frame.groupby("group")[metrics].mean().mean()
        means["peak_coverage80"] *= 100
        records.append(
            dict(
                model=model,
                group_days=len(frame),
                groups=frame.group.nunique(),
                dates=frame.day.nunique(),
                **means,
            )
        )
    contrasts = [("large_direct_c32768", model) for model in arms if model != "large_direct_c32768"]
    if "large_direct_c672" in arms:
        contrasts.append(("large_direct_c672", "base_direct_c672"))
    for model, baseline in contrasts:
        metrics = [
            *METRICS,
            *[
                name
                for name in arms[model]
                if name.startswith("point_curve_") and name in arms[baseline]
            ],
        ]
        diff = paired(
            arms[model],
            arms[baseline],
            metrics,
            ["sites", "peak_actual_kwh", "site_scale_sum_kwh"],
        )
        if len(diff) != 433:
            raise ValueError(f"{model} has incomplete trust-day support")
        comparison = intervals(diff, pd.Timestamp(DATES["main"][4]), 14, True, "all_dates_14d")
        comparison.loc[comparison.metric.eq("point_curve_within_one_hour_pct"), "unit"] = (
            "percentage points"
        )
        within_trust = diff.groupby(level="group").mean()
        within_trust["peak_coverage80"] *= 100
        leave_one_out = (within_trust.sum() - within_trust) / (len(within_trust) - 1)
        comparison["trusts_with_lower_value"] = comparison.metric.map(within_trust.lt(0).sum())
        comparison["leave_one_trust_out_min"] = comparison.metric.map(leave_one_out.min())
        comparison["leave_one_trust_out_max"] = comparison.metric.map(leave_one_out.max())
        comparisons.append(comparison.assign(model=model, reference=baseline))
    for name, result in [
        ("native_peak_scores", pd.DataFrame(records)),
        ("native_peak_paired", pd.concat(comparisons, ignore_index=True)),
        ("context_support", context_support(arms["large_direct_c32768"])),
    ]:
        temp = DEST / f"{name}.tmp"
        result.to_csv(temp, index=False)
        temp.replace(DEST / f"{name}.csv")
    print(pd.DataFrame(records).round(2).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("infer", "score"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--context", type=int, choices=(672, CONTEXT), default=CONTEXT)
    parser.add_argument("--native-grid", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.stage == "infer":
        infer(args.batch_size, args.context, args.native_grid)
    else:
        score()
