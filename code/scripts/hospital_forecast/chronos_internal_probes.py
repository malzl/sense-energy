"""Probe Chronos-2 on paired, load-only D1 windows with observed hospital targets.

The seeded sample deliberately covers different historical gap sizes. Summary
statistics describe these selected windows, not the distribution of test issues.
"""

import argparse
from contextlib import nullcontext

import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline
from windows import LENGTH, OUT

REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"
SEED = 4072
GAPS = ("none", "1_to_33", "34_plus")
ARCHIVE_LEVELS = [0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95]


def select_windows(study, per_stratum):
    root = OUT / study
    issues = pd.read_parquet(root / "issues.parquet").query("split == 'test'").copy()
    with np.load(root / "panel.npz") as archive:
        original, filled, calendar = (archive[name] for name in ("y", "hist", "calendar"))
    sites = issues.j.to_numpy()[:, None]
    past = issues["last"].to_numpy()[:, None] + np.arange(1 - LENGTH, 1)
    target = issues["first"].to_numpy()[:, None] + np.arange(issues.n.max())
    valid_steps = np.arange(issues.n.max()) < issues.n.to_numpy()[:, None]
    y = original[np.minimum(target, len(original) - 1), sites]
    complete = (np.isfinite(y) | ~valid_steps).all(axis=1)
    issues["missing"] = np.isnan(original[past, sites]).sum(axis=1)
    issues["gap"] = pd.cut(issues.missing, [-1, 0, 33, LENGTH], labels=GAPS)
    issues["study"] = study
    # One row per manifest entry, including occasions with incomplete verification.
    ph = calendar[past, 4]
    issues["constant_zero_past_holiday"] = np.all(ph == 0, axis=1)
    holiday = issues.loc[issues.holiday]
    holiday_stats = dict(
        study=study,
        all_issues=len(issues),
        holiday_issues=len(holiday),
        holiday_days=holiday.day.nunique(),
        first_holiday_after_zero_history_issues=int(holiday.constant_zero_past_holiday.sum()),
        first_holiday_after_zero_history_days=holiday.loc[
            holiday.constant_zero_past_holiday, "day"
        ].nunique(),
    )
    rng = np.random.default_rng(SEED)
    selected, counts = [], []
    for gap in GAPS:
        available = np.flatnonzero(complete & issues.gap.eq(gap).to_numpy())
        # Give each site a turn before repeating any site, with randomized order.
        candidates = issues.iloc[rng.permutation(available)][["site"]].copy()
        candidates["occurrence"] = candidates.groupby("site", sort=False).cumcount()
        chosen = candidates.sort_values("occurrence", kind="stable").head(per_stratum).index
        indices = issues.index.get_indexer(chosen)
        selected.extend(indices.tolist())
        counts.append(
            dict(
                study=study,
                gap=gap,
                eligible_complete=len(available),
                selected=len(indices),
                selected_sites=candidates.loc[chosen, "site"].nunique(),
            )
        )
    keys = issues.iloc[selected].reset_index(drop=True)
    masks = valid_steps[selected]
    obs = np.where(masks, y[selected], np.nan)
    return (
        keys,
        original[past[selected], sites[selected]],
        filled[past[selected], sites[selected]],
        obs,
        counts,
        holiday_stats,
    )


def forecast(model, x, horizon, device, use_bf16, batch_size):
    with (
        torch.inference_mode(),
        torch.autocast(device.split(":")[0], dtype=torch.bfloat16) if use_bf16 else nullcontext(),
    ):
        quantiles, _ = model.predict_quantiles(
            torch.from_numpy(x[:, None, :]),
            prediction_length=horizon,
            quantile_levels=model.quantiles,
            cross_learning=False,
            batch_size=batch_size,
        )
    return torch.stack([q[0] for q in quantiles]).float().numpy()


def describe_shift(shift, prefix):
    return {
        f"{prefix}_mae_kwh": np.mean(np.abs(shift)),
        f"{prefix}_p95_abs_kwh": np.quantile(np.abs(shift), 0.95),
        f"{prefix}_max_abs_kwh": np.max(np.abs(shift)),
    }


def summarize(keys, y, base, native, affine, levels, precision):
    archive = [levels.index(q) for q in ARCHIVE_LEVELS]
    daily = []
    summaries = []
    for (study, gap), group in keys.groupby(["study", "gap"], observed=True, sort=False):
        i = group.index.to_numpy()
        mask = np.isfinite(y[i])
        target = y[i][mask]
        standard = base[i][mask]
        affine_error = (affine[i][mask] - 128) / 2 - standard

        # For the native-mask comparison apply the same 13-level rearrangement
        # and non-negativity rule as the published project archive.
        imp, nat = [
            np.maximum(np.sort(pred[i][..., archive], axis=-1), 0) for pred in (base, native)
        ]
        low, med, high = (ARCHIVE_LEVELS.index(q) for q in (0.1, 0.5, 0.9))
        med_shift = nat[..., med] - imp[..., med]
        width_shift = (nat[..., high] - nat[..., low]) - (imp[..., high] - imp[..., low])
        result = dict(
            study=study,
            gap=gap,
            precision=precision,
            sites=group.site.nunique(),
            windows=len(i),
            target_half_hours=len(target),
            median_missing_slots=group.missing.median(),
            median_abs_observed_kwh=np.median(np.abs(target)),
            native_adjacent_quantile_tie_fraction=np.mean(np.diff(standard, axis=-1) == 0),
            **describe_shift(affine_error, "affine_all_heads"),
            **describe_shift(affine_error[:, levels.index(0.5)], "affine_q50"),
            **describe_shift(med_shift[mask], "mask_vs_fill_q50"),
            **describe_shift(width_shift[mask], "mask_vs_fill_80width"),
        )
        for label, p in (("fill", imp), ("mask", nat)):
            result[f"{label}_mae_kwh"] = np.abs(p[..., med][mask] - target).mean()
            result[f"{label}_coverage80"] = (
                (p[..., low][mask] <= target) & (target <= p[..., high][mask])
            ).mean()
            result[f"{label}_width80_kwh"] = (p[..., high] - p[..., low])[mask].mean()
        summaries.append(result)
        for j, r in enumerate(group.itertuples()):
            row = dict(
                study=study,
                gap=gap,
                site=r.site,
                day=r.day.date(),
                precision=precision,
                missing_slots=r.missing,
                target_half_hours=r.n,
            )
            for label, p in (("fill", imp), ("mask", nat)):
                row[f"{label}_mae_kwh"] = np.abs(p[j, : r.n, med] - y[i[j], : r.n]).mean()
                row[f"{label}_mean_width80_kwh"] = (p[j, : r.n, high] - p[j, : r.n, low]).mean()
            row["mean_abs_q50_shift_kwh"] = np.abs(med_shift[j, : r.n]).mean()
            daily.append(row)
    return summaries, daily


def run(device, per_stratum, batch_size, threads):
    torch.set_num_threads(threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    cohorts = [select_windows(s, per_stratum) for s in ("main", "mobility")]
    keys = pd.concat([c[0] for c in cohorts], ignore_index=True)
    raw, filled, y = [np.concatenate([c[j] for c in cohorts]) for j in (1, 2, 3)]
    assert np.isfinite(filled).all() and np.array_equal(
        filled[np.isfinite(raw)], raw[np.isfinite(raw)]
    )
    offset = (keys["first"] - keys["last"] - 1).to_numpy()[:, None]
    steps = offset + np.minimum(np.arange(y.shape[1]), keys.n.to_numpy()[:, None] - 1)
    horizon = int(steps.max() + 1)
    dest = OUT / "chronos_internal"
    dest.mkdir(exist_ok=True)
    pd.DataFrame([row for c in cohorts for row in c[4]]).to_csv(
        dest / "probe_sample.csv", index=False
    )
    pd.DataFrame([c[5] for c in cohorts]).to_csv(dest / "probe_holidays.csv", index=False)
    summary, daily, baseline = [], [], {}
    for precision, dtype in (("float32", torch.float32), ("bfloat16", torch.bfloat16)):
        model = BaseChronosPipeline.from_pretrained(
            "amazon/chronos-2",
            revision=REVISION,
            local_files_only=True,
            device_map=device,
            torch_dtype=dtype,
        )
        levels = model.quantiles
        forecasts = []
        for x in (filled, raw, 2 * filled + 128):
            p = forecast(model, x, horizon, device, dtype == torch.bfloat16, batch_size)
            forecasts.append(np.take_along_axis(p, steps[..., None], axis=1))
        base, native, affine = forecasts
        baseline[precision] = base
        result, windows = summarize(keys, y, base, native, affine, levels, precision)
        summary.extend(result)
        daily.extend(windows)
        print(precision, "complete", len(keys), "windows", flush=True)
        del model
    for row in summary:
        i = keys.study.eq(row["study"]) & keys.gap.eq(row["gap"])
        delta = (baseline["bfloat16"][i] - baseline["float32"][i])[np.isfinite(y[i])]
        row.update(describe_shift(delta, "bf16_vs_fp32"))
        row.update(describe_shift(delta[:, levels.index(0.5)], "bf16_vs_fp32_q50"))
        row.update(dict(device=device, torch_version=str(torch.__version__), seed=SEED))
    pd.DataFrame(summary).to_csv(dest / "probe_summary.csv", index=False)
    pd.DataFrame(daily).to_csv(dest / "probe_windows.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--per-stratum", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    run(args.device, args.per_stratum, args.batch_size, args.threads)
