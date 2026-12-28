"""Frozen Chronos-2 holiday upper-tail ablation with the two distance channels switched separately.

Every D1-eligible bank-holiday origin enters the four arms in the same fixed small batches.
The calendar and both channels replay against stored 21-level forecasts. Metrics on site-days
use original observed target slots. Trust maxima use the same pre-test rank donors as before.
"""

import argparse
import os
import zlib

import numpy as np
import pandas as pd
import torch
from copula import MEMBERS, Copulas, error_ranks, grids, groups, pack
from copula_dates import historical_issues
from copula_scores import score_day
from design import DATES, TZ, load, positions
from horizon_foundation import initialize
from special_day_calendar import calendar_for
from special_day_daily import closeness, infer
from uncertainty import crps
from windows import CAL, LENGTH

ARMS = {
    "calendar": (),
    "next_only": ("near_next_special",),
    "previous_only": ("near_previous_special",),
    "both": ("near_next_special", "near_previous_special"),
}
BATCH = 12


def input_statistics(pipe, keys, arrays, extra):
    """Call the installed scaler on the exact float32 covariate history and target values."""
    norm = pipe.model.instance_norm
    if not norm.use_arcsinh:
        raise ValueError("This probe assumes the released asinh transform")
    records = []
    features = {"holiday": arrays["calendar"][:, CAL.index("holiday")], **extra}
    for k in keys.drop_duplicates("day").itertuples():
        for name, values in features.items():
            context = torch.tensor(
                values[k.last + 1 - LENGTH : k.last + 1], device=pipe.model.device
            )[None]
            future = torch.tensor(values[k.last + 1 : k.first + k.n], device=pipe.model.device)[
                None
            ]
            past_z, (mu, scale) = norm(context)
            future_z, _ = norm(future, (mu, scale))
            target_z = future_z[0, -k.n :]
            target_raw = future[0, -k.n :]
            records.append(
                dict(
                    day=k.day,
                    channel=name,
                    context_slots=LENGTH,
                    context_min=context.min().item(),
                    context_max=context.max().item(),
                    context_mean=mu.item(),
                    context_scale=scale.item(),
                    context_z_min=past_z.min().item(),
                    context_z_max=past_z.max().item(),
                    future_z_min=future_z.min().item(),
                    future_z_max=future_z.max().item(),
                    target_raw_min=target_raw.min().item(),
                    target_raw_max=target_raw.max().item(),
                    target_standardized_min=((target_raw - mu) / scale).min().item(),
                    target_standardized_max=((target_raw - mu) / scale).max().item(),
                    target_z_min=target_z.min().item(),
                    target_z_max=target_z.max().item(),
                    target_z_max_bfloat16=target_z.max().to(torch.bfloat16).item(),
                )
            )
    return pd.DataFrame(records)


def site_results(keys, arrays, curves, levels):
    ix, valid = positions(keys)
    y = arrays["y"][ix, keys.j.to_numpy()[:, None]]
    valid &= np.isfinite(y)
    rows = []
    for arm, q in curves.items():
        for i, k in enumerate(keys.itertuples()):
            take = valid[i]
            if not take.any():
                continue
            actual = y[i, take]
            predicted = q[i, take]
            q10, q50, q90, q99 = [predicted[:, levels.index(v)] for v in [0.1, 0.5, 0.9, 0.99]]
            rows.append(
                dict(
                    day=k.day,
                    site=k.site,
                    arm=arm,
                    readings=int(take.sum()),
                    complete=bool(take.sum() == k.n),
                    actual_max_kwh=float(actual.max()),
                    max_q50_kwh=q50.max(),
                    max_q90_kwh=q90.max(),
                    max_q99_kwh=q99.max(),
                    mean_crps_kwh=crps(actual, predicted, levels).mean(),
                    coverage80_pct=100 * np.mean((actual >= q10) & (actual <= q90)),
                )
            )
    return pd.DataFrame(rows)


def trust_results(study, out, k, keys, arrays, levels, curves):
    hist = historical_issues(k)
    if (hist.day.max() + pd.Timedelta(days=1)).tz_localize(TZ) > keys.issue.min():
        raise ValueError("Donor outputs must precede issue time")
    _, yh, qh = pack(hist, np.load(out / "copula_history/chronos2_load.npy", mmap_mode="r"), arrays)
    local = (
        pd.to_datetime(arrays["utc"], unit="ns", utc=True)
        .tz_convert(TZ)
        .tz_localize(None)
        .normalize()
    )
    trained = (local >= DATES[study][0]) & (local <= DATES[study][1])
    scale = np.nanmean(arrays["y"][trained], axis=0, dtype="float64")
    ranks = error_ranks(yh, qh, scale)
    observed = {}
    for arm, raw in curves.items():
        dates, y, observed[arm] = pack(keys, raw, arrays, np.asarray(levels))
    rows = []
    for family, trust, js in groups(pd.read_csv(out / "roster.csv"), yh):
        if family != "trust":
            continue
        training = ranks[:, :, js]
        donors = int(np.isfinite(training).all(axis=(1, 2)).sum())
        if donors < 8:
            continue
        cop = Copulas(training)
        for i in np.flatnonzero(np.isfinite(y[:, :, js]).all(axis=(1, 2))):
            day = pd.Timestamp(dates[i])
            rng = np.random.default_rng([413, zlib.crc32(trust.encode()), day.toordinal()])
            rank = next(
                template for method, template in cop.ranks(rng, MEMBERS) if method == "empirical"
            )
            for arm, c in observed.items():
                paths = np.take_along_axis(
                    grids(c[i][:, js], MEMBERS, np.asarray(levels)), rank, axis=0
                )
                stats = score_day(paths, y[i][:, js], scale[js])
                rows.append(
                    dict(
                        day=day,
                        trust=trust,
                        sites=len(js),
                        donors=donors,
                        arm=arm,
                        actual_peak_kwh=stats["peak_actual_kwh"],
                        median_peak_kwh=float(np.median(paths.sum(axis=2).max(axis=1))),
                        peak_ncrps=stats["peak_ncrps"],
                        peak_coverage80_pct=100 * stats["peak_coverage80"],
                    )
                )
    return pd.DataFrame(rows)


def run(study, pipe):
    out, k, a = load(study)
    dest = out / "special_days"
    dense = pd.read_parquet(dest / "daily_issues.parquet").reset_index(drop=True)
    cal = calendar_for(study)
    keys = dense[dense.day.isin(cal.loc[cal.bank_holiday, "day"])]
    extra = closeness(a["utc"])
    levels = pipe.quantiles
    curves = {}
    audit = []
    manifest_indices = keys.index.to_numpy()
    valid = positions(keys)[1]
    for arm, channels in ARMS.items():
        selected = {c: extra[c] for c in channels}
        results = []
        for start in range(0, len(keys), BATCH):
            _, q = infer(
                pipe,
                keys.iloc[start : start + BATCH],
                a,
                "proximity" if channels else "calendar",
                selected,
            )
            results.append(q)
        curves[arm] = np.concatenate(results)
        if arm in ("calendar", "both"):
            source = (
                "daily_calendar_native.npy" if arm == "calendar" else "daily_proximity_native.npy"
            )
            ref = np.load(dest / source, mmap_mode="r")[manifest_indices]
            for i, key in enumerate(keys.itertuples()):
                diff = abs(curves[arm][i, valid[i]] - ref[i, valid[i]]).astype(float)
                audit.append(
                    dict(
                        day=key.day,
                        site=key.site,
                        arm=arm,
                        heads=diff.size,
                        exact_pct=100 * np.mean(diff == 0),
                        mean_abs_kwh=diff.mean(),
                        max_abs_kwh=diff.max(),
                        q90_max_abs_kwh=diff[:, levels.index(0.9)].max(),
                        q99_max_abs_kwh=diff[:, levels.index(0.99)].max(),
                        maximum_q90_replay=curves[arm][i, valid[i], levels.index(0.9)].max(),
                        maximum_q90_archive=ref[i, valid[i], levels.index(0.9)].max(),
                    )
                )
        print(study, arm, len(keys), "forecasts", flush=True)
    sites = site_results(keys, a, curves, levels)
    complete = sites[sites.complete & sites.actual_max_kwh.gt(0)].copy()
    complete["q90_max_to_observed_peak"] = complete.max_q90_kwh / complete.actual_max_kwh
    complete["over_5x"] = complete.q90_max_to_observed_peak.gt(5)
    summary = complete.groupby(["day", "arm"], as_index=False).agg(
        complete_site_days=("site", "size"),
        median_q90_peak_ratio=("q90_max_to_observed_peak", "median"),
        p95_q90_peak_ratio=("q90_max_to_observed_peak", lambda x: x.quantile(0.95)),
        count_q90_over_5x_observed_peak=("over_5x", "sum"),
        max_q90_kwh=("max_q90_kwh", "max"),
        max_q99_kwh=("max_q99_kwh", "max"),
    )
    norms = input_statistics(pipe, keys, a, extra)
    trusts = trust_results(study, out, k, keys, a, levels, curves)
    for name, df in [
        ("inputs", norms),
        ("site_days", sites),
        ("replay", pd.DataFrame(audit)),
        ("summary", summary),
        ("trust_days", trusts),
    ]:
        path = dest / f"tail_probe_{name}.csv"
        temp = path.with_suffix(".tmp")
        df.assign(study=study).to_csv(temp, index=False)
        temp.replace(path)


def dense_case(pipe):
    """Recreate the full original dense inference batches containing the May trust case."""
    out, issues, a = load("main")
    dest = out / "special_days"
    dense = pd.read_parquet(dest / "daily_issues.parquet").reset_index(drop=True)
    roster = pd.read_csv(out / "roster.csv")
    trust = "Lancashire Teaching Hospitals NHS Foundation Trust"
    sites = roster.loc[roster.organisation_name.str.strip().eq(trust), "site"]
    keys = dense[dense.day.eq("2026-05-04") & dense.site.isin(sites)]
    if len(keys) != len(sites) or len(keys) == 0:
        raise ValueError("The case trust needs every enrolled site")
    horizon = np.maximum(63, (dense["first"] + dense.n - 1 - dense["last"]).to_numpy())
    if np.unique(horizon[keys.index]).size != 1:
        raise ValueError("Case origins disagree on output patches")
    candidates = np.flatnonzero(horizon == horizon[keys.index[0]])
    case_pos = np.searchsorted(candidates, keys.index)
    if not np.array_equal(candidates[case_pos], keys.index):
        raise ValueError("Missing origin in dense batches")
    extra = closeness(a["utc"])
    levels = pipe.quantiles
    valid = positions(keys)[1]
    audit = []
    curves = {}
    for arm, channels in ARMS.items():
        selected = {c: extra[c] for c in channels}
        q = np.empty((len(keys), 50, len(levels)), dtype="float32")
        for block in np.unique(case_pos // 256):
            ids = candidates[block * 256 : (block + 1) * 256]
            take = case_pos // 256 == block
            _, heads = infer(
                pipe, dense.iloc[ids], a, "proximity" if channels else "calendar", selected
            )
            q[take] = heads[case_pos[take] % 256]
        curves[arm] = q
        if arm in ("calendar", "both"):
            source = (
                "daily_calendar_native.npy" if arm == "calendar" else "daily_proximity_native.npy"
            )
            ref = np.load(dest / source, mmap_mode="r")[keys.index]
            for i, row in enumerate(keys.itertuples()):
                diff = np.abs(q[i, valid[i]] - ref[i, valid[i]])
                audit.append(
                    dict(
                        day=row.day,
                        site=row.site,
                        arm=arm,
                        compared_heads=diff.size,
                        exact_pct=100 * np.mean(diff == 0),
                        max_abs_kwh=float(diff.max()),
                    )
                )
    for name, result in [
        ("site_days", site_results(keys, a, curves, levels)),
        ("trust_days", trust_results("main", out, issues, keys, a, levels, curves)),
        ("replay", pd.DataFrame(audit)),
    ]:
        path = dest / f"tail_probe_dense_case_{name}.csv"
        temp = path.with_suffix(".tmp")
        result.assign(study="main").to_csv(temp, index=False)
        temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dense-case-only",
        action="store_true",
        help="Only repeat the May trust case with its original batch companions.",
    )
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    model = initialize("chronos2")
    with torch.inference_mode():
        if not args.dense_case_only:
            for cohort in DATES:
                run(cohort, model)
        dense_case(model)
