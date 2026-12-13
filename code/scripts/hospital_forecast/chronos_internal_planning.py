"""Measure the effect of archived Chronos-2 quantile levels on complete planning windows.

Replay the pinned checkpoint on one CUDA device. Keep hindcast donor ranks and all random
permutations fixed across grids. Run with chronos_internal_planning.py main mobility.
"""

import argparse
import os
import zlib

import numpy as np
import pandas as pd
import torch
from copula import MEMBERS, error_ranks, grids
from copula_dates import historical_issues
from copula_scores import _scalar_scores
from design import DATES, load
from horizon_comparisons import disjoint, intervals, paired
from horizon_design import TZ, at_lead
from horizon_foundation import LEVELS, initialize
from horizon_planning import path_panel, permutations, window_manifest
from windows import LENGTH

from sense_energy.experiments.zero_shot import _to_array

METRICS = ["crps_kwh", "ncrps_pct", "coverage80", "width80_kwh"]


def test_heads(model, keys, arrays, h, maximum):
    """Use exactly the original batch construction and native horizon; keep unsorted heads."""
    offsets = np.arange(48 * h)
    last = keys["last"].to_numpy()
    start = keys.start.to_numpy()
    gap = start - last - 1
    if np.min(last) < LENGTH - 1 or gap.min() < 0 or (gap + len(offsets)).max() > maximum:
        raise ValueError("Planning window outside available native forecast")
    j = keys.j.to_numpy()
    y = arrays["y"][start[:, None] + offsets, j[:, None]]
    q = np.empty((len(keys), len(offsets), len(model.quantiles)), dtype="float32")
    for first in range(0, len(keys), 256):
        sl = slice(first, first + 256)
        x = arrays["hist"][last[sl, None] + np.arange(1 - LENGTH, 1), j[sl, None]]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            p, _ = model.predict_quantiles(
                torch.from_numpy(x[:, None, :]),
                prediction_length=maximum,
                quantile_levels=model.quantiles,
                batch_size=128,
                cross_learning=False,
            )
        steps = gap[sl, None] + offsets
        q[sl] = np.take_along_axis(_to_array(p, torch), steps[:, :, None], axis=1)
    if not np.isfinite(y).all() or not np.isfinite(q).all():
        raise ValueError("Missing complete-window values or model forecasts")
    return y, q


def diagnose_heads(study, h, keys, y, heads, archive_indices, retained):
    """Audit the shared interior and whether any permissible path could reach the actual peak."""
    keep = pd.MultiIndex.from_frame(keys[["site", "day"]]).isin(retained)
    if keep.sum() != len(retained):
        raise ValueError("Planning support for head diagnostics differs from archived windows")
    rows = []
    for i in np.flatnonzero(keep):
        raw = heads[i]
        old = raw[:, archive_indices]
        interior = raw[:, 1:-1]
        full_sorted = np.maximum(0, np.sort(raw, axis=1))
        interior_sorted = np.maximum(0, np.sort(interior, axis=1))
        observed_peak = float(y[i].max())
        rows.append(
            dict(
                slots=len(raw),
                crossed_archive_slots=(np.diff(old, axis=1) < 0).any(axis=1).sum(),
                crossed_interior_slots=(np.diff(interior, axis=1) < 0).any(axis=1).sum(),
                crossed_native_slots=(np.diff(raw, axis=1) < 0).any(axis=1).sum(),
                slots_with_shared_interior_changed=(full_sorted[:, 1:-1] != interior_sorted)
                .any(axis=1)
                .sum(),
                archive_peak_unreachable=int(observed_peak > max(0, old.max())),
                interior_peak_unreachable=int(observed_peak > interior_sorted.max()),
                native_peak_unreachable=int(observed_peak > full_sorted.max()),
            )
        )
    result = pd.DataFrame(rows).sum().to_dict()
    return dict(study=study, days_ahead=h, scored_site_windows=len(rows), **result)


def compare(study, daily):
    records = []
    metrics = METRICS
    for (h, method, quantity), part in daily.groupby(["days_ahead", "method", "quantity"]):
        by_grid = {
            label: arm.rename(columns={"site": "group", "end_day": "day"})
            for label, arm in part.groupby("grid")
        }
        for m, ref in [
            ("interior19", "archive13"),
            ("native21", "interior19"),
            ("native21", "archive13"),
        ]:
            diff = paired(by_grid[m], by_grid[ref], metrics, ["actual_kwh"])
            if len(diff) != len(by_grid[ref]) or len(diff) != len(by_grid[m]):
                raise ValueError("Quantile-grid arms do not share scored site-windows")
            anchor = pd.Timestamp(DATES[study][4])
            for subset, length, scheme in [
                (diff, 28, "all_dates_28d"),
                (disjoint(diff, h), 14, "disjoint_end_dates_14d"),
            ]:
                records.append(
                    intervals(subset, anchor, length, False, scheme).assign(
                        study=study,
                        days_ahead=h,
                        method=method,
                        quantity=quantity,
                        grid=m,
                        reference=ref,
                    )
                )
    return pd.concat(records, ignore_index=True)


def evaluate(study, model, diagnostics_only=False):
    out, k, a = load(study)
    destination = out / "chronos_internal"
    destination.mkdir(exist_ok=True)
    test = k[k.split.eq("test")]
    hist = historical_issues(k)
    deadline = at_lead(test, a, 14).issue.min().tz_convert("UTC")
    dates = (
        pd.to_datetime(a["utc"], unit="ns", utc=True).tz_convert(TZ).tz_localize(None).normalize()
    )
    fitted = (dates >= DATES[study][0]) & (dates <= DATES[study][1])
    scale = np.nanmean(a["y"][fitted], axis=0, dtype=np.float64)
    native = np.array(model.quantiles)
    levels = {"archive13": np.array(LEVELS), "interior19": native[1:-1], "native21": native}
    if not (len(native) == 21 and np.allclose(native[[0, 1, -2, -1]], [0.01, 0.05, 0.95, 0.99])):
        raise ValueError("Unexpected checkpoint quantile levels")
    indices = {
        arm: np.array([model.quantiles.index(v) for v in curve]) for arm, curve in levels.items()
    }
    archived = pd.read_csv(out / "horizons/planning_days.csv", parse_dates=["end_day"])
    daily, diagnostics = [], []
    for h in (7, 14):
        _, cal, cmax = window_manifest(hist, a, h, deadline)
        _, pred, tmax = window_manifest(test, a, h)
        # Reconstruct the prior residual templates once, from the legacy 13 sorted/floored heads.
        if not diagnostics_only:
            cy, cq = path_panel(model, cal, a, h, cmax)
        ty, heads = test_heads(model, pred, a, h, tmax)
        retained = pd.MultiIndex.from_frame(
            archived.loc[archived.days_ahead.eq(h), ["site", "end_day"]].drop_duplicates()
        )
        diagnostics.append(
            diagnose_heads(study, h, pred, ty, heads, indices["archive13"], retained)
        )
        if diagnostics_only:
            continue
        print(study, h, "native quantiles completed", len(cal), len(pred), flush=True)
        for j, site in k[["j", "site"]].drop_duplicates().itertuples(index=False, name=None):
            ci = np.flatnonzero(cal.j.eq(j))
            ti = np.flatnonzero(pred.j.eq(j))
            if len(ci) < 8 or not len(ti):
                continue
            z = error_ranks(cy[ci], cq[ci], scale[j])
            for i in ti:
                day = pred.day.iloc[i]
                rng = np.random.default_rng([413, zlib.crc32(site.encode()), day.toordinal(), h])
                ranks = dict(permutations(z, rng))
                actual = ty[i].astype("float64")
                for arm, idx in indices.items():
                    curve = np.maximum(0, np.sort(heads[i][:, idx], axis=-1))
                    marg = grids(curve, MEMBERS, levels[arm])
                    for method, rank in ranks.items():
                        scenarios = np.take_along_axis(marg, rank, axis=0)
                        for qty, op, den in [
                            ("total", np.sum, scale[j] * 48 * h),
                            ("peak", np.max, scale[j]),
                        ]:
                            obs = float(op(actual))
                            score = _scalar_scores(op(scenarios, axis=1), obs, qty)
                            loss = score[f"{qty}_crps_kwh"]
                            daily.append(
                                dict(
                                    study=study,
                                    days_ahead=h,
                                    site=site,
                                    end_day=day,
                                    grid=arm,
                                    method=method,
                                    quantity=qty,
                                    actual_kwh=obs,
                                    crps_kwh=loss,
                                    ncrps_pct=100 * loss / den,
                                    coverage80=score[f"{qty}_coverage80"],
                                    width80_kwh=score[f"{qty}_width80_kwh"],
                                )
                            )
        print(study, h, "planning scores completed", flush=True)
    diagnostic_output = destination / "planning_head_diagnostics.csv"
    temp = diagnostic_output.with_suffix(".tmp")
    pd.DataFrame(diagnostics).to_csv(temp, index=False)
    temp.replace(diagnostic_output)
    if diagnostics_only:
        return
    df = pd.DataFrame(daily)
    keys = ["study", "days_ahead", "grid", "method", "quantity"]
    per_window = df.groupby(keys)
    counts = per_window.agg(
        site_windows=("end_day", "size"), sites=("site", "nunique"), dates=("end_day", "nunique")
    )
    summary = pd.concat(
        [
            counts.join(est).assign(weighting=weight).reset_index()
            for weight, est in [
                ("site_window", per_window[METRICS].mean()),
                ("site_equal", df.groupby([*keys, "site"])[METRICS].mean().groupby(keys).mean()),
            ]
        ],
        ignore_index=True,
    )
    cols = ["days_ahead", "site", "end_day", "method", "quantity"]
    legacy = df[df.grid.eq("archive13")].merge(
        archived,
        on=cols,
        suffixes=("_replay", "_original"),
        validate="one_to_one",
        how="outer",
        indicator=True,
    )
    if not legacy["_merge"].eq("both").all() or not np.allclose(
        legacy.actual_kwh_replay, legacy.actual_kwh_original
    ):
        raise ValueError("Published and replayed planning supports disagree")
    audit = []
    for (h, method, qty), g in legacy.groupby(["days_ahead", "method", "quantity"]):
        for metric in METRICS:
            delta = g[metric + "_replay"] - g[metric + "_original"]
            audit.append(
                dict(
                    study=study,
                    days_ahead=h,
                    method=method,
                    quantity=qty,
                    metric=metric,
                    windows=len(g),
                    mean_difference=float(delta.mean()),
                    max_abs_difference=float(delta.abs().max()),
                )
            )
    for name, tab in [
        ("days", df),
        ("summary", summary),
        ("paired", compare(study, df)),
        ("replay", pd.DataFrame(audit)),
    ]:
        target = destination / f"planning_{name}.csv"
        temp = target.with_suffix(".tmp")
        tab.to_csv(temp, index=False)
        temp.replace(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("studies", choices=list(DATES), nargs="+")
    p.add_argument(
        "--diagnostics-only",
        action="store_true",
        help="Only replay test heads for crossing and peak support checks.",
    )
    args = p.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    network = initialize("chronos2")
    for study in args.studies:
        evaluate(study, network, args.diagnostics_only)
