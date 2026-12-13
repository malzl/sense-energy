"""Calendar-complete day-ahead Chronos-2 replay with known holiday proximity covariates."""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from design import DATES, load, positions
from horizon_design import LEADS, TZ, at_lead
from horizon_foundation import initialize
from spatial import LEVELS
from windows import LENGTH, windows

from sense_energy.analysis.special_days import SPECIAL_KINDS, special_calendar
from sense_energy.experiments.zero_shot import _to_array


def issue_rows(study, issues, a):
    existing = issues[issues.split.eq("test")].reset_index(drop=True)
    if study == "mobility":
        keys = existing[["day", "site", "j", "first", "n"]].copy()
    else:
        local = (
            pd.to_datetime(a["utc"], unit="ns", utc=True)
            .tz_convert(TZ)
            .tz_localize(None)
            .normalize()
        )
        days = pd.Series(np.arange(len(local)), index=local).groupby(level=0).agg(["min", "size"])
        days = days.loc[DATES[study][4] : DATES[study][5]].rename(
            columns={"min": "first", "size": "n"}
        )
        sites = issues[["j", "site"]].drop_duplicates().sort_values("j")
        keys = days.rename_axis("day").reset_index().merge(sites, how="cross")
    target = at_lead(keys, a, 1)
    target = target[target.eligible].reset_index(drop=True)
    target["common_eligible"] = np.logical_and.reduce(
        [at_lead(target, a, h).eligible for h in LEADS[1:]]
    )
    overlap = target.merge(existing, on=["day", "site"], validate="one_to_one")
    if len(overlap) != len(existing) or not np.array_equal(overlap.last_x, overlap.last_y):
        raise ValueError(f"{study}: dense forecast origins disagree with the original archive")
    if target.day.nunique() != len(pd.date_range(*DATES[study][4:])):
        raise ValueError(f"{study}: missing forecast date")
    return target


def closeness(utc):
    local = pd.to_datetime(utc, unit="ns", utc=True).tz_convert(TZ).tz_localize(None).normalize()
    day = local.to_numpy("datetime64[D]")
    delta = pd.Timedelta(days=370)
    events = special_calendar(str(local.min() - delta), str(local.max() + delta))
    dates = events.loc[events.kind.isin(SPECIAL_KINDS), "day"].to_numpy("datetime64[D]")
    last = dates[np.searchsorted(dates, day, side="right") - 1]
    nxt = dates[np.searchsorted(dates, day, side="left")]
    return {
        "near_next_special": (1 / (1 + (nxt - day).astype(int))).astype("float32"),
        "near_previous_special": (1 / (1 + (day - last).astype(int))).astype("float32"),
    }


def infer(pipe, keys, a, arm, extra):
    """Retain the archive's four output patches for regular dates and five for autumn DST."""
    q21 = np.empty((len(keys), 50, len(pipe.quantiles)), dtype="float32")
    q13 = np.empty((len(keys), 50, len(LEVELS)), dtype="float32")
    ix13 = [pipe.quantiles.index(v) for v in LEVELS]
    required = (keys["first"] + keys.n - 1 - keys["last"]).to_numpy()
    for length in np.unique(np.maximum(63, required)):
        indices = np.flatnonzero(np.maximum(63, required) == length)
        for start in range(0, len(indices), 256):
            ix = indices[start : start + 256]
            rows = keys.iloc[ix]
            target, _ = positions(rows)
            x, ext = windows(rows, a, "load" if arm == "load" else "calendar", length)
            if arm == "proximity":
                ends = rows["last"].to_numpy()[:, None]
                past = ends + np.arange(1 - LENGTH, 1)
                future = np.minimum(
                    ends + np.arange(1, length + 1),
                    (rows["first"] + rows.n - 1).to_numpy()[:, None],
                )
                ext.update({k: v[np.column_stack((past, future))] for k, v in extra.items()})
            data = (
                torch.from_numpy(x[:, None, :])
                if not ext
                else [
                    {
                        "target": v,
                        "past_covariates": {c: m[i, :LENGTH] for c, m in ext.items()},
                        "future_covariates": {c: m[i, LENGTH:] for c, m in ext.items()},
                    }
                    for i, v in enumerate(x)
                ]
            )
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                q, _ = pipe.predict_quantiles(
                    data,
                    prediction_length=int(length),
                    quantile_levels=pipe.quantiles,
                    batch_size=128,
                    cross_learning=False,
                )
            raw = np.take_along_axis(
                _to_array(q, torch),
                (target - rows["last"].to_numpy()[:, None] - 1)[:, :, None],
                axis=1,
            )
            q21[ix] = np.maximum(np.sort(raw, axis=2), 0)
            q13[ix] = np.maximum(np.sort(raw[:, :, ix13], axis=2), 0)
    if not np.isfinite(q21).all():
        raise ValueError("Nonfinite native quantiles")
    return q13, q21


def run(studies, arms):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    pipe = None
    for study in studies:
        out, k, a = load(study)
        dest = out / "special_days"
        dest.mkdir(exist_ok=True)
        for arm in arms:
            path = dest / "daily_issues.parquet"
            if arm == "manifest":
                issue_rows(study, k, a).to_parquet(path, index=False)
                continue
            keys = pd.read_parquet(path)
            if pipe is None:
                pipe = initialize("chronos2")
            prior = k[k.split.eq("test")].reset_index(drop=True)
            index = pd.MultiIndex.from_frame(keys[["day", "site"]]).get_indexer(
                pd.MultiIndex.from_frame(prior[["day", "site"]])
            )
            if (index < 0).any():
                raise ValueError("Missing original issue")
            common, native = infer(
                pipe, keys, a, arm, closeness(a["utc"]) if arm == "proximity" else {}
            )
            prefix = "daily" if arm == "load" else "daily_" + arm
            for suffix, data in [("common", common), ("native", native)]:
                file = dest / (prefix + "_" + suffix + ".npy")
                temp = file.with_suffix(".tmp.npy")
                np.save(temp, data)
                temp.replace(file)
            if arm in ("load", "calendar"):
                original = np.load(out / "distributions" / f"chronos2_{arm}.npy", mmap_mode="r")
                valid = positions(prior)[1]
                err = np.abs(original[valid] - common[index][valid])
                pd.DataFrame(
                    [
                        dict(
                            study=study,
                            arm=arm,
                            issues=len(keys),
                            archived_issues=len(prior),
                            compared_quantiles=err.size,
                            exact_pct=100 * np.mean(err == 0),
                            mae_kwh=err.mean(),
                            max_abs_kwh=err.max(),
                        )
                    ]
                ).to_csv(dest / (prefix + "_replay.csv"), index=False)
            print(study, arm, len(keys), "complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--studies", choices=list(DATES), nargs="+", default=list(DATES))
    p.add_argument(
        "--arms",
        choices=["manifest", "load", "calendar", "proximity"],
        nargs="+",
        default=["manifest", "load", "calendar", "proximity"],
    )
    args = p.parse_args()
    run(args.studies, args.arms)
