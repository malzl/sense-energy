"""Private descriptive scores for fresh issues at each of the 77 hospitals.

Run after cadence_scores.py with the same environment. Use --watch to refresh the
tables as additional complete methods arrive. A day comprises 48 elapsed half-hours
after issue. Means weight observed forecast errors equally, including in the weekly
row. Coverage is in percent. Scores are in kW and percent of the site's estimation
mean. Positive bias indicates overprediction. site_j is the zero-based main-panel
index. Keep the output in the private directory.

The minima describe the observed test period among the listed complete methods.
They must never be used for model selection or as a forecast of future performance.
An exact tie produces one row per tied method. Fresh issues at different cadences
occur at different times of day and do not support paired policy comparisons.
The 8,192-slot Chronos-3 run appears only as absolute scores alongside Chronos-2.
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
from cadence_scores import FIELDS, MINUTES, OUT, SITE, window_labels
from cpu_residuals import ARMS, VISITS
from dispatch import COV, DAILY
from frozen import SPECS
from grid import HALF, PRIV, load

TABLES = PRIV / "site_forecasts"
METHODS = [f"cpu_{k}" for k in ARMS if k not in VISITS] + [k for k in DAILY if k not in COV]
# Same-slot seasonal baselines depend solely on meter readings. Explicit calendar
# regressors, including holidays in KDE, LEAR and the small MLP, are covariates.
UNIVARIATE = {
    "cpu_latest",
    "cpu_lastweek",
    "cpu_climatology",
    "cpu_ewma",
    "cpu_sarima",
    "cpu_kde",
    "cpu_uni",
    "large",
    "base",
    "c2",
}
PRIMARY = set(METHODS) - {"medium"}
VIEWS = {
    "univariate": UNIVARIATE,
    "covariates": PRIMARY - UNIVARIATE,
    "combined": PRIMARY,
    "matched_context_8192": {"medium", "c2"},
}
PERIODS = [f"day_{k}" for k in range(1, 8)] + ["week"]


def expected_counts(a, offsets):
    """Rebuild the measurement, eligibility, split and clock masks independently."""
    start, stop = a["split"][-2:]
    valid = np.isfinite(a["y"])
    leads = np.arange(336)
    for u in offsets:
        issue = a["anchors"] + u
        idx = issue[:, None] + leads
        t = idx.clip(max=stop - 1)
        mask = (idx >= start) & (idx < stop) & (a["clock"][t] == a["clock"][issue - 1, None])
        delta = a["utc"][t] - a["utc"][issue, None]
        if np.any(mask & (delta != leads * HALF)):
            raise ValueError("Elapsed time mismatch at clock transition")
        observed = valid[t] & mask[:, :, None] & a["ok"][issue, None, :]
        yield observed.sum(axis=0).T


def read_method(path, key, a, counts, minutes):
    """Validate all 336 half-hours before computing any coarser period."""
    scale = a["scale"]
    with np.load(path) as f:
        for field in ("anchors", "split", "scale"):
            np.testing.assert_array_equal(f[field], a[field])
        for field, value in window_labels(a, minutes).items():
            np.testing.assert_array_equal(f[field], value)
        np.testing.assert_array_equal(f["lead_h"], np.arange(1, 337) / 2)
        np.testing.assert_array_equal(f["n"], counts, err_msg=f"Unmatched support for {key}")
        values = np.stack([f[k] for k in FIELDS[1:]], axis=-1)
        levels = len(f["p"])
    cpu = key.startswith("cpu_")
    if levels != (21 if not cpu and SPECS[key][0] == "chronos2" else 103):
        raise ValueError(f"Unexpected quantile count for {key}")
    if not np.isfinite(values[counts > 0]).all():
        raise ValueError(f"Missing scores for {key}")
    weighted = counts[..., None] * np.where(counts[..., None] > 0, values, 0)
    daily = weighted.reshape(len(scale), 7, 48, -1).sum(axis=2)
    sums = np.concatenate([daily, daily.sum(1, keepdims=True)], axis=1)
    n = counts.reshape(len(scale), 7, 48).sum(axis=2)
    n = np.concatenate([n, n.sum(1, keepdims=True)], axis=1)
    means = np.divide(sums, n[..., None], out=np.full_like(sums, np.nan), where=n[..., None] > 0)
    frame = pd.DataFrame(
        dict(
            site_j=np.repeat(np.arange(len(scale)), len(PERIODS)),
            lead_window=np.tile(PERIODS, len(scale)),
            method=key,
            inputs="univariate" if key in UNIVARIATE or key == "medium" else "covariates",
            context_cap="" if cpu else SPECS[key][1],
            levels=levels,
            forecasts=n.ravel(),
        )
    )
    for i, metric in enumerate(FIELDS[1:]):
        v = means[..., i]
        frame[metric + "_pct"] = 100 * v.ravel()
        if not metric.startswith("coverage"):
            frame[metric + "_kw"] = (2 * scale[:, None] * v).ravel()
    return frame


def compare(scores, minutes):
    """Use a separate candidate set for each view. Never break ties by list order."""
    tables, minima = [], []
    for view, candidates in VIEWS.items():
        keys = sorted(candidates.intersection(scores))
        if not keys:
            continue
        frame = pd.concat([scores[k] for k in keys], ignore_index=True)
        frame.insert(0, "view", view)
        frame.insert(0, "refresh_minutes", minutes)
        frame["methods_complete"] = len(keys)
        frame["methods_planned"] = len(candidates)
        frame["descriptive_only"] = True
        tables.append(frame)
        if view == "matched_context_8192" or len(keys) < 2:
            continue
        if view == "combined" and frame.inputs.nunique() != 2:
            continue
        group = ["site_j", "lead_window"]
        for criterion in ("crps", "mae"):
            field = criterion + "_pct"
            hit = frame[field] == frame.groupby(group)[field].transform("min")
            lowest = frame.loc[hit].copy()
            lowest["criterion"] = criterion
            lowest["ties"] = lowest.groupby(group)["method"].transform("size")
            minima.append(lowest)
    all_scores = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    best = (
        pd.concat(minima, ignore_index=True)
        if minima
        else pd.DataFrame(columns=[*all_scores.columns, "criterion", "ties"])
    )
    return all_scores, best


def write(frame, path):
    tmp = path.with_suffix(f".{os.getpid()}.part.csv")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def available(minutes, dates):
    for key in METHODS:
        stem = f"{key}_{minutes}"
        path = SITE / f"{stem}.npz"
        progress = OUT / f"{stem}.progress.csv"
        if not (path.exists() and progress.exists() and (OUT / f"{stem}.csv").exists()):
            continue
        state = pd.read_csv(progress).iloc[0]
        if (
            state["model"] == key
            and state.refresh_minutes == minutes
            and state.dates == state.planned_dates == dates
            and state.issues == state.planned_issues == dates * (1440 // minutes)
            and str(state.complete) == "True"
        ):
            yield key, path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    minutes_requested = [v for v in MINUTES if v >= 360]
    parser.add_argument(
        "--minutes", type=int, nargs="+", choices=minutes_requested, default=minutes_requested
    )
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--poll", type=int, default=60)
    args = parser.parse_args()
    os.umask(0o077)
    TABLES.mkdir(mode=0o700, exist_ok=True)
    a = load("main")
    start, stop = a["split"][-2:]
    nominal = np.arange(start - 15, stop - 47, 48)
    keep = a["clock"][nominal + 47] == a["clock"][nominal - 1]
    np.testing.assert_array_equal(a["anchors"], nominal[keep])
    if window_labels(a, 1440)["test_start"] != "2025-04-01" or len(a["scale"]) != 77:
        raise ValueError("Expected the main 77-site test beginning April 2025")
    counts, previous = {}, {}
    while True:
        remaining = 0
        for minutes in args.minutes:
            files = dict(available(minutes, len(a["anchors"])))
            remaining += len(METHODS) - len(files)
            version = {k: path.stat().st_mtime_ns for k, path in files.items()}
            if version == previous.get(minutes):
                continue
            labels = window_labels(a, minutes)
            if files:
                if minutes not in counts:
                    counts[minutes] = sum(expected_counts(a, range(0, 48, minutes // 30)))
                scores = {
                    k: read_method(path, k, a, counts[minutes], minutes)
                    for k, path in files.items()
                }
                all_scores, best = compare(scores, minutes)
                write(all_scores.assign(**labels), TABLES / f"scores_{minutes}.csv")
                write(best.assign(**labels), TABLES / f"lowest_{minutes}.csv")
            status = pd.DataFrame({"method": METHODS, "complete": [k in files for k in METHODS]})
            write(status.assign(**labels), TABLES / f"status_{minutes}.csv")
            previous[minutes] = version
            print(minutes, "minutes:", len(files), "/", len(METHODS), "complete", flush=True)
        if not args.watch or remaining == 0:
            return
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
