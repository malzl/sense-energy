"""Calendar-complete day-ahead quantile LightGBM with and without distance to special days."""

import argparse
import json

import numpy as np
import pandas as pd
from design import DATES, load, positions
from horizon_baselines import features, fit_quantiles, manifest
from special_day_daily import closeness
from windows import save_predictions


def run(study, threads):
    out, issues, a = load(study)
    destination = out / "special_days"
    dense = pd.read_parquet(destination / "daily_issues.parquet").assign(split="test")
    old = manifest(study, issues, a, 1, out)
    frame = pd.concat([old[old.split.ne("test")], dense], ignore_index=True)
    x, _, scale, y, valid = features(frame, a)
    t, _ = positions(frame)
    for arm in ("calendar", "proximity"):
        if arm == "proximity":
            for key, value in closeness(a["utc"]).items():
                x[key] = value[t].ravel()
        grid, result = fit_quantiles(x, scale, y, valid, frame, threads)
        name = "daily_lgb_" + arm
        save_predictions(destination, name, grid)
        if arm == "calendar":
            prior = old[old.split.eq("test")]
            idx = pd.MultiIndex.from_frame(dense[["day", "site"]]).get_indexer(
                pd.MultiIndex.from_frame(prior[["day", "site"]])
            )
            if (idx < 0).any():
                raise ValueError("Missing original test issue")
            archived = np.load(out / "horizons/d01/lgb_q_calendar.npy", mmap_mode="r")
            delta = np.abs(archived - grid[idx])
            result.update(
                archive_exact_pct=100 * np.mean(delta == 0), archive_max_abs_kwh=float(delta.max())
            )
        (destination / (name + "_fit.json")).write_text(json.dumps(result, indent=2, default=float))
        print(study, arm, result["train_rows_used"], len(dense), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--studies", choices=list(DATES), nargs="+", default=list(DATES))
    p.add_argument("--threads", type=int, default=5)
    options = p.parse_args()
    for study in options.studies:
        run(study, options.threads)
