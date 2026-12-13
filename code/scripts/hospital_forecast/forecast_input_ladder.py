"""Compare meter, calendar, temperature, visits and road inputs on the same linked sites.

The three archived LightGBM models provide the meter, calendar and weather forecasts.
Fit three further quantile models by adding visit counts, past road flow or both to
that weather specification. Use identical input rows, validation and early stopping.
The covariate replay uses historical visits; provider release timestamps are unknown.
"""

import argparse
import json

import numpy as np
import pandas as pd
from design import OUT, load
from engineered_scores import SitePanel
from horizon_baselines import features, fit_quantiles, manifest, mobility_features
from horizon_design import path_for
from horizon_weather import temperature
from windows import save_predictions

ROOT = OUT / "mobility"
DEST = ROOT / "input_ladder"
ARCHIVED = ("load", "calendar", "weather")
ADDITIONS = {
    "weather_visits": ["visits_last_complete_day", "visits_last_matching_weekday"],
    "weather_roads": ["historical_road_flow"],
    "weather_visits_roads": [
        "visits_last_complete_day",
        "visits_last_matching_weekday",
        "historical_road_flow",
    ],
}


def fit(lead, arms, threads):
    out, issues, arrays = load("mobility")
    frame = manifest("mobility", issues, arrays, lead, out)
    x, _, scale, y, valid = features(frame, arrays)
    temp = temperature(frame, arrays, lead)
    x["issued_temperature"] = temp.ravel()
    x["heating_degree"] = np.maximum(15.5 - temp, 0).ravel()
    x["cooling_degree"] = np.maximum(temp - 18.0, 0).ravel()
    activity = mobility_features(frame, lead)
    reference = json.loads((out / f"horizons/d{lead:02d}/lgb_q_weather_fit.json").read_text())
    target = DEST / f"d{lead:02d}"
    target.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        fields = ADDITIONS[arm]
        data = x.assign(**{field: np.repeat(activity[field].to_numpy(), 50) for field in fields})
        grid, settings = fit_quantiles(data, scale, y, valid, frame, threads)
        for field in ("train_rows_used", "validation_rows", "train_label_last", "test_first_issue"):
            if settings[field] != reference[field]:
                raise ValueError(f"{field} differs from the original weather benchmark")
        save_predictions(target, arm, grid)
        (target / f"{arm}_fit.json").write_text(json.dumps(settings, indent=2))
        print(f"Finished {arm}, {lead} day lead", flush=True)


def score():
    out, issues, arrays = load("mobility")
    test = issues.loc[issues.split.eq("test")].reset_index(drop=True)
    panel = SitePanel(test, arrays)
    scores, pairs = [], []
    for lead in (1, 2):
        frame = manifest("mobility", issues, arrays, lead, out)
        frame = frame.loc[frame.split.eq("test")].reset_index(drop=True)
        avail = mobility_features(frame, lead).notna().all(axis=1).to_numpy()
        common = np.isfinite(temperature(frame, arrays, lead)) & avail[:, None]
        complete = SitePanel(test, arrays, selection=common & test.scheduled.to_numpy()[:, None])
        for sample, selected in (("all", panel), ("all_inputs_observed", complete)):
            blocks = {}
            for arm in (*ARCHIVED, *ADDITIONS):
                path = (
                    path_for(out, "lgb_q_" + arm, lead)
                    if arm in ARCHIVED
                    else DEST / f"d{lead:02d}" / f"{arm}.npy"
                )
                summary, blocks[arm] = selected.evaluate(np.load(path, mmap_mode="r"))
                scores.append(dict(lead=lead, sample=sample, model=arm, **summary))
            for arm, reference in (
                ("calendar", "load"),
                ("weather", "calendar"),
                *((arm, "weather") for arm in ADDITIONS),
                ("weather_visits_roads", "weather_visits"),
                ("weather_visits_roads", "weather_roads"),
            ):
                for difference in selected.compare(blocks[arm], blocks[reference]):
                    pairs.append(
                        dict(lead=lead, sample=sample, model=arm, reference=reference, **difference)
                    )
    for filename, rows in (("scores", scores), ("paired", pairs)):
        temp = DEST / f"{filename}.tmp"
        pd.DataFrame(rows).to_csv(temp, index=False)
        temp.replace(DEST / f"{filename}.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("fit")
    training.add_argument("--lead", type=int, required=True, choices=[1, 2])
    training.add_argument("--arms", nargs="+", choices=list(ADDITIONS), default=list(ADDITIONS))
    training.add_argument("--threads", type=int, default=4)
    commands.add_parser("score")
    args = parser.parse_args()
    if args.command == "fit":
        fit(args.lead, args.arms, args.threads)
    else:
        score()
