"""Replay frozen Chronos-2 with future-known hospital calendar inputs across the full lead."""

import argparse
import os

import numpy as np
import torch
from design import DATES, load, positions
from foundation import LEVELS
from horizon_design import LEADS, at_lead, path_for
from horizon_foundation import initialize
from windows import CAL, LENGTH, save_predictions, windows

from sense_energy.experiments.zero_shot import _to_array


def forecast(model, keys, arrays, horizon):
    observed, calendar = windows(keys, arrays, "calendar", horizon)
    if list(calendar) != CAL or np.any(keys["last"] < LENGTH - 1):
        raise ValueError("Invalid calendar replay window")
    data = [
        {
            "target": observed[i],
            "past_covariates": {key: values[i, :LENGTH] for key, values in calendar.items()},
            "future_covariates": {key: values[i, LENGTH:] for key, values in calendar.items()},
        }
        for i in range(len(keys))
    ]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        quantiles, _ = model.predict_quantiles(
            data,
            prediction_length=horizon,
            quantile_levels=LEVELS,
            batch_size=128,
            cross_learning=False,
        )
    time, _ = positions(keys)
    steps = time - keys["last"].to_numpy()[:, None] - 1
    if steps.min() < 0 or steps.max() >= horizon:
        raise ValueError("Target day is outside the forecast window")
    result = np.take_along_axis(_to_array(quantiles, torch), steps[:, :, None], axis=1)
    return np.sort(result, axis=-1)


def run(studies, leads):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    model = initialize("chronos2")
    for study in studies:
        out, k, arrays = load(study)
        test = k[k.split.eq("test")]
        for lead in leads:
            path = path_for(out, "chronos2_calendar", lead)
            keys = at_lead(test, arrays, lead)
            horizon = int((keys["first"] + keys.n - 1 - keys["last"]).max())
            shape = (len(keys), 50, len(LEVELS))
            if lead == 1:
                # The original forecast used exactly these windows, model revision and inputs.
                archived = np.load(path, mmap_mode="r")
                if archived.shape != shape:
                    raise ValueError(f"Incompatible D1 benchmark in {path}")
                ref = forecast(model, keys.iloc[:256], arrays, horizon)
                np.testing.assert_allclose(np.maximum(ref, 0), archived[:256], rtol=2e-3, atol=1e-4)
                continue
            result = np.empty(shape, dtype="float32")
            for i in range(0, len(keys), 256):
                result[i : i + 256] = forecast(model, keys.iloc[i : i + 256], arrays, horizon)
            path.parent.mkdir(parents=True, exist_ok=True)
            save_predictions(path.parent, path.stem, result)
            print(study, lead, path.stem, len(keys), horizon, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studies", choices=list(DATES), nargs="+", default=list(DATES))
    parser.add_argument("--leads", type=int, choices=LEADS, nargs="+", default=LEADS)
    args = parser.parse_args()
    run(args.studies, args.leads)
