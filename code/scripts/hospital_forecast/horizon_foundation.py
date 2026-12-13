"""Frozen load-only forecasts of a fixed target day from earlier local issue times.

Run with the checkout interpreter for Chronos-2 and the configured external
checkpoint interpreter for Timestral and T0-gamma. D1 reads the original
benchmark. The remaining outputs retain exactly the same issue-row and horizon
axes as the original archive; scoring applies origin eligibility separately.
"""

import argparse
import os

import numpy as np
import torch
from copula_dates import historical_issues
from foundation import LEVELS, load_model, run_batches
from horizon_design import at_lead, path_for
from windows import LENGTH, OUT, save_predictions


def forecast_batch(name, model, observed, length):
    if name != "chronos2":
        prediction, _ = run_batches(name, model, observed, length, None, LEVELS, 32, "cuda:0")
        return prediction
    from sense_energy.experiments.zero_shot import _to_array

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        quantiles, _ = model.predict_quantiles(
            torch.from_numpy(observed[:, None, :]),
            prediction_length=length,
            quantile_levels=LEVELS,
            batch_size=128,
            cross_learning=False,
        )
    return _to_array(quantiles, torch)


def initialize(name):
    if name != "chronos2":
        return load_model(name, "cuda:0")
    from chronos import BaseChronosPipeline

    from sense_energy.compute import configure_torch

    configure_torch()
    return BaseChronosPipeline.from_pretrained(
        "amazon/chronos-2",
        revision="29ec3766d36d6f73f0696f85560a422f50e8498c",
        device_map="cuda:0",
        torch_dtype=torch.bfloat16,
    )


def batches(name, model, keys, arrays, maximum):
    last = keys["last"].to_numpy()
    if (last < LENGTH - 1).any():
        raise ValueError("A forecast context predates the archived meter record")
    offsets = np.arange(1 - LENGTH, 1)
    sites = keys.j.to_numpy()
    for i in range(0, len(keys), 256):
        sl = slice(i, i + 256)
        observed = arrays["hist"][last[sl, None] + offsets, sites[sl, None]]
        yield sl, forecast_batch(name, model, observed, maximum)


def predict_manifest(name, model, keys, arrays):
    # Forecast the entire gap from issue to end of the target local day in one
    # native call. Only the target day is retained for matched verification.
    maximum = int((keys["first"] + keys.n - 1 - keys["last"]).max())
    last = keys["last"].to_numpy()
    target = keys["first"].to_numpy()
    steps = (
        target[:, None]
        - last[:, None]
        - 1
        + np.minimum(np.arange(50), keys.n.to_numpy()[:, None] - 1)
    )
    if np.min(steps) < 0 or np.max(steps) >= maximum or maximum > 1024:
        raise ValueError(f"Unexpected target slice for the native horizon of {maximum} half-hours")
    result = np.empty((len(keys), 50, len(LEVELS)), dtype="float32")
    for sl, q in batches(name, model, keys, arrays, maximum):
        result[sl] = np.take_along_axis(q, steps[sl, :, None], axis=1)
    return np.sort(result, axis=-1), maximum


def run(name, studies, leads):
    import pandas as pd

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if not torch.cuda.is_available():
        raise RuntimeError("The frozen benchmark requires a visible GPU.")
    model = initialize(name)
    for study in studies:
        out = OUT / study
        k = pd.read_parquet(out / "issues.parquet")
        with np.load(out / "panel.npz") as archive:
            arrays = {key: archive[key] for key in ["utc", "y", "hist"]}
        manifests = {"test": k[k.split.eq("test")]}
        if name == "chronos2":
            manifests["history"] = historical_issues(k)
        for h in leads:
            for label, base in manifests.items():
                file = path_for(out, f"{name}_load", h, history=label == "history")
                if h == 1:
                    if np.load(file, mmap_mode="r").shape != (len(base), 50, len(LEVELS)):
                        raise ValueError(f"Incompatible original one-day archive {file}")
                    continue
                file.parent.mkdir(parents=True, exist_ok=True)
                keys = at_lead(base, arrays, h)
                if not (
                    keys[["day", "site", "j", "first", "n"]].equals(
                        base[["day", "site", "j", "first", "n"]]
                    )
                ):
                    raise ValueError("Horizon design changed the target row order")
                q, steps = predict_manifest(name, model, keys, arrays)
                save_predictions(file.parent, file.stem, q)
                print(study, label, h, name, len(keys), steps, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=["chronos2", "t0gamma", "timestral"])
    parser.add_argument(
        "--studies", choices=["main", "mobility"], nargs="+", default=["main", "mobility"]
    )
    parser.add_argument(
        "--leads", nargs="+", type=int, choices=[1, 2, 3, 7, 14], default=[1, 2, 3, 7, 14]
    )
    args = parser.parse_args()
    run(args.family, args.studies, args.leads)
