"""Replay the released Chronos-3 Base on the archived hospital test origins.

Inference used chronos-forecasting==3.0.0, torch==2.8.0, transformers==5.16.1
and pyarrow==24.0.0 in a separate Python 3.13 environment. Download MODEL_ID at
REVISION once to the Hugging Face cache. Inference reads that checkpoint locally.
Compute scores with chronos3_scores.py in the original study environment.
"""

import argparse
from time import monotonic

import numpy as np
import pandas as pd
import torch
from chronos import Chronos3Pipeline
from foundation import LEVELS
from horizon_design import LEADS, at_lead
from windows import LENGTH, OUT, save_predictions

MODEL_ID = "amazon/chronos-3-base"
REVISION = "82143e8cca0640097599f53020829e66423e1f20"


def forecast(model, keys, arrays, context, batch_size, *, horizon=None, levels=LEVELS, sort=True):
    last = keys["last"].to_numpy()
    start = keys["first"].to_numpy() - last - 1
    count = keys.n.to_numpy()
    needed = int((start + count).max())
    horizon = needed if horizon is None else horizon
    if start.min() < 0 or not needed <= horizon <= model.model_prediction_length:
        raise ValueError(f"Invalid target offsets for native forecast length {horizon}")
    offsets = np.arange(1 - context, 1)
    target_steps = start[:, None] + np.minimum(np.arange(50), count[:, None] - 1)
    sites = keys.j.to_numpy()
    out = np.empty((len(keys), 50, len(levels)), dtype=np.float32)
    for i in range(0, len(keys), batch_size):
        batch = slice(i, i + batch_size)
        history_steps = last[batch, None] + offsets
        history = arrays["hist"][history_steps.clip(min=0), sites[batch, None]]
        history[history_steps < 0] = np.nan
        with torch.inference_mode():
            quantiles, _ = model.predict_quantiles(
                history[:, None, :],
                prediction_length=horizon,
                quantile_levels=levels,
                context_length=context,
                batch_size=batch_size,
                cross_learning=False,
            )
        values = torch.stack([item[0] for item in quantiles]).float().cpu().numpy()
        if values.shape != (len(history), horizon, len(levels)):
            raise ValueError(f"Unexpected quantile axes: {values.shape}")
        out[batch] = np.take_along_axis(values, target_steps[batch, :, None], axis=1)
    return np.sort(out, axis=-1) if sort else out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, choices=["main", "mobility"])
    parser.add_argument("--leads", type=int, nargs="+", choices=LEADS, default=LEADS)
    parser.add_argument("--context", type=int, default=LENGTH, help="Half-hour meter readings")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    torch.set_num_threads(2)
    model = Chronos3Pipeline.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        local_files_only=True,
        device_map="cuda:0",
        dtype=torch.bfloat16,
    )
    if not 0 < args.context <= model.model_context_length:
        parser.error(f"--context must be between 1 and {model.model_context_length}")
    out = OUT / args.study
    issues = pd.read_parquet(out / "issues.parquet")
    test = issues.loc[issues.split.eq("test")].reset_index(drop=True)
    with np.load(out / "panel.npz") as archive:
        arrays = {key: archive[key] for key in ("utc", "y", "hist")}
    for lead in args.leads:
        start = monotonic()
        keys = at_lead(test, arrays, lead)
        prediction = forecast(model, keys, arrays, args.context, args.batch_size)
        dest = out / "chronos3" / f"d{lead:02d}"
        dest.mkdir(exist_ok=True, parents=True)
        save_predictions(dest, f"base_c{args.context}", prediction)
        print(
            f"{args.study} D{lead} context={args.context}: {len(keys)} forecasts, "
            f"{monotonic() - start:.1f} seconds",
            flush=True,
        )


if __name__ == "__main__":
    main()
