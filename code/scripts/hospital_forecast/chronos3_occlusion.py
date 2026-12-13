"""Occlusion of context blocks for Chronos-3 Base (context 672) on CPU, one day ahead.

For a sample of scheduled test origins (three for each site: the first, middle and last date with
48 target half-hours), each block of the context is set to missing (NaN, which the model masks)
and the forecast is repeated. Blocks, as offsets from the last reading at issue (16:00 to 16:30):

- issue_day: the issue day to 16:30 (33 readings);
- day_before, two_days_before: the 48 readings of each of the two days before the issue day;
- same_weekday: the target half-hours one week before the target day;
- older: all other readings of the 14-day context (including the same weekday two weeks before).

Output: results/experiments/hospital_forecast/main/attribution/occlusion_c3.npz with the sorted
13-level forecasts of the 48 target half-hours, for the full context and each occluded block.
Used by results/briefings/hospital_forecasting_deck/figures_attribution.py.

Run on CPU with two threads (no GPU was free): about 6 minutes for each of the six variants.
Chronos-3 Base stands in for Chronos-3 Large, which is too slow on CPU. Occlusion is not SHAP:
the changes of the blocks do not add up to the forecast.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos import Chronos3Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from foundation import LEVELS  # noqa: E402
from horizon_design import at_lead  # noqa: E402

OUT = Path(__file__).resolve().parents[3] / "results/experiments/hospital_forecast/main"
C = 672


def main():
    torch.set_num_threads(2)
    issues = pd.read_parquet(OUT / "issues.parquet")
    test = issues.loc[issues.split.eq("test")].reset_index(drop=True)
    with np.load(OUT / "panel.npz") as archive:
        arrays = {k: archive[k] for k in ("utc", "y", "hist", "slot")}
    keys = at_lead(test, arrays, 1)
    keys = keys.loc[keys.scheduled & keys.n.eq(48)]
    rows = []
    for _, g in keys.groupby("j"):
        g = g.sort_values("day")
        pick = np.unique(np.linspace(0, len(g) - 1, 3).round().astype(int))
        rows.append(g.iloc[pick])
    sample = pd.concat(rows)
    print(len(sample), "origins", flush=True)
    last = sample["last"].to_numpy()
    start = sample["first"].to_numpy() - last - 1
    assert (start >= 0).all()
    # The block offsets below assume that the last reading is that of 16:00 to 16:30 (slot 32).
    assert (arrays["slot"][last] == 32).all()
    steps = np.arange(1 - C, 1)  # offsets from the last reading
    blocks = {
        "issue_day": (steps >= -32),
        "day_before": (steps <= -33) & (steps >= -80),
        "two_days_before": (steps <= -81) & (steps >= -128),
        "same_weekday": (steps <= -273) & (steps >= -320),
    }
    blocks["older"] = (steps <= -129) & ~blocks["same_weekday"]
    model = Chronos3Pipeline.from_pretrained(
        "amazon/chronos-3-base",
        revision="82143e8cca0640097599f53020829e66423e1f20",
        local_files_only=True,
        device_map="cpu",
        dtype=torch.float32,
    )
    hist = arrays["hist"][last[:, None] + steps[None, :], sample.j.to_numpy()[:, None]].astype(
        "float32"
    )
    horizon = int(start.max() + 48)
    target = start[:, None] + np.arange(48)
    result = {}
    for name, mask in [("full", None), *blocks.items()]:
        t = time.time()
        x = hist.copy()
        if mask is not None:
            x[:, mask] = np.nan
        with torch.inference_mode():
            q, _ = model.predict_quantiles(
                x[:, None, :],
                prediction_length=horizon,
                quantile_levels=list(LEVELS),
                context_length=C,
                batch_size=77,
                cross_learning=False,
            )
        v = torch.stack([item[0] for item in q]).float().numpy()
        result[name] = np.sort(np.take_along_axis(v, target[:, :, None], axis=1), axis=-1)
        print(name, f"{time.time() - t:.0f} s", flush=True)
    (OUT / "attribution").mkdir(exist_ok=True)
    np.savez(
        OUT / "attribution/occlusion_c3.npz",
        rows=sample.index.to_numpy(),
        j=sample.j.to_numpy(),
        day=sample.day.astype("int64").to_numpy(),
        levels=np.asarray(LEVELS),
        **result,
    )
    print("done", flush=True)


if __name__ == "__main__":
    main()
