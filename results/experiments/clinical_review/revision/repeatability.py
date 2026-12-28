"""Small deterministic check separating quantile selection from bfloat16 batching."""

import os

import numpy as np
import pandas as pd
import torch
from native import HERE, V2, inputs_for, load, panel

# isort: split
from foundation import LEVELS


def run():
    os.environ["HF_HUB_OFFLINE"] = "1"
    torch.set_num_threads(3)
    _, test, _ = panel()
    with np.load(V2 / "panel.npz") as z:
        a = {k: z[k] for k in ("hist", "holiday", "y")}
    first = np.isfinite(a["y"]).argmax(0)
    with np.load(V2 / "inputs/temperature_test_d01.npz") as z:
        temp = {k: z[k] for k in ("past", "future")}
    model = load("large")
    archive = np.load(V2 / "forecasts/d01/large_c32768_temp.npy", mmap_mode="r")
    opts = dict(
        prediction_length=63,
        context_length=32768,
        cross_learning=False,
        symmetric_averaging=False,
        trend_differencing=False,
        context_upsampling=False,
    )
    levels = list(model.quantiles)
    rows = []
    for lo in (0, 12288):
        items = inputs_for(("large", 32768, "temp"), test, a, first, temp, lo, lo + 64)
        variants = {"archive": archive[lo : lo + 64]}
        for batch, lev in [(24, levels), (24, LEVELS), (32, LEVELS), (48, levels)]:
            with torch.inference_mode():
                out = model.predict_quantiles(items, batch_size=batch, quantile_levels=lev, **opts)[
                    0
                ]
            x = np.stack([q[0].float().cpu().numpy() for q in out])[:, 15:63]
            values = x[..., np.searchsorted(lev, LEVELS)]
            variants[f"{batch} rows {len(lev)} levels"] = np.maximum(np.sort(values, axis=-1), 0)
        ref = variants["24 rows 103 levels"]
        np.testing.assert_array_equal(ref, variants["24 rows 13 levels"])
        for name, val in variants.items():
            for label, target in [("24 rows 103 levels", ref), ("archive", variants["archive"])]:
                rows.append(
                    dict(
                        chunk=lo,
                        variant=name,
                        reference=label,
                        exact_cases=(val == target).all((1, 2)).sum(),
                        n=len(val),
                        mae_kwh=np.abs(val - target).mean(),
                        max_kwh=np.abs(val - target).max(),
                    )
                )
    pd.DataFrame(rows).to_csv(HERE / "repeatability.csv", index=False)


if __name__ == "__main__":
    run()
