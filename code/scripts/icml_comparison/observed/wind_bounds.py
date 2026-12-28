"""Verify the change in turbine ranking under unknown dependence within each half hour."""

import gc
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from common import OUT
from kdd import forecaster, load, prepare

sys.path.append(str(Path(__file__).resolve().parents[1]))
from coupling import measures


@torch.inference_mode()
def run():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0" and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(
        4 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.set_float32_matmul_precision("high")
    data = prepare(load(), 134)
    target = data["30T", "native"][1]
    mask = np.isfinite(data["10T", "native"][1].reshape(len(target), 96, 3)).all(-1)
    frames = []
    t = time.monotonic()
    for model in ["timesfm-2.5", "timesfm-3"]:
        predict = forecaster(model)
        v = pd.read_csv(OUT / f"kdd_{model}_134.csv")
        for arm in ["coarse_history", "native"]:
            ctx, y, _, _, site, window = data["10T", arm]
            q = predict(ctx, 288).astype(float).reshape(len(ctx), 96, 3, 9)
            x = measures(q, target)
            totals = np.where(mask[..., None], x, 0).sum(axis=1)
            old = v[(v.freq == "10T") & (v.arm == arm)]
            np.testing.assert_array_equal(old.site, site)
            np.testing.assert_array_equal(old.window, window)
            delta = np.max(np.abs(old.crps_sum - totals[:, 1]))
            print(
                model,
                arm,
                time.monotonic() - t,
                delta,
                "crossings",
                np.sum(np.diff(q, axis=-1) < 0),
                totals.sum(0) / mask.sum(),
                flush=True,
            )
            out = pd.DataFrame(totals, columns=["lower", "score", "upper", "mean_error"]).assign(
                model=model,
                arm=arm,
                window=window,
                site=site,
                n=mask.sum(1),
                discrepancy=np.abs(old.crps_sum.to_numpy() - totals[:, 1]),
            )
            frames.append(out)
            pd.concat(frames).to_csv(OUT.parent / "coupling" / "wind.csv", index=False)
        del predict
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    run()
