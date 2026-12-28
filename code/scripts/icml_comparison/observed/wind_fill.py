"""Preserve archived half-hour means by imputing within observed blocks."""

import os
import sys
import gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from common import OUT
from kdd import load, prepare, forecaster, aggr

sys.path.append(str(Path(__file__).resolve().parents[1]))
from coupling import measures


def inputs():
    source = load()
    data = prepare(source, 134)
    coarse, y, _, _, sites, windows = data["30T", "native"]
    target = data["10T", "native"][1]
    obs, t, _ = source["10T"]
    starts = t.get_indexer(source["30T"][1][-960::96][windows])
    assert (starts >= 2304).all()
    raw = obs[sites[:, None], starts[:, None] + np.arange(-2304, 0)]
    nf = np.isnan(raw)
    x = np.where(nf, np.repeat(coarse, 3, axis=-1), raw)
    assert np.isfinite(x).all()
    delta = np.max(abs(aggr(x) - coarse))
    print("history", nf.sum(), raw.size, nf.any(axis=1).sum(), "max abs difference", delta)
    assert delta < 0.00013
    valid = np.isfinite(target.reshape(-1, 96, 3)).all(-1)
    assert valid.sum() == 127933
    return x, y, windows, valid


@torch.inference_mode()
def run():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0" and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(
        4 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    x, y, windows, valid = inputs()
    rows = []
    for model in ["timesfm-2.5", "timesfm-3"]:
        predict = forecaster(model)
        q = predict(x, 288).astype(float).reshape(-1, 96, 3, 9)
        v = np.where(valid[..., None], measures(q, y), 0)
        print(model, v.sum((0, 1)) / valid.sum())
        for j in np.unique(windows):
            mask = windows == j
            rows.append(
                dict(model=model, window=j, n=valid[mask].sum(), crps_sum=v[mask, :, 1].sum())
            )
        pd.DataFrame(rows).to_csv(OUT.parent / "coupling" / "wind_fill.csv", index=False)
        del predict
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    run()
