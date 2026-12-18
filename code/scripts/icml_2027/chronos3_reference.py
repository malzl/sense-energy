"""Original Chronos-3 Base forecasts on the exact development cases used for adaptation."""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from chronos import Chronos3Pipeline
from chronos3_transfer import MODEL, TASKS, prep, scores
from experiments import OUT, boot


def original(src, net, weights):
    bank, (scale, day, j, group) = prep(src)
    values = scores(net, bank, scale, weights)
    rows = []
    for k, task in enumerate(TASKS):
        x = values[:, :, k]
        a = np.column_stack([x, x[:, 0] - x[:, 1]])
        site, draws = boot(a, day, j, group, draws=2000, block=28)
        lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
        for i, key in enumerate(("E", "L", "R")):
            rows.append(
                dict(
                    task=task,
                    stat=key,
                    cases=len(j),
                    series=len(site),
                    estimate=site[:, i].mean(),
                    low=lo[i],
                    high=hi[i],
                )
            )
    f = pd.DataFrame(rows)
    f.to_csv(OUT / f"reference3_{src}.csv", index=False, float_format="%.12g")
    print(src, f.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sources", nargs="+", default=["sense", "uci"])
    args = p.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    assert os.getenv("CUDA_VISIBLE_DEVICES") == "0" and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    pipe = Chronos3Pipeline.from_pretrained(str(MODEL), device_map="cuda", dtype=torch.float32)
    levels = np.asarray(pipe.quantiles)
    weights = np.diff(np.r_[0, (levels[1:] + levels[:-1]) / 2, 1])
    OUT.mkdir(exist_ok=True, parents=True)
    for src in args.sources:
        original(src, pipe.model, weights)
