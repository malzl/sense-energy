# ruff: noqa: E741
"""Public screen: does a pretrained forecaster size its reaction to known-future covariates correctly?

Rule fixed before the first run (25 December 2026).
Model: Chronos-2, frozen, default settings, on the official fev-bench windows.
Tasks: the fev-bench tasks with known-future covariates, at least five windows and a size that runs on the processor.
Two forecasts per window: with the covariates (official task) and from the target alone.
Trust weight w: Q_w = Q_0 + w (Q_1 - Q_0) at every quantile level, w in {0, 0.1, ..., 1.5}, quantiles re-sorted.
  in-sample best w: lowest total pinball loss over all windows (description only);
  held-out w for window i: lowest total pinball loss over the windows before i (w = 1 for the first window).
A general problem means: the in-sample best w lies outside [0.8, 1.2] in at least half of the tasks.
A working remedy means: the held-out forecast has a lower official SQL than the forecast with covariates in at least
two thirds of the tasks, and the geometric mean of the SQL ratios is 0.98 or lower.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

THREADS = int(os.environ.get("SCREEN_THREADS", "4"))
torch.set_num_threads(THREADS)
import datasets  # noqa: E402
import fev  # noqa: E402
from chronos import Chronos2Pipeline  # noqa: E402

SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--autogluon--fev_datasets/snapshots/d3e7e720f4158eab03ebcb021f1cce779cd92acc"
)
YAML = Path(os.environ["FEV_TASKS_YAML"])
OUT = Path(__file__).resolve().parents[3] / "results/experiments/icml_scout/trust_screen"
TASKS = [
    "epf_de",
    "epf_be",
    "epf_fr",
    "epf_np",
    "epf_pjm",
    "rohlik_orders_1D",
    "rohlik_orders_1W",
    "uci_air_quality_1D",
    "solar_with_weather_1H",
    "proenfo_gfc14",
    "solar_with_weather_15T",
    "uci_air_quality_1H",
    "favorita_transactions_1D",
    "entsoe_15T",
    "entsoe_30T",
    "entsoe_1H",
    "proenfo_gfc12",
    "proenfo_gfc17",
]
GRID = np.round(np.arange(0, 1.51, 0.1), 1)
Q = [str(round(x, 1)) for x in np.arange(0.1, 0.91, 0.1)]
LEV = np.array([float(x) for x in Q])


def arrays(pred):
    """DatasetDict of one window -> {target: (point [series, h], quantiles [series, h, 9])}."""
    out = {}
    for key in pred.keys():  # noqa: SIM118
        d = pred[key].with_format("numpy")
        out[key] = (
            np.stack([np.asarray(v, "f8") for v in d["predictions"]]),
            np.stack([np.stack([np.asarray(v, "f8") for v in d[q]]) for q in Q], -1),
        )
    return out


def truth(window, keys):
    past, future = window.get_input_data()
    gt = window.get_ground_truth().with_format("numpy")
    return {k: np.stack([np.asarray(v, "f8") for v in gt[k]]) for k in keys}


def pinball(y, q):
    d = y[..., None] - q
    return float(np.nansum(np.maximum(LEV * d, (LEV - 1) * d)))


def pooled(a0, a1, w):
    return {
        k: (a0[k][0] + w * (a1[k][0] - a0[k][0]), np.sort(a0[k][1] + w * (a1[k][1] - a0[k][1]), -1))
        for k in a0
    }


def as_dataset(a):
    return datasets.DatasetDict(
        {
            k: datasets.Dataset.from_dict(
                {"predictions": list(p), **{q: list(qq[..., j]) for j, q in enumerate(Q)}}
            )
            for k, (p, qq) in a.items()
        }
    )


def main():
    cfgs = {
        (x.get("task_name") or x["dataset_config"]): x
        for x in yaml.safe_load(YAML.read_text())["tasks"]
    }
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    done = (
        {json.loads(l)["task"] for l in (OUT / "tasks.jsonl").read_text().splitlines()}
        if (OUT / "tasks.jsonl").exists()
        else set()
    )  # noqa: E741
    for name in sys.argv[1:] or TASKS:
        if name in done:
            continue
        t0 = time.time()
        cfg = dict(cfgs[name])
        cfg["dataset_path"] = SNAP  # noqa: E702
        bare = dict(cfg)
        bare["known_dynamic_columns"] = []
        bare["past_dynamic_columns"] = []  # noqa: E702
        task1, task0 = fev.Task(**cfg), fev.Task(**bare)
        p1 = pipe.predict_fev(task1, batch_size=64)[0]
        p0 = pipe.predict_fev(task0, batch_size=64)[0]
        A1, A0 = [arrays(p) for p in p1], [arrays(p) for p in p0]
        Y = [truth(task1.get_window(i), A1[i].keys()) for i in range(task1.num_windows)]
        loss = np.array(
            [
                [sum(pinball(Y[i][k], pooled(A0[i], A1[i], w)[k][1]) for k in Y[i]) for w in GRID]
                for i in range(len(Y))
            ]
        )  # [window, w]
        best = float(GRID[loss.sum(0).argmin()])
        held = [1.0] + [float(GRID[loss[:i].sum(0).argmin()]) for i in range(1, len(Y))]
        sql = lambda preds: float(task1.evaluation_summary(preds, model_name="x")["SQL"])  # noqa: B023, E731
        row = dict(
            task=name,
            windows=len(Y),
            horizon=task1.horizon,
            known=cfg.get("known_dynamic_columns"),
            sql_without=sql([as_dataset(a) for a in A0]),
            sql_with=sql([as_dataset(a) for a in A1]),
            best_w=best,
            sql_best=sql([as_dataset(pooled(A0[i], A1[i], best)) for i in range(len(Y))]),
            held_w=held,
            sql_held=sql([as_dataset(pooled(A0[i], A1[i], held[i])) for i in range(len(Y))]),
            pinball_by_w=[float(x) for x in loss.sum(0) / loss.sum(0)[10]],
            seconds=round(time.time() - t0, 1),
        )
        with open(OUT / "tasks.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(
            f"{name}: without {row['sql_without']:.4f}  with {row['sql_with']:.4f}  best w {best:.1f} -> {row['sql_best']:.4f}  held-out -> {row['sql_held']:.4f}  ({row['seconds']} s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
