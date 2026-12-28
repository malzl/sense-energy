"""Reproduce the two representations on data after the TimesFM 2.5 snapshot."""

import argparse
import gc
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

from released_kdd import MODELS, REV25, REV3, TABLES, forecasts, score

FIRST = "2025-10-03"
NESO_END = "2026-09-05 21:00"
HUB = Path.home() / ".cache/huggingface/hub"


def windows(x, groups, active, scale=None):
    """Series by half hour from FIRST, with missing readings coded as NaN."""
    # The first common target is at 23:30, with 16 preceding days of inputs.
    starts = np.arange(768 + 47, x.shape[1] - 95, 96)
    slots = starts[:, None] + np.arange(-768, 96)
    keep = active[slots // 48].all(axis=1)
    starts, slots = starts[keep], slots[keep]
    assert np.all(np.diff(starts) >= 96) and slots.min() >= 0
    recorded = np.isfinite(x[:, slots])
    series, origin = np.where(recorded[:, :, 768:].any(axis=2))
    t = starts[origin]
    filled = pd.DataFrame(x.T).ffill().fillna(0.).to_numpy().T
    inputs = filled[series[:, None], t[:, None] + np.arange(-768, 0)]
    target = x[series[:, None], t[:, None] + np.arange(96)]
    valid = np.isfinite(target)
    assert valid.any(1).all() and np.isfinite(inputs).all()
    return dict(inputs=inputs, target=target, valid=valid, series=series,
                group=groups[series], day=t // 48,
                complete=recorded[series, origin].all(1),
                scale=scale[series] if scale is not None else None)


def wind_inputs(path):
    frame = pd.read_csv(path, usecols=["DATETIME", "WIND"], parse_dates=["DATETIME"])
    data = frame.set_index("DATETIME").sort_index().loc[FIRST:NESO_END, "WIND"]
    assert data.index.equals(pd.date_range(FIRST, NESO_END, freq="30min"))
    assert np.isfinite(data).all()
    x = data.to_numpy(dtype=np.float32)[None, :]
    print("NESO WIND input SHA-256", hashlib.sha256(x.astype("<f4").tobytes()).hexdigest())
    return windows(x, np.array([0]), np.ones((x.shape[1] + 47) // 48, dtype=bool))


def interval(g, day, loss, length):
    """Reweight groups and consecutive periods jointly within each model."""
    _, group = np.unique(g, return_inverse=True)
    time = (day - day.min()) // length
    total = np.zeros((group.max() + 1, time.max() + 1, 2))
    np.add.at(total, (group, time), loss)
    rng = np.random.default_rng(744103)
    u = rng.exponential(size=(3999, total.shape[0]))
    v = rng.exponential(size=(3999, total.shape[1]))
    samples = np.einsum("ij,ik,jkl->il", u, v, total, optimize=True)
    return np.percentile(100 * (1 - samples[:, 1] / samples[:, 0]), [2.5, 97.5])


def summary(panel, model, data, loss):
    cases = {"available": np.ones(len(loss), dtype=bool)}
    scales = {"MW": 1.}
    if data["scale"] is not None:
        cases["complete"] = data["complete"]
        scales = {"kWh": 1., "pct_historical_mean": 100 / data["scale"][:, None, None]}
    for unit, mult in scales.items():
        scaled = loss * mult
        for rule, mask in cases.items():
            n = int(data["valid"][mask].sum())
            group, day, site = (data[k][mask] for k in ("group", "day", "series"))
            for k, metric in enumerate(("CRPS", "MAE")):
                values = scaled[mask, :, k]
                native, repeated = values.sum(axis=0) / n
                lo, hi = interval(group, day, values, 14)
                l28, h28 = interval(group, day, values, 28)
                yield dict(panel=panel, model=model, sample=rule, unit=unit,
                           series=len(np.unique(site)), groups=len(np.unique(group)),
                           origins=len(np.unique(day)), windows=mask.sum(), slots=n,
                           metric=metric, native=native, repeated=repeated,
                           reduction=100 * (1 - repeated / native),
                           low14=lo, high14=hi, low28=l28, high28=h28)


def run(panels, hub=HUB):
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    import torch

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0" and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(5 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    weights = (hub / "models--google--timesfm-2.5-200m-pytorch/snapshots" / REV25,
               hub / "models--google--timesfm-3.0-pytorch/snapshots" / REV3)
    with torch.inference_mode():
        for model, path in zip(MODELS, weights):
            predict = forecasts(model, path)
            for panel, data in panels.items():
                target, valid = data["target"], data["valid"]
                loss = np.empty((len(valid), 2, 2))
                for i, factor in enumerate((1, 3)):
                    for start in range(0, len(valid), 240):
                        sub = slice(start, start + 240)
                        inputs = np.repeat(data["inputs"][sub], factor, axis=1)
                        q = predict(inputs, factor * 96)
                        s = score(q, target[sub], valid[sub])
                        loss[sub, i] = np.column_stack((s["crps_sum"], s["mae_sum"]))
                    print(model, panel, "factor", factor, "MiB reserved",
                          int(torch.cuda.max_memory_reserved() / 2**20), flush=True)
                assert np.isfinite(loss).all()
                yield pd.DataFrame(summary(panel, model, data, loss))
            del predict
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wind", type=Path, help="Local NESO generation mix CSV")
    parser.add_argument("--hub", type=Path, default=HUB)
    parser.add_argument("--inference", action="store_true")
    args = parser.parse_args()
    ref = pd.read_csv(TABLES / "released_control.csv")
    np.testing.assert_allclose(ref.reduction, 100 * (1 - ref.repeated / ref.native))
    print(ref.round(4).to_string(index=False))
    if args.wind:
        data = wind_inputs(args.wind)
        if args.inference:
            observed = pd.concat(run({"NESO": data}, args.hub), ignore_index=True)
            expected = ref[ref.panel == "NESO"].reset_index(drop=True)
            pd.testing.assert_frame_equal(observed, expected, rtol=1e-4, atol=1e-6)
