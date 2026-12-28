"""Regenerate the public scores with the two TimesFM checkpoints."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from check import ARMS, HERE, aggregate, check
from windows import HUB, fev, gift


def load(version, device, continuous=True):
    if device == "cuda":
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0" and torch.cuda.device_count() == 1
        torch.set_float32_matmul_precision("high")
    else:
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    if version == "25":
        import timesfm

        path = (
            HUB
            / "models--google--timesfm-2.5-200m-pytorch/snapshots/1d952420fba87f3c6dee4f240de0f1a0fbc790e3"
        )
        model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            str(path), torch_compile=False, local_files_only=True
        )

        def run(x, h, continuous=continuous):
            model.compile(
                timesfm.ForecastConfig(
                    max_context=max(map(len, x)),
                    max_horizon=h,
                    per_core_batch_size=min(len(x), 64),
                    normalize_inputs=True,
                    use_continuous_quantile_head=continuous,
                    fix_quantile_crossing=True,
                )
            )
            return model.forecast(horizon=h, inputs=list(x))[1][:, :, 1:]
    else:
        import timesfm3

        path = (
            HUB
            / "models--google--timesfm-3.0-pytorch/snapshots/297aa8f81ab7e152fa70c00de64e2da596d50572"
        )
        model = timesfm3.TimesFM3Forecaster.from_pretrained(
            str(path), device=device, local_files_only=True, per_core_batch_size=64
        )
        np.testing.assert_allclose(model.config.quantiles, np.arange(1, 10) / 10)

        def run(x, h):
            pred = model.predict_batch(contexts=list(x), horizon=h, return_quantiles=True)
            return np.stack([r.quantiles for r in pred])

    return run


def scores(q, y):
    # Probability .15 for endpoint deciles, .10 otherwise, as in the paired wind analysis.
    assert q.shape == (*y.shape, 9) and np.isfinite(q).all()
    q = q.astype(float)
    p = np.array([0.15] + [0.1] * 7 + [0.15])
    coeff = p * (2 * p.cumsum() - p - 1)
    cr = np.abs(q - y[:, :, None]) @ p - np.sort(q, axis=2) @ coeff
    ae = np.abs(q[:, :, 4] - y)
    valid = np.isfinite(y)
    return np.stack(
        [np.where(valid, x, 0.0).sum(axis=1) / valid.sum(axis=1) for x in [cr, ae]], axis=1
    )


def forecast(run, x, y, key):
    factor = int(key[-1]) if key.startswith("repeat") else 1
    z = [np.repeat(row, factor) if key != "short" else row[-max(1, len(row) // 4) :] for row in x]
    h = y.shape[1]
    q = run(z, h * factor)
    q = q.astype(float).reshape(len(y), h, factor, 9).mean(2)
    return scores(q, y)


@torch.inference_mode()
def generate(part, device, gift_root):
    # The smaller set of additional forecasts ran on CPU in the experiment.
    # This includes the last four GIFT tasks for TimesFM 3.
    t25 = load("25", device)
    t3 = load("3", device)
    rows = []

    def evaluate(name, x, y, metadata, pred, version, benchmark, head, nw=None):
        frame = pd.DataFrame(dict(n=np.isfinite(y).sum(1), **metadata))
        assert np.all(frame.n > 0)
        for key in ARMS:
            frame[key + "_" + version] = forecast(pred, x, y, key)[:, 0]
        rows.extend(aggregate(frame, name, benchmark, head, nw))

    if part != "extra":
        specs = pd.read_csv(HERE / "fev_tasks.csv")
        for i, k, x, y, meta in fev():
            assert specs.loc[i, "window_step_size"] >= y.shape[1]
            for v, fn in [("25", t25), ("3", t3)]:
                evaluate(k, x, y, meta, fn, v, "fev", "continuous", specs.loc[i, "num_windows"])
            print("fev", k, len(x), flush=True)

    for i, k, x, y, meta in gift(gift_root):
        if part != "extra":
            evaluate(k, x, y, meta, lambda xx, h: t25(xx, h, False), "25", "gift", "standard")
        if part != "main" and 3 * y.shape[1] <= 1024:
            evaluate(k, x, y, meta, t25, "25", "gift", "continuous")
        if part == "all" or (i < 93) == (part == "main"):
            evaluate(k, x, y, meta, t3, "3", "gift", "both")
        print("gift", k, len(x), flush=True)
    return pd.DataFrame(rows)


def combine(d):
    keys = ["benchmark", "task", "period", "cases", "targets"]
    merged = []
    for group in ["fev", "gift"]:
        f = d[d.benchmark == group]
        a = f.loc[f.native_25.notna(), keys + ["head"] + [k + "_25" for k in ARMS]]
        b = f.loc[f.native_3.notna(), keys + [k + "_3" for k in ARMS]]
        t = a.merge(b, on=keys, validate="m:1")
        assert len(t) == len(a)
        merged.append(t)
    return pd.concat(merged, ignore_index=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--part", choices=["all", "main", "extra", "combine"], default="all")
    p.add_argument(
        "--gift-root",
        type=Path,
        help="Local copy of the pinned GIFT-Eval snapshot. Otherwise stream public files.",
    )
    p.add_argument("--output", type=Path, default=HERE / "new")
    a = p.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    if a.part == "combine":
        frame = pd.concat(
            [pd.read_csv(a.output / (k + ".csv")) for k in ["main", "extra"]], ignore_index=True
        )
    else:
        frame = generate(a.part, a.device, a.gift_root)
        if a.part != "all":
            frame.to_csv(a.output / (a.part + ".csv"), index=False)
            raise SystemExit(0)
    target = a.output / "scores.csv"
    if target.resolve() == (HERE / "scores.csv").resolve():
        raise ValueError("Choose an output directory separate from the published tables.")
    combine(frame).to_csv(target, index=False)
    check(target)
