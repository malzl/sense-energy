"""Reissue the three KDD configurations from local files, without network access."""

import argparse
import gc
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from released import MODELS, TABLES, aggregate, wind

DATA_REV = "d3e7e720f4158eab03ebcb021f1cce779cd92acc"
REV25 = "1d952420fba87f3c6dee4f240de0f1a0fbc790e3"
REV3 = "297aa8f81ab7e152fa70c00de64e2da596d50572"


def prepare(root):
    data = {}
    for freq in ("10T", "30T"):
        frame = pq.read_table(root / freq, columns=["id", "timestamp", "Patv"]).to_pandas()
        frame = frame.sort_values("id")
        clock = pd.DatetimeIndex(frame.timestamp.iloc[0])
        assert frame.id.nunique() == len(frame) == 134
        assert all(pd.DatetimeIndex(t).equals(clock) for t in frame.timestamp)
        data[freq] = np.stack(frame.Patv), clock, frame.id.to_numpy()
    x, u, ids = data["10T"]
    y, v, ids30 = data["30T"]
    np.testing.assert_array_equal(ids, ids30)
    np.testing.assert_array_equal(u.get_indexer(v), 2 + 3 * np.arange(len(v)))
    triples = x[:, 2:2 + 3 * len(v)].reshape(134, -1, 3)
    count = np.isfinite(triples).sum(axis=-1)
    means = np.nansum(triples, axis=-1, dtype=float) / np.maximum(count, 1)
    means[count == 0] = np.nan
    np.testing.assert_allclose(means, y, atol=.00013, rtol=0, equal_nan=True)
    site = np.tile(np.random.default_rng(411172).permutation(134), 10)
    window = np.repeat(np.arange(10), 134)
    dates = v[-960::96][window]
    contexts = {}
    for label, obs, clock, steps in (("native", y, v, 96), ("original", x, u, 288)):
        t = clock.get_indexer(dates)
        assert t.min() >= steps * 8
        history = pd.DataFrame(obs.T).ffill().fillna(0.).to_numpy().T
        contexts[label] = history[site[:, None], t[:, None] + np.arange(-8 * steps, 0)]
    contexts["repeat"] = np.repeat(contexts["native"], 3, axis=1)
    j = v.get_indexer(dates)[:, None] + np.arange(96)
    target = y[site[:, None], j]
    valid = count[site[:, None], j] == 3
    assert valid.sum() == 127933 and np.isfinite(target[valid]).all()
    print("First target time", dates[0], "complete half hours", valid.sum())
    return contexts, target, valid, site, window


def forecasts(label, path):
    if label == "timesfm-2.5":
        import timesfm

        model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            str(path), torch_compile=False, local_files_only=True)

        def run(x, h):
            model.compile(timesfm.ForecastConfig(
                max_context=x.shape[1], max_horizon=h, per_core_batch_size=40,
                normalize_inputs=True, use_continuous_quantile_head=True,
                fix_quantile_crossing=True))
            return model.forecast(horizon=h, inputs=list(x))[1][:, :, 1:]
    else:
        import timesfm3

        model = timesfm3.TimesFM3Forecaster.from_pretrained(
            str(path), device="cuda", local_files_only=True, per_core_batch_size=40)
        np.testing.assert_allclose(model.config.quantiles, np.arange(1, 10) / 10)

        def run(x, h):
            pred = model.predict_batch(contexts=list(x), horizon=h, return_quantiles=True)
            return np.stack([r.quantiles for r in pred])
    return run


def score(q, y, valid):
    q = np.asarray(q, dtype=float)
    assert q.shape in ((len(y), 96, 9), (len(y), 288, 9)) and np.isfinite(q).all()
    # Align equal ranks within triples, then score the discrete predictive law.
    deciles = q.reshape(len(y), 96, -1, 9).mean(2)
    point = deciles[:, :, 4]
    paths = np.repeat(deciles, [3, 2, 2, 2, 2, 2, 2, 2, 3], axis=2)
    paths.sort(axis=2)
    coef = (2 * np.arange(20) + 1 - 20) / 20
    crps = (abs(paths - y[:, :, None]) - paths * coef).mean(2)
    return dict(count=valid.sum(1), crps_sum=np.where(valid, crps, 0).sum(1),
                mae_sum=np.where(valid, abs(point - y), 0).sum(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hub", type=Path, default=Path.home() / ".cache/huggingface/hub")
    parser.add_argument("--inference", action="store_true", help="Run both models on one CUDA device")
    args = parser.parse_args()
    root = args.hub / "datasets--autogluon--fev_datasets/snapshots" / DATA_REV / "kdd_cup_2022"
    contexts, target, valid, site, window = prepare(root)
    expected = pd.read_csv(TABLES / "released_wind.csv")
    np.testing.assert_array_equal(valid.sum(1).reshape(10, 134).sum(1),
                                  expected.groupby("window")["count"].first())
    if not args.inference:
        return
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    import torch

    assert torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    weights = (args.hub / "models--google--timesfm-2.5-200m-pytorch/snapshots" / REV25,
               args.hub / "models--google--timesfm-3.0-pytorch/snapshots" / REV3)
    records = []
    with torch.inference_mode():
        for model, path in zip(MODELS, weights):
            predict = forecasts(model, path)
            for name, context in contexts.items():
                q = predict(context, 96 if name == "native" else 288)
                loss = pd.DataFrame(score(q, target, valid))
                records.append(loss.assign(model=model, input=name, site=site, window=window))
            del predict
            gc.collect()
            torch.cuda.empty_cache()
    result, wins = aggregate(pd.concat(records))
    wind(result, wins)
    pd.testing.assert_frame_equal(result, expected, rtol=1e-4, atol=1e-6)
    pd.testing.assert_frame_equal(wins, pd.read_csv(TABLES / "released_wins.csv"))


if __name__ == "__main__":
    main()
