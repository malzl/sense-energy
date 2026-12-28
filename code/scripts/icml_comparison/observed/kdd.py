"""Reissue univariate KDD turbine forecasts on aligned physical windows."""

import argparse
import gc
import os
import time

os.environ.update(
    HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1"
)
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from common import DECILES, OUT
from experiments import member_crps
from forecast_released import HUB

REV = "d3e7e720f4158eab03ebcb021f1cce779cd92acc"
DATA = HUB / ("datasets--autogluon--fev_datasets/snapshots/" + REV + "/kdd_cup_2022")


def aggr(a):
    t = a.reshape(*a.shape[:-1], -1, 3)
    count = np.isfinite(t).sum(-1)
    return np.where(count > 0, np.nansum(t, axis=-1, dtype=float) / count.clip(min=1), np.nan)


def load():
    a = {}
    for key in ["10T", "30T"]:
        d = (
            pq.read_table(DATA / key, columns=["id", "timestamp", "Patv"])
            .to_pandas()
            .sort_values("id")
        )
        t = pd.DatetimeIndex(d.timestamp.iloc[0])
        assert len(d) == 134 and all(pd.DatetimeIndex(y).equals(t) for y in d.timestamp)
        a[key] = (np.stack(d.Patv), t, d.id.to_numpy())
    x, u, uid = a["10T"]
    y, v, vid = a["30T"]
    assert np.array_equal(uid, vid)
    j = u.get_indexer(v)
    assert np.array_equal(j, 2 + 3 * np.arange(len(v)))
    assert np.nanmax(abs(aggr(x[:, 2 : 2 + 3 * len(v)]) - y)) < 0.00013
    assert np.array_equal(np.isnan(aggr(x[:, 2 : 2 + 3 * len(v)])), np.isnan(y))
    assert (u[-2880] - v[-960]).total_seconds() == 1800
    return a


def prepare(a, n):
    rng = np.random.default_rng(411172)
    idx = rng.permutation(134)[:n]
    issue = np.repeat(np.arange(10), n)
    turbine = np.tile(idx, 10)
    dates = a["30T"][1][-960::96][issue]
    cache = {}
    for frequency, steps in [("30T", 2), ("10T", 6)]:
        data, clock, _ = a[frequency]
        prior = pd.DataFrame(data.T).ffill().fillna(0.0).to_numpy().T
        x = clock.get_indexer(dates)
        h = 48 * steps
        season = 24 * steps
        train_err = np.abs(data[:, season:] - data[:, :-season])
        se = np.nanmean(train_err[:, : x.min() - season - steps], axis=1)[turbine]
        assert se.min() > 0 and x.min() > season * 20
        for arm, delay, history in [
            ("native", 0, 16),
            ("earlier", steps // 2, 16),
            ("start_later", 0, 16),
            ("short", 0, 2),
            ("coarse_history", 0, 16),
        ]:
            if arm in ("start_later", "coarse_history") and frequency == "30T":
                continue
            start = x + (steps // 2 if arm == "start_later" else 0)
            end = start - delay
            assert np.all(end <= start)
            y = data[turbine[:, None], start[:, None] + np.arange(h)]
            c = prior[turbine[:, None], end[:, None] - np.arange(season * history, 0, -1)]
            if arm == "coarse_history":
                c = np.repeat(cache[("30T", "native")][0], 3, axis=1)
            assert np.isfinite(c).all() and (end >= c.shape[1]).all()
            cache[(frequency, arm)] = (c, y, delay, se, turbine, issue)
    return cache


def forecaster(name):
    if name == "timesfm-2.5":
        import timesfm

        path = (
            HUB
            / "models--google--timesfm-2.5-200m-pytorch/snapshots/1d952420fba87f3c6dee4f240de0f1a0fbc790e3"
        )
        model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            str(path), torch_compile=False, local_files_only=True
        )

        def run(x, h):
            model.compile(
                timesfm.ForecastConfig(
                    max_context=x.shape[1],
                    max_horizon=h,
                    per_core_batch_size=40,
                    normalize_inputs=True,
                    use_continuous_quantile_head=True,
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
            str(path), device="cuda", local_files_only=True, per_core_batch_size=40
        )
        np.testing.assert_allclose(model.config.quantiles, DECILES)

        def run(x, h):
            return np.stack(
                [
                    r.quantiles
                    for r in model.predict_batch(contexts=list(x), horizon=h, return_quantiles=True)
                ]
            )

    return run


def scores(q, y, se, complete=None, common_truth=None):
    q = np.asarray(q, dtype=float)
    assert q.shape == (*y.shape, 9) and np.isfinite(q).all()
    w = np.repeat(q, [3, 2, 2, 2, 2, 2, 2, 2, 3], axis=2)
    cr = member_crps(w, y, axis=2)
    d = y[:, :, None] - q
    pin = (2 * np.where(d >= 0, d * DECILES, d * (DECILES - 1))).mean(-1)
    med = q[:, :, 4]
    ma = np.abs(med - y)
    # A common quantile rank across each triple defines a comonotonic
    # forecast law for the 30-minute average. No test data enter predictions.
    if y.shape[1] == 288:
        target = aggr(y)
        paths = w.reshape(len(w), 96, 3, 20).mean(axis=2)
        point = aggr(med)
    else:
        target = y
        point = med
        paths = w
    if complete is None:
        complete = np.isfinite(target)
    if common_truth is not None:
        np.testing.assert_allclose(target, common_truth, atol=0.00013, equal_nan=True)
        target = common_truth
    c = member_crps(paths, target, axis=2)
    out = dict(
        crps=np.nanmean(cr, axis=1) / se,
        sql_common=np.nanmean(pin, axis=1) / se,
        mase=np.nanmean(ma, axis=1) / se,
        mae_coarse=np.nanmean(np.where(complete, abs(target - point), np.nan), axis=1),
        count_coarse=complete.sum(1),
        crps_coarse=np.nanmean(np.where(complete, c, np.nan), axis=1),
        crps_sum=np.where(complete, c, 0.0).sum(1),
        error_coarse=np.where(complete, abs(target - point), 0.0).sum(1),
    )
    for k in range(4):
        out["crps_" + str(k)] = np.nanmean(np.split(cr, 4, axis=1)[k], axis=1) / se
    return out


@torch.inference_mode()
def main(n, models, primary):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0" and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(
        4.0 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    data = prepare(load(), n)
    a = data["10T", "native"][1]
    b = data["30T", "native"][1]
    np.testing.assert_allclose(aggr(a), b, atol=0.00013, equal_nan=True)
    complete = np.isfinite(a.reshape(len(a), -1, 3)).all(-1)
    for model in models:
        run = forecaster(model)
        output = []
        t = time.monotonic()
        for (freq, arm), (ctx, y, gap, se, site, window) in data.items():
            if primary and arm not in {"native", "coarse_history"}:
                continue
            q = run(ctx, y.shape[1] + gap)[:, gap:]
            s = scores(q, y, se, complete, b) if arm != "start_later" else scores(q, y, se)
            out = pd.DataFrame(s).assign(model=model, freq=freq, arm=arm, site=site, window=window)
            output.append(out)
            pd.concat(output).to_csv(OUT / f"kdd_{model}_{n}.csv", index=False)
            print(
                model,
                freq,
                arm,
                round(time.monotonic() - t, 1),
                round(np.nanmean(s["crps"]), 4),
                "peak MB",
                int(torch.cuda.max_memory_reserved() / 2**20),
                flush=True,
            )
        del run
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--models", nargs="+", default=["timesfm-2.5", "timesfm-3"])
    p.add_argument("--primary", action="store_true")
    a = p.parse_args()
    main(a.n, a.models, a.primary)
