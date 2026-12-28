"""Reissue hourly ProEnFo and control electricity forecasts at the same physical time on 3-hour targets."""

import gc
import os
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from common import OUT
from experiments import member_crps
from kdd import DATA, forecaster

SOURCES = {
    "proenfo_gfc12": (11, 10),
    "proenfo_gfc14": (1, 20),
    "proenfo_gfc17": (8, 20),
    "entsoe/1H": (6, 20),
    "ercot/1H": (8, 20),
}


def pack(values, windows):
    assert values.ndim == 2
    m, h = values.shape
    start = h - windows * 168
    assert start >= 384 and np.isfinite(values[:, start - 384 :]).all()
    issue = np.repeat(np.arange(windows), m)
    series = np.tile(np.arange(m), windows)
    origin = start + 168 * issue
    x = values[series[:, None], origin[:, None] + np.arange(-384, 0)]
    y = values[series[:, None], origin[:, None] + np.arange(168)]
    scale = np.nanmean(values[:, :start], axis=1)[series]
    assert (scale > 0).all()
    return dict(
        x=x,
        y=y.reshape(len(y), 56, 3).mean(2, dtype=float),
        scale=scale,
        series=series,
        issue=issue,
    )


def prepare():
    sources = []
    for src, (n, t) in SOURCES.items():
        d = (
            pq.read_table(DATA.parent / src, columns=["id", "timestamp", "target"])
            .to_pandas()
            .sort_values("id")
        )
        clock = pd.DatetimeIndex(d.timestamp.iloc[0])
        assert all(pd.DatetimeIndex(x).equals(clock) for x in d.timestamp)
        assert np.all((clock[1:] - clock[:-1]).total_seconds() == 3600)
        assert len(d) == n and len(d.id.unique()) == n
        a = pack(np.stack(d.target).astype("f"), t)
        a["source"] = np.repeat(src, n * t)
        sources.append(a)
    out = {k: np.concatenate([d[k] for d in sources]) for k in sources[0]}
    assert out["x"].shape == (570, 384)
    return out


def predict(run, context, truth):
    coarse = context.reshape(len(context), 128, 3).mean(2, dtype=float).astype("f")
    cases = []
    for factor in [1, 3, 2, 4, 0]:
        x = np.repeat(coarse, factor, axis=1) if factor else context
        f = factor if factor else 3
        q = run(x, f * 56).astype(float).reshape(len(x), 56, f, 9)
        assert np.isfinite(q).all()
        mix = q.mean(2)
        w = np.repeat(mix, [3, 2, 2, 2, 2, 2, 2, 2, 3], axis=2)
        cr = member_crps(w, truth, axis=2)
        mae = np.abs(mix[:, :, 4] - truth)
        cases.append(pd.DataFrame(dict(factor=factor, crps=cr.mean(1), mae=mae.mean(1))))
        print(
            factor,
            round(time.monotonic(), 1),
            "GPU peak MB",
            int(torch.cuda.max_memory_reserved() / 2**20),
            flush=True,
        )
    return cases


def summarise(df):
    rows = []
    for (model, src), g in df.groupby(["model", "source"]):
        for metric in ["crps", "mae"]:
            values = g.pivot(index=["issue", "series"], columns="factor", values=metric)
            assert values.shape[1] == 5 and len(values) == np.prod(SOURCES[src])
            window = values.groupby(level="issue").mean()
            series = values.groupby(level="series").mean()
            w = (
                np.random.default_rng(10863)
                .exponential(size=(9999, len(window) // 2))
                .repeat(2, axis=1)
            )
            mean = values.mean()
            for f in [0, 1, 2, 3, 4]:
                loo = window.sum() - window
                leave = 100 * (1 - loo[f] / loo[1])
                lo, hi = np.percentile(
                    100 * (1 - (w @ window[f].to_numpy()) / (w @ window[1].to_numpy())), [2.5, 97.5]
                )
                rows.append(
                    dict(
                        model=model,
                        source=src,
                        metric=metric,
                        factor=f,
                        cases=len(values),
                        score=mean[f],
                        reduction=100 * (1 - mean[f] / mean[1]),
                        low=lo,
                        high=hi,
                        window_wins=(window[f] < window[1]).sum(),
                        windows=len(window),
                        series_wins=(series[f] < series[1]).sum(),
                        series=len(series),
                        loo_low=leave.min(),
                        loo_high=leave.max(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "proenfo.csv", index=False)


@torch.inference_mode()
def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0" and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(
        4.0 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    data = prepare()
    output = []
    for model in ["timesfm-2.5", "timesfm-3"]:
        run = forecaster(model)
        for t in predict(run, data["x"], data["y"]):
            t["model"] = model
            for key in ["series", "issue", "source"]:
                t[key] = data[key]
            t["scaled_crps"] = t.crps / data["scale"]
            output.append(t)
        df = pd.concat(output)
        df.to_csv(OUT / "proenfo_losses.csv", index=False)
        summarise(df)
        del run
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
