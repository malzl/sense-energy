"""Peak decisions over the original one-day test windows of six fev-bench tasks."""

import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE.parent / "icml_public/fev_tasks.json").read_text())


def source(task):
    cfg = MANIFEST["tasks"][task]
    root = Path(os.environ.get("FEV_CACHE", ".cache/fev-peaks"))
    file = root / cfg["file"]
    if not file.exists():
        url = "https://huggingface.co/datasets/autogluon/fev_datasets/resolve/"
        with urllib.request.urlopen(url + MANIFEST["revision"] + "/" + cfg["file"]) as r:
            buf = r.read()
        assert hashlib.sha256(buf).hexdigest() == cfg["sha256"]
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(buf)
    assert hashlib.sha256(file.read_bytes()).hexdigest() == cfg["sha256"]
    return file


def read(task):
    config = MANIFEST["tasks"][task]
    x = config["config"]
    t, w = x["horizon"], x["num_windows"]
    assert t == x["seasonality"] and "initial_cutoff" not in x and "window_step_size" not in x
    raw = pq.read_table(source(task), columns=["id", "timestamp", "target"])
    series = {}
    for key, stamp, series_data in zip(raw["id"], raw["timestamp"], raw["target"], strict=True):
        ident = str(key.as_py())
        assert ident not in series
        y = series_data.values.to_numpy().astype("<f8")  # noqa: PD011 (Arrow ListScalar)
        dates = pd.DatetimeIndex(stamp.values.to_numpy().astype("datetime64[ns]"))  # noqa: PD011
        assert len(y) == len(dates)
        assert np.all(np.diff(dates) == np.timedelta64(1440 // t, "m"))
        # Anchor all days to the end of the series, exactly as for fev.Task.
        start = len(y) % t
        series[ident] = (y[start:].reshape(-1, t), dates[start::t])
    items = [series[key] for key in sorted(series)]
    test = np.stack([y[-w:] for y, _ in items])
    assert np.isfinite(test).all() and (test >= 0).all()
    first = min(dates[-w] for _, dates in items)
    digest = hashlib.sha256(test.astype("<f8").tobytes()).hexdigest()
    print(task, test.shape, first, digest, flush=True)
    assert len(items) == config["series"]
    assert digest == config["target_sha256"]
    return items, first, w


def panel(items, first, w, train):
    from data import TAU

    for j, (y, dates) in enumerate(items):
        valid = np.flatnonzero((np.isfinite(y) & (y >= 0)).all(axis=1))
        if train:
            take = valid[dates[valid] + pd.Timedelta(days=1) <= first][-365:]
        else:
            take = np.arange(len(y) - w, len(y))
        weekend = dates.dayofweek >= 5
        inputs = []
        for i in take:
            prior = valid[valid < i][-28:]
            if len(prior) < 5 or y[prior].mean() == 0:
                assert train
                continue
            assert dates[prior[-1]] < dates[i]
            same = prior[weekend[prior] == weekend[i]]
            if len(same) == 0:
                same = prior
            scale = y[prior].mean()

            def paths(ids, y=y, scale=scale):
                pick = np.floor((np.arange(28) + 0.5) * len(ids) / 28).astype(int)
                return y[ids[pick]] / scale

            inputs.append(
                (
                    i,
                    y[i] / scale,
                    paths(prior),
                    paths(same),
                    np.quantile(y[same] / scale, TAU, axis=0).T,
                )
            )
        if not inputs:
            assert train
            continue
        ii, obs, old, history, q = map(np.stack, zip(*inputs, strict=True))
        if train:
            assert dates[ii[-1]] + pd.Timedelta(days=1) <= first
        else:
            assert len(ii) == w
        days = (dates[ii] - first).days
        meta = pd.DataFrame(dict(j=j, cluster=j, day=days, b=days // 14, week=dates[ii].dayofweek))
        yield meta, obs, old, history, old, q


def run_experiment(domain, inputs):
    from data import LOCAL, prepare
    from fit import fit
    from score import SEEDS, evaluate, history
    from timing_policy import run as timing

    for train in (True, False):
        prepare(domain, panel(*inputs, train), train)
    # Always compute both historical forecasts from the current panel.
    history(domain, refresh=True)
    timing(domain)
    for seed in SEEDS:
        for model in ("nested", "value"):
            fit(domain, model, seed)
    evaluate(domain, methods=("nested", "value"))
    assert (LOCAL / domain / "test" / "index.csv").exists()


if __name__ == "__main__":
    if len(sys.argv) == 1:
        import subprocess

        for dataset in MANIFEST["tasks"]:
            subprocess.run([sys.executable, "-Bu", __file__, dataset], check=True)
    else:
        task = sys.argv[1]
        if task == "--verify":
            for name in MANIFEST["tasks"]:
                read(name)
        else:
            os.environ["SPANS_SLOTS"] = str(MANIFEST["tasks"][task]["config"]["horizon"])
            import torch

            torch.set_num_threads(3)
            torch.set_num_interop_threads(1)
            run_experiment("fev_" + task, read(task))
