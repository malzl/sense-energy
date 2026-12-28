"""Default searches in an unmodified library (PROTOCOL.md, parts H, M and N): NeuralForecast 3.4.1 on hourly data.

Needs an environment of its own with neuralforecast==3.4.1. Calls public functions of the library only. Without
options the scripts repeat the first example, NHITS on hourly load.

    python library_example.py search 1      # default search, search seed 1 (the default of the library)
    python library_example.py fit 1         # cross-fits the chosen configuration, windows a day and an hour apart
    python library_example.py validate 1    # both spacings on common validation days
    python library_example.py search 1 --network PatchTST --data traffic
"""

import argparse
import json
import logging
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inputs import DEST  # noqa: E402

OUT = DEST / "practice/library"
FEV = Path(os.getenv("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub")) / "datasets--autogluon--fev_datasets/snapshots/d3e7e720f4158eab03ebcb021f1cce779cd92acc"
ZONES = (0, 1, 3, 4, 7, 8, 9, 10)  # zones 3 and 7 equal zone 2 up to scale, zone 6 follows it closely
PANELS = {"load": ("proenfo_gfc12", ZONES), "traffic": ("M_DENSE/1H", tuple(range(30)))}
NETWORKS = ("DLinear", "NHITS", "PatchTST")  # a linear model, a multilayer perceptron and a transformer
H, BLOCK, HISTORY, FOLDS = 24, 28, 5, 5  # hours ahead, days per block, longest history in days, groups
YEAR, NEXT, LAST = 365, 374, 730  # days for training, and first and last day of the later period
QUIET = dict(logger=False, enable_progress_bar=False, enable_checkpointing=False, enable_model_summary=False)
HOUR = pd.Timedelta(hours=1)


def folder(network="NHITS", data="load"):
    """Losses of one network on one dataset. The first example lies one level above the others."""
    return OUT if (network, data) == ("NHITS", "load") else OUT / f"{network.lower()}_{data}"


def panel(data="load"):
    """Hourly series (load by zone or traffic by sensor, series x hours) and the first time stamp."""
    name, series = PANELS[data]
    t = pq.read_table(next((FEV / name).glob("*.parquet")), columns=["timestamp", "target"], use_threads=False)
    y = np.stack([t["target"][j].values.to_numpy(zero_copy_only=False).astype(float)[: LAST * 24 + 12] for j in series])  # noqa: PD011
    start = pd.Timestamp(t["timestamp"][0].values.to_numpy()[0])  # noqa: PD011
    assert np.isfinite(y).all() and (y >= 0).all() and start == start.normalize()
    return y, start


def frame(y, start, first, last, tail=0):
    """Long table of all zones from midnight of day `first` to midnight of day `last`, plus `tail` hours."""
    ds = pd.date_range(start + pd.Timedelta(days=first), periods=24 * (last - first) + tail, freq="h")
    part = y[:, 24 * first : 24 * last + tail]
    return pd.DataFrame(dict(unique_id=np.repeat([f"{z:02d}|{first:03d}" for z in range(len(y))], len(ds)),
                             ds=np.tile(ds, len(y)), y=part.ravel()))


def runs(days):
    """First day and last day + 1 of every run of consecutive days."""
    days = np.asarray(days)
    cut = np.flatnonzero(np.diff(days) > 1)
    return list(zip(days[np.r_[0, cut + 1]], days[np.r_[cut, len(days) - 1]] + 1, strict=True))


def blocks(seed):
    """28-day blocks of the training year in five groups. The last block has 29 days."""
    block = np.minimum(np.arange(YEAR) // BLOCK, YEAR // BLOCK - 1)
    group = np.random.default_rng([881501, seed]).permutation(np.arange(block.max() + 1) % FOLDS)
    return block, group[block]


def split(group, fold):
    held = np.flatnonzero(group == fold)
    near = np.abs(np.arange(YEAR)[:, None] - held).min(1)
    return np.flatnonzero(near > HISTORY), held


def losses(fcst, column, start, scale):
    """Error over the hours from noon to midnight, by zone and day, for the forecasts issued at midnight and at noon."""
    issue = fcst["cutoff"] + HOUR
    day = fcst["ds"].dt.normalize()
    keep = (fcst["ds"].dt.hour >= 12) & (issue >= day) & issue.dt.hour.isin((0, 12))
    q = pd.DataFrame(dict(zone=fcst["unique_id"].str[:2].astype(int), segment=fcst["unique_id"].str[3:].astype(int),
                          day=(day - start).dt.days, issue=np.where(issue.dt.hour == 12, "late", "early"), error=(fcst[column] - fcst["y"]).abs()))[keep]
    n = q.groupby(["zone", "segment", "day", "issue"]).error
    assert (n.size() == 12).all()
    e = n.mean().unstack("issue").dropna()  # the last day of a training segment has no noon forecast
    key = e.index.to_frame().to_numpy()
    return key, 100 * e[["early", "late"]].to_numpy() / scale[key[:, 0], None]


def search(seed, cpus=8, trials=10, data=None, network="NHITS", each=2):
    """The default search of the library on the first year. Only the number of processors and the folders are set."""
    import ray
    from neuralforecast import NeuralForecast, auto
    from neuralforecast.common._base_auto import RayOptions
    from ray.tune import RunConfig
    from ray.tune.search.basic_variant import BasicVariantGenerator

    y, start = data or panel()
    if not ray.is_initialized():
        ray.init(address="local", num_cpus=cpus, num_gpus=0, include_dashboard=False, object_store_memory=400 * 2**20,
                 _temp_dir=os.environ["RAY_FOLDER"], logging_level="ERROR", log_to_driver=False)
    model = getattr(auto, "Auto" + network)(h=H, search_alg=BasicVariantGenerator(random_state=seed), num_samples=trials, ray_options=RayOptions(
        cpus=each, run_config=RunConfig(storage_path=os.environ["RAY_FOLDER"] + "/tune", name=f"{network}{len(y)}_{seed}", verbose=0)))
    nf = NeuralForecast(models=[model], freq="h")
    nf.fit(df=frame(y, start, 0, YEAR), val_size=BLOCK * 24)
    grid = nf.models[0].results
    chosen = grid.get_best_result(metric="loss", mode="min").config
    plain = [k for k in chosen if k not in ("h", "loss", "valid_loss")]
    table = [{**{k: r.config[k] for k in plain}, "loss": (r.metrics or {}).get("loss", np.inf)} for r in grid]
    best = min(range(len(table)), key=lambda i: table[i]["loss"] if np.isfinite(table[i]["loss"]) else np.inf)  # a fit can diverge
    assert all(chosen[k] == table[best][k] for k in plain)
    whole = losses(nf.predict_insample(step_size=12), "Auto" + network, start, y[:, : YEAR * 24].mean(1))
    ok = whole[0][:, 2] >= HISTORY
    return dict(seed=seed, best=best, trials=table, insample_whole=whole[1][ok].mean(0).tolist())


def build(network, config, spacing):
    from neuralforecast import models

    return getattr(models, network)(h=H, **{**config, "step_size": spacing, "max_steps": int(config["max_steps"])}, **QUIET)


def fit(config, seed, spacing, data=None, folds=range(FOLDS), network="NHITS"):
    from neuralforecast import NeuralForecast

    y, start = data or panel()
    scale = y[:, : YEAR * 24].mean(1)
    block, group = blocks(seed)
    end = min(LAST, (y.shape[1] - 12) // 24)  # the noon forecast needs 12 hours of the next day, which the traffic data lack at the end
    rows = []
    for fold in folds:
        train, _ = split(group, fold)
        df = pd.concat([frame(y, start, a, b) for a, b in runs(train) if b - a > HISTORY])
        nf = NeuralForecast(models=[build(network, config, spacing)], freq="h")
        nf.fit(df=df)
        key, loss = losses(nf.predict_insample(step_size=12), network, start, scale)
        ok = key[:, 2] >= key[:, 1] + HISTORY  # days with a full history of five days inside the segment
        rows += [("in", fold, z, d, *v) for (z, _, d), v in zip(key[ok], loss[ok], strict=True)]
        n = len(df) // 24 - HISTORY * df.unique_id.nunique()
        spans = [(b, 0) for b in np.unique(block[group == fold])] + [(None, 0)]
        for b, _ in spans:
            first, last = (NEXT, end) if b is None else (np.flatnonzero(block == b)[0], np.flatnonzero(block == b)[-1] + 1)
            cv = nf.cross_validation(df=frame(y, start, first - HISTORY, last, tail=12) if first >= HISTORY else frame(y, start, 0, last, tail=12),
                                     use_fitted=True, n_windows=None, step_size=12,
                                     test_size=24 * (last - max(first, HISTORY)) + 12)
            key, loss = losses(cv, network, start, scale)
            rows += [("later" if b is None else "out", fold, z, d, *v) for (z, _, d), v in zip(key, loss, strict=True)]
        print(f"seed {seed} spacing {spacing} fold {fold}: {n} training days, {time.strftime('%H:%M:%S')}", flush=True)
    return pd.DataFrame(rows, columns=["part", "fold", "zone", "day", "early", "late"])


def validate(config, data=None, network="NHITS"):
    """Validation losses of one configuration with windows a day and an hour apart, fitted as in the search.
    own: the loss that the search compares, over windows at the spacing of the configuration. midnight, every: over the
    forecasts of the same 28 days issued at midnight, or at every hour."""
    from neuralforecast import NeuralForecast

    y, start = data or panel()
    df = frame(y, start, 0, YEAR)
    out = {}
    for spacing in (24, 1):
        nf = NeuralForecast(models=[build(network, config, spacing)], freq="h")
        nf.fit(df=df, val_size=BLOCK * 24)
        f = nf.predict_insample(step_size=1)
        issue = f["cutoff"] + HOUR
        first, end = start + pd.Timedelta(days=YEAR - BLOCK), start + pd.Timedelta(days=YEAR)
        keep = (issue >= first) & (issue + H * HOUR <= end)
        error = (f[network] - f["y"]).abs()[keep]
        night = issue[keep].dt.hour == 0
        assert night.sum() == len(y) * BLOCK * H and len(error) == len(y) * (24 * BLOCK - H + 1) * H
        out[spacing] = dict(own=float(nf.models[0].valid_trajectories[-1][1]), midnight=float(error[night].mean()), every=float(error.mean()))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=("search", "fit", "validate"))
    p.add_argument("seeds", nargs="+", type=int)
    p.add_argument("--network", choices=NETWORKS, default="NHITS")
    p.add_argument("--data", choices=tuple(PANELS), default="load")
    p.add_argument("--spacing", type=int, nargs="+", choices=(1, 24), default=(24, 1))
    p.add_argument("--fold", type=int, help="one of the five groups only, in a file of its own")
    a = p.parse_args()
    warnings.filterwarnings("ignore")
    for name in ("pytorch_lightning", "lightning", "lightning.pytorch", "ray"):
        logging.getLogger(name).setLevel(logging.ERROR)
    import torch

    threads = int(os.getenv("OMP_NUM_THREADS", "2"))
    torch.set_num_threads(threads)
    out = folder(a.network, a.data)
    out.mkdir(parents=True, exist_ok=True)
    data = panel(a.data)
    for s in a.seeds:
        path = out / f"search_{s}.json"
        if a.task == "search":
            if not path.exists():
                found = search(s, int(os.getenv("SEARCH_CPUS", "8")), data=data, network=a.network, each=threads)
                path.write_text(json.dumps(found, indent=1))
                print("seed", s, "spacing of the ten:", [t["step_size"] for t in found["trials"]], "chosen:",
                      found["trials"][found["best"]], time.strftime("%H:%M:%S"), flush=True)
            continue
        found = json.loads(path.read_text())
        best = found["trials"][found["best"]]
        config = {k: v for k, v in best.items() if k != "loss"}
        if a.task == "validate" and not (dest := out / f"validate_{s}.json").exists():
            v = dict(seed=s, searched=best["loss"], **{str(k): r for k, r in validate(config, data, a.network).items()})
            dest.write_text(json.dumps(v, indent=1))
            print(v, time.strftime("%H:%M:%S"), flush=True)
        for spacing in a.spacing if a.task == "fit" else ():
            dest = out / (f"fit_{s}_{spacing}.csv" if a.fold is None else f"fit_{s}_{spacing}_{a.fold}.csv")
            if not dest.exists():
                part = dest.with_suffix(".part")
                fit(config, s, spacing, data, range(FOLDS) if a.fold is None else [a.fold], a.network).to_csv(part, index=False, float_format="%.8g")
                part.replace(dest)


if __name__ == "__main__":
    main()
