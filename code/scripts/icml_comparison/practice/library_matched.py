"""Study P (PROTOCOL.md): every candidate of the stored default searches, fitted again as in the search and scored with
the validation objective of the library and with objectives that are the same for all candidates.

    nf/bin/python library_matched.py one NHITS load 3 7     # search 3, candidate 7
    taskset -c 20-23 nf/bin/python library_matched.py all --workers 4

Needs the environment of library_example.py. Finished candidates are skipped. Each candidate gets a JSON file with its
losses and an NPZ file with its forecasts on the validation days and on the later days.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

import library_example as L
import numpy as np
import pandas as pd

OUT = L.OUT / "matched"
CASES = [(n, d) for n in L.NETWORKS for d in L.PANELS]


def paths(network, data, seed, trial):
    stem = OUT / f"{network.lower()}_{data}" / f"candidate_{seed}_{trial}"
    return stem.with_suffix(".json"), stem.with_suffix(".npz")


def mean(e, mask):
    return float(e[mask].mean())


def one(network, data, seed, trial):
    from neuralforecast import NeuralForecast

    done, kept = paths(network, data, seed, trial)
    if done.exists():
        return
    done.parent.mkdir(parents=True, exist_ok=True)
    found = json.loads((L.folder(network, data) / f"search_{seed}.json").read_text())
    stored = found["trials"][trial]
    config = {k: v for k, v in stored.items() if k != "loss"}
    spacing = int(config["step_size"])
    y, start = L.panel(data)
    scale = y[:, : L.YEAR * 24].mean(1)
    began = time.time()
    nf = NeuralForecast(models=[L.build(network, config, spacing)], freq="h")
    nf.fit(df=L.frame(y, start, 0, L.YEAR), val_size=L.BLOCK * 24)
    own = float(nf.models[0].valid_trajectories[-1][1])
    f = nf.predict_insample(step_size=1)
    issue = f["cutoff"] + L.HOUR
    first, end = start + pd.Timedelta(days=L.YEAR - L.BLOCK), start + pd.Timedelta(days=L.YEAR)
    keep = (issue >= first) & (issue + L.H * L.HOUR <= end)
    v, hour = f[keep], issue[keep].dt.hour.to_numpy()
    error = (v[network] - v["y"]).abs().to_numpy()
    assert len(error) == len(y) * (24 * L.BLOCK - L.H + 1) * L.H
    task = L.losses(v, network, start, scale)[1].mean(0)  # hours from noon to midnight, issued at midnight and at noon
    last = min(L.LAST, (y.shape[1] - 12) // 24)
    cv = nf.cross_validation(df=L.frame(y, start, L.NEXT - L.HISTORY, last, tail=12), use_fitted=True, n_windows=None, step_size=12,
                             test_size=24 * (last - L.NEXT) + 12)
    key, later = L.losses(cv, network, start, scale)
    out = dict(network=network, data=data, seed=seed, trial=trial, spacing=spacing, chosen=bool(found["best"] == trial), searched=stored["loss"],
               own=own, every=float(error.mean()), midnight=mean(error, hour == 0), noon=mean(error, hour == 12),
               task_midnight=float(task[0]), task_noon=float(task[1]), later_midnight=float(later[:, 0].mean()), later_noon=float(later[:, 1].mean()),
               finite=bool(np.isfinite(error).all()), minutes=round((time.time() - began) / 60, 2))
    np.savez_compressed(kept.with_suffix(".part.npz"), validation=v[network].to_numpy("f"), validation_y=v["y"].to_numpy("f"),
                        validation_hour=hour.astype("i1"), later_key=key.astype("i4"), later=later.astype("f"),
                        later_forecast=cv[network].to_numpy("f"), later_y=cv["y"].to_numpy("f"))
    kept.with_suffix(".part.npz").replace(kept)
    done.write_text(json.dumps(out, indent=1))
    print(json.dumps(out), time.strftime("%H:%M:%S"), flush=True)


def everything(workers):
    """All 600 candidates, a fixed number of single-thread workers at a time."""
    env = {**os.environ, **{f"{k}_NUM_THREADS": "1" for k in ("OMP", "MKL", "OPENBLAS")}}
    waiting = [(n, d, s, t) for n, d in CASES for s in range(1, 11) for t in range(10) if not paths(n, d, s, t)[0].exists()]
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    print(len(waiting), "candidates", time.strftime("%d %b %H:%M:%S"), flush=True)
    running, failed = {}, []
    while waiting or running:
        for proc in [p for p in running if p.poll() is not None]:
            task, began = running.pop(proc)
            good = proc.returncode == 0 and paths(*task)[0].exists()
            print("done  " if good else "FAILED", *task, f"{(time.time() - began) / 60:.1f} min", time.strftime("%H:%M:%S"), flush=True)
            if not good:
                failed.append(task)
        if waiting and len(running) < workers:
            task = waiting.pop(0)
            with (logs / "{}_{}_{}_{}.log".format(*task)).open("w") as log:
                proc = subprocess.Popen([sys.executable, "-B", __file__, "one", *map(str, task)], stdout=log, stderr=log, env=env)
            running[proc] = task, time.time()
        else:
            time.sleep(1)
    print("failed:", failed, time.strftime("%d %b %H:%M:%S"), flush=True)
    sys.exit(bool(failed))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=("one", "all"))
    p.add_argument("case", nargs="*")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.task == "all":
        everything(a.workers)
    else:
        warnings.filterwarnings("ignore")
        import logging

        import torch

        for name in ("pytorch_lightning", "lightning", "lightning.pytorch"):
            logging.getLogger(name).setLevel(logging.ERROR)
        torch.set_num_threads(1)
        one(a.case[0], a.case[1], int(a.case[2]), int(a.case[3]))
