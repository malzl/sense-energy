"""Recompute the full archive in restartable 14-day chunks using the external model runtime.

Supply the project src, external worker directory and project dependencies on PYTHONPATH
(or install both model packages in the project environment).
"""

import argparse
import fcntl

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from fm_worker import load_new_model, run_new_model

from sense_energy.config import REPORTS_DIR
from sense_energy.experiments import poc
from sense_energy.experiments.fm_covariates import CovariateWindows, standardise
from sense_energy.experiments.forecast_probe import RECORD_END, RECORD_START, setup
from sense_energy.experiments.zero_shot import contexts_for


def forecast_record(name, weather):
    cfg, panel = setup()
    origins = poc.make_origins(panel, cfg, RECORD_START, RECORD_END, 1)
    base = REPORTS_DIR / "foundation_comparison"
    folder = base / f"record_{name}_{weather}"
    folder.mkdir(parents=True, exist_ok=True)
    out = folder.with_suffix(".parquet")
    qs = [0.1, 0.3, 0.5, 0.7, 0.9]
    model = load_new_model(name)
    cw = CovariateWindows(cfg, panel, weather) if weather != "none" else None
    j = {s: i for i, s in enumerate(panel.sites)}
    parts = []
    for start in range(0, len(origins), 14):
        days = origins[start : start + 14]
        path = folder / f"{start:04}.parquet"
        parts.append(path)
        if path.exists():
            continue
        keys, x, h = contexts_for(panel, days, cfg)
        features = None
        if cw:
            features = np.empty((len(keys), len(cw.names), x.shape[1] + h), dtype="float32")
            for i, (o, s) in enumerate(keys):
                past, future = standardise(*cw.window(o, j[s], s, x.shape[1], h))
                for k, n in enumerate(cw.names):
                    features[i, k] = np.r_[past[n], future[n]]
        q, _ = run_new_model(name, x, h, features, 16 if cw else 96, qs, model)
        frames = []
        for i, o in enumerate(days):
            steps = o.target_pos - o.origin_pos - 1
            v = q[i * len(j) : (i + 1) * len(j)][:, steps].reshape(-1, len(qs))
            frames.append(
                pd.DataFrame(
                    {
                        "model": name + "_" + weather,
                        "target": np.tile(panel.index[o.target_pos], len(j)),
                        "site_code": np.repeat(panel.sites, len(steps)),
                        "point": v[:, 2],
                        **{f"q{int(t * 100)}": v[:, k] for k, t in enumerate(qs)},
                    }
                )
            )
        tmp = path.with_suffix(".tmp")
        pd.concat(frames).to_parquet(tmp, index=False)
        tmp.replace(path)
        print(name, weather, start + len(days), len(origins), flush=True)
    tmp = out.with_suffix(".tmp")
    with pq.ParquetWriter(tmp, pq.read_schema(parts[0])) as writer:
        for part in parts:
            writer.write_table(pq.read_table(part))
    tmp.replace(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=["timestral", "t0gamma"])
    ap.add_argument("weather", choices=["none", "ifs"])
    args = ap.parse_args()
    folder = REPORTS_DIR / "foundation_comparison" / f"record_{args.model}_{args.weather}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not folder.with_suffix(".parquet").exists():
            forecast_record(args.model, args.weather)
