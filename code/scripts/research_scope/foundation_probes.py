"""Repeat the visitor, context, plant-state and issue-time experiments."""

import argparse

import numpy as np
import pandas as pd
from fm_worker import load_new_model, run_new_model

from sense_energy.analysis.forecast_anatomy import mobility_scores
from sense_energy.config import REPORTS_DIR
from sense_energy.data.mobility import ATTRIBUTION
from sense_energy.experiments import forecast_probe as probe
from sense_energy.experiments import poc
from sense_energy.experiments.fm_covariates import standardise
from sense_energy.experiments.zero_shot import _assemble, contexts_for

OUT = REPORTS_DIR / "foundation_comparison"


def windows_as_arrays(windows):
    if windows is None:
        return None, None
    cov, history = [], []
    for p, f in windows:
        known = {key: p[key] for key in f}
        a, b = standardise(known, f)
        if f:
            cov.append(np.stack([np.r_[a[k], b[k]] for k in f]))
        past = [k for k in p if k not in f]
        if past:
            history.append(
                np.stack([(p[k] - np.mean(p[k])) / max(np.std(p[k]), 1.0e-6) for k in past])
            )
    return np.stack(cov) if cov else None, np.stack(history) if history else None


def run(family, suite):
    model = load_new_model(family)
    cfg, panel = probe.setup(probe.MOBILITY_SITES if suite == "mobility" else None)
    start, end, stride = (
        (probe.MOBILITY_START, probe.MOBILITY_END, 1)
        if suite == "mobility"
        else (cfg["test_start"], cfg["test_end"], cfg["origin_stride_days"])
    )
    origins = poc.make_origins(panel, cfg, start, end, stride)
    length = cfg["context_periods"]
    if suite == "mobility":
        specs = [("mob_" + v, v, length, origins) for v in probe.MOBILITY_VARIANTS] + [
            ("mob_" + v + "_ctx336", v, 336, origins) for v in ("base", "oracle")
        ]
    elif suite == "plant":
        specs = [("plant_" + v, v, length, origins) for v in ("state_oracle", "state_past")]
    elif suite == "context":
        specs = [(f"ctx{n}", None, n, origins) for n in (*probe.CONTEXTS, *probe.LONG_CONTEXTS)]
    else:
        specs = [
            (
                f"issue{hour:02}",
                None,
                length,
                probe.intraday_origins(panel, cfg, start, end, stride, hour),
            )
            for hour in probe.ISSUE_HOURS
        ]
    paths = []
    OUT.mkdir(parents=True, exist_ok=True)
    quantiles = cfg["quantiles"]
    for label, variant, n, days in specs:
        path = OUT / f"{family}_{label}.parquet"
        paths.append(path)
        if path.exists():
            continue
        local = {**cfg, "context_periods": n}
        keys, contexts, h = contexts_for(panel, days, local)
        windows = None
        if suite == "mobility":
            windows = probe.mobility_windows(panel, days, local, variant)
        elif suite == "plant":
            windows = probe.plant_windows(panel, days, local, variant)
        cov, past = windows_as_arrays(windows)
        del windows
        q, _ = run_new_model(
            family,
            contexts,
            h,
            cov,
            16 if cov is not None or n > 4000 else 64,
            quantiles,
            model,
            past,
        )
        frame = _assemble(label, keys, q, q[:, :, quantiles.index(0.5)], panel, quantiles)
        tmp = path.with_suffix(".tmp")
        frame.to_parquet(tmp, index=False)
        tmp.replace(path)
        print(family, label, len(frame), flush=True)
    frames = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    if suite == "mobility":
        target = OUT / f"{family}_mobility.parquet"
        frames.to_parquet(target, index=False)
        scores, delta, _ = mobility_scores(panel, target)
        scores.to_csv(OUT / f"{family}_mobility_scores.csv", index=False)
        delta.to_csv(OUT / f"{family}_mobility_paired.csv", index=False)
        print(ATTRIBUTION)
    else:
        _, scores, _ = poc.score(frames, panel, quantiles)
        scores.dropna(axis=1, how="all").to_csv(OUT / f"{family}_{suite}_scores.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["timestral", "t0gamma"])
    parser.add_argument("suite", choices=["mobility", "context", "plant", "intraday"])
    opts = parser.parse_args()
    run(opts.model, opts.suite)
