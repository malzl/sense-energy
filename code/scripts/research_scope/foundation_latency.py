"""Replay the native meters at fixed issue times with 0, 24 or 48 hours of simulated delay."""

import json
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
from fm_worker import load_new_model, run_new_model
from meter_replay import block_interval, original_readings, per_site, site_summary

from sense_energy.config import PROJECT_ROOT, REPORTS_DIR
from sense_energy.experiments import poc
from sense_energy.experiments.forecast_probe import setup
from sense_energy.experiments.zero_shot import contexts_for


def run(family):
    cfg, panel = setup()
    model = load_new_model(family)
    sites = panel.sites
    raw = panel.y_raw[sites]
    strict, _, _, _ = original_readings(PROJECT_ROOT / "code/data", raw)
    rng = np.random.default_rng(20261124)
    outputs = {}
    for source, meter in (
        ("strict", pd.DataFrame(strict, index=raw.index, columns=sites)),
        ("stored", panel.y_imp[sites]),
    ):
        view = replace(panel, y_imp=meter)
        for hours in (0, 24, 48):
            variant = {**cfg, "data_lag_periods": 2 * hours}
            origins = poc.make_origins(
                view, variant, cfg["test_start"], cfg["test_end"], cfg["origin_stride_days"]
            )
            _, x, h = contexts_for(view, origins, variant)
            ok = np.isfinite(x).all(axis=1)
            q = np.full((len(x), h), np.nan)
            q[ok] = run_new_model(family, x[ok], h, None, 48, [0.5], model)[0][:, :, 0]
            by_origin = q.reshape(len(origins), len(sites), h)
            outputs[source, hours] = np.concatenate(
                [
                    a[:, o.target_pos - o.origin_pos - 1].T
                    for a, o in zip(by_origin, origins, strict=True)
                ]
            )
            print(family, source, hours, flush=True)
    pos = np.concatenate([o.target_pos for o in origins])
    y = strict[pos]
    mask = np.isfinite(y) & np.logical_and.reduce([np.isfinite(a) for a in outputs.values()])
    result = dict(
        matched_cells=int(mask.sum()),
        sites=int(mask.any(axis=0).sum()),
        origins=len(origins),
        horizons="Meter availability delays in hours. Hold the 16:30 decision and target day fixed. Normalize by original actual demand.",
    )
    estimates = {k: per_site(y, a, mask) for k, a in outputs.items()}
    for (s, h), estimate in estimates.items():
        result[f"{s}_{h}h"] = site_summary(estimate, rng)
        if h:
            difference = site_summary(estimate - estimates[s, 0], rng)
            difference["95_origin_pair_block"] = block_interval(
                panel.local_date[pos], y, mask, outputs[s, h], outputs[s, 0], rng
            )
            result[f"{s}_{h}h_minus_0h"] = difference
    path = REPORTS_DIR / "foundation_comparison" / f"{family}_meter_latency.json"
    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run(sys.argv[1])
