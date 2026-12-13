"""Paired date/trust sensitivity and original-meter label audit for the new models."""

import json

import numpy as np
import pandas as pd
from meter_replay import original_readings, score_saved
from transfer_error_uncertainty import main as interval_analysis

from sense_energy.config import DATA_DIR, REPORTS_DIR


def run():
    out = REPORTS_DIR / "foundation_comparison"
    pairs = []
    for m in ("timestral", "t0gamma"):
        pairs.extend([(f"{m}_6w", f"{m}_2w"), (f"{m}_12w", f"{m}_6w")])
        pairs.extend([(f"{m}_{w}w", f"chronos2_{w}w") for w in (2, 6, 12)])
    pairs.extend([(f"t0gamma_{w}w", f"timestral_{w}w") for w in (2, 6, 12)])
    # Both Hub repositories were created after the last evaluation target.
    checks = interval_analysis(pairs, out, "2026-10-15")
    (out / "transfer_crossed_intervals.json").write_text(
        json.dumps(checks, indent=2, allow_nan=False) + "\n"
    )
    pooled = pd.read_csv(out / "benchmark_site_pooled.csv").set_index("model")
    reference = pd.read_parquet(
        REPORTS_DIR / "poc/forecasts_chronos2_ifs.parquet", columns=["site_code", "target", "point"]
    )
    ix = reference.pivot(index="target", columns="site_code", values="point")
    raw = pd.read_parquet(
        DATA_DIR / "processed/elec/site/wide_raw.parquet", columns=ix.columns.tolist()
    )
    clean, _, _, count = original_readings(DATA_DIR, raw)
    pos = raw.index.get_indexer(ix.index)
    if min(pos) < 0:
        raise ValueError("Missing target times")
    truth = raw.to_numpy()[pos]
    present = np.isfinite(clean[pos])
    pred = {}
    for name in pooled.index:
        if name.startswith(("timestral", "t0gamma", "chronos2")):
            f = pd.read_parquet(
                REPORTS_DIR / f"poc/forecasts_{name}.parquet",
                columns=["site_code", "target", "point"],
            )
            pred[name] = (
                f.pivot(index="target", columns="site_code", values="point")
                .reindex_like(ix)
                .to_numpy()
            )
    scores = score_saved(pred, truth, present, pooled, np.random.default_rng(20261124))
    result = dict(
        label="Original actual readings at all constituent meters",
        meters=count,
        observed=int(np.isfinite(truth).sum()),
        original=int(present.sum()),
        scores=scores,
    )
    (out / "original_meter_scores.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
