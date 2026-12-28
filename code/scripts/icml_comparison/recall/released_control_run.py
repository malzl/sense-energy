"""Match the KDD representation experiment to the local electricity and wind panels."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "results/papers/icml_forecast_audit/replication"))
from released_control import FIRST, run, wind_inputs, windows

DEST = ROOT / "results/experiments/icml_comparison/recall"


def clinical():
    with np.load(DEST.parent / 'overlap/sense.npz') as f:
        dates = pd.date_range(end="2026-05-08", periods=len(f["active"]))
        np.testing.assert_array_equal(dates.dayofyear, f["doy"])
        np.testing.assert_array_equal(dates.dayofweek, f["dow"])
        assert dates.min() < pd.Timestamp(FIRST)
        k = dates.get_loc(FIRST)
        data = windows(f["x"][:, k * 48:], f["g"], f["active"][k:], f["scale"])
        assert data["inputs"].shape == (6189, 768)
        assert data["complete"].sum() == 4830
        assert data["valid"].sum() == 583352 and (data["scale"] > 0).all()
        return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inference", action="store_true")
    args = parser.parse_args()
    panels = {"NESO": wind_inputs(ROOT / "code/data/external/neso/generation_mix_halfhourly.csv"),
              "SENSE": clinical()}
    for panel, data in panels.items():
        print(panel, data["inputs"].shape, data["valid"].sum(), data["complete"].sum(), flush=True)
    if args.inference:
        results = []
        for batch in run(panels):
            results.append(batch)
            print(batch.round(4).to_string(index=False), flush=True)
            pd.concat(results).to_csv(DEST / 'released_control.csv', index=False)
