"""Recheck contrasts and copy only aggregate outputs for the note."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
D = ROOT / "results/experiments/icml_comparison/recall/transfer_views/paired_times"
P = ROOT / "results/papers/icml_forecast_transfer_tests/tables"
FILES = [
    "paired",
    "steps",
    "dose",
    "occurrences",
    "positions",
    "identity",
    "reversal_intervals",
    "assignment",
    "mixed",
    "influence",
    "influence_curves",
]


def load_all():
    data = {}
    for name in FILES:
        frame = pd.read_csv(D / (name + ".csv"))
        assert len(frame) > 0 and frame.notna().all().all()
        assert np.isfinite(frame.select_dtypes("number").to_numpy()).all()
        if "lo" in frame:
            assert (frame.hi >= frame.lo).all() and (frame.min_run <= frame.max_run).all()
        data[name] = frame
    return data


def wide(x, index):
    return x.pivot(index=index, columns="metric", values="value")


def verify(data):
    a = wide(data["paired"], ["source", "model", "arm"])
    x = wide(data["dose"], ["source", "arm", "dose"])
    y = wide(data["positions"], ["source", "model", "scope", "view", "extra"])
    z = wide(data["assignment"], ["source", "arm", "dose"])
    w = wide(data["mixed"], ["source", "arm", "passes", "comparison"])
    for frame in [a, x, w]:
        np.testing.assert_allclose(frame.difference, frame.R_early - frame.R_mid, atol=2e-8)
        np.testing.assert_allclose(frame.gap_pp, frame.held - frame.train, atol=2e-8)
        np.testing.assert_allclose(frame.apparent, frame.value - frame.difference, atol=2e-8)
    np.testing.assert_allclose(z["mean"], x.loc[z.index].difference, atol=1.0e-7)
    np.testing.assert_allclose(y.value - y.apparent, y.difference, atol=1.0e-8)
    assert len(data["steps"]) == 120 and (data["steps"].minimum > 0).all()
    assert len(x) == 48 and len(y) == 1600 and len(data["influence"]) == 10 and len(w) == 16
    assert len(data["identity"]) == 64
    for (s, m), part in data["identity"].groupby(["source", "model"]):
        scores = a.loc[s, m, "incumbent"]
        np.testing.assert_allclose(scores.difference, part.difference.iloc[-1], atol=2.0e-6)
        np.testing.assert_allclose(scores.R_early, part.gain.iloc[0], atol=2.0e-6)
        np.testing.assert_allclose(scores.R_mid, part.gain.iloc[-1], atol=2.0e-6)
        ref = a.loc[s, m, "specialists"]
        np.testing.assert_allclose(ref.later_early, scores.later_early, atol=1.0e-8)
        np.testing.assert_allclose(ref.later_mid, a.loc[s, m, "midnight"].later_mid, atol=1.0e-8)
        pos = y.loc[s, "bolt", "all", "actual", 15]
        np.testing.assert_allclose(pos.difference, x.loc[s, "fixed", 16].difference, atol=1.0e-5)
    for folder, n in dict(fits=120, coverage=240, arrange=200, mixed=16, influence=40).items():
        assert len(list((D / folder).glob("*.npz"))) == n
    print(
        "All checks passed for the eleven aggregate tables and five sets of experimental outputs."
    )


if __name__ == "__main__":
    data = load_all()
    verify(data)
    P.mkdir(exist_ok=True, parents=True)
    for name in FILES:
        (P / (name + ".csv")).write_bytes((D / (name + ".csv")).read_bytes())
