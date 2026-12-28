"""Median forecast of the chosen SARIMA for all issues, needed for its bias on extreme days (same fit as the paper)."""

import json
import sys
from pathlib import Path

import numpy as np
from scenario_base import RAM, panel


def main():
    a0 = panel()
    sys.path.insert(0, str(Path(__file__).parents[1] / "hospital_transformer"))
    from data import PRIVATE
    from sarima import ORDERS, P, Sarima, dataset, name

    runs = [json.loads(p.read_text()) for p in (PRIVATE / "sarima").glob("*.json")]
    assert len(runs) == len(ORDERS)
    best = min(runs, key=lambda r: r["validation_mae_pct"])
    m = Sarima(dataset(), {k: best[k] for k in "pqQ"})
    m.calibrate()
    print("fitted", name(best), flush=True)
    folder = RAM / "runs/sarima_history/issued"
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    mid = int(np.abs(np.asarray(P) - 0.5).argmin())
    for b in a0["anchors"]:
        np.savez(folder / f"{b}.npz", q=m.forecast(b)[:, :, [mid, mid]].astype("f4"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
