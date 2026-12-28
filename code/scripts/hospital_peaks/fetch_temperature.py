"""Local working copy of the 16:30 Chronos-3 Large forecasts with calendar and temperature.

Reads our own archived predictions from the private bucket (nothing is written there), checks the
checksum through hospital_rolling/forecast_store.py and keeps leads 7.5-31.5 h (the first complete
local date) of the 11 acute hospitals in memory. Also verifies the CRPS against the saved scores.
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hospital_rolling"))
from cadence_scores import path_for, score_fresh  # noqa: E402
from forecast_store import connect, restore  # noqa: E402
from grid import load  # noqa: E402

OUT = Path("/dev/shm/sense-extremes-1018/peak_time")
KEYS = ("temperature", "flag")


def main():
    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=True)
    a = load("main")
    acute = np.flatnonzero(a["service"] == 0)
    client, scope = connect()

    def one(job):
        key, b = job
        path = OUT / f"{key}_{b}.npz"
        if path.exists():
            return
        f = restore(client, scope, key, int(b), 0)
        assert int(f["origin"]) == b
        if b in a["anchors"][[0, 200, -1]]:
            q = (f["q"] / a["scale"][:, None, None]).astype("f")
            with np.load(path_for(key, b, 0)) as s:
                np.testing.assert_allclose(
                    score_fresh(a, int(b), q, f["p"])["crps"], s["crps"], rtol=1e-6
                )
        tmp = path.with_suffix(".part.npz")
        np.savez(tmp, q=f["q"][acute, 15:63], p=f["p"], sites=acute)
        tmp.replace(path)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, [(k, b) for k in KEYS for b in a["anchors"]]))
    print({k: len(list(OUT.glob(f"{k}_[0-9]*[0-9].npz"))) for k in KEYS})


if __name__ == "__main__":
    main()
