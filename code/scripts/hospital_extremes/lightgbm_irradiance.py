"""LightGBM with exactly the irradiance input of the other models.

The published row also gave LightGBM the ensemble spread of irradiance and a solar index.
Here it receives only the ensemble mean, as Chronos and TimeXer do. Estimation, validation,
test, issues, targets, settings and error quantiles stay as in hospital_rolling (read only).

    CUDA_VISIBLE_DEVICES= .venv/bin/python code/scripts/hospital_extremes/lightgbm_irradiance.py
"""

import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/scripts/hospital_rolling"))

import features as F  # noqa: E402
import models as M  # noqa: E402
from cadence_scores import path_for, score_fresh  # noqa: E402
from cpu_residuals import inputs  # noqa: E402
from grid import P  # noqa: E402

OUT = Path("/dev/shm/sense-extremes-1018/lightgbm_irradiance")
EXTRA = ("sun_sd", "sun_index")
weather = F.weather


def mean_only(*args):
    f = weather(*args)
    for k in EXTRA:
        f.pop(k, None)  # absent in the reference model
    return f


def run(job):
    fit, a, b = STATE["fit"], STATE["a"], job
    path = OUT / f"{b}.npz"
    if path.exists():
        return
    r = score_fresh(a, int(b), fit.forecast(b, [0])[0], P)
    with np.load(path_for("cpu_control", b, 0)) as ref:
        np.testing.assert_array_equal(ref["split"], a["split"])
        np.testing.assert_array_equal(np.isfinite(ref["crps"]), np.isfinite(r["crps"]))
    tmp = path.with_suffix(".part.npz")
    np.savez(tmp, **{k: r[k] for k in ("crps", "residual", "width80", "covered", "split")})
    tmp.replace(path)


STATE = {}

if __name__ == "__main__":
    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    a = inputs("solar")
    bs = a["anchors"]
    # The unchanged model must give the published scores before the change is made.
    old = M.Fit(a, "solar", deadline=None)
    for b in bs[[0, 200, -1]]:
        got = score_fresh(a, int(b), old.forecast(b, [0])[0], P)["crps"]
        with np.load(path_for("cpu_solar", b, 0)) as ref:
            np.testing.assert_allclose(got, ref["crps"], rtol=1e-5, atol=1e-7)
    print("published model reproduced", round(time.time() - t0), "s", flush=True)
    F.weather = mean_only
    u = np.array([bs[0]])
    names = list(F.design(a, u, np.array([0]), u + 5, "solar"))
    base = list(F.design(a, u, np.array([0]), u + 5, "control"))
    assert [k for k in names if k not in base] == ["sun"] and set(base) < set(names)
    STATE.update(a=a, fit=M.Fit(a, "solar", deadline=None))
    with mp.get_context("fork").Pool(6) as pool:
        for i, _ in enumerate(pool.imap_unordered(run, bs), 1):
            if i % 100 == 0:
                print(i, "of", len(bs), round(time.time() - t0), "s", flush=True)
    print("done", len(list(OUT.glob("[0-9]*.npz"))), round(time.time() - t0), "s")
