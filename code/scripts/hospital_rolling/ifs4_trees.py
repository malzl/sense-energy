"""LightGBM on the four-member EMOS means, preserving the original partition and anchors."""

import multiprocessing as mp
import os, sys, shutil, time
import pandas as pd
import numpy as np
from cpu_residuals import inputs, snapshot, Replay
from models import Fit, VISITS, EXTERNAL
from grid import P
from ifs4_native import WX4, OUTPUT, RUN_OFFSETS
from cadence_scores import score_fresh, atomic, path_for

# No raw atmospheric variables or missing products filled from the control.
# Net radiation/cloud, solid precipitation, spread-only predictors are omitted.
# 'net' would reduce exactly to 'control' without any net radiation or cloud.
ARMS = [k for k in EXTERNAL + ["joint"] + VISITS if k not in ("combined", "normal", "net")]
TRAIN = WX4 / "trees"


def prepare(arm):
    a = inputs(arm)
    panel = "visit" if arm in VISITS else "main"
    calibrated = {}
    for k in ["temp", "wind", "humidity", "rain", "sun"]:
        field = k if k == "temp" else k + "_mean"
        with np.load(WX4 / (panel + "_" + field + ".npz")) as f:
            v = f["mean"]
            warm = int(f["warm"])
        v[:warm] = np.nan
        assert np.isfinite(v[warm:, :, 1:]).all()
        calibrated[k] = calibrated[k + "_mean"] = v
    # Keep original feature positions. All-missing columns cannot generate a split.
    missing = np.full_like(v, np.nan)
    for k in ("temp_sd", "wind_sd", "rain_sd", "humidity_sd", "sun_sd", "snow", "net", "cloud"):
        calibrated[k] = missing
    a["w"] = a["ifs"] = calibrated
    a["typical"] = (
        pd.DataFrame(calibrated["temp"][:, :, 4:8].mean(2))
        .shift(1)
        .rolling(31, center=True, min_periods=1)
        .mean()
        .shift(365)
        .to_numpy("f")
    )
    assert a["split"][0] // 48 >= warm + 5
    return a


def run(item):
    arm, until, smoke = item
    a = prepare(arm)
    bs = a["anchors"]
    model = TRAIN / arm / ("model_" + str(bs[0]) + ".npz")
    model.parent.mkdir(exist_ok=True, parents=True)
    if not model.exists():
        fit = Fit(a, arm, deadline=None)
        snapshot(fit, model)
    replay = Replay(arm, root=TRAIN, a=a)
    for off in RUN_OFFSETS:
        todo = bs[[0, -1]] if smoke else bs
        for bi, b in enumerate(todo):
            if time.time() > until:
                return
            if shutil.disk_usage(WX4).free < 50 * 2**30:
                raise OSError("disk reserve")
            folder = OUTPUT / "mean" / ("cpu_" + arm) / str(off) / str(b)
            if (folder / "scores.npz").exists():
                continue
            q = replay.forecast(b, [off])[0]
            if bi == 0 and off == 0 and "fit" in locals():
                np.testing.assert_array_equal(q, fit.forecast(b, [off])[0])
            assert q.shape == (len(a["scale"]), 384, 103) and np.isfinite(q).all()
            r = score_fresh(a, int(b + off), q, P)
            r.pop("calendar", None)
            base = path_for("cpu_" + arm, b, off)
            if base.exists():
                with np.load(base) as f:
                    np.testing.assert_array_equal(f["split"], a["split"])
                    np.testing.assert_array_equal(np.isfinite(f["crps"]), np.isfinite(r["crps"]))
                    r["original_crps"] = f["crps"]
                    r["original_residual"] = f["residual"]
            # Keep fitted tree text + all residual quantiles for exact local replay.
            atomic(folder / "scores.npz", p=P, origin=b + off, **r)
            if bi == 0 or (bi + 1) % 100 == 0:
                print(arm, off, bi + 1, "of", len(todo), flush=True)
        if smoke:
            return
    print("done", arm, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    until = int(sys.argv[1])
    keys = sys.argv[2:] or ARMS
    assert set(keys) <= set(ARMS)
    with mp.get_context("fork").Pool(min(len(keys), 7)) as pool:
        pool.map(run, [(k, until, False) for k in keys], chunksize=1)
