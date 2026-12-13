"""One frozen Chronos-3 Large D1 future-temperature arm on one idle GPU."""

import argparse
import os
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
for k in ["MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[k] = "4"
import numpy as np  # noqa: E402
from inputs import DEST, ROOT, SRC  # noqa: E402

sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast_v2"))
import foundation as fm  # noqa: E402


def run(name):
    import torch

    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    print(torch.cuda.get_device_name(0), flush=True)
    t0 = time.monotonic()
    arm = ("large", 32768, "temp")
    with np.load(DEST / "paths.npz") as f:
        ix = f["ix"]
        future = f[name]
    cases = fm.case_frame("test", 1).iloc[ix].reset_index(drop=True)
    with np.load(SRC / "panel.npz") as f:
        a = {k: f[k] for k in ("hist", "y", "holiday")}
    with np.load(SRC / "inputs/temperature_test_d01.npz") as g:
        past = g["past"]
        archived = g["future"][ix]
    start_of = np.argmax(np.isfinite(a["y"]), axis=0)
    model = fm.load("large")

    def predict(lo, hi, paths):
        items = fm.inputs_for(arm, cases, a, start_of, dict(past=past, future=paths), lo, hi)
        with torch.inference_mode():
            q, _ = model.predict_quantiles(
                items,
                prediction_length=63,
                quantile_levels=fm.LEVELS,
                batch_size=32,
                cross_learning=False,
                context_length=32768,
                symmetric_averaging=False,
                trend_differencing=False,
                context_upsampling=False,
            )
        out = np.stack([x[0].float().cpu().numpy() for x in q])[:, -48:]
        assert out.shape == (hi - lo, 48, 13) and np.isfinite(out).all()
        return np.maximum(np.sort(out, axis=-1), 0)

    ncheck = 20
    reproduced = predict(0, ncheck, archived)
    expected = np.load(SRC / "forecasts/d01/large_c32768_temp.npy", mmap_mode="r")[ix[:ncheck]]
    print(
        "archived reproduction n, different, MAE, max",
        ncheck,
        np.sum(reproduced != expected),
        abs(reproduced - expected).mean(),
        abs(reproduced - expected).max(),
        flush=True,
    )
    with (DEST / f"replay_{name}.npy").open("xb") as f:
        np.save(f, reproduced)
    t1 = time.monotonic()
    print("startup", t1 - t0, flush=True)
    for lo in range(0, len(ix), 128):
        hi = min(lo + 128, len(ix))
        path = DEST / f"{name}_{lo:04d}.npy"
        if path.exists():
            continue
        out = predict(lo, hi, future)
        with path.open("xb") as f:
            np.save(f, out)
        print(name, hi, len(ix), round(hi / (time.monotonic() - t1), 2), "cases/s", flush=True)
    print("elapsed", time.monotonic() - t0, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["control", "mean"])
    run(p.parse_args().name)
