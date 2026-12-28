"""One configuration of original normalized quantiles. The optional working copy is RAM only."""

import os
import shutil
import sys
import time

import numpy as np
from grid import load
from recalibrate import ROOT, VISITS, Replay, forecast
from stream import RAM

WORK = RAM / "isotonic_scratch"
PRIVATE = ROOT / "dependence"


def inputs(key, offset):
    name = key.removeprefix("emos_")
    panel = "visit" if name in VISITS else "main"
    a = load(panel)
    with np.load(ROOT / f"{key}_{offset:02d}.npz") as f:
        np.testing.assert_array_equal(a["split"], f["split"])
        np.testing.assert_array_equal(a["anchors"], f["anchors"])
        np.testing.assert_array_equal(a["scale"], f["scale"])
        assert int(f["offset"]) == offset
        p = f["levels"]
        original = f["blocks"][0]
    return a, p, original


def read(key, offset, a, p, stage=False):
    name = key.removeprefix("emos_")
    shape = (len(a["anchors"]), len(a["scale"]), 336, len(p))
    path = WORK / f"{key}_{offset:02d}.npy"
    if path.exists():
        q = np.load(path, mmap_mode="r")
        assert q.shape == shape and q.dtype == np.float32
        return q
    replay = Replay(name[4:]) if name.startswith("cpu_") else None
    if key != name and replay is not None:
        from calibrated_inputs import apply

        apply(replay.a, "visit" if name in VISITS else "main")
    if stage:
        WORK.mkdir(parents=True, mode=0o700, exist_ok=True)
        assert not WORK.stat().st_mode & 0o077
        assert shutil.disk_usage(WORK).free > 120 * 2**30
        tmp = path.with_suffix(".part.npy")
        q = np.lib.format.open_memmap(tmp, mode="w+", dtype="f", shape=shape)
    else:
        q = np.empty(shape, dtype="f")
    for i, b in enumerate(a["anchors"]):
        if key != name and replay is None:
            with np.load(RAM / "emos_native" / f"{name}_{offset:02d}" / f"{i:04d}.npz") as f:
                assert int(f["origin"]) == b + offset
                v = f["p"]
                x = (f["q"][:, :336] / a["scale"][:, None, None]).astype("f")
        else:
            x, v = forecast(a, name, b, replay, offset)
        np.testing.assert_array_equal(v, p)
        q[i] = x
        if i % 100 == 99:
            print(key, "loaded", i + 1, flush=True)
    if stage:
        q.flush()
        tmp.replace(path)
    return q


if __name__ == "__main__":
    os.umask(0o077)
    for k in sys.argv[1:]:
        tic = time.monotonic()
        a, p, _ = inputs(k, 0)
        read(k, 0, a, p, stage=True)
        print(k, "ready", time.monotonic() - tic)
