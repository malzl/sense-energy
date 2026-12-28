"""Substitute site-specific forward-only EMOS temperatures and recalibrate load separately."""

import argparse
import os

import numpy as np
from calibrated_inputs import apply
from conditional_calibration import evaluate_learned
from cpu_residuals import Replay, inputs
from grid import P, load
from recalibrate import ROOT, VISITS, evaluate
from stream import RAM


def run(key, offset, smoke=False):
    name = f"emos_{key}_{offset:02d}.npz"
    if not smoke and (ROOT / name).is_file() and (ROOT / "learned" / name).is_file():
        return
    panel = "visit" if key in VISITS else "main"
    a = load(panel)
    bs = a["anchors"]
    cpu = key.startswith("cpu_")
    if cpu:
        panel_inputs = apply(inputs(key[4:]), panel)
        replay = Replay(key[4:], a=panel_inputs)
        levels = P
    else:
        directory = RAM / "emos_native" / f"{key}_{offset:02d}"
        with np.load(directory / "0000.npz") as f:
            levels = f["p"]
    # Bound this transient cache by one configuration and issue slot per worker.
    cache = {}

    def issued(k):
        if k not in cache:
            if cpu:
                q = replay.forecast(bs[k], [offset])[0, :, :336].copy()
            else:
                with np.load(directory / f"{k:04d}.npz") as f:
                    assert int(f["origin"]) == bs[k] + offset
                    np.testing.assert_array_equal(levels, f["p"])
                    z = f["q"]
                q = (z[:, :336] / a["scale"][:, None, None]).astype("f")
            cache[k] = q
        return cache[k], levels

    evaluate(key, smoke=smoke, offset=offset, issued=issued)
    if not smoke:
        evaluate_learned(key, offset=offset, issued=issued)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    run(**vars(parser.parse_args()))
