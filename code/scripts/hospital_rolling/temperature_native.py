"""Generate native output for one local EMOS variant with the existing Chronos environment."""

import argparse
import os
import shutil

import numpy as np
from frozen import SPECS, get_model, infer, inputs, setup, values
from grid import PRIV, save
from stream import RAM


def prepare(key):
    a = setup(key)
    panel = "visit" if key in ("visit", "visits", "stale") else "main"
    with np.load(PRIV / "recalibration" / (panel + "_emos.npz")) as f:
        np.testing.assert_array_equal(f["split"], a["split"])
        assert "temp" in a["fields"]
        a["cov"]["temp"] = f["temp"]
    a["past"]["temp"] = values(a, "temp", np.arange(len(a["wall"])), a["runs"])
    return a


def run(key, offset, check_inputs=False):
    a = prepare(key)
    if check_inputs:
        for i in [0, len(a["anchors"]) // 2, -1]:
            for u in (0, 12, 24, 36):
                x, z, _, _ = inputs(a, key, int(a["anchors"][i] + u))
                assert z.shape[0] == len(a["scale"]) and z.shape[2] == 384
                temp = 1 + a["fields"].index("temp")
                assert np.isfinite(z[:, temp]).all()
                assert np.isfinite(x[:, temp, -1]).all()
        print(key, "temperature inputs checked", flush=True)
        return
    import torch

    if not (os.environ.get("SENSE_EMOS_LANE") == "1" and torch.cuda.device_count() == 1):
        raise RuntimeError("Run via the shared-card guard")
    torch.set_num_threads(1)
    model = get_model(SPECS[key][0])
    directory = RAM / "emos_native" / f"{key}_{offset:02d}"
    for i, b in enumerate(a["anchors"]):
        path = directory / f"{i:04d}.npz"
        if path.is_file():
            continue
        if shutil.disk_usage(RAM).free < 36 * 2**30:
            raise OSError("Working memory reserve")
        q, daily = infer(model, a, key, int(b + offset), i == 0)
        save(
            path,
            q=q,
            p=np.asarray(model.quantiles),
            origin=b + offset,
            **({} if daily is None else dict(daily=daily)),
        )
        if i % 25 == 0:
            print(key, offset, i + 1, len(a["anchors"]), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key")
    parser.add_argument("--offset", type=int, default=0, choices=[0, 12, 24, 36])
    parser.add_argument("--check-inputs", action="store_true")
    run(**vars(parser.parse_args()))
